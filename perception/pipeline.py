"""
perception/pipeline.py — YOLOv8n primary perception pipeline.

Consumes carla_server camera stream at 20 Hz, runs YOLOv8n inference,
tracks rolling p99 latency against 40ms SLO, emits Prometheus metrics.

Deploy:
    modal deploy perception/pipeline.py
Health check:
    curl https://<url>/health
Detections stream:
    python perception/client.py wss://<url>/ws/detections
"""
import threading
import modal

IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "ultralytics==8.3.157",
        "numpy<2",
        "fastapi",
        "uvicorn[standard]",
        "websockets",
        "prometheus-client",
    )
    .run_commands(
        # ultralytics pulls opencv-python (needs GTK/libGL chain); swap for headless
        "pip install --force-reinstall --no-deps opencv-python-headless",
        # Bake yolov8n.pt into image layer — skip download on cold start
        "python3 -c \"from ultralytics import YOLO; YOLO('yolov8n.pt')\"",
    )
)

app = modal.App("perception-sentinel-perception", image=IMAGE)

CARLA_WS = "wss://therealruthvik--perception-sentinel-carla-serve.modal.run/ws"
SLO_P99_MS = 40.0
LATENCY_WINDOW = 1000  # rolling window: ~50s at 20 Hz

_state: dict = {}
_ready: bool = False
_error: str = ""


# ── consumer thread (carla_server → YOLOv8n → det_q) ─────────────────────────

def _consumer_thread() -> None:
    """
    1. Load YOLOv8n + warm-up run.
    2. Connect to carla_server WS, consume camera frames.
    3. Run inference, track p99 latency, push detections to queue.
    """
    global _ready, _error

    import asyncio
    import base64
    import collections
    import json
    import queue
    import time

    import cv2
    import numpy as np
    import websockets
    from ultralytics import YOLO
    from prometheus_client import Counter, Gauge, Histogram

    inf_hist = Histogram(
        "perception_inference_latency_seconds",
        "YOLOv8n per-frame inference latency",
        buckets=[0.005, 0.010, 0.020, 0.030, 0.040, 0.060, 0.100, 0.200],
    )
    slo_breach_counter = Counter(
        "perception_slo_breach_total",
        "Frames where rolling p99 exceeded 40ms SLO",
    )
    p99_gauge = Gauge("perception_p99_latency_ms", "Rolling p99 inference latency (ms)")
    frames_counter = Counter("perception_frames_total", "Total frames processed by YOLOv8n")

    try:
        print("[perception] loading YOLOv8n …")
        model = YOLO("yolov8n.pt")
        # Warm-up: first inference triggers torch JIT compile; do it now not on frame 0
        # half=True enables FP16 on T4 GPU — ~2x throughput, well under 40ms SLO
        model(np.zeros((480, 640, 3), dtype=np.uint8), verbose=False, half=True)
        print("[perception] model ready (warm-up done)")

        det_q: queue.Queue = queue.Queue(maxsize=8)
        latencies: collections.deque = collections.deque(maxlen=LATENCY_WINDOW)
        _state.update({"det_q": det_q, "latencies": latencies})
        _ready = True

        async def _stream_once() -> None:
            print(f"[perception] connecting to carla_server …")
            async with websockets.connect(
                CARLA_WS,
                max_size=50 * 1024 * 1024,
                open_timeout=60,
                ping_interval=20,
                ping_timeout=40,
            ) as ws:
                print("[perception] carla_server stream connected")
                frame_n = 0
                async for raw in ws:
                    msg = json.loads(raw)
                    if msg["type"] == "status":
                        print(f"[perception] carla_server: {msg['msg']}")
                        continue
                    if msg["type"] != "camera":
                        continue

                    arr = cv2.imdecode(
                        np.frombuffer(base64.b64decode(msg["frame"]), dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    )

                    t0 = time.perf_counter()
                    results = model(arr, verbose=False, half=True)
                    lat_s = time.perf_counter() - t0
                    lat_ms = lat_s * 1000.0

                    inf_hist.observe(lat_s)
                    frames_counter.inc()
                    latencies.append(lat_ms)

                    p99 = float(np.percentile(latencies, 99)) if len(latencies) >= 10 else lat_ms
                    p99_gauge.set(p99)
                    slo_ok = p99 <= SLO_P99_MS
                    if not slo_ok:
                        slo_breach_counter.inc()

                    dets = []
                    for r in results:
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            dets.append({
                                "class": model.names[cls_id],
                                "conf": round(float(box.conf[0]), 3),
                                "box": [round(float(v), 1) for v in box.xyxy[0].tolist()],
                            })

                    payload = {
                        "frame": frame_n,
                        "ts": msg["ts"],
                        "latency_ms": round(lat_ms, 2),
                        "p99_ms": round(p99, 2),
                        "slo_ok": slo_ok,
                        "detections": dets,
                    }
                    try:
                        det_q.put_nowait(payload)
                    except queue.Full:
                        pass

                    if frame_n % 100 == 0:
                        print(
                            f"[perception] frame={frame_n:06d}  "
                            f"lat={lat_ms:.1f}ms  p99={p99:.1f}ms  "
                            f"slo={'ok' if slo_ok else 'BREACH!'}  "
                            f"dets={len(dets)}"
                        )
                    frame_n += 1

        async def _stream_loop() -> None:
            backoff = 5.0
            while True:
                try:
                    await _stream_once()
                    print("[perception] carla_server stream ended — reconnecting")
                except Exception as exc:
                    print(f"[perception] carla_server error: {exc} — retry in {backoff:.0f}s")
                    _state["last_carla_error"] = str(exc)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.5, 30.0)

        asyncio.run(_stream_loop())

    except Exception as exc:
        _error = str(exc)
        print(f"[perception] consumer failed: {exc}")
        raise


# ── FastAPI ASGI server ────────────────────────────────────────────────────────

@app.function(timeout=3600, scaledown_window=600, cpu=2.0, gpu="T4")
@modal.asgi_app()
def serve() -> object:
    import asyncio
    import json
    import queue as _queue

    import numpy as np
    from fastapi import FastAPI, WebSocket
    from fastapi.responses import Response
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
    from starlette.websockets import WebSocketDisconnect

    threading.Thread(target=_consumer_thread, daemon=True).start()

    web = FastAPI(title="perception-sentinel-perception", version="0.1.0")

    @web.get("/health")
    async def health() -> dict:
        lats = _state.get("latencies")
        p99 = (
            float(np.percentile(list(lats), 99))
            if lats and len(lats) >= 10
            else None
        )
        return {
            "status": "ok" if _ready else ("error" if _error else "initializing"),
            "model": "yolov8n",
            "slo_p99_ms": SLO_P99_MS,
            "p99_ms": round(p99, 2) if p99 is not None else None,
            "slo_ok": (p99 <= SLO_P99_MS) if p99 is not None else None,
            "frames_in_window": len(lats) if lats else 0,
            "error": _error or _state.get("last_carla_error") or None,
        }

    @web.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @web.websocket("/ws/detections")
    async def ws_detections(ws: WebSocket) -> None:
        """
        Streams YOLOv8n detection results at ~20 Hz.

        Message schema (JSON text frames):
          {"frame": int, "ts": float, "latency_ms": float, "p99_ms": float,
           "slo_ok": bool,
           "detections": [{"class": str, "conf": float, "box": [x1,y1,x2,y2]}]}
        """
        await ws.accept()

        while not _ready:
            if _error:
                await ws.send_text(json.dumps({"type": "error", "msg": _error}))
                await ws.close()
                return
            await ws.send_text(json.dumps({"type": "status", "msg": "loading model…"}))
            await asyncio.sleep(1)

        det_q: _queue.Queue = _state["det_q"]
        try:
            while True:
                try:
                    await ws.send_text(json.dumps(det_q.get_nowait()))
                except _queue.Empty:
                    await asyncio.sleep(0.025)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            print(f"[ws_detections] error: {exc}")

    return web
