"""
carla_server/server.py — CARLA dataset replay server.

Streams pre-recorded camera (JPEG) + LiDAR (float32) sensor data at 20 Hz
from a Modal Volume. No live CARLA process, no GPU required.

Workflow:
    1. Generate dataset (run once):
           modal run carla_server/server.py::generate_dataset
    2. Deploy replay server:
           modal deploy carla_server/server.py
    3. Connect client:
           python carla_server/client.py <ws-url>/ws
"""
import threading
import modal

IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy<2",
        "opencv-python-headless",
        "fastapi",
        "uvicorn[standard]",
    )
)

dataset_vol = modal.Volume.from_name("carla-dataset", create_if_missing=True)
app = modal.App("perception-sentinel-carla", image=IMAGE)

_state: dict = {}
_initialized: bool = False
_init_error: str = ""


# ── synthetic data generators ─────────────────────────────────────────────────

def _make_camera_frame(frame_idx: int, rng) -> bytes:
    """640×480 synthetic urban driving scene → JPEG bytes."""
    import cv2
    import numpy as np

    W, H = 640, 480
    horizon = int(H * 0.42)
    frame = np.zeros((H, W, 3), dtype=np.uint8)

    # Sky: blue gradient (BGR)
    for y in range(horizon):
        v = int(160 + 95 * y / horizon)
        frame[y] = [v // 2, v * 3 // 4, v]

    # Road: gray + subtle per-pixel noise
    road = np.full((H - horizon, W, 3), 72, dtype=np.uint8)
    road = np.clip(
        road.astype(np.int16) + rng.integers(-6, 7, road.shape, dtype=np.int16),
        0, 255,
    ).astype(np.uint8)
    frame[horizon:] = road

    vp_x = W // 2

    # Lane boundaries (solid white, perspective convergence)
    for row in range(horizon + 4, H, 2):
        f = (row - horizon) / (H - horizon)
        for sign in (-1, 1):
            x = int(vp_x + sign * f * W * 0.36)
            if 0 <= x < W:
                frame[row, max(0, x - 1) : x + 2] = 200

    # Dashed centre line (animated — scrolls toward viewer)
    for row in range(horizon + 20, H, 38):
        if ((row // 38) + frame_idx // 4) % 2 == 0:
            f = (row - horizon) / (H - horizon)
            w = max(2, int(f * 8))
            cv2.line(frame, (vp_x - w, row),
                     (vp_x + w, min(row + 22, H - 1)), (200, 200, 200), 2)

    # Vehicle ahead — oscillates between 10 m and 40 m
    dist_norm = 0.25 + 0.45 * abs(float(np.sin(frame_idx * 0.07)))
    cy = int(horizon + (H - horizon) * (1 - dist_norm * 0.7))
    ch = max(14, int((H - horizon) * (1 - dist_norm) * 0.28))
    cw = int(ch * 1.9)
    if cy - ch > horizon:
        cv2.rectangle(frame, (vp_x - cw // 2, cy - ch),
                      (vp_x + cw // 2, cy), (60, 80, 130), -1)
        cv2.rectangle(frame,
                      (vp_x - cw // 3, cy - ch + 3),
                      (vp_x + cw // 3, cy - ch // 2),
                      (170, 200, 220), -1)

    # Side buildings
    for sign in (-1, 1):
        base_x = int(vp_x + sign * W * 0.38)
        for k in range(4):
            bx = base_x + sign * k * 55
            bh = 70 + k * 25
            col = (85 + k * 18, 90 + k * 12, 100 + k * 10)
            cv2.rectangle(frame, (bx, horizon - bh + 10),
                          (bx + 48, horizon + 8), col, -1)

    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return buf.tobytes()


def _make_lidar_scan(frame_idx: int, rng) -> "np.ndarray":
    """
    Synthetic 32-ch LiDAR scan → float32 [N, 4]: x, y, z, intensity.
    CARLA convention: x=forward, y=right, z=up. Sensor at z=+2.5 m.
    ~2800 pts/frame  (56 000 pts/s ÷ 20 Hz).
    """
    import numpy as np

    pts: list = []

    # Ground plane
    n = 1600
    pts.append(np.column_stack([
        rng.uniform(2.0, 50.0, n).astype(np.float32),
        rng.uniform(-18.0, 18.0, n).astype(np.float32),
        rng.uniform(-2.55, -2.45, n).astype(np.float32),
        rng.uniform(0.05, 0.35, n).astype(np.float32),
    ]))

    # Vehicle ahead (oscillating distance)
    vdist = 12.0 + 18.0 * abs(float(np.sin(frame_idx * 0.07)))
    n = 300
    pts.append(np.column_stack([
        rng.uniform(vdist - 2.0, vdist + 2.0, n).astype(np.float32),
        rng.uniform(-1.0, 1.0, n).astype(np.float32),
        rng.uniform(-2.5, 0.8, n).astype(np.float32),
        rng.uniform(0.4, 0.9, n).astype(np.float32),
    ]))

    # Building walls (both sides)
    for side_y in (-8.0, 8.0):
        n = 450
        pts.append(np.column_stack([
            rng.uniform(3.0, 40.0, n).astype(np.float32),
            (side_y + rng.uniform(-0.25, 0.25, n)).astype(np.float32),
            rng.uniform(-2.5, 6.0, n).astype(np.float32),
            rng.uniform(0.2, 0.55, n).astype(np.float32),
        ]))

    return np.vstack(pts).astype(np.float32)


# ── dataset generation (run once) ─────────────────────────────────────────────

@app.function(volumes={"/data": dataset_vol}, cpu=2.0, timeout=600)
def generate_dataset(n_frames: int = 400) -> str:
    """
    Generate synthetic CARLA-like sensor data packed into 3 files:
      /data/camera.bin        — concatenated JPEG bytes
      /data/camera_idx.npy   — int64 [n_frames, 2]: (offset, length) per frame
      /data/lidar.npy         — float32 [n_frames, N, 4]: all LiDAR scans

    3 file-opens total → fast cold-start even on slow volume mounts.

        modal run carla_server/server.py::generate_dataset
    """
    import io
    import json
    import os
    import numpy as np

    os.makedirs("/data", exist_ok=True)
    rng = np.random.default_rng(42)

    # Build camera blob + offset index
    cam_blobs: list[bytes] = []
    for i in range(n_frames):
        cam_blobs.append(_make_camera_frame(i, rng))
        if i % 100 == 0:
            print(f"[generate] camera {i}/{n_frames}")

    offsets = np.zeros((n_frames, 2), dtype=np.int64)
    pos = 0
    for i, b in enumerate(cam_blobs):
        offsets[i] = [pos, len(b)]
        pos += len(b)

    with open("/data/camera.bin", "wb") as f:
        for b in cam_blobs:
            f.write(b)
    np.save("/data/camera_idx.npy", offsets)
    print(f"[generate] camera.bin written ({pos // 1024} KB)")

    # Build LiDAR array — pad/trim all scans to same point count
    rng2 = np.random.default_rng(42)  # re-seed for determinism
    scans = [_make_lidar_scan(i, rng2) for i in range(n_frames)]
    min_pts = min(s.shape[0] for s in scans)
    lidar_arr = np.stack([s[:min_pts] for s in scans])  # [n_frames, pts, 4]
    np.save("/data/lidar.npy", lidar_arr)
    print(f"[generate] lidar.npy shape={lidar_arr.shape}")

    meta = {"n_frames": n_frames, "fps": 20, "cam_w": 640, "cam_h": 480,
            "lidar_pts": int(min_pts), "lidar_channels": 32, "lidar_range_m": 50}
    with open("/data/meta.json", "w") as f:
        json.dump(meta, f)

    dataset_vol.commit()
    msg = f"Done: {n_frames} frames packed into /data/camera.bin + /data/lidar.npy"
    print(msg)
    return msg


# ── replay init (once per container) ──────────────────────────────────────────

def _init_replay() -> None:
    """
    Load packed dataset (3 file-opens) into RAM, then drive queues at 20 Hz.
    Sets _initialized=True before loop starts so health → ok immediately.
    """
    global _initialized, _init_error
    if _initialized:
        return

    import base64
    import os
    import queue
    import time
    import numpy as np

    try:
        for path in ("/data/camera.bin", "/data/camera_idx.npy", "/data/lidar.npy"):
            if not os.path.exists(path):
                raise RuntimeError(
                    f"{path} not found — run: "
                    "modal run carla_server/server.py::generate_dataset"
                )

        print("[replay] loading dataset …")
        t0 = time.monotonic()

        cam_blob = open("/data/camera.bin", "rb").read()
        cam_idx  = np.load("/data/camera_idx.npy")   # [n, 2] int64
        lidar_arr = np.load("/data/lidar.npy")         # [n, pts, 4] float32

        n = len(cam_idx)
        print(f"[replay] loaded {n} frames in {time.monotonic()-t0:.1f}s  "
              f"cam={len(cam_blob)//1024}KB  lidar={lidar_arr.nbytes//1024}KB")

        cam_q: queue.Queue = queue.Queue(maxsize=4)
        lidar_q: queue.Queue = queue.Queue(maxsize=4)
        _state.update({"cam_q": cam_q, "lidar_q": lidar_q, "running": True})
        _initialized = True
        print("[replay] streaming at 20 Hz (looping dataset)")

        interval = 1.0 / 20.0
        frame = 0
        while _state.get("running"):
            ts = frame / 20.0
            idx = frame % n
            off, ln = int(cam_idx[idx, 0]), int(cam_idx[idx, 1])

            try:
                cam_q.put_nowait({
                    "frame": base64.b64encode(cam_blob[off : off + ln]).decode(),
                    "width": 640, "height": 480, "ts": ts,
                })
            except queue.Full:
                pass

            pts = lidar_arr[idx]
            try:
                lidar_q.put_nowait({
                    "points": base64.b64encode(pts.tobytes()).decode(),
                    "shape": list(pts.shape), "ts": ts,
                })
            except queue.Full:
                pass

            frame += 1
            time.sleep(interval)

    except Exception as exc:
        _init_error = str(exc)
        print(f"[replay] init failed: {exc}")
        raise


# ── FastAPI ASGI server ────────────────────────────────────────────────────────

@app.function(
    timeout=3600,
    scaledown_window=600,
    volumes={"/data": dataset_vol},
)
@modal.asgi_app()
def serve() -> object:
    """
    ASGI factory — returns FastAPI immediately; replay starts in background.
    Same WebSocket protocol as live CARLA server; client.py works unchanged.
    """
    import asyncio
    import json
    import queue as _queue

    from fastapi import FastAPI, WebSocket
    from starlette.websockets import WebSocketDisconnect

    threading.Thread(target=_init_replay, daemon=True).start()

    web = FastAPI(title="perception-sentinel-carla", version="0.2.0")

    @web.get("/health")
    async def health() -> dict:
        return {
            "status": "ok" if _initialized else ("error" if _init_error else "initializing"),
            "source": "dataset-replay",
            "carla": "replay" if _initialized else (_init_error or "loading dataset…"),
            "sensors": ["camera/rgb 640×480 @20Hz", "lidar/ray_cast 32ch @20Hz"],
        }

    @web.websocket("/ws")
    async def ws_stream(ws: WebSocket) -> None:
        """
        Multiplexed sensor stream.

        Message schema (JSON text frames):
          Camera: {"type":"camera","frame":<base64 JPEG>,"width":640,"height":480,"ts":<float>}
          LiDAR:  {"type":"lidar","points":<base64 float32 [N,4]>,"shape":[N,4],"ts":<float>}
                  LiDAR columns: x, y, z, intensity
        """
        await ws.accept()

        while not _initialized:
            if _init_error:
                await ws.send_text(json.dumps({"type": "error", "msg": _init_error}))
                await ws.close()
                return
            await ws.send_text(json.dumps({"type": "status", "msg": "loading dataset…"}))
            await asyncio.sleep(1)

        cam_q: _queue.Queue = _state["cam_q"]
        lidar_q: _queue.Queue = _state["lidar_q"]

        try:
            while True:
                sent = False
                try:
                    await ws.send_text(json.dumps({"type": "camera",
                                                   **cam_q.get_nowait()}))
                    sent = True
                except _queue.Empty:
                    pass
                try:
                    await ws.send_text(json.dumps({"type": "lidar",
                                                   **lidar_q.get_nowait()}))
                    sent = True
                except _queue.Empty:
                    pass
                if not sent:
                    await asyncio.sleep(0.025)

        except WebSocketDisconnect:
            pass
        except Exception as exc:
            print(f"[ws_stream] error: {exc}")

    return web
