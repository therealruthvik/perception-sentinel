"""
Local WebSocket client for perception-sentinel CARLA server.

Usage:
    python carla_server/client.py wss://<modal-url>/ws
    python carla_server/client.py wss://<modal-url>/ws --save-dir ./frames
    python carla_server/client.py wss://<modal-url>/ws --display

Deps (local only):
    pip install websockets numpy opencv-python
"""
import argparse
import asyncio
import base64
import json
import sys
from pathlib import Path

import numpy as np


async def run(url: str, save_dir: Path | None, display: bool) -> None:
    try:
        import websockets
    except ImportError:
        sys.exit("missing dep: pip install websockets")

    if display:
        try:
            import cv2 as _cv2  # noqa: F401
        except ImportError:
            sys.exit("missing dep: pip install opencv-python")

    if save_dir:
        (save_dir / "camera").mkdir(parents=True, exist_ok=True)
        (save_dir / "lidar").mkdir(parents=True, exist_ok=True)

    frame_idx = lidar_idx = 0
    print(f"[client] connecting → {url}")

    print("[client] waiting for container + CARLA init (cold start ~25s)…")
    async with websockets.connect(
        url,
        max_size=50 * 1024 * 1024,  # 50 MB — LiDAR scans can be large
        open_timeout=120,           # covers Modal cold start + CARLA init
        ping_interval=20,
        ping_timeout=60,
    ) as ws:
        print("[client] connected  (ctrl-c to stop)")

        async for raw in ws:
            msg = json.loads(raw)
            kind = msg["type"]

            if kind == "status":
                print(f"[server] {msg['msg']}")
                continue

            if kind == "error":
                print(f"[server] ERROR: {msg['msg']}")
                break

            if kind == "camera":
                frame_bytes = base64.b64decode(msg["frame"])
                ts = msg["ts"]

                if save_dir:
                    (save_dir / "camera" / f"{frame_idx:06d}.jpg").write_bytes(
                        frame_bytes
                    )

                if display:
                    import cv2

                    arr = cv2.imdecode(
                        np.frombuffer(frame_bytes, dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                    cv2.imshow("CARLA Camera", arr)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                print(
                    f"[camera] {frame_idx:06d}  ts={ts:.3f}  "
                    f"{msg['width']}×{msg['height']}  "
                    f"{len(frame_bytes) // 1024} KB"
                )
                frame_idx += 1

            elif kind == "lidar":
                pts = np.frombuffer(
                    base64.b64decode(msg["points"]), dtype=np.float32
                ).reshape(msg["shape"])
                ts = msg["ts"]
                ranges = np.linalg.norm(pts[:, :3], axis=1)

                if save_dir:
                    np.save(
                        save_dir / "lidar" / f"{lidar_idx:06d}.npy",
                        pts,
                    )

                print(
                    f"[lidar]  {lidar_idx:06d}  ts={ts:.3f}  "
                    f"pts={pts.shape[0]}  "
                    f"range=[{ranges.min():.1f}, {ranges.max():.1f}] m"
                )
                lidar_idx += 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="perception-sentinel CARLA WebSocket client"
    )
    parser.add_argument(
        "url",
        help="WebSocket URL from modal deploy output, e.g. wss://xxx--serve.modal.run/ws",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Save camera frames (DIR/camera/*.jpg) and LiDAR scans (DIR/lidar/*.npy)",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Live camera preview via OpenCV (requires local display)",
    )
    args = parser.parse_args()

    try:
        asyncio.run(run(args.url, args.save_dir, args.display))
    except KeyboardInterrupt:
        print("\n[client] stopped")


if __name__ == "__main__":
    main()
