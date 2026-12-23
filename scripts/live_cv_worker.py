"""Edge CV worker that streams `cv_step` payloads into RollMetrics `/ws/live`.

Supports two input modes:
- `--jsonl PATH`: replay precomputed CV step records (for offline testing and edge replay)
- `--video PATH`: read frames with OpenCV and emit lightweight motion/pose observables

Use `--dry-run` to validate and print `cv_step` JSON payloads without opening a socket.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any


def build_cv_step_payload(
    timestamp_sec: float,
    *,
    ref_signal: str = "NONE",
    ref_conf: float = 0.0,
    ref_arm: str = "right",
    observables: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a normalized `/ws/live` `cv_step` message payload."""
    raw_obs = observables if isinstance(observables, dict) else {}
    return {
        "type": "cv_step",
        "timestamp_sec": round(max(0.0, float(timestamp_sec)), 3),
        "ref_signal": str(ref_signal or "NONE"),
        "ref_conf": round(max(0.0, min(1.0, float(ref_conf))), 4),
        "ref_arm": "left" if str(ref_arm or "").lower() == "left" else "right",
        "observables": {
            "both_upright": bool(raw_obs.get("both_upright", False)),
            "both_seated": bool(raw_obs.get("both_seated", False)),
            "top_athlete": str(raw_obs.get("top_athlete", "none")),
            "facing_same_dir": bool(raw_obs.get("facing_same_dir", False)),
            "bottom_turtled": bool(raw_obs.get("bottom_turtled", False)),
            "submission_locked": bool(raw_obs.get("submission_locked", False)),
            "stalling_side": str(raw_obs.get("stalling_side", "none")),
        },
    }


def load_jsonl_steps(path: Path) -> list[dict[str, Any]]:
    """Load and normalize `cv_step` payloads from a JSONL file."""
    steps: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            cleaned = line.strip()
            if not cleaned:
                continue
            item = json.loads(cleaned)
            if not isinstance(item, dict):
                continue
            steps.append(
                build_cv_step_payload(
                    float(item.get("timestamp_sec") or 0.0),
                    ref_signal=str(item.get("ref_signal") or "NONE"),
                    ref_conf=float(item.get("ref_conf") or 0.0),
                    ref_arm=str(item.get("ref_arm") or "right"),
                    observables=item.get("observables") if isinstance(item.get("observables"), dict) else None,
                )
            )
    return steps


def extract_video_steps(video_path: Path, sample_fps: float = 1.0, max_steps: int = 30) -> list[dict[str, Any]]:
    """Extract lightweight baseline `cv_step` payloads from a local video using OpenCV."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        stride = max(1, round(native_fps / max(0.2, sample_fps)))
        frame_idx = 0
        steps: list[dict[str, Any]] = []
        while len(steps) < max_steps:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % stride == 0:
                h, w = frame.shape[:2]
                t_sec = frame_idx / max(1.0, native_fps)
                aspect_upright = (h >= w)
                steps.append(
                    build_cv_step_payload(
                        t_sec,
                        ref_signal="NONE",
                        ref_conf=0.0,
                        ref_arm="right",
                        observables={
                            "both_upright": bool(aspect_upright),
                            "top_athlete": "none",
                        },
                    )
                )
            frame_idx += 1
        return steps
    finally:
        cap.release()


async def stream_steps_over_ws(
    ws_url: str,
    steps: list[dict[str, Any]],
    *,
    profile: str = "local",
    finalize: bool = True,
) -> list[dict[str, Any]]:
    """Send normalized `cv_step` payloads over `/ws/live` and collect HUD replies."""
    import websockets

    replies: list[dict[str, Any]] = []
    async with websockets.connect(ws_url) as ws:
        _initial = json.loads(await ws.recv())
        await ws.send(json.dumps({"type": "init", "profile": profile}))
        replies.append(json.loads(await ws.recv()))
        for step in steps:
            await ws.send(json.dumps(step))
            replies.append(json.loads(await ws.recv()))
        if finalize:
            await ws.send(json.dumps({"type": "finalize"}))
            replies.append(json.loads(await ws.recv()))
    return replies


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stream RollMetrics cv_step payloads into /ws/live.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--jsonl", type=Path, help="Path to JSONL file of precomputed cv_step records.")
    src.add_argument("--video", type=Path, help="Path to local MP4 video file.")
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8090/ws/live", help="Target /ws/live WebSocket URL.")
    parser.add_argument("--sample-fps", type=float, default=1.0, help="Frame sampling rate for --video mode.")
    parser.add_argument("--max-steps", type=int, default=30, help="Maximum steps to emit in --video mode.")
    parser.add_argument("--profile", choices=("local", "cloud"), default="local")
    parser.add_argument("--dry-run", action="store_true", help="Print payloads instead of connecting to WebSocket.")
    args = parser.parse_args(argv)

    steps = (
        load_jsonl_steps(args.jsonl)
        if args.jsonl is not None
        else extract_video_steps(args.video, sample_fps=args.sample_fps, max_steps=args.max_steps)
    )
    if args.dry_run:
        for step in steps:
            print(json.dumps(step))
        return 0

    replies = asyncio.run(stream_steps_over_ws(args.ws_url, steps, profile=args.profile))
    print(f"Sent {len(steps)} cv_step frames; received {len(replies)} HUD messages.", file=sys.stderr)
    if replies:
        print(json.dumps(replies[-1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
