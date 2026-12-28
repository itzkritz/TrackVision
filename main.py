"""Real-time object detection (YOLOv8n) and tracking (Deep SORT) with OpenCV."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from detector import ObjectDetector
from tracker import ObjectTracker
from visualizer import Visualizer

WINDOW_NAME = "TrackVision - YOLOv8n + Deep SORT"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time Object Detection (YOLOv8n) and Tracking (Deep SORT)."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (e.g., 0) or path to a video file (default: 0).",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Path or name of the pre-trained YOLO weights (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Minimum detection confidence threshold (default: 0.35).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO inference image size (default: 640).",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Optional class filter by name or ID, e.g. --classes person car",
    )
    parser.add_argument(
        "--max-age",
        type=int,
        default=30,
        help="Frames a lost track stays alive before deletion (default: 30).",
    )
    parser.add_argument(
        "--n-init",
        type=int,
        default=3,
        help="Consecutive frames needed to confirm a track ID (default: 3).",
    )
    parser.add_argument(
        "--max-cosine-distance",
        type=float,
        default=0.3,
        help="Appearance similarity threshold for Deep SORT (default: 0.3).",
    )
    parser.add_argument(
        "--trails",
        action="store_true",
        help="Draw motion trails behind tracked objects.",
    )
    parser.add_argument(
        "--trail-length",
        type=int,
        default=30,
        help="Maximum points stored per track trail (default: 30).",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="Optional output video path (e.g., outputs/result.mp4).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening a display window (useful with --save).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional limit on frames to process.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Optional requested webcam capture width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Optional requested webcam capture height.",
    )
    return parser.parse_args()


def open_capture(source: str, width: int | None, height: int | None) -> tuple[cv2.VideoCapture, bool]:
    """Open a webcam index (with Windows DirectShow fallback) or video file."""
    is_webcam = source.isdigit()
    if is_webcam:
        index = int(source)
        cap = cv2.VideoCapture(index)
        if not cap.isOpened() and sys.platform.startswith("win"):
            cap.release()
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open webcam index {index}. Check camera connection/permissions "
                "or pass a video file with --source path/to/video.mp4."
            )
        if width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    else:
        video_path = Path(source)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video file: {video_path}")

    return cap, is_webcam


def create_writer(output_path: str, fps: float, frame_size: tuple[int, int]) -> cv2.VideoWriter:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = fps if fps and fps > 1.0 else 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, safe_fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for: {out}")
    return writer


def save_snapshot(frame: "cv2.typing.MatLike", output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    snap_path = output_dir / f"snapshot_{stamp}.png"
    cv2.imwrite(str(snap_path), frame)
    return snap_path


def main() -> int:
    args = parse_args()
    cap: cv2.VideoCapture | None = None
    writer: cv2.VideoWriter | None = None

    try:
        print(f"Initializing YOLOv8 detector ({args.model}, device={args.device})...")
        detector = ObjectDetector(
            model_path=args.model,
            device=args.device,
            conf=args.conf,
            imgsz=args.imgsz,
            classes=args.classes,
        )
        device_label = "CUDA" if detector.device.startswith("cuda") else "CPU"
        print(f"Detector ready on {device_label}.")

        print("Initializing Deep SORT tracker...")
        tracker = ObjectTracker(
            device=detector.device,
            max_age=args.max_age,
            n_init=args.n_init,
            max_cosine_distance=args.max_cosine_distance,
        )
        print(f"Tracker ready (embedder_gpu={detector.device.startswith('cuda')}).")

        visualizer = Visualizer(trail_length=args.trail_length)
        cap, is_webcam = open_capture(args.source, args.width, args.height)
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Opened {'webcam' if is_webcam else 'video'} '{args.source}' ({src_w}x{src_h} @ {src_fps:.1f} FPS)")

        if args.save:
            writer = create_writer(args.save, src_fps, (src_w, src_h))
            print(f"Recording annotated output to: {args.save}")

        if not args.no_display:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        show_trails = args.trails
        paused = False
        smoothed_fps = 0.0
        frames_processed = 0
        total_elapsed = 0.0
        unique_ids: set[int | str] = set()
        last_annotated = None
        last_tracks = []
        last_raw = None
        output_dir = Path("outputs")

        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    if frames_processed == 0:
                        print("[WARN] No frames could be read from the source.")
                    break

                t0 = time.perf_counter()
                detections = detector.detect(frame)
                tracks = tracker.update(detections, frame)
                elapsed = max(time.perf_counter() - t0, 1e-6)
                inst_fps = 1.0 / elapsed
                smoothed_fps = inst_fps if smoothed_fps == 0.0 else (0.9 * smoothed_fps + 0.1 * inst_fps)
                total_elapsed += elapsed
                frames_processed += 1

                for tr in tracks:
                    unique_ids.add(tr["id"])

                annotated = visualizer.draw(
                    frame=frame,
                    tracks=tracks,
                    fps=smoothed_fps,
                    device_label=device_label,
                    show_trails=show_trails,
                    paused=False,
                    show_controls=not args.no_display,
                )

                last_raw = frame
                last_tracks = tracks
                last_annotated = annotated

                if writer is not None:
                    writer.write(annotated)

                if args.max_frames is not None and frames_processed >= args.max_frames:
                    break
            else:
                if last_raw is not None:
                    annotated = visualizer.draw(
                        frame=last_raw,
                        tracks=last_tracks,
                        fps=smoothed_fps,
                        device_label=device_label,
                        show_trails=show_trails,
                        paused=True,
                        show_controls=True,
                    )
                    last_annotated = annotated

            if not args.no_display and last_annotated is not None:
                cv2.imshow(WINDOW_NAME, last_annotated)
                key = cv2.waitKey(30 if paused else 1) & 0xFF
                if key in (ord("q"), 27):  # q or ESC
                    break
                if key in (ord("p"), ord(" ")):
                    paused = not paused
                elif key == ord("t"):
                    show_trails = not show_trails
                elif key == ord("s"):
                    snap = save_snapshot(last_annotated, output_dir)
                    print(f"Saved snapshot: {snap}")

                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break

        avg_fps = (frames_processed / total_elapsed) if total_elapsed > 0 else 0.0
        print("\n--- Run Summary ---")
        print(f"Frames processed : {frames_processed}")
        print(f"Average FPS      : {avg_fps:.2f}")
        print(f"Unique track IDs : {len(unique_ids)}")
        if args.save:
            print(f"Saved video      : {args.save}")
        return 0

    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
