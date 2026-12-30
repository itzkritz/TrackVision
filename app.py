"""Streamlit web UI for TrackVision (YOLOv8n + Deep SORT).

Designed to run both locally (with CUDA if available) and on Streamlit Community
Cloud's free CPU tier. Reuses detector.py, tracker.py, and visualizer.py.
"""

from __future__ import annotations

import gc
import shutil
import subprocess
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from detector import ObjectDetector
from tracker import ObjectTracker
from visualizer import Visualizer

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "yolov8n.pt"
DEMO_VIDEO_PATH = APP_DIR / "assets" / "demo_pan.mp4"

st.set_page_config(
    page_title="TrackVision — Object Detection & Tracking",
    page_icon="🎯",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading YOLOv8n model...")
def load_detector() -> ObjectDetector:
    """Load the YOLO detector once per server process to minimize RAM usage."""
    return ObjectDetector(
        model_path=str(MODEL_PATH) if MODEL_PATH.exists() else "yolov8n.pt",
        device="auto",
        conf=0.35,
        imgsz=480,
    )


def reencode_for_browser(src_path: Path, dst_path: Path) -> Path:
    """Convert OpenCV's mp4v output to browser-compatible H.264 MP4 using ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return src_path

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src_path),
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-preset",
        "veryfast",
        "-crf",
        "26",
        "-an",
        str(dst_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 0:
        return dst_path
    return src_path


def process_video(
    video_path: Path,
    detector: ObjectDetector,
    conf: float,
    imgsz: int,
    selected_classes: list[str],
    show_trails: bool,
    max_frames: int,
    frame_skip: int,
    max_age: int,
    n_init: int,
    max_cosine_distance: float,
) -> tuple[bytes, dict]:
    """Run YOLOv8n + Deep SORT on a video file and return MP4 bytes + summary stats."""
    detector.configure(conf=conf, imgsz=imgsz, classes=selected_classes or None)
    tracker = ObjectTracker(
        device=detector.device,
        max_age=max_age,
        n_init=n_init,
        max_cosine_distance=max_cosine_distance,
    )
    visualizer = Visualizer(trail_length=25)
    device_label = "CUDA" if detector.device.startswith("cuda") else "CPU"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open the video file.")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 24.0
    out_fps = max(1.0, src_fps / max(1, frame_skip))

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Cap output resolution so free CPU tier stays fast and responsive.
    max_side = 960
    scale = min(1.0, max_side / max(src_w, src_h, 1))
    out_w = max(2, (int(round(src_w * scale)) // 2) * 2)
    out_h = max(2, (int(round(src_h * scale)) // 2) * 2)

    estimated_steps = (
        max(1, min(total_reported // max(1, frame_skip), max_frames))
        if max_frames > 0 and total_reported > 0
        else (max_frames if max_frames > 0 else max(1, total_reported // max(1, frame_skip)))
    )

    progress_bar = st.progress(0.0, text="Processing video frames...")
    preview = st.empty()

    with tempfile.TemporaryDirectory() as tmp_dir:
        raw_out = Path(tmp_dir) / "raw_tracked.mp4"
        web_out = Path(tmp_dir) / "web_tracked.mp4"
        writer = cv2.VideoWriter(
            str(raw_out),
            cv2.VideoWriter_fourcc(*"mp4v"),
            out_fps,
            (out_w, out_h),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Failed to initialize output video writer.")

        processed = 0
        read_idx = 0
        total_elapsed = 0.0
        smoothed_fps = 0.0
        unique_ids: set[int | str] = set()
        class_hits: Counter[str] = Counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                read_idx += 1
                if frame_skip > 1 and (read_idx - 1) % frame_skip != 0:
                    continue

                if scale < 1.0:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                t0 = time.perf_counter()
                detections = detector.detect(frame)
                tracks = tracker.update(detections, frame)
                elapsed = max(time.perf_counter() - t0, 1e-6)
                inst_fps = 1.0 / elapsed
                smoothed_fps = inst_fps if smoothed_fps == 0.0 else (0.85 * smoothed_fps + 0.15 * inst_fps)
                total_elapsed += elapsed
                processed += 1

                for tr in tracks:
                    unique_ids.add(tr["id"])
                    class_hits[tr["class_name"]] += 1

                annotated = visualizer.draw(
                    frame=frame,
                    tracks=tracks,
                    fps=smoothed_fps,
                    device_label=device_label,
                    show_trails=show_trails,
                    paused=False,
                    show_controls=False,
                )
                writer.write(annotated)

                if processed == 1 or processed % 5 == 0:
                    ratio = min(1.0, processed / max(1, estimated_steps))
                    progress_bar.progress(
                        ratio,
                        text=f"Processed frame {processed} | {smoothed_fps:.1f} FPS ({device_label}) | Tracked: {len(tracks)}",
                    )
                    preview.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        caption=f"Live preview — frame {processed}",
                        width="stretch",
                    )

                if max_frames > 0 and processed >= max_frames:
                    break
        finally:
            cap.release()
            writer.release()

        if processed == 0:
            raise RuntimeError("No frames could be read from this video.")

        progress_bar.progress(1.0, text="Encoding video for browser playback...")
        final_path = reencode_for_browser(raw_out, web_out)
        video_bytes = final_path.read_bytes()
        encoded_h264 = final_path == web_out

    preview.empty()
    progress_bar.empty()
    gc.collect()

    avg_fps = (processed / total_elapsed) if total_elapsed > 0 else 0.0
    stats = {
        "frames": processed,
        "avg_fps": avg_fps,
        "unique_ids": len(unique_ids),
        "top_class": class_hits.most_common(1)[0][0] if class_hits else "None",
        "device": device_label,
        "h264": encoded_h264,
    }
    return video_bytes, stats


def process_image(
    image_bytes: bytes,
    detector: ObjectDetector,
    conf: float,
    imgsz: int,
    selected_classes: list[str],
) -> tuple[np.ndarray, Counter[str]]:
    """Run YOLOv8n detection on a single uploaded image."""
    detector.configure(conf=conf, imgsz=imgsz, classes=selected_classes or None)
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("Could not decode the uploaded image.")

    detections = detector.detect(frame)
    canvas = frame.copy()
    counts: Counter[str] = Counter()

    for idx, (xywh, score, cls_name) in enumerate(detections, start=1):
        x, y, w, h = xywh
        x1, y1, x2, y2 = int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))
        counts[cls_name] += 1
        color = (0, 200, 120)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {score:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, 0.55, 1)
        by1 = max(0, y1 - th - 10)
        cv2.rectangle(canvas, (x1, by1), (x1 + tw + 10, by1 + th + 10), color, -1)
        cv2.putText(canvas, label, (x1 + 5, by1 + th + 4), font, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), counts


def main() -> None:
    detector = load_detector()
    device_label = "CUDA" if detector.device.startswith("cuda") else "CPU"
    all_class_names = sorted(detector.class_names.values())

    st.title("TrackVision")
    st.caption(
        f"Real-time Object Detection (**YOLOv8n**) & Multi-Object Tracking (**Deep SORT**) "
        f"· Active device: **{device_label}**"
    )

    with st.sidebar:
        st.header("Settings")
        conf = st.slider("Confidence threshold", 0.10, 0.90, 0.35, 0.05)
        imgsz_default_idx = 2 if device_label == "CUDA" else 1
        imgsz = st.selectbox("Inference image size", [320, 480, 640], index=imgsz_default_idx)
        selected_classes = st.multiselect(
            "Filter classes (empty = all 80)",
            options=all_class_names,
            default=[],
        )
        show_trails = st.checkbox("Draw motion trails", value=True)
        max_frames = st.slider(
            "Max frames to process (0 = full video)",
            min_value=0,
            max_value=600,
            value=150 if device_label == "CPU" else 300,
            step=30,
        )
        frame_skip = st.selectbox("Process every Nth frame", [1, 2, 3], index=0)

        with st.expander("Advanced Deep SORT settings"):
            max_age = st.slider("max_age", 5, 90, 30, 5)
            n_init = st.slider("n_init", 1, 10, 3, 1)
            max_cosine_distance = st.slider("max_cosine_distance", 0.1, 0.8, 0.3, 0.05)

        if device_label == "CPU":
            st.info(
                "Running on free CPU hosting — shorter clips, `480` image size, "
                "or processing every 2nd frame will run much faster."
            )

    tab_demo, tab_video, tab_image = st.tabs(["Built-in Demo", "Upload Video", "Upload Image"])

    with tab_demo:
        if not DEMO_VIDEO_PATH.exists():
            st.warning("Built-in demo video (`assets/demo_pan.mp4`) was not found.")
        else:
            st.write("Run YOLOv8n + Deep SORT on the bundled sample clip (`demo_pan.mp4`).")
            if st.button("Run Tracking on Demo Video", type="primary", key="run_demo"):
                try:
                    video_bytes, stats = process_video(
                        video_path=DEMO_VIDEO_PATH,
                        detector=detector,
                        conf=conf,
                        imgsz=imgsz,
                        selected_classes=selected_classes,
                        show_trails=show_trails,
                        max_frames=max_frames,
                        frame_skip=frame_skip,
                        max_age=max_age,
                        n_init=n_init,
                        max_cosine_distance=max_cosine_distance,
                    )
                    st.session_state["demo_result"] = (video_bytes, stats)
                except Exception as exc:
                    st.error(f"Processing failed: {exc}")
                    with st.expander("Show full error details"):
                        st.code(traceback.format_exc())

            if "demo_result" in st.session_state:
                _render_video_result(*st.session_state["demo_result"], "trackvision_demo.mp4")

    with tab_video:
        uploaded_video = st.file_uploader(
            "Upload a short video (MP4, AVI, MOV, MKV)",
            type=["mp4", "avi", "mov", "mkv"],
        )
        if uploaded_video is not None and st.button("Run Tracking on Uploaded Video", type="primary", key="run_upload"):
            with tempfile.NamedTemporaryFile(suffix=Path(uploaded_video.name).suffix or ".mp4", delete=False) as tmp:
                tmp.write(uploaded_video.getbuffer())
                tmp_path = Path(tmp.name)
            try:
                video_bytes, stats = process_video(
                    video_path=tmp_path,
                    detector=detector,
                    conf=conf,
                    imgsz=imgsz,
                    selected_classes=selected_classes,
                    show_trails=show_trails,
                    max_frames=max_frames,
                    frame_skip=frame_skip,
                    max_age=max_age,
                    n_init=n_init,
                    max_cosine_distance=max_cosine_distance,
                )
                out_name = f"trackvision_{Path(uploaded_video.name).stem}.mp4"
                st.session_state["upload_result"] = (video_bytes, stats, out_name)
            except Exception as exc:
                st.error(f"Processing failed: {exc}")
                with st.expander("Show full error details"):
                    st.code(traceback.format_exc())
            finally:
                tmp_path.unlink(missing_ok=True)

        if "upload_result" in st.session_state:
            _render_video_result(*st.session_state["upload_result"])

    with tab_image:
        uploaded_img = st.file_uploader(
            "Quick single-frame detection (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded_img is not None:
            try:
                annotated_rgb, counts = process_image(
                    image_bytes=uploaded_img.getvalue(),
                    detector=detector,
                    conf=conf,
                    imgsz=imgsz,
                    selected_classes=selected_classes,
                )
                st.image(annotated_rgb, caption="YOLOv8n detections", width="stretch")
                if counts:
                    summary = ", ".join(f"**{name}**: {cnt}" for name, cnt in counts.most_common())
                    st.success(f"Detected objects — {summary}")
                else:
                    st.info("No objects detected above the selected confidence threshold.")
            except Exception as exc:
                st.error(f"Image processing failed: {exc}")
                with st.expander("Show full error details"):
                    st.code(traceback.format_exc())


def _render_video_result(video_bytes: bytes, stats: dict, filename: str) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Frames Processed", stats["frames"])
    c2.metric("Average FPS", f"{stats['avg_fps']:.1f}")
    c3.metric("Unique Track IDs", stats["unique_ids"])
    c4.metric("Top Class", stats["top_class"])

    st.video(video_bytes)
    if not stats.get("h264", True):
        st.warning(
            "`ffmpeg` was not found on this host, so the video uses `mp4v` encoding. "
            "If the inline player looks blank, use the download button below."
        )
    st.download_button(
        label="Download Tracked Video (.mp4)",
        data=video_bytes,
        file_name=filename,
        mime="video/mp4",
    )


if __name__ == "__main__":
    main()
