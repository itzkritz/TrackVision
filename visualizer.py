"""OpenCV visualization utilities for bounding boxes, track IDs, trails, and HUD."""

from __future__ import annotations

from collections import Counter, deque

import cv2
import numpy as np

from tracker import TrackItem


def color_for_id(track_id: int | str) -> tuple[int, int, int]:
    """Generate a deterministic, visually distinct BGR color for each track ID."""
    seed = track_id if isinstance(track_id, int) else abs(hash(track_id))
    hue = int((seed * 137.508) % 180)  # OpenCV HSV hue range is [0, 179]
    hsv = np.uint8([[[hue, 220, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


class Visualizer:
    """Draws bounding boxes, ID badges, optional motion trails, and status HUD."""

    def __init__(self, trail_length: int = 30, stale_ttl: int = 60) -> None:
        self.trail_length = max(2, trail_length)
        self.stale_ttl = stale_ttl
        self._trails: dict[int | str, deque[tuple[int, int]]] = {}
        self._last_seen: dict[int | str, int] = {}
        self._frame_idx = 0

    def draw(
        self,
        frame: np.ndarray,
        tracks: list[TrackItem],
        fps: float,
        device_label: str,
        show_trails: bool = False,
        paused: bool = False,
        show_controls: bool = True,
    ) -> np.ndarray:
        """Return an annotated copy of the frame."""
        canvas = frame.copy()
        self._frame_idx += 1
        h, w = canvas.shape[:2]

        active_counts: Counter[str] = Counter()

        for track in tracks:
            tid = track["id"]
            x1, y1, x2, y2 = track["bbox"]
            cls_name = track["class_name"]
            conf = track["conf"]
            color = color_for_id(tid)
            active_counts[cls_name] += 1

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            if tid not in self._trails:
                self._trails[tid] = deque(maxlen=self.trail_length)
            self._trails[tid].append((cx, cy))
            self._last_seen[tid] = self._frame_idx

            if show_trails and len(self._trails[tid]) > 1:
                pts = list(self._trails[tid])
                total = len(pts)
                for i in range(1, total):
                    thickness = max(1, int(round(1 + 3 * (i / total))))
                    cv2.line(canvas, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)

            # Bounding box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            # Label badge
            label = f"ID {tid} | {cls_name}"
            if conf is not None:
                label = f"{label} {conf:.2f}"

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            text_thickness = 1
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
            pad_x, pad_y = 6, 4

            badge_x1 = max(0, min(x1, w - tw - 2 * pad_x))
            badge_x2 = min(w - 1, badge_x1 + tw + 2 * pad_x)
            if y1 >= th + 2 * pad_y + 2:
                badge_y2 = y1
                badge_y1 = y1 - th - 2 * pad_y
            else:
                badge_y1 = y1
                badge_y2 = min(h - 1, y1 + th + 2 * pad_y)

            cv2.rectangle(canvas, (badge_x1, badge_y1), (badge_x2, badge_y2), color, -1)
            luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
            text_color = (0, 0, 0) if luminance > 145 else (255, 255, 255)
            text_y = badge_y2 - pad_y - baseline // 2
            cv2.putText(
                canvas,
                label,
                (badge_x1 + pad_x, text_y),
                font,
                font_scale,
                text_color,
                text_thickness,
                cv2.LINE_AA,
            )

        # Prune old trails to keep memory bounded
        expired = [
            tid for tid, seen in self._last_seen.items()
            if self._frame_idx - seen > self.stale_ttl
        ]
        for tid in expired:
            self._trails.pop(tid, None)
            self._last_seen.pop(tid, None)

        self._draw_hud(canvas, fps, device_label, len(tracks), active_counts, paused, show_controls)
        return canvas

    @staticmethod
    def _draw_hud(
        canvas: np.ndarray,
        fps: float,
        device_label: str,
        active_count: int,
        active_counts: Counter[str],
        paused: bool,
        show_controls: bool,
    ) -> None:
        h, w = canvas.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        summary = f"FPS: {fps:5.1f} | Device: {device_label.upper()} | Tracked: {active_count}"
        if active_counts:
            top_items = ", ".join(f"{name}:{cnt}" for name, cnt in active_counts.most_common(4))
            summary = f"{summary} ({top_items})"
        if paused:
            summary = f"[PAUSED] {summary}"

        (tw, th), baseline = cv2.getTextSize(summary, font, 0.55, 1)
        box_w = min(w - 16, tw + 20)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + th + baseline + 14), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0, canvas)
        cv2.putText(
            canvas,
            summary,
            (18, 8 + th + 6),
            font,
            0.55,
            (255, 255, 255) if not paused else (0, 220, 255),
            1,
            cv2.LINE_AA,
        )

        if show_controls:
            hint = "Q/ESC: Quit | P/Space: Pause | S: Save snapshot | T: Toggle trails"
            (hw, hh), hb = cv2.getTextSize(hint, font, 0.45, 1)
            y_top = max(0, h - hh - hb - 16)
            overlay = canvas.copy()
            cv2.rectangle(overlay, (8, y_top), (min(w - 8, 22 + hw), h - 8), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)
            cv2.putText(
                canvas,
                hint,
                (15, h - 14),
                font,
                0.45,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
