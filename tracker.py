"""Deep SORT tracker wrapper using GPU-accelerated MobileNet appearance features."""

from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import TypedDict

import numpy as np
import torch
from deep_sort_realtime.deepsort_tracker import DeepSort

from detector import Detection

_TORCH_LOAD_LOCK = threading.Lock()


@contextmanager
def _allow_legacy_deepsort_checkpoint():
    """Temporarily set weights_only=False while Deep SORT loads its bundled
    legacy MobileNetV2 weights (saved before PyTorch 1.6 zipfile format).
    """
    with _TORCH_LOAD_LOCK:
        orig_load = torch.load

        def _compat_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return orig_load(*args, **kwargs)

        torch.load = _compat_load
        try:
            yield
        finally:
            torch.load = orig_load


class TrackItem(TypedDict):
    id: int | str
    bbox: tuple[int, int, int, int]
    class_name: str
    conf: float | None


class ObjectTracker:
    """Maintains persistent track IDs across video frames using Deep SORT."""

    def __init__(
        self,
        device: str = "cpu",
        max_age: int = 30,
        n_init: int = 3,
        max_cosine_distance: float = 0.3,
        nn_budget: int = 100,
    ) -> None:
        use_gpu = device.startswith("cuda")
        with _allow_legacy_deepsort_checkpoint():
            self.tracker = DeepSort(
                max_age=max_age,
                n_init=n_init,
                max_cosine_distance=max_cosine_distance,
                nn_budget=nn_budget,
                embedder="mobilenet",
                half=False,
                bgr=True,
                embedder_gpu=use_gpu,
            )

    def update(self, detections: list[Detection], frame: np.ndarray) -> list[TrackItem]:
        """Update tracker with current frame detections and return confirmed active tracks."""
        h, w = frame.shape[:2]
        tracks = self.tracker.update_tracks(detections, frame=frame)
        active: list[TrackItem] = []

        for track in tracks:
            if not track.is_confirmed() or track.time_since_update > 0:
                continue

            left, top, right, bottom = track.to_ltrb()
            x1 = int(max(0, min(round(left), w - 1)))
            y1 = int(max(0, min(round(top), h - 1)))
            x2 = int(max(0, min(round(right), w - 1)))
            y2 = int(max(0, min(round(bottom), h - 1)))
            if x2 <= x1 or y2 <= y1:
                continue

            raw_id = track.track_id
            track_id: int | str = int(raw_id) if str(raw_id).isdigit() else str(raw_id)
            class_name = track.get_det_class() or "object"
            det_conf = track.get_det_conf()
            conf = float(det_conf) if det_conf is not None else None

            active.append(
                {
                    "id": track_id,
                    "bbox": (x1, y1, x2, y2),
                    "class_name": class_name,
                    "conf": conf,
                }
            )

        return active
