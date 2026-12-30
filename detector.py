"""YOLOv8n object detector wrapper with CUDA support and class filtering."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from ultralytics import YOLO


Detection = tuple[list[float], float, str]


def resolve_device(requested: str = "auto") -> str:
    """Resolve 'auto' | 'cuda' | 'cpu' into an available PyTorch device string."""
    req = requested.strip().lower()
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda"):
        if torch.cuda.is_available():
            return req
        print("[WARN] CUDA requested but not available; falling back to CPU.")
        return "cpu"
    if req == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported device '{requested}'. Use 'auto', 'cuda', or 'cpu'.")


class ObjectDetector:
    """Wraps a pre-trained YOLOv8 model and formats outputs for Deep SORT."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        device: str = "auto",
        conf: float = 0.35,
        imgsz: int = 640,
        classes: Iterable[str] | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.conf = conf
        self.imgsz = imgsz
        self.model = YOLO(model_path)
        self.class_names: dict[int, str] = {
            int(k): str(v) for k, v in self.model.names.items()
        }
        self.class_ids = self._resolve_class_filter(classes)

        # Warm up on CUDA once so first displayed frame has realistic latency.
        if self.device.startswith("cuda"):
            dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
            self.model.predict(
                source=dummy,
                imgsz=self.imgsz,
                conf=self.conf,
                device=self.device,
                verbose=False,
            )

    def _resolve_class_filter(self, classes: Iterable[str] | None) -> list[int] | None:
        if not classes:
            return None

        name_to_id = {name.lower(): idx for idx, name in self.class_names.items()}
        resolved: list[int] = []
        for item in classes:
            token = str(item).strip()
            if not token:
                continue
            if token.isdigit():
                cls_id = int(token)
                if cls_id not in self.class_names:
                    raise ValueError(
                        f"Unknown class ID '{cls_id}'. Valid range: 0..{len(self.class_names) - 1}."
                    )
                resolved.append(cls_id)
            else:
                key = token.lower()
                if key not in name_to_id:
                    sample = ", ".join(list(name_to_id.keys())[:10])
                    raise ValueError(
                        f"Unknown class name '{token}'. Examples: {sample}, ..."
                    )
                resolved.append(name_to_id[key])

        return sorted(set(resolved)) if resolved else None

    def configure(
        self,
        conf: float | None = None,
        imgsz: int | None = None,
        classes: Iterable[str] | None = None,
    ) -> None:
        """Update runtime inference settings without reloading model weights."""
        if conf is not None:
            self.conf = conf
        if imgsz is not None:
            self.imgsz = imgsz
        self.class_ids = self._resolve_class_filter(classes)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run YOLOv8 inference on a BGR frame.

        Returns detections in Deep SORT's required format:
        [([left, top, width, height], confidence, class_name), ...]
        """
        h, w = frame.shape[:2]
        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf,
            classes=self.class_ids,
            device=self.device,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), score, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            left = float(max(0.0, min(x1, w - 1)))
            top = float(max(0.0, min(y1, h - 1)))
            right = float(max(0.0, min(x2, w - 1)))
            bottom = float(max(0.0, min(y2, h - 1)))
            box_w = right - left
            box_h = bottom - top
            if box_w <= 1.0 or box_h <= 1.0:
                continue

            class_name = self.class_names.get(int(cls_id), f"class_{cls_id}")
            detections.append(([left, top, box_w, box_h], float(score), class_name))

        return detections
