"""YOLO object/person detector. Loads pretrained weights; does not train."""

from __future__ import annotations

from typing import Any

from ..config import AIConfig
from ..geometry import xyxy_to_xywh
from ..labels import is_tracked_class
from ..types import FramePacket, ObjectDetection


class YOLODetector:
    """Ultralytics YOLO wrapper. Weights are loaded on first detect() call."""

    def __init__(self, config: AIConfig | None = None, model: Any = None) -> None:
        self.config = config or AIConfig()
        self._model = model

    def load(self) -> None:
        if self._model is not None:
            return
        from ultralytics import YOLO

        self._model = YOLO(self.config.weights)

    def detect(self, packet: FramePacket) -> list[ObjectDetection]:
        if packet.image is None:
            return []
        self.load()
        width, height = packet.size()
        if width <= 0 or height <= 0:
            return []
        results = self._model.predict(
            packet.image,
            verbose=False,
            conf=self.config.detect_confidence,
            device=self.config.device or None,
        )
        detections: list[ObjectDetection] = []
        if not results:
            return detections
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return detections
        names = getattr(result, "names", None) or getattr(self._model, "names", {})
        xyxy = boxes.xyxy
        confs = boxes.conf
        clss = boxes.cls
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = (float(v) for v in xyxy[i].tolist())
            class_id = int(clss[i].item()) if clss is not None else -1
            class_name = str(names.get(class_id, class_id)) if isinstance(names, dict) else str(class_id)
            if not is_tracked_class(class_name):
                continue
            detections.append(
                ObjectDetection(
                    class_name=class_name,
                    class_id=class_id,
                    confidence=float(confs[i].item()) if confs is not None else 0.0,
                    bbox=xyxy_to_xywh(x1 / width, y1 / height, x2 / width, y2 / height),
                )
            )
        return detections
