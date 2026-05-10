import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

# Class config
CLASSES = {0: "helmet", 1: "head", 2: "person"}

# Color per class (BGR)
COLORS = {
    "helmet": (0, 255, 0),    # green  — safe
    "head":   (0, 0, 255),    # red    — violation (no helmet)
    "person": (255, 165, 0),  # orange — neutral
}

class PPEDetector:
    def __init__(self, weights_path: str, conf_threshold: float = 0.4):
        self.model = YOLO(weights_path)
        self.conf = conf_threshold
        print(f"Model loaded from {weights_path}")

    def predict(self, frame: np.ndarray) -> dict:
        """
        Run inference on a single frame (numpy BGR image).
        Returns annotated frame + structured detections.
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            verbose=False,
            half=False,
            imgsz=416,
            augment=False,
        )[0]

        detections = []
        helmet_count = 0
        violation_count = 0

        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = CLASSES.get(cls_id, "unknown")
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            detections.append({
                "class": cls_name,
                "confidence": round(confidence, 3),
                "bbox": [x1, y1, x2, y2]
            })

            if cls_name == "helmet":
                helmet_count += 1
            elif cls_name == "head":
                violation_count += 1  # head without helmet = violation

        # Annotate frame
        annotated = self._draw(frame.copy(), detections)

        # Compliance stats
        total_heads = helmet_count + violation_count
        compliance_pct = (
            round((helmet_count / total_heads) * 100, 1)
            if total_heads > 0 else 100.0
        )

        return {
            "frame": annotated,
            "detections": detections,
            "stats": {
                "helmet_count": helmet_count,
                "violation_count": violation_count,
                "total_heads": total_heads,
                "compliance_pct": compliance_pct,
            }
        }

    def _draw(self, frame: np.ndarray, detections: list) -> np.ndarray:
        for det in detections:
            cls_name = det["class"]
            x1, y1, x2, y2 = det["bbox"]
            color = COLORS.get(cls_name, (255, 255, 255))
            conf = det["confidence"]

            # Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label background
            label = f"{cls_name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)

            # Label text
            cv2.putText(
                frame, label,
                (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 1, cv2.LINE_AA
            )

        return frame
