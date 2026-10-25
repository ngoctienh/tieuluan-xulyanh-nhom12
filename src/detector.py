"""
[NHIỆM VỤ 1] Mô-đun Phát hiện người bằng YOLOv8 / YOLOv11 (src/detector.py).
- Lọc riêng lớp 'person' (class_id = 0 trong COCO).
- Xuất tọa độ Bounding Box (x1, y1, x2, y2), độ tự tin và ảnh vùng cơ thể chuẩn hóa (256 x 128).
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import torch

from src.config import (
    CROP_HEIGHT,
    CROP_WIDTH,
    DEFAULT_YOLO_CONF,
    DEFAULT_YOLO_IMGSZ,
    DEFAULT_YOLO_IOU,
    DEFAULT_YOLO_WEIGHTS,
    ensure_directories,
)


class PersonDetector:
    """Bộ phát hiện cơ thể người thời gian thực dựa trên Ultralytics YOLOv8/v11."""

    PERSON_CLASS_ID = 0

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_YOLO_WEIGHTS,
        device: str | None = None,
        min_box_width: int = 24,
        min_box_height: int = 48,
    ) -> None:
        ensure_directories()
        self.weights_path = Path(weights_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.min_box_width = min_box_width
        self.min_box_height = min_box_height

        from ultralytics import YOLO

        # Nếu file chưa có trong weights/, Ultralytics tự tải bản chính thức và lưu vào đường dẫn này
        model_ref = str(self.weights_path) if self.weights_path.exists() else self.weights_path.name
        self.model = YOLO(model_ref)
        # Nếu Ultralytics vừa tải vào thư mục hiện tại thì di chuyển gọn vào weights/
        local_downloaded = Path(self.weights_path.name)
        if local_downloaded.exists() and not self.weights_path.exists():
            try:
                local_downloaded.replace(self.weights_path)
                self.model = YOLO(str(self.weights_path))
            except OSError:
                pass

    @staticmethod
    def extract_person_crop(
        frame_bgr: np.ndarray,
        bbox_xyxy: tuple[int, int, int, int],
        out_height: int = CROP_HEIGHT,
        out_width: int = CROP_WIDTH,
    ) -> np.ndarray:
        """Cắt vùng ảnh cơ thể người và chuẩn hóa kích thước về (256, 128, 3)."""
        x1, y1, x2, y2 = bbox_xyxy
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros((out_height, out_width, 3), dtype=np.uint8)
        return cv2.resize(crop, (out_width, out_height), interpolation=cv2.INTER_LINEAR)

    def detect_persons(
        self,
        frame_bgr: np.ndarray,
        conf_thres: float = DEFAULT_YOLO_CONF,
        iou_thres: float = DEFAULT_YOLO_IOU,
        imgsz: int = DEFAULT_YOLO_IMGSZ,
    ) -> list[dict]:
        """
        Phát hiện toàn bộ người trong khung hình.

        Args:
            frame_bgr: Ảnh BGR kích thước (H, W, 3) kiểu uint8.
            conf_thres: Ngưỡng độ tự tin tối thiểu.
            iou_thres: Ngưỡng NMS IoU.
            imgsz: Kích thước ảnh đầu vào của mạng YOLO.

        Returns:
            Danh sách dict:
                [
                    {
                        "bbox": (x1, y1, x2, y2),
                        "conf": float,
                        "crop": np.ndarray (256, 128, 3) uint8
                    },
                    ...
                ]
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        height, width = frame_bgr.shape[:2]
        results = self.model.predict(
            source=frame_bgr,
            classes=[self.PERSON_CLASS_ID],
            conf=conf_thres,
            iou=iou_thres,
            imgsz=imgsz,
            device=self.device,
            verbose=False,
        )

        detections: list[dict] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.detach().cpu().numpy()
        conf_arr = boxes.conf.detach().cpu().numpy()

        for raw_box, conf_val in zip(xyxy_arr, conf_arr):
            x1 = max(0, min(width - 1, int(round(raw_box[0]))))
            y1 = max(0, min(height - 1, int(round(raw_box[1]))))
            x2 = max(0, min(width, int(round(raw_box[2]))))
            y2 = max(0, min(height, int(round(raw_box[3]))))

            box_w = x2 - x1
            box_h = y2 - y1
            if box_w < self.min_box_width or box_h < self.min_box_height:
                continue

            bbox = (x1, y1, x2, y2)
            crop = self.extract_person_crop(frame_bgr, bbox)
            detections.append(
                {
                    "bbox": bbox,
                    "conf": float(conf_val),
                    "crop": crop,
                }
            )

        return detections
