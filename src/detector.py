"""
[NHIỆM VỤ 1 - THÀNH VIÊN 1] Mô-đun Phát hiện người bằng YOLOv8/YOLOv11 (src/detector.py).
- Nhánh Git: feat/yolo-detector
- Đầu vào: Khung hình gốc frame_bgr (H, W, 3) kiểu uint8 + ngưỡng tự tin conf_thres.
- Đầu ra: Danh sách các đối tượng người [{"bbox": (x1, y1, x2, y2), "conf": float, "crop": img_256x128}, ...].
"""
