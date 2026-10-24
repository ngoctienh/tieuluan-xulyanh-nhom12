"""
[NHIỆM VỤ 2 - THÀNH VIÊN 2] Mô-đun Trích xuất đặc trưng hình dáng & Định danh Re-ID (src/reid_identifier.py).
- Nhánh Git: feat/reid-model
- Đầu vào: Danh sách ảnh cơ thể crop (256, 128, 3) + hồ sơ mẫu gallery_features.npz + ngưỡng theta.
- Đầu ra: Danh sách [{"embedding": vec_512d, "raw_name": str, "similarity": float}, ...] + hàm đăng ký mẫu mới.
"""
