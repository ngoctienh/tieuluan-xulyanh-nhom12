# Hệ Thống Nhận Diện Và Truy Vết 5 Thành Viên Qua Đặc Điểm Hình Dáng (Nhóm 12)

- **Học phần:** Xử lý ảnh và thị giác máy tính (`010100086902`)
- **Giảng viên hướng dẫn:** ThS. Hồ Văn Quí
- **Kiến trúc mô hình:** `YOLOv8n` (Object Detection) + `MobileNetV3-Large / ResNet-50` (3-Stripe Part-based Re-ID + BNNeck) + `DeepSORT` (8D Kalman Filter + Hungarian Matching + Temporal Majority Voting)

---

## 1. Thành viên Nhóm 12 & Mã định danh chuẩn

| STT | Họ và tên | MSSV | Mã thư mục (`member_id`) | Màu khung nhận diện |
| :---: | :--- | :---: | :---: | :--- |
| 1 | Huỳnh Nguyên Khánh | 2431540025 | `Khanh` | Xanh dương (`#1E8CFF`) |
| 2 | Vũ Hoàng Anh Đức | 2431540037 | `Duc` | Xanh lá (`#3CC33C`) |
| 3 | Đinh Hoàng Hữu Phát | 2431540034 | `Phat` | Cam (`#FF9B00`) |
| 4 | Hồ Ngọc Tiến | 2431540053 | `Tien` | Tím hồng (`#BE3CD2`) |
| 5 | Đinh Lê Lâm Nghi | 2431540267 | `Nghi` | Xanh ngọc (`#14C8C3`) |
| — | *Đối tượng ngoài nhóm* | — | `Unknown` | **Đỏ cảnh báo (`#EB2D2D`)** |

---

## 2. Chạy ngay ứng dụng (Chưa cần đủ video 5 thành viên vẫn chạy được ngay!)

### Mở Giao diện Desktop PyQt6 trực quan:
```powershell
python main.py
```
Trên giao diện, bạn có thể:
- Nhấn **🎥 Mở Webcam Trực Tiếp** hoặc **📂 Chọn File Video (.mp4)**.
- Chuyển đổi trực tiếp giữa `MobileNetV3-Large` và `ResNet-50`, hoặc bật đối chứng `DeepSORT` vs `SORT`.
- Kéo thanh trượt chỉnh ngưỡng tương đồng Cosine `θ` thời gian thực.

### Chạy bằng dòng lệnh (CLI) và xuất video demo:
```powershell
python main.py --cli --source duong_dan_video.mp4 --save-video
```

---

## 3. Quy trình bổ sung hình ảnh / video 5 thành viên "từ từ" theo 3 mức độ

Hệ thống được thiết kế linh hoạt để **có dữ liệu bạn nào là thêm vào nhận diện được ngay bạn đó**, không bắt buộc phải chờ đủ cả 5 người mới chạy được:

### Mức 1 – Đăng ký tức thì trong 5 giây ngay trên Giao diện (Không cần train):
1. Chạy `python main.py`.
2. Ở mục **4. Đăng Ký Mẫu Ngoại Hình**, chọn tên thành viên trong danh sách:
   - Nhấn **📸 Chụp 12 Mẫu Từ Camera** nếu bạn đó đang đứng trước webcam, **HOẶC**
   - Nhấn **🖼 Nạp Ảnh Mẫu Từ Máy** và chọn 5–15 bức ảnh toàn thân của bạn đó gửi qua Zalo.
3. Hệ thống tự động dùng YOLOv8 tách vùng cơ thể, trích xuất vector 512 chiều lưu vào `data/gallery_features/gallery_features.npz` và nhận diện đúng tên ngay lập tức!

### Mức 2 – Bỏ ảnh mẫu vào thư mục Gallery:
- Copy ảnh của từng thành viên vào `data/dataset/gallery/<Khanh|Duc|Phat|Tien|Nghi>/` rồi chạy:
  ```powershell
  python scripts/train_reid.py --build-gallery-only
  ```

### Mức 3 – Khi đã quay video của các thành viên để Huấn luyện Fine-tune đạt điểm tối đa:
1. Đặt video quay từng bạn vào `data/raw_videos/Khanh/`, `data/raw_videos/Tien/`, ... (và video người lạ nếu có vào `data/raw_videos/Unknown/`).
2. Tự động cắt ảnh cơ thể `256 × 128` và chia tập `train / gallery / test`:
   ```powershell
   python scripts/prepare_dataset.py --frame-step 6
   ```
3. Huấn luyện mạng Re-ID (`Cross-Entropy + Batch-Hard Triplet Loss` + `Random Erasing`) và tự động cập nhật `weights/reid_best.pth` + `gallery_features.npz`:
   ```powershell
   python scripts/train_reid.py --backbone mobilenet_v3_large --epochs 20
   ```
4. Xuất trọn bộ số liệu & 4 biểu đồ thực nghiệm 300 DPI phục vụ Báo cáo Tiểu luận vào `docs/figures/`:
   ```powershell
   python scripts/evaluate_metrics.py
   ```

---

## 4. Cấu trúc mã nguồn hoàn chỉnh

- `src/config.py`: Cấu hình trung tâm (danh sách 5 thành viên, màu sắc, đường dẫn, siêu tham số).
- `src/detector.py`: Mô-đun phát hiện người `YOLOv8` và chuẩn hóa vùng ảnh `256 × 128`.
- `src/reid_identifier.py`: Mạng `ReIDBackboneNet` (`MobileNetV3-Large` / `ResNet-50` + 3-Stripe Pooling + BNNeck), quản lý Gallery và định danh `Cosine Similarity`.
- `src/tracker.py`: Thuật toán `DeepSORT` (8D Kalman Filter + Matching Cascade + Hungarian + `Temporal Majority Voting`) kèm chế độ `SORT` để chạy đối chứng.
- `src/pipeline.py`: Bộ điều phối kết nối toàn tuyến, tối ưu tốc độ FPS trên CPU, kết xuất nhãn tiếng Việt và ghi nhật ký `outputs/attendance_log.csv`.
- `src/app_ui.py`: Giao diện người dùng `PyQt6` đa luồng (`QThread`).
- `scripts/prepare_dataset.py`, `scripts/train_reid.py`, `scripts/evaluate_metrics.py`: Bộ công cụ chuẩn bị dữ liệu, huấn luyện và xuất biểu đồ báo cáo.
