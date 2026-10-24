# Nhận Diện Và Truy Vết Đối Tượng Thông Qua Đặc Điểm Hình Dáng (Nhóm 12)

- **Học phần:** Xử lý ảnh và thị giác máy tính (`010100086902`)
- **Giảng viên hướng dẫn:** ThS. Hồ Văn Quí
- **Phạm vi nhận diện:** 5 thành viên Nhóm 12 + phát hiện đối tượng lạ (`Unknown`)
- **Kiến trúc mô hình:** `YOLOv8/v11` (Object Detection) + `ResNet-50 / MobileNetV3` (Person Re-ID) + `DeepSORT` (Multi-Object Tracking)

---

## 1. Thành viên Nhóm 12

| STT | Họ và tên | MSSV | Mã định danh chuẩn (`member_id`) |
| :---: | :--- | :---: | :---: |
| 1 | Huỳnh Nguyên Khánh | 2431540025 | `Khanh` |
| 2 | Vũ Hoàng Anh Đức | 2431540037 | `Duc` |
| 3 | Đinh Hoàng Hữu Phát | 2431540034 | `Phat` |
| 4 | Hồ Ngọc Tiến | 2431540053 | `Tien` |
| 5 | Đinh Lê Lâm Nghi | 2431540267 | `Nghi` |

*(Đối tượng ngoài nhóm không vượt ngưỡng tương đồng `theta` sẽ được gán nhãn `Unknown`).*

---

## 2. Cấu trúc thư mục chuẩn của dự án

```text
tieuluanxulyanh/
├── data/
│   ├── raw_videos/               # [TV1] Video quay thô 5 thành viên & người lạ (.mp4 - lưu Drive)
│   ├── dataset/
│   │   ├── train/                # [TV1 -> TV2] Ảnh cơ thể 256x128 dùng huấn luyện Re-ID
│   │   ├── gallery/              # [TV1 -> TV2] 15-20 ảnh mẫu chuẩn mỗi thành viên
│   │   └── test/                 # [TV1 -> TV5] Tập kiểm thử & nhãn chuẩn Ground-Truth
│   └── gallery_features/         # [TV2 -> TV3, TV4] Chứa file vector mẫu gallery_features.npz
├── weights/                      # Trọng số mô hình (.pt của YOLO, .pth của Re-ID - lưu Drive)
├── src/
│   ├── __init__.py
│   ├── config.py                 # Hằng số dùng chung (tên, màu sắc BGR, kích thước 256x128, ngưỡng theta)
│   ├── detector.py               # [Nhiệm vụ 1] Phát hiện người bằng YOLOv8/v11
│   ├── reid_identifier.py        # [Nhiệm vụ 2] Trích xuất đặc trưng ResNet/MobileNet & định danh Cosine
│   ├── tracker.py                # [Nhiệm vụ 3] Truy vết DeepSORT & làm mượt tên Temporal Voting
│   └── app_ui.py                 # [Nhiệm vụ 4] Giao diện ứng dụng PyQt6 / Streamlit
├── scripts/
│   ├── prepare_dataset.py        # [Nhiệm vụ 1] Cắt ảnh cơ thể 256x128 từ video thô
│   ├── train_reid.py             # [Nhiệm vụ 2] Huấn luyện mạng Re-ID & trích xuất Gallery
│   └── evaluate_metrics.py       # [Nhiệm vụ 5] Tính mAP, Rank-1, MOTA, IDF1, FPS & xuất biểu đồ
├── outputs/                      # Video kết quả demo & nhật ký điểm danh attendance_log.csv
├── docs/
│   └── figures/                  # [Nhiệm vụ 5] Chứa ảnh biểu đồ đánh giá chèn vào Báo cáo Tiểu luận
├── main.py                       # [Nhiệm vụ 4] File khởi chạy chính tích hợp toàn hệ thống
├── requirements.txt              # Danh sách thư viện cài đặt
├── .gitignore                    # Cấu hình bỏ qua video/dataset/weights nặng khi đẩy GitHub
└── ĐKĐT_LVN_XLATGMT_Nhom12.docx  # Bản đăng ký đề tài chính thức
```

---

## 3. Phân công 5 nhiệm vụ & Quy ước Đầu vào – Đầu ra

| Nhiệm vụ | Nhánh Git (`branch`) | File phụ trách | Đầu vào nhận vào | Đầu ra bàn giao |
| :--- | :--- | :--- | :--- | :--- |
| **Nhiệm vụ 1**<br>*(Data & Detection)* | `feat/yolo-detector` | `src/detector.py`<br>`scripts/prepare_dataset.py` | Frame `BGR (H, W, 3)` hoặc video thô | • Thư mục ảnh `256x128` (`train/gallery/test`)<br>• List `[{"bbox": (x1,y1,x2,y2), "conf": float, "crop": img_256x128}]` |
| **Nhiệm vụ 2**<br>*(Re-ID & Gallery)* | `feat/reid-model` | `src/reid_identifier.py`<br>`scripts/train_reid.py` | Ảnh `crop (256, 128, 3)` + ngưỡng `theta` | • File `weights/reid_model.pth` & `gallery_features.npz`<br>• List `[{"embedding": vec_512d, "raw_name": str, "similarity": float}]` |
| **Nhiệm vụ 3**<br>*(DeepSORT Tracking)* | `feat/deepsort-tracker` | `src/tracker.py` | `bbox + conf` (TV1) + `embedding + raw_name` (TV2) | • List `[{"track_id": int, "stable_name": str, "similarity": float, "bbox": tuple, "trajectory": list}]` |
| **Nhiệm vụ 4**<br>*(UI & Integration)* | `feat/app-ui` | `src/app_ui.py`<br>`main.py` | 3 mô-đun của TV1, TV2, TV3 + nguồn Camera/Video | • Phần mềm chạy trực tiếp (BBox màu riêng + Tên + Quỹ đạo + Điểm danh + Quick Enrollment)<br>• `outputs/demo_result.mp4` & `attendance_log.csv` |
| **Nhiệm vụ 5**<br>*(Evaluation & Docs)* | `feat/evaluation-docs` | `scripts/evaluate_metrics.py`<br>`docs/figures/` | Kết quả dự đoán + nhãn chuẩn Ground-Truth + lý thuyết TV1–TV4 | • Biểu đồ `mAP`, `Rank-1`, `Confusion Matrix 6x6`, `MOTA/IDF1`, `FPS`<br>• Quyển Báo cáo Tiểu luận & Slide thuyết trình |

---

## 4. Quy trình làm việc nhóm với Git / GitHub

1. **Cài đặt môi trường lần đầu:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Tạo nhánh riêng theo nhiệm vụ trước khi code (không code thẳng vào `main`):**
   ```bash
   git checkout -b feat/<ten-nhanh-cua-ban>
   ```
3. **Đẩy nhánh lên GitHub và tạo Pull Request khi hoàn thành mô-đun:**
   ```bash
   git add .
   git commit -m "Hoan thanh mo-dun ..."
   git push -u origin feat/<ten-nhanh-cua-ban>
   ```
   *(Lưu ý: Video `.mp4` gốc, thư mục ảnh `dataset/` và trọng số `.pt/.pth` lưu trên Google Drive chung của nhóm, không đẩy lên GitHub).*
