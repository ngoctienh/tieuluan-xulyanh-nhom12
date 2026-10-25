"""
[NHIỆM VỤ 1] Script chuẩn bị dữ liệu tự động từ Video/Ảnh thô của 5 thành viên (scripts/prepare_dataset.py).

Cách đặt dữ liệu đầu vào linh hoạt (có thể bổ sung từ từ từng thành viên):
- Cách A (theo thư mục con):
      data/raw_videos/Khanh/*.mp4 (hoặc *.jpg, *.png)
      data/raw_videos/Duc/*.mp4
      ...
      data/raw_videos/Unknown/*.mp4 (video người ngoài nhóm để kiểm thử FAR)
- Cách B (đặt tên file có tiền tố mã thành viên ngay trong data/raw_videos/):
      data/raw_videos/Khanh_goc1.mp4, data/raw_videos/Tien_quaylung.mp4, ...

Chạy lệnh:
      python scripts/prepare_dataset.py --frame-step 6
Script sẽ dùng YOLOv8 tự động cắt vùng cơ thể chuẩn (256 x 128) và chia tự động vào:
  - data/dataset/train/<MemberID>/    (70%)
  - data/dataset/gallery/<MemberID>/  (15%)
  - data/dataset/test/<MemberID>/     (15%)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    GALLERY_IMG_DIR,
    MEMBER_IDS,
    RAW_VIDEOS_DIR,
    TEST_DIR,
    TRAIN_DIR,
    UNKNOWN_ID,
    ensure_directories,
)
from src.detector import PersonDetector

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def infer_identity_from_path(file_path: Path) -> str | None:
    """Suy ra mã thành viên (Khanh, Duc, Phat, Tien, Nghi hoặc Unknown) từ thư mục cha hoặc tên file."""
    valid_targets = MEMBER_IDS + [UNKNOWN_ID]
    parent_name = file_path.parent.name
    for target in valid_targets:
        if parent_name.lower() == target.lower():
            return target
    stem_lower = file_path.stem.lower()
    for target in valid_targets:
        if stem_lower.startswith(target.lower()):
            return target
    return None


def extract_crops_from_media(
    detector: PersonDetector,
    media_path: Path,
    frame_step: int = 6,
    conf_thres: float = 0.45,
) -> list[np.ndarray]:
    crops: list[np.ndarray] = []
    suffix = media_path.suffix.lower()

    if suffix in IMAGE_EXTS:
        raw = np.fromfile(str(media_path), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            return crops
        dets = detector.detect_persons(img, conf_thres=conf_thres)
        if dets:
            largest = max(dets, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
            crops.append(largest["crop"])
        return crops

    if suffix in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(media_path))
        idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if idx % frame_step == 0:
                dets = detector.detect_persons(frame, conf_thres=conf_thres)
                if dets:
                    # Chọn người chính (khung lớn nhất) trong video quay mẫu đơn của từng thành viên
                    largest = max(dets, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
                    crops.append(largest["crop"])
            idx += 1
        cap.release()

    return crops


def save_image_unicode(path: Path, img_bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if ok:
        buf.tofile(str(path))


def main() -> int:
    parser = argparse.ArgumentParser(description="Trích xuất ảnh cơ thể 256x128 tự động từ video/ảnh thô.")
    parser.add_argument("--raw-dir", type=str, default=str(RAW_VIDEOS_DIR), help="Thư mục chứa video/ảnh gốc.")
    parser.add_argument("--frame-step", type=int, default=6, help="Khoảng cách lấy mẫu khung hình (mặc định: 6).")
    parser.add_argument("--conf", type=float, default=0.45, help="Ngưỡng phát hiện người YOLOv8.")
    parser.add_argument("--seed", type=int, default=42, help="Seed chia tập train/gallery/test.")
    args = parser.parse_args()

    ensure_directories()
    raw_root = Path(args.raw_dir)
    all_files = [
        p for p in raw_root.rglob("*")
        if p.is_file() and p.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS)
    ]

    if not all_files:
        print(f"[Thông báo] Chưa có tệp video/ảnh nào trong '{raw_root}'.")
        print("Khi có video của các thành viên, hãy đặt vào ví dụ: data/raw_videos/Tien/video1.mp4 rồi chạy lại lệnh này!")
        return 0

    detector = PersonDetector()
    collected_by_person: dict[str, list[np.ndarray]] = {}

    for media_file in sorted(all_files):
        person_id = infer_identity_from_path(media_file)
        if person_id is None:
            print(f"[Bỏ qua] Không xác định được tên thành viên từ đường dẫn: {media_file.name}")
            continue
        print(f"[Đang trích xuất] {media_file.name} -> Nhãn: {person_id} ...")
        crops = extract_crops_from_media(detector, media_file, frame_step=args.frame_step, conf_thres=args.conf)
        collected_by_person.setdefault(person_id, []).extend(crops)
        print(f"   + Thu được {len(crops)} ảnh cơ thể (256x128).")

    rng = random.Random(args.seed)
    print("\n=== KẾT QUẢ PHÂN CHIA TẬP DỮ LIỆU ===")
    for person_id, crops in collected_by_person.items():
        if not crops:
            continue
        rng.shuffle(crops)
        if person_id == UNKNOWN_ID:
            for idx, crop in enumerate(crops, start=1):
                save_image_unicode(TEST_DIR / UNKNOWN_ID / f"unknown_{idx:04d}.jpg", crop)
            print(f"• {UNKNOWN_ID:10s}: {len(crops)} ảnh -> data/dataset/test/Unknown/")
            continue

        n = len(crops)
        n_train = max(1, int(round(0.70 * n)))
        n_gal = max(1, int(round(0.15 * n))) if n >= 3 else 0
        train_set = crops[:n_train]
        gal_set = crops[n_train : n_train + n_gal] if n_gal > 0 else crops[: min(5, n)]
        test_set = crops[n_train + n_gal :] if (n_train + n_gal) < n else crops[-min(3, n) :]

        for idx, img in enumerate(train_set, start=1):
            save_image_unicode(TRAIN_DIR / person_id / f"{person_id}_train_{idx:04d}.jpg", img)
        for idx, img in enumerate(gal_set, start=1):
            save_image_unicode(GALLERY_IMG_DIR / person_id / f"{person_id}_gal_{idx:04d}.jpg", img)
        for idx, img in enumerate(test_set, start=1):
            save_image_unicode(TEST_DIR / person_id / f"{person_id}_test_{idx:04d}.jpg", img)

        print(
            f"• {person_id:10s}: Tổng {n:4d} ảnh  ->  Train: {len(train_set):3d} | Gallery: {len(gal_set):3d} | Test: {len(test_set):3d}"
        )

    print("\nHoàn tất! Tiếp theo bạn có thể chạy: python scripts/train_reid.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
