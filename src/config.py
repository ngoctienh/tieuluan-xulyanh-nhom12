"""
Cấu hình trung tâm dùng chung toàn dự án Nhóm 12 (src/config.py).
Đề tài: Nhận diện, tìm kiếm và truy vết đối tượng thông qua đặc điểm hình dáng.
- Mặc định khởi tạo sẵn 5 đối tượng mẫu (5 thành viên Nhóm 12) phục vụ báo cáo.
- Hỗ trợ đăng ký mở rộng thêm đối tượng mới bất kỳ ngay trong lúc chạy (lưu vào custom_profiles.json).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import unicodedata
import torch as _torch

# Đường dẫn thư mục gốc dự án
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_VIDEOS_DIR = DATA_DIR / "raw_videos"
DATASET_DIR = DATA_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
GALLERY_IMG_DIR = DATASET_DIR / "gallery"
TEST_DIR = DATASET_DIR / "test"

GALLERY_FEATURES_DIR = DATA_DIR / "gallery_features"
GALLERY_NPZ_PATH = GALLERY_FEATURES_DIR / "gallery_features.npz"
CUSTOM_PROFILES_PATH = GALLERY_FEATURES_DIR / "custom_profiles.json"

WEIGHTS_DIR = BASE_DIR / "weights"
DEFAULT_YOLO_WEIGHTS = WEIGHTS_DIR / "yolov8n.pt"
DEFAULT_REID_WEIGHTS = WEIGHTS_DIR / "reid_best.pth"

OUTPUTS_DIR = BASE_DIR / "outputs"
DOCS_FIGURES_DIR = BASE_DIR / "docs" / "figures"

# 5 đối tượng mặc định của Nhóm 12 (dùng cho tập dữ liệu báo cáo gốc)
CORE_MEMBER_IDS = ("Khanh", "Duc", "Phat", "Tien", "Nghi")

MEMBERS_INFO: dict[str, dict] = {
    "Khanh": {
        "full_name": "Huỳnh Nguyên Khánh",
        "ascii_name": "Huynh Nguyen Khanh",
        "mssv": "2431540025",
        "color_bgr": (255, 140, 30),   # Xanh dương
        "color_hex": "#1E8CFF",
    },
    "Duc": {
        "full_name": "Vũ Hoàng Anh Đức",
        "ascii_name": "Vu Hoang Anh Duc",
        "mssv": "2431540037",
        "color_bgr": (60, 195, 60),    # Xanh lá
        "color_hex": "#3CC33C",
    },
    "Phat": {
        "full_name": "Đinh Hoàng Hữu Phát",
        "ascii_name": "Dinh Hoang Huu Phat",
        "mssv": "2431540034",
        "color_bgr": (0, 165, 245),    # Cam vàng
        "color_hex": "#F5A500",
    },
    "Tien": {
        "full_name": "Hồ Ngọc Tiến",
        "ascii_name": "Ho Ngoc Tien",
        "mssv": "2431540053",
        "color_bgr": (210, 60, 190),   # Tím hồng
        "color_hex": "#BE3CD2",
    },
    "Nghi": {
        "full_name": "Đinh Lê Lâm Nghi",
        "ascii_name": "Dinh Le Lam Nghi",
        "mssv": "2431540267",
        "color_bgr": (195, 200, 20),   # Xanh ngọc
        "color_hex": "#14C8C3",
    },
}

# Danh sách mã định danh động (cập nhật trực tiếp tại chỗ để mọi mô-đun dùng chung)
MEMBER_IDS: list[str] = list(MEMBERS_INFO.keys())

UNKNOWN_ID = "Unknown"
UNKNOWN_INFO = {
    "full_name": "Unknown",
    "ascii_name": "Unknown",
    "mssv": "---",
    "color_bgr": (45, 45, 235),        # Đỏ cảnh báo cho mọi đối tượng không khớp / ngoài mục tiêu
    "color_hex": "#EB2D2D",
}

# Bảng màu nổi bật (không trùng màu Đỏ của Unknown) dành cho các đối tượng mới thêm vào
_EXTRA_PALETTE: list[tuple[tuple[int, int, int], str]] = [
    ((95, 210, 45), "#2DD25F"),    # Xanh lục sáng
    ((245, 170, 40), "#28AAF5"),   # Xanh da trời
    ((35, 205, 245), "#F5CD23"),   # Vàng sáng
    ((235, 115, 155), "#9B73EB"),  # Tím lam
    ((180, 205, 45), "#2DCDB4"),   # Ngọc bích
]

# Kích thước chuẩn hóa vùng ảnh cơ thể người (Cao x Rộng = 256 x 128, tỷ lệ 2:1)
CROP_HEIGHT = 256
CROP_WIDTH = 128
EMBEDDING_DIM = 512

# Tham số suy luận mặc định (tự động tối ưu 480 trên CPU để đạt ~30 FPS, 640 trên GPU)
DEFAULT_YOLO_CONF = 0.45
DEFAULT_YOLO_IOU = 0.50
DEFAULT_YOLO_IMGSZ = 640 if _torch.cuda.is_available() else 480

DEFAULT_REID_BACKBONE = "mobilenet_v3_large"
DEFAULT_REID_THETA = 0.65

# Tham số Truy vết DeepSORT & Làm mượt danh tính
DEFAULT_MAX_AGE = 35
DEFAULT_N_INIT = 2
DEFAULT_MAX_COSINE_DIST = 0.35
DEFAULT_LAMBDA_WEIGHT = 0.15
DEFAULT_VOTING_WINDOW = 15
MAX_TRAJECTORY_LEN = 50


def _strip_vietnamese(text: str) -> str:
    text_rep = text.replace("đ", "d").replace("Đ", "D")
    norm = unicodedata.normalize("NFD", text_rep)
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")


def _make_unique_id(full_name: str) -> str:
    ascii_str = _strip_vietnamese(full_name).strip()
    slug = re.sub(r"[^A-Za-z0-9]+", "_", ascii_str).strip("_")
    if not slug or slug.lower() == UNKNOWN_ID.lower():
        slug = "Target"
    candidate = slug
    idx = 2
    existing_lower = {k.lower() for k in MEMBERS_INFO}
    while candidate.lower() in existing_lower or candidate.lower() == UNKNOWN_ID.lower():
        candidate = f"{slug}_{idx}"
        idx += 1
    return candidate


def load_custom_profiles() -> None:
    """Tự động nạp thêm các đối tượng do người dùng đăng ký mở rộng từ custom_profiles.json."""
    if not CUSTOM_PROFILES_PATH.exists():
        return
    try:
        with open(CUSTOM_PROFILES_PATH, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if not isinstance(saved, dict):
            return
        for m_id, info in saved.items():
            if m_id == UNKNOWN_ID or m_id in MEMBERS_INFO:
                continue
            bgr = tuple(info.get("color_bgr", [95, 210, 45]))
            MEMBERS_INFO[m_id] = {
                "full_name": str(info.get("full_name", m_id)),
                "ascii_name": str(info.get("ascii_name", _strip_vietnamese(str(info.get("full_name", m_id))))),
                "mssv": str(info.get("mssv", "Mở rộng")),
                "color_bgr": (int(bgr[0]), int(bgr[1]), int(bgr[2])),
                "color_hex": str(info.get("color_hex", "#2DD25F")),
            }
            if m_id not in MEMBER_IDS:
                MEMBER_IDS.append(m_id)
    except Exception:
        pass


def save_custom_profiles() -> None:
    """Lưu danh sách các đối tượng mở rộng (ngoài 5 thành viên gốc) xuống tệp JSON."""
    CUSTOM_PROFILES_PATH.parent.mkdir(parents=True, exist_ok=True)
    custom_only = {
        m_id: {
            "full_name": info["full_name"],
            "ascii_name": info["ascii_name"],
            "mssv": info.get("mssv", "Mở rộng"),
            "color_bgr": list(info["color_bgr"]),
            "color_hex": info["color_hex"],
        }
        for m_id, info in MEMBERS_INFO.items()
        if m_id not in CORE_MEMBER_IDS
    }
    if custom_only:
        with open(CUSTOM_PROFILES_PATH, "w", encoding="utf-8") as f:
            json.dump(custom_only, f, indent=2, ensure_ascii=False)
    elif CUSTOM_PROFILES_PATH.exists():
        CUSTOM_PROFILES_PATH.unlink()


def register_custom_target(full_name: str, explicit_id: str | None = None) -> str:
    """Đăng ký thêm 1 đối tượng mới cần tìm kiếm ngay trong thời gian chạy."""
    clean_name = full_name.strip()
    if not clean_name:
        raise ValueError("Tên đối tượng không được để trống.")

    m_id = explicit_id if (explicit_id and explicit_id not in MEMBERS_INFO) else _make_unique_id(clean_name)
    palette_idx = max(0, len(MEMBER_IDS) - len(CORE_MEMBER_IDS)) % len(_EXTRA_PALETTE)
    color_bgr, color_hex = _EXTRA_PALETTE[palette_idx]

    MEMBERS_INFO[m_id] = {
        "full_name": clean_name,
        "ascii_name": _strip_vietnamese(clean_name),
        "mssv": "Mở rộng",
        "color_bgr": color_bgr,
        "color_hex": color_hex,
    }
    if m_id not in MEMBER_IDS:
        MEMBER_IDS.append(m_id)

    (GALLERY_IMG_DIR / m_id).mkdir(parents=True, exist_ok=True)
    save_custom_profiles()
    return m_id


def remove_custom_target(member_id: str) -> bool:
    """Xóa đối tượng mở rộng khỏi danh sách (5 thành viên gốc chỉ xóa mẫu Gallery, giữ khung danh sách)."""
    if member_id in CORE_MEMBER_IDS or member_id not in MEMBERS_INFO:
        return False
    MEMBERS_INFO.pop(member_id, None)
    if member_id in MEMBER_IDS:
        MEMBER_IDS.remove(member_id)
    save_custom_profiles()
    return True


def ensure_directories() -> None:
    """Đảm bảo toàn bộ các thư mục dữ liệu, trọng số và kết quả luôn tồn tại."""
    for folder in [
        RAW_VIDEOS_DIR,
        TRAIN_DIR,
        GALLERY_IMG_DIR,
        TEST_DIR,
        GALLERY_FEATURES_DIR,
        WEIGHTS_DIR,
        OUTPUTS_DIR,
        DOCS_FIGURES_DIR,
    ]:
        folder.mkdir(parents=True, exist_ok=True)
    for member_id in MEMBER_IDS:
        (TRAIN_DIR / member_id).mkdir(parents=True, exist_ok=True)
        (GALLERY_IMG_DIR / member_id).mkdir(parents=True, exist_ok=True)


def get_member_display_name(member_id: str, use_vietnamese: bool = True) -> str:
    """Lấy tên hiển thị từ mã định danh đối tượng."""
    if member_id in MEMBERS_INFO:
        key = "full_name" if use_vietnamese else "ascii_name"
        return MEMBERS_INFO[member_id][key]
    return UNKNOWN_INFO["full_name"] if use_vietnamese else UNKNOWN_INFO["ascii_name"]


def get_member_color_bgr(member_id: str) -> tuple[int, int, int]:
    """Lấy màu BGR đặc trưng của từng đối tượng (hoặc màu Đỏ cho Unknown)."""
    if member_id in MEMBERS_INFO:
        return MEMBERS_INFO[member_id]["color_bgr"]
    return UNKNOWN_INFO["color_bgr"]


# Nạp tự động các đối tượng mở rộng đã lưu (nếu có) ngay khi khởi động
load_custom_profiles()
