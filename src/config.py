"""
Cấu hình trung tâm dùng chung toàn dự án Nhóm 12 (src/config.py).
Đề tài: Nhận diện và truy vết đối tượng thông qua đặc điểm hình dáng (Phạm vi: 5 thành viên trong nhóm).
"""

from pathlib import Path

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

WEIGHTS_DIR = BASE_DIR / "weights"
DEFAULT_YOLO_WEIGHTS = WEIGHTS_DIR / "yolov8n.pt"
DEFAULT_REID_WEIGHTS = WEIGHTS_DIR / "reid_best.pth"

OUTPUTS_DIR = BASE_DIR / "outputs"
DOCS_FIGURES_DIR = BASE_DIR / "docs" / "figures"

# Danh sách 5 thành viên Nhóm 12 và màu sắc nhận diện riêng biệt (định dạng BGR cho OpenCV)
MEMBERS_INFO = {
    "Khanh": {
        "full_name": "Huỳnh Nguyên Khánh",
        "ascii_name": "Huynh Nguyen Khanh",
        "mssv": "2431540025",
        "color_bgr": (255, 140, 30),   # Xanh dương đậm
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
        "color_bgr": (0, 155, 255),    # Cam
        "color_hex": "#FF9B00",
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

MEMBER_IDS = list(MEMBERS_INFO.keys())  # ["Khanh", "Duc", "Phat", "Tien", "Nghi"]
UNKNOWN_ID = "Unknown"
UNKNOWN_INFO = {
    "full_name": "Unknown (Người lạ)",
    "ascii_name": "Unknown",
    "mssv": "---",
    "color_bgr": (45, 45, 235),        # Đỏ cảnh báo
    "color_hex": "#EB2D2D",
}

# Kích thước chuẩn hóa vùng ảnh cơ thể người (Cao x Rộng = 256 x 128, tỷ lệ 2:1)
CROP_HEIGHT = 256
CROP_WIDTH = 128
EMBEDDING_DIM = 512

# Tham số suy luận mặc định (tự động tối ưu 480 trên CPU để đạt ~25 FPS, 640 trên GPU)
import torch as _torch

DEFAULT_YOLO_CONF = 0.45
DEFAULT_YOLO_IOU = 0.50
DEFAULT_YOLO_IMGSZ = 640 if _torch.cuda.is_available() else 480

DEFAULT_REID_BACKBONE = "mobilenet_v3_large"  # Hoặc "resnet50"
DEFAULT_REID_THETA = 0.65                     # Ngưỡng Cosine phân biệt 5 thành viên và Unknown

# Tham số Truy vết DeepSORT & Làm mượt danh tính
DEFAULT_MAX_AGE = 35          # Số frame giữ dấu tối đa khi bị che khuất (~1.2 giây ở 30 FPS)
DEFAULT_N_INIT = 2            # Số frame liên tiếp để xác nhận Track mới
DEFAULT_MAX_COSINE_DIST = 0.35
DEFAULT_LAMBDA_WEIGHT = 0.15  # Trọng số kết hợp khoảng cách động học Mahalanobis (lambda) và ngoại hình (1-lambda)
DEFAULT_VOTING_WINDOW = 15    # Cửa sổ bỏ phiếu đa số giữ ổn định tên thành viên
MAX_TRAJECTORY_LEN = 50       # Số điểm lịch sử tối đa vẽ đuôi quỹ đạo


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
    """Lấy họ tên hiển thị từ mã định danh thành viên."""
    if member_id in MEMBERS_INFO:
        key = "full_name" if use_vietnamese else "ascii_name"
        return MEMBERS_INFO[member_id][key]
    return UNKNOWN_INFO["full_name"] if use_vietnamese else UNKNOWN_INFO["ascii_name"]


def get_member_color_bgr(member_id: str) -> tuple[int, int, int]:
    """Lấy màu BGR đặc trưng của từng thành viên (hoặc màu Đỏ cho Unknown)."""
    if member_id in MEMBERS_INFO:
        return MEMBERS_INFO[member_id]["color_bgr"]
    return UNKNOWN_INFO["color_bgr"]
