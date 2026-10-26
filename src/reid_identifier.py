"""
[NHIỆM VỤ 2] Mô-đun Trích xuất đặc trưng hình dáng & Định danh Re-ID (src/reid_identifier.py).
- Hỗ trợ 2 mạng Backbone theo danh mục gợi ý của Giảng viên:
  1. MobileNetV3-Large (nhẹ, tốc độ cao trên CPU/Laptop)
  2. ResNet-50 (độ chính xác cao)
- Kiến trúc Part-based Horizontal Stripe Pooling (3 dải cơ thể: Đầu-Vai, Thân trên, Thân dưới)
  kết hợp Global Pooling + BNNeck xuất vector ngoại hình 512 chiều chuẩn hóa L2.
- Định danh tập mở (Open-set Identification) qua Cosine Similarity với ngưỡng theta
  để phân biệt 5 thành viên Nhóm 12 và nhãn 'Unknown' (Người lạ).
- Hỗ trợ Quick Gallery Enrollment (đăng ký mẫu mới tức thời không cần huấn luyện lại).
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from src.config import (
    CROP_HEIGHT,
    CROP_WIDTH,
    DEFAULT_REID_BACKBONE,
    DEFAULT_REID_THETA,
    DEFAULT_REID_WEIGHTS,
    EMBEDDING_DIM,
    GALLERY_IMG_DIR,
    GALLERY_NPZ_PATH,
    MEMBER_IDS,
    UNKNOWN_ID,
    ensure_directories,
    register_custom_target,
)

# Hằng số chuẩn hóa kênh màu chuẩn ImageNet
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class ReIDBackboneNet(nn.Module):
    """
    Mạng trích xuất đặc trưng hình dáng Person Re-ID (ResNet-50 / MobileNetV3-Large).
    Kết hợp chia dải ngang cơ thể (3-Stripe Part Pooling) + Global Max Pooling + BNNeck -> 512-dim L2.
    """

    def __init__(
        self,
        backbone_name: str = DEFAULT_REID_BACKBONE,
        embedding_dim: int = EMBEDDING_DIM,
        num_classes: int = len(MEMBER_IDS),
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.embedding_dim = embedding_dim

        if self.backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            base = models.resnet50(weights=weights)
            # Giữ độ phân giải không gian tốt hơn ở tầng layer4 cho bài toán Re-ID (stride=1)
            base.layer4[0].conv2.stride = (1, 1)
            base.layer4[0].downsample[0].stride = (1, 1)
            self.features = nn.Sequential(
                base.conv1,
                base.bn1,
                base.relu,
                base.maxpool,
                base.layer1,
                base.layer2,
                base.layer3,
                base.layer4,
            )
            feat_channels = 2048
        elif self.backbone_name in ("mobilenet_v3_large", "mobilenetv3"):
            weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            base = models.mobilenet_v3_large(weights=weights)
            self.features = base.features
            feat_channels = 960
        else:
            raise ValueError(f"Backbone '{backbone_name}' không được hỗ trợ. Chọn 'mobilenet_v3_large' hoặc 'resnet50'.")

        # Chia bản đồ đặc trưng thành 3 dải cơ thể theo chiều dọc + 1 nhánh toàn cục
        self.stripe_pool = nn.AdaptiveAvgPool2d((3, 1))
        self.global_pool = nn.AdaptiveMaxPool2d((1, 1))

        concat_dim = feat_channels * 4
        # Khởi tạo trực giao cố định seed để ngay cả khi chưa fine-tune vẫn bảo toàn khoảng cách Cosine
        rng_state = torch.random.get_rng_state()
        torch.manual_seed(42)
        self.projector = nn.Linear(concat_dim, embedding_dim, bias=False)
        nn.init.orthogonal_(self.projector.weight)
        torch.random.set_rng_state(rng_state)

        self.bn_neck = nn.BatchNorm1d(embedding_dim)
        nn.init.constant_(self.bn_neck.weight, 1.0)
        nn.init.constant_(self.bn_neck.bias, 0.0)
        self.bn_neck.bias.requires_grad_(False)

        # Đầu phân loại chỉ sử dụng trong quá trình huấn luyện (Cross-Entropy + Triplet Loss)
        self.classifier = nn.Linear(embedding_dim, max(2, num_classes), bias=False)

    def forward(self, x: torch.Tensor, return_logits: bool = False):
        feat_map = self.features(x)  # (B, C, H', W')

        # Chuẩn hóa từng dải cơ thể giúp cân bằng đóng góp giữa thân trên, thân giữa và chân
        stripes = self.stripe_pool(feat_map).squeeze(-1)  # (B, C, 3)
        stripes = F.normalize(stripes, p=2, dim=1)
        stripes_flat = stripes.permute(0, 2, 1).reshape(x.size(0), -1)  # (B, 3*C)

        glob = self.global_pool(feat_map).flatten(1)  # (B, C)
        glob = F.normalize(glob, p=2, dim=1)

        combined = torch.cat([stripes_flat, glob], dim=1)  # (B, 4*C)
        raw_feat = self.projector(combined)                # (B, 512)
        bn_feat = self.bn_neck(raw_feat)
        norm_embedding = F.normalize(bn_feat, p=2, dim=1)  # Vector chuẩn hóa L2: ||f||_2 = 1

        if return_logits:
            logits = self.classifier(bn_feat)
            return norm_embedding, raw_feat, logits
        return norm_embedding


def extract_hsv_body_descriptor(crop_bgr: np.ndarray) -> np.ndarray:
    """
    Trích xuất bổ trợ phân bố màu sắc HSV bất biến độ sáng theo 3 dải cơ thể (Đầu-Vai / Áo / Quần).
    Hỗ trợ tăng độ phân biệt tức thì khi dùng Quick Enrollment trước khi fine-tune mạng sâu.
    """
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h_img = hsv.shape[0]
    cuts = [0, h_img // 3, (2 * h_img) // 3, h_img]
    hists = []
    for i in range(3):
        part = hsv[cuts[i] : cuts[i + 1], :, :]
        # Bỏ viền ngoài 15% chiều ngang để giảm nhiễu nền lọt vào Bounding Box
        w_img = part.shape[1]
        margin = max(1, int(w_img * 0.15))
        part_center = part[:, margin : w_img - margin, :]
        hist_hs = cv2.calcHist([part_center], [0, 1], None, [12, 6], [0, 180, 0, 256]).flatten()
        hist_v = cv2.calcHist([part_center], [2], None, [8], [0, 256]).flatten()
        part_vec = np.concatenate([hist_hs, hist_v]).astype(np.float32)
        norm = np.linalg.norm(part_vec) + 1e-6
        hists.append(part_vec / norm)
    vec = np.concatenate(hists)  # 3 * (72 + 8) = 240 chiều
    return vec / (np.linalg.norm(vec) + 1e-6)


class ReIDIdentifier:
    """
    Bộ quản lý trích xuất đặc trưng ngoại hình, cơ sở dữ liệu mẫu Gallery 5 thành viên
    và định danh tập mở bằng độ tương đồng Cosine.
    """

    def __init__(
        self,
        backbone_name: str = DEFAULT_REID_BACKBONE,
        weights_path: str | Path = DEFAULT_REID_WEIGHTS,
        gallery_npz_path: str | Path = GALLERY_NPZ_PATH,
        device: str | None = None,
    ) -> None:
        ensure_directories()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone_name = backbone_name
        self.weights_path = Path(weights_path)
        self.gallery_npz_path = Path(gallery_npz_path)
        self.is_finetuned = False

        self.model = ReIDBackboneNet(
            backbone_name=self.backbone_name,
            embedding_dim=EMBEDDING_DIM,
            num_classes=len(MEMBER_IDS),
            pretrained=True,
        )
        self._load_checkpoint_if_available()
        self.model.to(self.device)
        self.model.eval()

        # Ma trận chiếu cố định 240 -> 512 để kết hợp mượt đặc trưng cấu trúc màu khi chưa fine-tune
        rng = np.random.RandomState(2026)
        q_mat, _ = np.linalg.qr(rng.randn(EMBEDDING_DIM, 240).astype(np.float32))
        self._color_proj = q_mat.astype(np.float32)  # (512, 240)

        # Từ điển lưu đa mẫu vector cho từng thành viên: {member_id: np.ndarray(M, 512)}
        self.gallery: dict[str, np.ndarray] = {}
        self.load_gallery()

    def _load_checkpoint_if_available(self) -> None:
        """Tự động nạp trọng số đã huấn luyện trên tập dữ liệu 5 thành viên nếu có."""
        if not self.weights_path.exists():
            return
        try:
            ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
            state_dict = ckpt.get("model_state_dict", ckpt)
            ckpt_backbone = ckpt.get("backbone_name", self.backbone_name)
            if ckpt_backbone != self.backbone_name:
                self.backbone_name = ckpt_backbone
                self.model = ReIDBackboneNet(
                    backbone_name=self.backbone_name,
                    embedding_dim=EMBEDDING_DIM,
                    num_classes=ckpt.get("num_classes", len(MEMBER_IDS)),
                    pretrained=False,
                )
            self.model.load_state_dict(state_dict, strict=False)
            self.is_finetuned = True
        except Exception as exc:
            print(f"[ReID] Cảnh báo không thể nạp checkpoint '{self.weights_path}': {exc}")

    @staticmethod
    def preprocess_crops(crops_bgr: list[np.ndarray]) -> torch.Tensor:
        """Chuyển danh sách ảnh BGR (256, 128, 3) sang Tensor chuẩn hóa (N, 3, 256, 128)."""
        batch = []
        for img in crops_bgr:
            if img.shape[0] != CROP_HEIGHT or img.shape[1] != CROP_WIDTH:
                img = cv2.resize(img, (CROP_WIDTH, CROP_HEIGHT), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            chw = np.transpose(rgb, (2, 0, 1))
            batch.append(chw)
        arr = np.stack(batch, axis=0)
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(arr)

    @torch.no_grad()
    def extract_embeddings(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """
        Trích xuất vector đặc trưng ngoại hình 512 chiều chuẩn hóa L2 cho danh sách ảnh cơ thể.

        Returns:
            np.ndarray kích thước (N, 512), float32, với ||f_i||_2 = 1.0.
        """
        if not crops_bgr:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

        tensor_in = self.preprocess_crops(crops_bgr).to(self.device)
        cnn_emb = self.model(tensor_in).cpu().numpy().astype(np.float32)  # (N, 512)

        if self.is_finetuned:
            # Khi đã huấn luyện chuyên sâu trên tập 5 thành viên, dùng thuần đặc trưng mạng Re-ID
            norms = np.linalg.norm(cnn_emb, axis=1, keepdims=True) + 1e-8
            return cnn_emb / norms

        # Khi chưa fine-tune (chế độ chạy ngay / Quick Enrollment), kết hợp CNN Stripe + HSV Stripe
        fused = []
        for idx, crop in enumerate(crops_bgr):
            hsv_desc = extract_hsv_body_descriptor(crop)             # (240,)
            hsv_512 = self._color_proj @ hsv_desc                    # (512,)
            hsv_512 = hsv_512 / (np.linalg.norm(hsv_512) + 1e-8)
            vec = 0.65 * cnn_emb[idx] + 0.35 * hsv_512
            vec = vec / (np.linalg.norm(vec) + 1e-8)
            fused.append(vec.astype(np.float32))
        return np.stack(fused, axis=0)

    def load_gallery(self, npz_path: str | Path | None = None) -> dict[str, int]:
        """Nạp cơ sở dữ liệu Gallery từ file .npz (hoặc tự động quét ảnh trong data/dataset/gallery/)."""
        target = Path(npz_path) if npz_path else self.gallery_npz_path
        self.gallery = {}

        if target.exists():
            data = np.load(str(target), allow_pickle=False)
            for key in data.files:
                arr = data[key].astype(np.float32)
                if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] == EMBEDDING_DIM:
                    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
                    self.gallery[key] = arr / norms
        else:
            # Nếu chưa có file .npz nhưng người dùng đã bỏ ảnh vào data/dataset/gallery/<MemberID>/
            self.rebuild_gallery_from_folder()

        return self.get_gallery_summary()

    def save_gallery(self, npz_path: str | Path | None = None) -> None:
        """Lưu cơ sở dữ liệu Gallery hiện tại xuống file .npz."""
        target = Path(npz_path) if npz_path else self.gallery_npz_path
        target.parent.mkdir(parents=True, exist_ok=True)
        non_empty = {k: v.astype(np.float32) for k, v in self.gallery.items() if v is not None and len(v) > 0}
        if non_empty:
            np.savez_compressed(str(target), **non_empty)
        elif target.exists():
            target.unlink()

    def rebuild_gallery_from_folder(self, gallery_folder: str | Path = GALLERY_IMG_DIR) -> dict[str, int]:
        """Quét toàn bộ ảnh mẫu trong data/dataset/gallery/<TargetID>/ (tự nhận thêm thư mục đối tượng mới nếu có)."""
        folder = Path(gallery_folder)
        if not folder.exists():
            return {}

        for sub in sorted(folder.iterdir()):
            if sub.is_dir() and sub.name != UNKNOWN_ID and sub.name not in MEMBER_IDS:
                has_imgs = any(p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} for p in sub.iterdir())
                if has_imgs:
                    register_custom_target(full_name=sub.name, explicit_id=sub.name)

        updated = False
        for member_id in MEMBER_IDS:
            m_dir = folder / member_id
            if not m_dir.exists():
                continue
            img_paths = sorted(
                [p for p in m_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
            )
            if not img_paths:
                continue
            crops = []
            for p in img_paths:
                # Đọc an toàn với đường dẫn tiếng Việt trên Windows
                raw_bytes = np.fromfile(str(p), dtype=np.uint8)
                img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
                if img is not None:
                    crops.append(img)
            if crops:
                embs = self.extract_embeddings(crops)
                self.gallery[member_id] = embs
                updated = True

        if updated:
            self.save_gallery()
        return self.get_gallery_summary()

    def enroll_samples(
        self,
        member_id: str,
        crops_bgr: list[np.ndarray],
        max_templates: int = 50,
        save_crops_to_disk: bool = True,
    ) -> int:
        """
        Đăng ký nhanh mẫu ngoại hình mới cho 1 thành viên (Quick Gallery Enrollment)
        mà không cần huấn luyện lại mô hình.

        Returns:
            Tổng số vector mẫu hiện có của thành viên đó sau khi cập nhật.
        """
        if member_id not in MEMBER_IDS:
            raise ValueError(f"Mã thành viên '{member_id}' không hợp lệ. Phải thuộc {MEMBER_IDS}.")
        if not crops_bgr:
            return len(self.gallery.get(member_id, []))

        new_embs = self.extract_embeddings(crops_bgr)
        if member_id in self.gallery and len(self.gallery[member_id]) > 0:
            merged = np.vstack([self.gallery[member_id], new_embs])
        else:
            merged = new_embs

        if len(merged) > max_templates:
            merged = merged[-max_templates:]

        self.gallery[member_id] = merged
        self.save_gallery()

        if save_crops_to_disk:
            out_dir = GALLERY_IMG_DIR / member_id
            out_dir.mkdir(parents=True, exist_ok=True)
            existing_count = len(list(out_dir.glob("*.jpg")))
            for i, crop in enumerate(crops_bgr):
                out_file = out_dir / f"enroll_{existing_count + i + 1:04d}.jpg"
                ok, buf = cv2.imencode(".jpg", crop)
                if ok:
                    buf.tofile(str(out_file))

        return len(self.gallery[member_id])

    def clear_gallery(self, member_id: str | None = None) -> None:
        """Xóa hồ sơ mẫu của 1 thành viên hoặc toàn bộ Gallery."""
        if member_id is None:
            self.gallery = {}
        else:
            self.gallery.pop(member_id, None)
        self.save_gallery()

    def get_gallery_summary(self) -> dict[str, int]:
        """Trả về số lượng vector mẫu hiện có của từng thành viên trong nhóm."""
        return {m_id: int(len(self.gallery[m_id])) if m_id in self.gallery else 0 for m_id in MEMBER_IDS}

    def match_embeddings(
        self,
        embeddings: np.ndarray,
        theta: float = DEFAULT_REID_THETA,
        top_k: int = 3,
        target_id: str | None = None,
    ) -> list[tuple[str, float, dict[str, float]]]:
        """
        So khớp ma trận vector ngoại hình (N, 512) với Gallery bằng Cosine Similarity.
        - Nếu target_id = None: nhận diện tất cả đối tượng đã lưu mẫu trong Gallery.
        - Nếu target_id được chỉ định: chỉ tìm kiếm duy nhất đối tượng đó trong đám đông (còn lại gán Unknown).
        """
        results: list[tuple[str, float, dict[str, float]]] = []
        if target_id is not None:
            active_members = [target_id] if (target_id in self.gallery and len(self.gallery[target_id]) > 0) else []
        else:
            active_members = [m for m in MEMBER_IDS if m in self.gallery and len(self.gallery[m]) > 0]

        if len(embeddings) == 0:
            return results

        if not active_members:
            for _ in range(len(embeddings)):
                results.append((UNKNOWN_ID, 0.0, {}))
            return results

        for emb in embeddings:
            member_scores: dict[str, float] = {}
            for m_id in active_members:
                g_mat = self.gallery[m_id]              # (M, 512)
                sims = g_mat @ emb                      # Cosine similarity do cả 2 đã chuẩn hóa L2
                k = min(top_k, len(sims))
                top_sims = np.partition(sims, -k)[-k:]  # Trung bình top-k mẫu gần nhất giúp chống nhiễu góc quay
                member_scores[m_id] = float(np.mean(top_sims))

            best_member = max(member_scores, key=member_scores.get)
            best_sim = member_scores[best_member]
            assigned_id = best_member if best_sim >= theta else UNKNOWN_ID
            results.append((assigned_id, best_sim, member_scores))

        return results

    def identify(
        self,
        crops_bgr: list[np.ndarray],
        theta: float = DEFAULT_REID_THETA,
        target_id: str | None = None,
    ) -> list[dict]:
        """
        Nhận diện danh sách ảnh cơ thể người (256, 128, 3).
        """
        embeddings = self.extract_embeddings(crops_bgr)
        matches = self.match_embeddings(embeddings, theta=theta, target_id=target_id)

        outputs: list[dict] = []
        for emb, (raw_name, sim, scores) in zip(embeddings, matches):
            outputs.append(
                {
                    "embedding": emb,
                    "raw_name": raw_name,
                    "similarity": sim,
                    "member_scores": scores,
                }
            )
        return outputs
