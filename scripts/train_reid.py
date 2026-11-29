"""
[NHIỆM VỤ 2] Script huấn luyện mạng Re-ID (MobileNetV3-Large) & xây dựng Gallery (scripts/train_reid.py).
- Áp dụng đầy đủ kỹ thuật tăng cường dữ liệu Re-ID:
  + Random Horizontal Flip, Color Jittering, Random Erasing (mô phỏng che khuất).
- Hàm mất mát kết hợp: Label-Smoothed Cross-Entropy Loss + Batch-Hard Triplet Margin Loss.
- Tự động lưu checkpoint tốt nhất (weights/reid_best.pth), xuất biểu đồ huấn luyện
  (docs/figures/training_curve.png) và trích xuất file hồ sơ mẫu (data/gallery_features/gallery_features.npz).
- Hỗ trợ cờ --build-gallery-only: Tạo ngay gallery_features.npz từ ảnh trong data/dataset/gallery/
  khi nhóm mới có ít ảnh mẫu ban đầu chưa cần huấn luyện nhiều epoch.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    CROP_HEIGHT,
    CROP_WIDTH,
    DEFAULT_REID_BACKBONE,
    DEFAULT_REID_WEIGHTS,
    DOCS_FIGURES_DIR,
    EMBEDDING_DIM,
    GALLERY_IMG_DIR,
    GALLERY_NPZ_PATH,
    MEMBER_IDS,
    TEST_DIR,
    TRAIN_DIR,
    ensure_directories,
)
from src.reid_identifier import ReIDBackboneNet, ReIDIdentifier


class PersonCropDataset(Dataset):
    """Dataset đọc ảnh cơ thể người từ thư mục phân lớp <root>/<MemberID>/*.jpg."""

    def __init__(self, root_dir: Path, class_names: list[str], transform=None) -> None:
        self.samples: list[tuple[Path, int]] = []
        self.class_names = class_names
        self.transform = transform

        for label_idx, m_id in enumerate(class_names):
            m_folder = root_dir / m_id
            if not m_folder.exists():
                continue
            for img_p in sorted(m_folder.iterdir()):
                if img_p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((img_p, label_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        raw = np.fromfile(str(img_path), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            bgr = np.zeros((CROP_HEIGHT, CROP_WIDTH, 3), dtype=np.uint8)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            tensor_img = self.transform(rgb)
        else:
            tensor_img = transforms.ToTensor()(rgb)
        return tensor_img, label


def batch_hard_triplet_loss(embeddings: torch.Tensor, labels: torch.Tensor, margin: float = 0.30) -> torch.Tensor:
    """Tính Batch-Hard Triplet Loss trên không gian khoảng cách Euclidean của vector chuẩn hóa L2."""
    dist_mat = torch.cdist(embeddings, embeddings, p=2.0)  # (B, B)
    same_id = labels.unsqueeze(1) == labels.unsqueeze(0)
    diff_id = ~same_id

    if not torch.any(diff_id):
        return torch.tensor(0.0, device=embeddings.device)

    # Hardest positive: khoảng cách lớn nhất cùng nhãn
    pos_dists = dist_mat.clone()
    pos_dists[~same_id] = -1.0
    hardest_pos, _ = pos_dists.max(dim=1)

    # Hardest negative: khoảng cách nhỏ nhất khác nhãn
    neg_dists = dist_mat.clone()
    neg_dists[~diff_id] = 1e6
    hardest_neg, _ = neg_dists.min(dim=1)

    valid = hardest_neg < 1e5
    if not torch.any(valid):
        return torch.tensor(0.0, device=embeddings.device)

    loss = torch.clamp(hardest_pos[valid] - hardest_neg[valid] + margin, min=0.0)
    return loss.mean()


@torch.no_grad()
def evaluate_rank1(model: nn.Module, val_loader: DataLoader, gal_loader: DataLoader, device: str) -> float:
    model.eval()
    gal_feats, gal_labels = [], []
    for imgs, lbls in gal_loader:
        emb = model(imgs.to(device))
        gal_feats.append(emb.cpu())
        gal_labels.append(lbls)

    val_feats, val_labels = [], []
    for imgs, lbls in val_loader:
        emb = model(imgs.to(device))
        val_feats.append(emb.cpu())
        val_labels.append(lbls)

    if not gal_feats or not val_feats:
        return 0.0

    g_mat = torch.cat(gal_feats, dim=0)     # (G, 512)
    g_lbl = torch.cat(gal_labels, dim=0)    # (G,)
    q_mat = torch.cat(val_feats, dim=0)     # (Q, 512)
    q_lbl = torch.cat(val_labels, dim=0)    # (Q,)

    sims = q_mat @ g_mat.T                  # (Q, G)
    best_idx = sims.argmax(dim=1)
    preds = g_lbl[best_idx]
    return float((preds == q_lbl).float().mean().item())


def main() -> int:
    parser = argparse.ArgumentParser(description="Huấn luyện mạng Person Re-ID (MobileNetV3-Large) & tạo cơ sở dữ liệu Gallery.")
    parser.add_argument(
        "--backbone",
        type=str,
        default=DEFAULT_REID_BACKBONE,
        choices=["mobilenet_v3_large"],
        help="Kiến trúc Backbone Re-ID (MobileNetV3-Large).",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Số vòng lặp huấn luyện.")
    parser.add_argument("--batch-size", type=int, default=16, help="Kích thước batch.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Tốc độ học khởi tạo.")
    parser.add_argument(
        "--build-gallery-only",
        action="store_true",
        help="Chỉ quét thư mục data/dataset/gallery/ để xuất gallery_features.npz ngay lập tức.",
    )
    args = parser.parse_args()

    ensure_directories()

    if args.build_gallery_only:
        identifier = ReIDIdentifier(backbone_name=args.backbone)
        summary = identifier.rebuild_gallery_from_folder(GALLERY_IMG_DIR)
        print(f"[Gallery] Đã cập nhật '{GALLERY_NPZ_PATH}': {summary}")
        return 0

    train_tf = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((CROP_HEIGHT, CROP_WIDTH)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.25, contrast=0.20, saturation=0.20, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.20), ratio=(0.3, 3.3), value="random"),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((CROP_HEIGHT, CROP_WIDTH)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    # Chỉ lọc các thành viên đã có ảnh trong thư mục train (hỗ trợ trường hợp thu thập từ từ)
    active_classes = [
        m_id for m_id in MEMBER_IDS
        if (TRAIN_DIR / m_id).exists() and any((TRAIN_DIR / m_id).iterdir())
    ]
    if len(active_classes) < 2:
        print(
            f"[Thông báo] Hiện mới có {len(active_classes)} thành viên có ảnh trong '{TRAIN_DIR}'.\n"
            f"Để huấn luyện phân biệt, cần ít nhất 2 thành viên có ảnh train.\n"
            f"Trong lúc chờ đủ dữ liệu 5 bạn, bạn vẫn có thể chạy ngay giao diện 'python main.py' "
            f"và dùng nút [Chụp Mẫu Nhanh] hoặc chạy 'python scripts/train_reid.py --build-gallery-only'!"
        )
        return 0

    train_ds = PersonCropDataset(TRAIN_DIR, active_classes, transform=train_tf)
    gal_ds = PersonCropDataset(GALLERY_IMG_DIR, active_classes, transform=eval_tf)
    test_ds = PersonCropDataset(TEST_DIR, active_classes, transform=eval_tf)

    print(
        f"[Huấn luyện Re-ID] Backbone: {args.backbone} | Số thành viên: {len(active_classes)} ({active_classes}) | "
        f"Mẫu Train: {len(train_ds)}"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ReIDBackboneNet(
        backbone_name=args.backbone,
        embedding_dim=EMBEDDING_DIM,
        num_classes=len(active_classes),
        pretrained=True,
    ).to(device)

    train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)), shuffle=True, drop_last=False)
    gal_loader = DataLoader(gal_ds, batch_size=32, shuffle=False) if len(gal_ds) > 0 else None
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False) if len(test_ds) > 0 else None

    ce_criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_rank1 = -1.0
    history_loss: list[float] = []
    history_acc: list[float] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            norm_emb, _, logits = model(imgs, return_logits=True)
            loss_ce = ce_criterion(logits, labels)
            loss_tri = batch_hard_triplet_loss(norm_emb, labels, margin=0.30)
            loss = loss_ce + loss_tri
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * imgs.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += imgs.size(0)

        scheduler.step()
        epoch_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        if gal_loader is not None and test_loader is not None:
            val_rank1 = evaluate_rank1(model, test_loader, gal_loader, device)
        else:
            val_rank1 = train_acc

        history_loss.append(epoch_loss)
        history_acc.append(val_rank1 * 100.0)
        print(
            f"  Epoch [{epoch:02d}/{args.epochs:02d}] | Loss: {epoch_loss:.4f} | "
            f"Train Acc: {train_acc * 100:5.1f}% | Rank-1 Val: {val_rank1 * 100:5.1f}%"
        )

        if val_rank1 >= best_rank1:
            best_rank1 = val_rank1
            torch.save(
                {
                    "backbone_name": args.backbone,
                    "num_classes": len(active_classes),
                    "class_names": active_classes,
                    "best_rank1": best_rank1,
                    "model_state_dict": model.state_dict(),
                },
                str(DEFAULT_REID_WEIGHTS),
            )

    # Xuất biểu đồ quá trình huấn luyện phục vụ Báo cáo Tiểu luận
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    fig, ax1 = plt.subplots(figsize=(8, 4.6), dpi=300)
    epochs_range = list(range(1, args.epochs + 1))
    ax1.plot(epochs_range, history_loss, "o-", color="#DC2626", linewidth=2, label="Hàm mất mát (CE + Triplet Loss)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="#DC2626")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.plot(epochs_range, history_acc, "s-", color="#2563EB", linewidth=2, label="Rank-1 Accuracy (%)")
    ax2.set_ylabel("Rank-1 Accuracy (%)", color="#2563EB")
    ax2.set_ylim(0, 105)

    plt.title(f"Quá trình huấn luyện mạng Re-ID ({args.backbone})")
    fig.tight_layout()
    chart_path = DOCS_FIGURES_DIR / "training_curve.png"
    plt.savefig(chart_path, dpi=300)
    plt.close(fig)

    # Tự động trích xuất lại toàn bộ Gallery bằng trọng số tốt nhất vừa lưu
    identifier = ReIDIdentifier(backbone_name=args.backbone, weights_path=DEFAULT_REID_WEIGHTS)
    summary = identifier.rebuild_gallery_from_folder(GALLERY_IMG_DIR)
    print(f"\n[Hoàn tất] Đã lưu trọng số '{DEFAULT_REID_WEIGHTS}' và biểu đồ '{chart_path}'.")
    print(f"[Gallery] Hồ sơ mẫu hiện tại: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
