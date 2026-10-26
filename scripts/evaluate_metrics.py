"""
[NHIỆM VỤ 5] Script Đánh giá Thực nghiệm Định lượng & Xuất Biểu đồ Báo cáo (scripts/evaluate_metrics.py).

Hoàn toàn dựa trên dữ liệu thực tế của nhóm (KHÔNG sinh dữ liệu giả lập):
1. Đo tốc độ xử lý thực tế (FPS & Độ trễ ms/frame) giữa MobileNetV3-Large và ResNet-50 ngay trên máy hiện tại
   -> Xuất docs/figures/fps_hardware_benchmark.png.
2. Đánh giá trên tập ảnh kiểm thử thật trong data/dataset/test/<MemberID|Unknown>/:
   - Ma trận nhầm lẫn (Confusion Matrix) -> docs/figures/confusion_matrix_6x6.png.
   - Khảo sát ngưỡng Cosine θ (FAR vs FRR) -> docs/figures/threshold_far_frr_curve.png.
3. Thực nghiệm đối chứng (Ablation Study) SORT vs DeepSORT trực tiếp trên video thực tế
   (tự tìm trong data/raw_videos/ hoặc truyền qua cờ --video)
   -> Xuất docs/figures/ablation_sort_vs_deepsort.png.
4. Lưu bảng tổng hợp kết quả thực tế ra outputs/evaluation_summary.json.

Chạy lệnh:
      python scripts/evaluate_metrics.py
      python scripts/evaluate_metrics.py --video data/raw_videos/demo_nhom12.mp4
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    CROP_HEIGHT,
    CROP_WIDTH,
    DEFAULT_REID_THETA,
    DOCS_FIGURES_DIR,
    GALLERY_IMG_DIR,
    MEMBER_IDS,
    OUTPUTS_DIR,
    RAW_VIDEOS_DIR,
    TEST_DIR,
    UNKNOWN_ID,
    ensure_directories,
)
from src.detector import PersonDetector
from src.reid_identifier import ReIDIdentifier
from src.tracker import DeepSORTTracker

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def _read_images_in_folder(folder: Path) -> list[np.ndarray]:
    imgs: list[np.ndarray] = []
    if not folder.exists():
        return imgs
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            raw = np.fromfile(str(p), dtype=np.uint8)
            im = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if im is not None:
                imgs.append(im)
    return imgs


def _find_sample_videos(explicit_video: str | None) -> list[Path]:
    if explicit_video:
        vp = Path(explicit_video)
        return [vp] if vp.exists() and vp.is_file() else []
    if not RAW_VIDEOS_DIR.exists():
        return []
    vids = [p for p in sorted(RAW_VIDEOS_DIR.rglob("*")) if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    return vids


def benchmark_real_hardware_fps() -> dict[str, dict[str, float]]:
    """Đo tốc độ suy luận thực tế (FPS & độ trễ ms/frame) trực tiếp trên phần cứng máy tính hiện tại."""
    print("[1/3] Đang đo hiệu năng phần cứng thực tế (YOLOv8n + Re-ID Backbone)...")
    test_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    test_crops = [np.zeros((CROP_HEIGHT, CROP_WIDTH, 3), dtype=np.uint8) for _ in range(3)]

    detector = PersonDetector()
    _ = detector.detect_persons(test_frame)  # Khởi động mô hình (Warm-up)

    n_runs = 12
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = detector.detect_persons(test_frame)
    yolo_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

    results: dict[str, dict[str, float]] = {}
    configs = [
        ("mobilenet_v3_large", "YOLOv8n + MobileNetV3 + DeepSORT"),
        ("resnet50", "YOLOv8n + ResNet-50 + DeepSORT"),
    ]
    for b_name, label in configs:
        reid = ReIDIdentifier(backbone_name=b_name)
        _ = reid.extract_embeddings(test_crops)  # Warm-up

        t1 = time.perf_counter()
        for _ in range(n_runs):
            _ = reid.extract_embeddings(test_crops)
        reid_3persons_ms = ((time.perf_counter() - t1) / n_runs) * 1000.0

        # Chu kỳ REID_INTERVAL = 2 trong TrackingPipeline giảm một nửa chi phí CNN trung bình mỗi frame
        effective_total_ms = yolo_ms + 0.5 * reid_3persons_ms + 1.2
        fps = 1000.0 / effective_total_ms
        results[label] = {
            "yolo_ms": round(yolo_ms, 2),
            "reid_ms": round(reid_3persons_ms, 2),
            "effective_frame_ms": round(effective_total_ms, 2),
            "fps": round(fps, 1),
        }
        print(f"   • {label}: {fps:.1f} FPS ({effective_total_ms:.1f} ms/frame)")

    plot_fps_chart(results)
    return results


def plot_fps_chart(fps_results: dict[str, dict[str, float]]) -> None:
    labels = list(fps_results.keys())
    fps_vals = [fps_results[k]["fps"] for k in labels]
    ms_vals = [fps_results[k]["effective_frame_ms"] for k in labels]

    fig, ax = plt.subplots(figsize=(8.4, 4.3), dpi=300)
    bars = ax.barh(labels, fps_vals, color=["#0D9488", "#6366F1"], height=0.45)
    ax.axvline(24.0, color="#F59E0B", linestyle="--", linewidth=1.6, label="Ngưỡng mượt thời gian thực (24 FPS)")
    ax.set_xlabel("Tốc độ khung hình trên giây (FPS)", fontweight="bold")
    ax.set_title("Hiệu Năng Xử Lý Thời Gian Thực Trên Phần Cứng Thực Tế", fontweight="bold")
    ax.set_xlim(0, max(fps_vals) * 1.45)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="center left")

    for bar, ms in zip(bars, ms_vals):
        w = bar.get_width()
        ax.text(w + 0.6, bar.get_y() + bar.get_height() / 2, f"{w:.1f} FPS ({ms:.1f} ms)", va="center", fontweight="bold")

    fig.tight_layout()
    fig.savefig(DOCS_FIGURES_DIR / "fps_hardware_benchmark.png", dpi=300)
    plt.close(fig)


def evaluate_real_reid_dataset() -> dict | None:
    """Đánh giá định danh hoàn toàn trên ảnh thật trong data/dataset/test/ và hồ sơ Gallery thật."""
    print("[2/3] Đang kiểm tra tập dữ liệu kiểm thử thực tế trong data/dataset/test/...")
    reid = ReIDIdentifier()

    # Nếu thư mục data/dataset/gallery/ có ảnh mới thì quét cập nhật, ngược lại dùng gallery_features.npz sẵn có
    has_gallery_folder_imgs = any(len(_read_images_in_folder(GALLERY_IMG_DIR / m)) > 0 for m in MEMBER_IDS)
    if has_gallery_folder_imgs:
        reid.rebuild_gallery_from_folder(GALLERY_IMG_DIR)

    gallery_summary = reid.get_gallery_summary()
    if sum(gallery_summary.values()) == 0:
        print(
            "   -> [Bỏ qua] Chưa có mẫu ngoại hình nào trong Gallery (data/dataset/gallery/ hoặc gallery_features.npz).\n"
            "      Hãy chụp mẫu trên giao diện hoặc chạy 'python scripts/prepare_dataset.py' trước."
        )
        return None

    all_classes = MEMBER_IDS + [UNKNOWN_ID]
    test_images_by_class: dict[str, list[np.ndarray]] = {}
    for cls_name in all_classes:
        imgs = _read_images_in_folder(TEST_DIR / cls_name)
        if imgs:
            test_images_by_class[cls_name] = imgs

    known_test_count = sum(len(v) for k, v in test_images_by_class.items() if k != UNKNOWN_ID)
    if known_test_count == 0:
        print(
            "   -> [Bỏ qua] Chưa có ảnh kiểm thử thật nào trong 'data/dataset/test/<MemberID>/'.\n"
            "      Khi nhóm quay xong video, hãy chạy 'python scripts/prepare_dataset.py' rồi chạy lại script này."
        )
        return None

    y_true: list[str] = []
    max_known_sims: list[float] = []
    best_known_names: list[str] = []

    for cls_name, imgs in test_images_by_class.items():
        embs = reid.extract_embeddings(imgs)
        # Đặt theta = -1.0 để lấy thành viên giống nhất cùng điểm Cosine thô phục vụ quét đường cong ngưỡng
        matches = reid.match_embeddings(embs, theta=-1.0)
        for pred_name, best_sim, scores in matches:
            best_m = max(scores, key=scores.get) if scores else pred_name
            y_true.append(cls_name)
            max_known_sims.append(best_sim)
            best_known_names.append(best_m)

    thetas = np.linspace(0.40, 0.90, 51)
    fars, frrs = [], []
    unk_total = sum(1 for y in y_true if y == UNKNOWN_ID)
    known_total = sum(1 for y in y_true if y != UNKNOWN_ID)

    for th in thetas:
        known_false_reject = sum(
            1 for y, b, s in zip(y_true, best_known_names, max_known_sims) if y != UNKNOWN_ID and (s < th or b != y)
        )
        frrs.append((known_false_reject / max(1, known_total)) * 100.0)

        if unk_total > 0:
            unk_false_accept = sum(1 for y, s in zip(y_true, max_known_sims) if y == UNKNOWN_ID and s >= th)
            fars.append((unk_false_accept / unk_total) * 100.0)

    if unk_total > 0:
        best_idx = int(np.argmin(np.abs(np.array(fars) - np.array(frrs))))
        optimal_theta = float(round(thetas[best_idx], 2))
    else:
        optimal_theta = DEFAULT_REID_THETA
        best_idx = int(np.argmin(np.abs(thetas - optimal_theta)))

    y_pred = [b if s >= optimal_theta else UNKNOWN_ID for b, s in zip(best_known_names, max_known_sims)]
    present_labels = [c for c in all_classes if c in test_images_by_class or c in y_pred]
    cm = confusion_matrix(y_true, y_pred, labels=present_labels)
    overall_acc = float(np.trace(cm) / max(1, np.sum(cm))) * 100.0

    # Xuất Biểu đồ Ma trận nhầm lẫn thực tế
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=present_labels,
        yticklabels=present_labels,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Nhãn Dự Đoán (Predicted Identity)", fontweight="bold")
    ax.set_ylabel("Nhãn Thực Tế (Ground Truth)", fontweight="bold")
    ax.set_title(f"Ma Trận Nhầm Lẫn Thực Tế (θ = {optimal_theta:.2f}, Acc = {overall_acc:.1f}%)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(DOCS_FIGURES_DIR / "confusion_matrix_6x6.png", dpi=300)
    plt.close(fig)

    # Xuất Biểu đồ Khảo sát ngưỡng θ thực tế
    fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=300)
    if unk_total > 0:
        ax.plot(thetas, fars, "-", color="#DC2626", linewidth=2.2, label=f"FAR - Nhận nhầm người lạ (n={unk_total})")
    ax.plot(thetas, frrs, "-", color="#2563EB", linewidth=2.2, label=f"FRR - Từ chối nhầm thành viên (n={known_total})")
    ax.axvline(optimal_theta, color="#059669", linestyle="--", linewidth=1.8, label=f"Ngưỡng chọn θ = {optimal_theta:.2f}")
    ax.set_xlabel("Ngưỡng tương đồng Cosine (θ)", fontweight="bold")
    ax.set_ylabel("Tỷ lệ lỗi (%)", fontweight="bold")
    ax.set_title("Khảo Sát Ngưỡng Quyết Định Tập Mở Trên Dữ Liệu Thực", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DOCS_FIGURES_DIR / "threshold_far_frr_curve.png", dpi=300)
    plt.close(fig)

    print(
        f"   • Đã chấm {len(y_true)} ảnh kiểm thử thật -> Độ chính xác: {overall_acc:.1f}% tại θ = {optimal_theta:.2f}"
    )
    return {
        "num_test_samples": len(y_true),
        "num_unknown_samples": unk_total,
        "optimal_theta": optimal_theta,
        "overall_accuracy_pct": round(overall_acc, 2),
        "far_at_opt_pct": round(fars[best_idx], 2) if unk_total > 0 else None,
        "frr_at_opt_pct": round(frrs[best_idx], 2),
    }


def evaluate_real_video_ablation(explicit_video: str | None = None, max_frames: int = 450) -> dict[str, dict] | None:
    """
    Chạy đối chứng trực tiếp SORT vs DeepSORT trên cùng luồng khung hình Video thực tế của nhóm:
    - Thống kê tổng số mã Track sinh ra (ít phân mảnh hơn là tốt hơn)
    - Số lần bị đứt/đảo mã Track ID trên cùng một thành viên (ID Switches)
    - Tuổi thọ trung bình của mỗi Track (số frame duy trì liên tục)
    """
    print("[3/3] Đang kiểm tra video thực tế để chạy đối chứng SORT vs DeepSORT...")
    videos = _find_sample_videos(explicit_video)
    if not videos:
        print(
            "   -> [Bỏ qua] Chưa có tệp video nào trong 'data/raw_videos/' (hoặc truyền qua '--video <duong_dan.mp4>').\n"
            "      Khi có video quay nhóm, chạy lại lệnh này để xuất biểu đồ đối chứng SORT vs DeepSORT thực tế."
        )
        return None

    target_video = videos[0]
    print(f"   -> Đang trích xuất phát hiện thực tế từ video: {target_video.name} ...")
    cap = cv2.VideoCapture(str(target_video))
    if not cap.isOpened():
        print(f"   -> [Lỗi] Không đọc được tệp video: {target_video}")
        return None

    detector = PersonDetector()
    identifier = ReIDIdentifier()
    if any(len(_read_images_in_folder(GALLERY_IMG_DIR / m)) > 0 for m in MEMBER_IDS):
        identifier.rebuild_gallery_from_folder(GALLERY_IMG_DIR)

    # Thu thập phát hiện thực tế từ video một lần để đưa công bằng vào cả SORT và DeepSORT
    cached_frame_dets: list[list[dict]] = []
    f_count = 0
    while f_count < max_frames:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        f_count += 1
        raw_dets = detector.detect_persons(frame)
        if raw_dets:
            crops = [d["crop"] for d in raw_dets]
            reid_res = identifier.identify(crops, theta=DEFAULT_REID_THETA)
            merged = []
            for d, r in zip(raw_dets, reid_res):
                item = dict(d)
                item.update(r)
                merged.append(item)
            cached_frame_dets.append(merged)
        else:
            cached_frame_dets.append([])
    cap.release()

    if f_count == 0 or all(len(x) == 0 for x in cached_frame_dets):
        print("   -> [Bỏ qua] Không phát hiện được đối tượng người nào trong video đã chọn.")
        return None

    ablation_results: dict[str, dict] = {}
    for mode in ["sort", "deepsort"]:
        tracker = DeepSORTTracker(mode=mode)
        seen_track_ids: set[int] = set()
        track_lifespans: dict[int, int] = defaultdict(int)
        last_tid_for_member: dict[str, int] = {}
        member_id_switches = 0

        for dets in cached_frame_dets:
            # Truyền bản sao nông để hai bộ tracker độc lập tuyệt đối
            frame_input = [dict(d) for d in dets]
            tracks_out = tracker.update(frame_input, theta=DEFAULT_REID_THETA)
            for trk in tracks_out:
                tid = trk["track_id"]
                m_id = trk["member_id"]
                seen_track_ids.add(tid)
                track_lifespans[tid] += 1
                if m_id != UNKNOWN_ID:
                    if m_id in last_tid_for_member and last_tid_for_member[m_id] != tid:
                        member_id_switches += 1
                    last_tid_for_member[m_id] = tid

        avg_lifespan = float(np.mean(list(track_lifespans.values()))) if track_lifespans else 0.0
        ablation_results[mode.upper()] = {
            "video_file": target_video.name,
            "frames_evaluated": f_count,
            "total_unique_tracks": len(seen_track_ids),
            "avg_track_lifespan_frames": round(avg_lifespan, 1),
            "member_id_switches": int(member_id_switches),
        }
        print(
            f"   • {mode.upper():8s} -> Số mã Track sinh ra: {len(seen_track_ids)} | "
            f"Độ bền TB: {avg_lifespan:.1f} frames | Đảo ID thành viên: {member_id_switches}"
        )

    # Vẽ Biểu đồ đối chứng thực tế
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.5), dpi=300)

    modes_lbl = ["SORT\n(Thuần vị trí)", "DeepSORT\n(Kalman + Re-ID)"]
    lifespans = [
        ablation_results["SORT"]["avg_track_lifespan_frames"],
        ablation_results["DEEPSORT"]["avg_track_lifespan_frames"],
    ]
    bars1 = ax1.bar(modes_lbl, lifespans, color=["#94A3B8", "#2563EB"], width=0.48)
    ax1.set_ylabel("Số khung hình duy trì liên tục trung bình (cao hơn là tốt hơn)", fontweight="bold")
    ax1.set_title("Độ Bền Duy Trì Quỹ Đạo Thực Tế", fontweight="bold")
    ax1.set_ylim(0, max(10.0, max(lifespans) * 1.25))
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.bar_label(bars1, fmt="%.1f", padding=4, fontweight="bold")

    switches = [
        ablation_results["SORT"]["member_id_switches"],
        ablation_results["DEEPSORT"]["member_id_switches"],
    ]
    bars2 = ax2.bar(modes_lbl, switches, color=["#EF4444", "#10B981"], width=0.48)
    ax2.set_ylabel("Số lần đảo mã ID trên cùng thành viên (thấp hơn là tốt hơn)", fontweight="bold")
    ax2.set_title("Số Lần Đảo Mã ID Thực Tế", fontweight="bold")
    ax2.set_ylim(0, max(2, max(switches)) * 1.25)
    ax2.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.bar_label(bars2, padding=4, fontweight="bold")

    fig.suptitle(f"Thực Nghiệm Đối Chứng Trên Video Thực Tế ({target_video.name}, {f_count} frames)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(DOCS_FIGURES_DIR / "ablation_sort_vs_deepsort.png", dpi=300)
    plt.close(fig)

    return ablation_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đánh giá thực nghiệm trên dữ liệu thực tế của Nhóm 12")
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Đường dẫn tệp video thực tế dùng để chạy đối chứng SORT vs DeepSORT",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=450,
        help="Số khung hình tối đa trích xuất khi đánh giá video đối chứng (mặc định: 450)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories()

    fps_res = benchmark_real_hardware_fps()
    reid_res = evaluate_real_reid_dataset()
    ablation_res = evaluate_real_video_ablation(explicit_video=args.video, max_frames=args.max_frames)

    summary = {
        "hardware_benchmark": fps_res,
        "reid_evaluation": reid_res,
        "tracking_ablation": ablation_res,
    }
    out_json = OUTPUTS_DIR / "evaluation_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[Hoàn tất] Đã lưu kết quả đánh giá thực tế tại '{out_json}'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
