"""
Điểm khởi chạy chính của Hệ thống Nhận diện & Truy vết 5 Thành viên Nhóm 12 (main.py).

Cách sử dụng:
1. Mở giao diện Desktop PyQt6 trực quan (mặc định):
       python main.py
2. Chạy xử lý trực tiếp trên tệp video / webcam bằng dòng lệnh (CLI):
       python main.py --cli --source data/raw_videos/demo.mp4 --save-video
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import cv2

from src.config import (
    DEFAULT_REID_BACKBONE,
    DEFAULT_REID_THETA,
    DEFAULT_YOLO_CONF,
    DEFAULT_YOLO_WEIGHTS,
    OUTPUTS_DIR,
    ensure_directories,
)
from src.pipeline import AttendanceCSVLogger, TrackingPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Nhóm 12 - Hệ thống Nhận diện & Truy vết 5 Thành viên qua Đặc điểm Hình dáng"
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Chạy chế độ dòng lệnh (không mở cửa sổ PyQt6).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Nguồn đầu vào cho chế độ --cli: '0' cho Webcam hoặc đường dẫn file .mp4.",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=DEFAULT_REID_BACKBONE,
        choices=["mobilenet_v3_large", "resnet50"],
        help="Mạng trích xuất đặc trưng hình dáng Re-ID.",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="deepsort",
        choices=["deepsort", "sort"],
        help="Thuật toán truy vết đa đối tượng.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_YOLO_CONF,
        help="Ngưỡng độ tự tin phát hiện người của YOLOv8.",
    )
    parser.add_argument(
        "--theta",
        type=float,
        default=DEFAULT_REID_THETA,
        help="Ngưỡng tương đồng Cosine phân biệt 5 thành viên và Unknown.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Lưu video kết quả vào thư mục outputs/ khi chạy --cli.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Không bật cửa sổ cv2.imshow khi xử lý ngầm video ở chế độ --cli.",
    )
    return parser.parse_args()


def run_cli_mode(args: argparse.Namespace, pipeline: TrackingPipeline) -> int:
    src: int | str = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[Lỗi] Không thể mở nguồn video: {args.source}")
        return 1

    csv_logger = AttendanceCSVLogger()
    writer = None
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    out_fps = src_fps if (src_fps and 5.0 <= src_fps <= 60.0) else 25.0

    print(f"[CLI] Đang xử lý nguồn: {args.source} | Nhấn phím 'q' để thoát...")
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        vis_frame, active_tracks, fps_val = pipeline.process_frame(frame)
        if pipeline.frame_idx % 15 == 1 and active_tracks:
            csv_logger.log_tracks(pipeline.frame_idx, active_tracks)

        if args.save_video:
            if writer is None:
                h, w = vis_frame.shape[:2]
                out_file = OUTPUTS_DIR / "cli_output_demo.mp4"
                writer = cv2.VideoWriter(str(out_file), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
                print(f"[CLI] Đang ghi video kết quả tại: {out_file}")
            writer.write(vis_frame)

        if not args.no_display:
            cv2.imshow("Nhom 12 - Person Re-ID & DeepSORT Tracking", vis_frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

        if pipeline.frame_idx % 30 == 0:
            print(f"  Frame {pipeline.frame_idx:04d} | FPS: {fps_val:5.1f} | Active tracks: {len(active_tracks)}")

    if writer is not None:
        writer.release()
    cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()
    print("[CLI] Hoàn tất xử lý!")
    return 0


def main() -> int:
    ensure_directories()
    args = parse_args()

    print("[Khởi tạo] Đang nạp mô hình YOLOv8 + Mạng Re-ID + Bộ truy vết DeepSORT...")
    pipeline = TrackingPipeline(
        yolo_weights=DEFAULT_YOLO_WEIGHTS,
        reid_backbone=args.backbone,
        conf_thres=args.conf,
        theta=args.theta,
        tracker_mode=args.tracker,
    )

    if args.cli:
        return run_cli_mode(args, pipeline)

    from src.app_ui import launch_desktop_app

    return launch_desktop_app(pipeline)


if __name__ == "__main__":
    sys.exit(main())
