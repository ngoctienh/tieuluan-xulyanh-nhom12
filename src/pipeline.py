"""
Bộ điều phối Pipeline tích hợp Phát hiện + Định danh Re-ID + Truy vết DeepSORT + Vẽ đồ họa tiếng Việt (src/pipeline.py).
"""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import (
    DEFAULT_REID_BACKBONE,
    DEFAULT_REID_THETA,
    DEFAULT_YOLO_CONF,
    DEFAULT_YOLO_WEIGHTS,
    MEMBER_IDS,
    MEMBERS_INFO,
    OUTPUTS_DIR,
    UNKNOWN_ID,
    ensure_directories,
    get_member_color_bgr,
    get_member_display_name,
)
from src.detector import PersonDetector
from src.reid_identifier import ReIDIdentifier
from src.tracker import DeepSORTTracker, iou_batch


class VietnameseBadgeRenderer:
    """Bộ kết xuất nhãn tiếng Việt có bộ nhớ đệm (cache) tốc độ cao cho khung hình OpenCV."""

    def __init__(self, font_size: int = 15) -> None:
        self.font = self._load_font(font_size)
        self._cache: dict[tuple[str, tuple[int, int, int]], np.ndarray] = {}

    @staticmethod
    def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        candidates = [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/tahomabd.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
        ]
        for font_path in candidates:
            if Path(font_path).exists():
                try:
                    return ImageFont.truetype(font_path, size=size)
                except OSError:
                    continue
        return ImageFont.load_default()

    def get_badge_bgr(self, text: str, color_bgr: tuple[int, int, int]) -> np.ndarray:
        key = (text, color_bgr)
        if key in self._cache:
            return self._cache[key]

        dummy = Image.new("RGB", (10, 10))
        d_draw = ImageDraw.Draw(dummy)
        bbox = d_draw.textbbox((0, 0), text, font=self.font)
        tw = max(10, bbox[2] - bbox[0])
        th = max(10, bbox[3] - bbox[1])

        pad_x, pad_y = 8, 5
        w, h = tw + 2 * pad_x, th + 2 * pad_y
        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])

        img = Image.new("RGB", (w, h), color=color_rgb)
        draw = ImageDraw.Draw(img)
        draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, font=self.font, fill=(255, 255, 255))

        badge_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        if len(self._cache) > 512:
            self._cache.clear()
        self._cache[key] = badge_bgr
        return badge_bgr


def draw_tracks_on_frame(
    frame_bgr: np.ndarray,
    active_tracks: list[dict],
    badge_renderer: VietnameseBadgeRenderer,
    fps: float = 0.0,
    draw_trajectory: bool = True,
    tracker_mode: str = "deepsort",
    show_hud: bool = True,
) -> np.ndarray:
    """Vẽ khung Bounding Box, nhãn tên tiếng Việt, đường quỹ đạo và thông số FPS lên khung hình."""
    canvas = frame_bgr.copy()
    h_frame, w_frame = canvas.shape[:2]

    for trk in active_tracks:
        member_id = trk["member_id"]
        track_id = trk["track_id"]
        stable_name = trk["stable_name"]
        sim = trk["similarity"]
        x1, y1, x2, y2 = trk["bbox"]
        color = get_member_color_bgr(member_id)

        x1_c = max(0, min(w_frame - 1, x1))
        y1_c = max(0, min(h_frame - 1, y1))
        x2_c = max(0, min(w_frame - 1, x2))
        y2_c = max(0, min(h_frame - 1, y2))

        # 1. Vẽ đường quỹ đạo di chuyển (Trajectory) đậm dần về hiện tại
        if draw_trajectory and len(trk["trajectory"]) >= 2:
            pts = trk["trajectory"]
            num_pts = len(pts)
            for idx in range(1, num_pts):
                thickness = max(1, int(np.ceil(3.5 * (idx / num_pts))))
                cv2.line(canvas, pts[idx - 1], pts[idx], color, thickness, lineType=cv2.LINE_AA)
            cv2.circle(canvas, pts[-1], 4, color, -1, lineType=cv2.LINE_AA)

        # 2. Vẽ khung Bounding Box + Góc nhấn thẩm mỹ
        cv2.rectangle(canvas, (x1_c, y1_c), (x2_c, y2_c), color, 2)
        corner_len = min(18, max(6, (x2_c - x1_c) // 4, (y2_c - y1_c) // 6))
        for cx, cy, dx, dy in [
            (x1_c, y1_c, 1, 1),
            (x2_c, y1_c, -1, 1),
            (x1_c, y2_c, 1, -1),
            (x2_c, y2_c, -1, -1),
        ]:
            cv2.line(canvas, (cx, cy), (cx + dx * corner_len, cy), color, 4)
            cv2.line(canvas, (cx, cy), (cx, cy + dy * corner_len), color, 4)

        # 3. Nhãn hiển thị [ID] Họ tên (Điểm tương đồng)
        if member_id == UNKNOWN_ID:
            label_text = f"[ID:{track_id:02d}] Unknown ({sim:.2f})" if sim > 0 else f"[ID:{track_id:02d}] Unknown"
        else:
            # Làm tròn 1 chữ số thập phân ở key cache giúp tốc độ cực nhanh, không tạo lại ảnh liên tục
            sim_disp = round(sim, 2)
            label_text = f"[ID:{track_id:02d}] {stable_name} ({sim_disp:.2f})"

        badge = badge_renderer.get_badge_bgr(label_text, color)
        bh, bw = badge.shape[:2]
        by1 = y1_c - bh if y1_c - bh >= 0 else y1_c
        by2 = min(h_frame, by1 + bh)
        bx1 = x1_c
        bx2 = min(w_frame, bx1 + bw)

        crop_bh = by2 - by1
        crop_bw = bx2 - bx1
        if crop_bh > 0 and crop_bw > 0:
            canvas[by1:by2, bx1:bx2] = badge[:crop_bh, :crop_bw]

    # 4. Thanh HUD trạng thái góc trên bên trái (dùng cho chế độ CLI / xuất video độc lập)
    if show_hud:
        hud_text = f"FPS: {fps:4.1f} | Mode: {tracker_mode.upper()} | Active: {len(active_tracks)}"
        hud_badge = badge_renderer.get_badge_bgr(hud_text, (45, 35, 25))
        hh, hw = hud_badge.shape[:2]
        if hh < h_frame - 12 and hw < w_frame - 12:
            canvas[10 : 10 + hh, 10 : 10 + hw] = hud_badge

    return canvas


class TrackingPipeline:
    """Lớp kết nối đầu-cuối: YOLOv8 Detector -> Re-ID Identifier -> DeepSORT Tracker."""

    def __init__(
        self,
        yolo_weights: str | Path = DEFAULT_YOLO_WEIGHTS,
        reid_backbone: str = DEFAULT_REID_BACKBONE,
        conf_thres: float = DEFAULT_YOLO_CONF,
        theta: float = DEFAULT_REID_THETA,
        tracker_mode: str = "deepsort",
        reid_interval: int = 2,
    ) -> None:
        ensure_directories()
        self.detector = PersonDetector(weights_path=yolo_weights)
        self.identifier = ReIDIdentifier(backbone_name=reid_backbone)
        self.tracker = DeepSORTTracker(mode=tracker_mode)
        self.badge_renderer = VietnameseBadgeRenderer(font_size=15)

        self.conf_thres = conf_thres
        self.theta = theta
        self.reid_interval = max(1, reid_interval)
        self.draw_trajectory = True
        self.show_hud = True

        # target_member_id = None -> Nhận diện tất cả đối tượng đã lưu mẫu
        # target_member_id = "<id>" -> Chỉ tìm kiếm duy nhất đối tượng đó trong đám đông (gán ID:01, còn lại khung Đỏ ID:02+)
        self.target_member_id: str | None = None
        self._crowd_id_map: dict[int, int] = {}
        self._next_crowd_id: int = 2

        self.frame_idx = 0
        self._fps_ema = 0.0
        self.attendance_status: dict[str, dict] = {}
        self._sync_status_keys()
        self.stranger_count = 0
        self.last_raw_detections: list[dict] = []

    def _sync_status_keys(self) -> None:
        for m_id in MEMBER_IDS:
            if m_id not in self.attendance_status:
                self.attendance_status[m_id] = {
                    "present": False,
                    "last_seen": "---",
                    "similarity": 0.0,
                    "track_id": None,
                }
        for stale_id in list(self.attendance_status.keys()):
            if stale_id not in MEMBER_IDS:
                self.attendance_status.pop(stale_id, None)

    def set_target_filter(self, target_id: str | None) -> None:
        """Đặt chế độ tìm kiếm: None (tất cả mẫu trong kho) hoặc mã của 1 đối tượng mục tiêu duy nhất."""
        self.target_member_id = target_id
        self._crowd_id_map = {}
        self._next_crowd_id = 2
        for trk in self.tracker.tracks:
            trk.vote_history.clear()

    def reset_session(self) -> None:
        self.tracker.reset()
        self._crowd_id_map = {}
        self._next_crowd_id = 2
        self.frame_idx = 0
        self._fps_ema = 0.0
        self.attendance_status = {}
        self._sync_status_keys()
        self.stranger_count = 0
        self.last_raw_detections = []

    def switch_backbone(self, backbone_name: str) -> None:
        if backbone_name.lower() != self.identifier.backbone_name.lower():
            self.identifier = ReIDIdentifier(backbone_name=backbone_name)
            self.tracker.reset()

    def process_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, list[dict], float]:
        """
        Xử lý trọn vẹn 1 khung hình: Phát hiện -> Trích xuất/Định danh -> Truy vết -> Vẽ kết quả.
        Tối ưu thông minh chu kỳ trích xuất Re-ID cho các Track cô lập để tăng FPS trên CPU.
        """
        t0 = time.perf_counter()
        self.frame_idx += 1

        raw_dets = self.detector.detect_persons(frame_bgr, conf_thres=self.conf_thres)
        self.last_raw_detections = raw_dets

        # Xác định phát hiện nào cần chạy CNN Re-ID ở frame này, phát hiện nào có thể dùng cache an toàn
        confirmed_tracks = [t for t in self.tracker.tracks if t.is_confirmed() and t.time_since_update <= 1]
        need_reid_indices: list[int] = []
        dets_with_reid: list[dict] = [dict(d) for d in raw_dets]

        run_full_reid = (self.frame_idx % self.reid_interval == 1) or (len(confirmed_tracks) == 0)

        if not run_full_reid and len(raw_dets) > 0:
            det_boxes = np.array([d["bbox"] for d in raw_dets], dtype=np.float64)
            trk_boxes = np.array([t.to_xyxy() for t in confirmed_tracks], dtype=np.float64)
            ious = iou_batch(det_boxes, trk_boxes)  # (D, T)

            # Kiểm tra xem có 2 người đang đứng gần / giao cắt nhau không
            det_self_ious = iou_batch(det_boxes, det_boxes)
            np.fill_diagonal(det_self_ious, 0.0)

            for d_idx in range(len(raw_dets)):
                best_t = int(np.argmax(ious[d_idx]))
                best_iou = ious[d_idx, best_t]
                overlapping_person = np.max(det_self_ious[d_idx]) > 0.12
                matched_trk = confirmed_tracks[best_t]

                if best_iou > 0.75 and not overlapping_person and matched_trk.last_embedding is not None:
                    cached_name, cached_sim = matched_trk.get_stable_identity(theta=self.theta)
                    if self.target_member_id is not None and cached_name != self.target_member_id:
                        cached_name = UNKNOWN_ID
                    dets_with_reid[d_idx]["embedding"] = matched_trk.last_embedding
                    dets_with_reid[d_idx]["raw_name"] = cached_name
                    dets_with_reid[d_idx]["similarity"] = cached_sim
                else:
                    need_reid_indices.append(d_idx)
        else:
            need_reid_indices = list(range(len(raw_dets)))

        if need_reid_indices:
            crops_to_run = [raw_dets[i]["crop"] for i in need_reid_indices]
            reid_results = self.identifier.identify(
                crops_to_run, theta=self.theta, target_id=self.target_member_id
            )
            for idx, r_out in zip(need_reid_indices, reid_results):
                dets_with_reid[idx].update(r_out)

        raw_tracks = self.tracker.update(dets_with_reid, theta=self.theta)
        self._sync_status_keys()

        # Xử lý gán ID theo chế độ:
        # - Nếu đang ở chế độ "Chỉ tìm 1 đối tượng": mục tiêu khớp tốt nhất được gán ID:01,
        #   tất cả các đối tượng còn lại trong đám đông giữ khung Đỏ Unknown với ID cố định từ 02, 03, 04...
        active_tracks: list[dict] = []
        if self.target_member_id is not None:
            matched_candidates = [
                (i, t) for i, t in enumerate(raw_tracks) if t["member_id"] == self.target_member_id
            ]
            best_target_idx: int | None = None
            if matched_candidates:
                best_target_idx = max(matched_candidates, key=lambda pair: pair[1]["similarity"])[0]

            for i, trk in enumerate(raw_tracks):
                item = dict(trk)
                orig_tid = item["track_id"]
                if i == best_target_idx:
                    item["track_id"] = 1
                else:
                    item["member_id"] = UNKNOWN_ID
                    item["stable_name"] = get_member_display_name(UNKNOWN_ID)
                    if orig_tid not in self._crowd_id_map:
                        self._crowd_id_map[orig_tid] = self._next_crowd_id
                        self._next_crowd_id += 1
                    item["track_id"] = self._crowd_id_map[orig_tid]
                active_tracks.append(item)
        else:
            active_tracks = raw_tracks

        # Cập nhật trạng thái giám sát đối tượng thời gian thực + đếm đối tượng chưa định danh (Unknown)
        now_str = datetime.now().strftime("%H:%M:%S")
        currently_present = set()
        strangers = 0

        for trk in active_tracks:
            m_id = trk["member_id"]
            if m_id in MEMBERS_INFO:
                currently_present.add(m_id)
                self.attendance_status[m_id] = {
                    "present": True,
                    "last_seen": now_str,
                    "similarity": trk["similarity"],
                    "track_id": trk["track_id"],
                }
            else:
                strangers += 1

        for m_id in MEMBER_IDS:
            if m_id not in currently_present:
                self.attendance_status[m_id]["present"] = False
                self.attendance_status[m_id]["track_id"] = None

        self.stranger_count = strangers

        dt = max(1e-4, time.perf_counter() - t0)
        inst_fps = 1.0 / dt
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst_fps)

        vis_frame = draw_tracks_on_frame(
            frame_bgr=frame_bgr,
            active_tracks=active_tracks,
            badge_renderer=self.badge_renderer,
            fps=self._fps_ema,
            draw_trajectory=self.draw_trajectory,
            tracker_mode=self.tracker.mode,
            show_hud=self.show_hud,
        )
        return vis_frame, active_tracks, self._fps_ema


class AttendanceCSVLogger:
    """Ghi nhật ký truy vết & điểm danh ra file outputs/attendance_log.csv."""

    def __init__(self, csv_path: str | Path = OUTPUTS_DIR / "attendance_log.csv") -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with open(self.csv_path, mode="w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["Timestamp", "Frame", "Track_ID", "Member_ID", "Full_Name", "Similarity", "X1", "Y1", "X2", "Y2"]
                )

    def log_tracks(self, frame_idx: int, active_tracks: list[dict]) -> None:
        if not active_tracks:
            return
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.csv_path, mode="a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            for trk in active_tracks:
                x1, y1, x2, y2 = trk["bbox"]
                writer.writerow(
                    [
                        now_str,
                        frame_idx,
                        trk["track_id"],
                        trk["member_id"],
                        get_member_display_name(trk["member_id"]),
                        f"{trk['similarity']:.4f}",
                        x1,
                        y1,
                        x2,
                        y2,
                    ]
                )
