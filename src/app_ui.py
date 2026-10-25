"""
[NHIỆM VỤ 4] Giao diện ứng dụng Desktop PyQt6 chuyên nghiệp (src/app_ui.py).
- Khung vẽ Video tùy biến (VideoCanvasWidget) chống tràn khung trên mọi tỷ lệ màn hình / DPI Windows.
- Thanh trực quan hóa "3-Stripe Part-based Re-ID" thời gian thực ngay dưới màn hình Camera.
- Thanh chỉ số trạng thái (Metric Pills) + Đèn báo ghi hình ● REC + Chụp ảnh báo cáo 1 chạm.
- Bảng điểm danh thời gian thực 5 thành viên Nhóm 12 + Cảnh báo người lạ (Unknown).
- Tab chuyển đổi gọn gàng giữa [Cấu hình AI] và [Đăng ký mẫu nhanh Gallery].
"""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time
import cv2
import numpy as np
from PyQt6.QtCore import QRect, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.config import (
    DEFAULT_REID_BACKBONE,
    DEFAULT_REID_THETA,
    DEFAULT_YOLO_CONF,
    MEMBER_IDS,
    MEMBERS_INFO,
    OUTPUTS_DIR,
    UNKNOWN_ID,
    UNKNOWN_INFO,
    ensure_directories,
    get_member_color_bgr,
)
from src.pipeline import AttendanceCSVLogger, TrackingPipeline


DARK_STYLESHEET = """
QMainWindow, QWidget#centralRoot {
    background-color: #0F172A;
    color: #E2E8F0;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 13px;
}
QLabel, QCheckBox {
    background-color: transparent;
    color: #E2E8F0;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 13px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #64748B;
    background-color: #0F172A;
}
QCheckBox::indicator:checked {
    background-color: #2563EB;
    border: 1px solid #3B82F6;
}
QGroupBox {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 9px;
    margin-top: 10px;
    padding: 12px 10px 10px 10px;
    font-weight: bold;
    color: #93C5FD;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    background-color: #1E293B;
}
QTabWidget::pane {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 8px;
    top: -1px;
    padding: 8px;
}
QTabBar::tab {
    background-color: #0F172A;
    color: #94A3B8;
    border: 1px solid #334155;
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 7px 14px;
    margin-right: 4px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #1E293B;
    color: #60A5FA;
    border-top: 2px solid #3B82F6;
}
QTabBar::tab:hover:!selected {
    background-color: #162033;
    color: #E2E8F0;
}
QPushButton {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    padding: 7px 10px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #1D4ED8;
}
QPushButton:disabled {
    background-color: #334155;
    color: #64748B;
}
QPushButton#btnSuccess {
    background-color: #059669;
}
QPushButton#btnSuccess:hover {
    background-color: #047857;
}
QPushButton#btnDanger {
    background-color: #DC2626;
}
QPushButton#btnDanger:hover {
    background-color: #B91C1C;
}
QPushButton#btnSecondary {
    background-color: #475569;
}
QPushButton#btnSecondary:hover {
    background-color: #334155;
}
QPushButton#btnTeal {
    background-color: #0D9488;
}
QPushButton#btnTeal:hover {
    background-color: #0F766E;
}
QComboBox {
    background-color: #0F172A;
    border: 1px solid #475569;
    border-radius: 5px;
    padding: 5px 8px;
    color: #F8FAFC;
}
QComboBox QAbstractItemView {
    background-color: #0F172A;
    color: #F8FAFC;
    selection-background-color: #2563EB;
    border: 1px solid #475569;
}
QSlider::groove:horizontal {
    border: 1px solid #334155;
    height: 6px;
    background: #0F172A;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #3B82F6;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #F8FAFC;
    border: 2px solid #2563EB;
    width: 14px;
    margin: -5px 0;
    border-radius: 8px;
}
QTableWidget {
    background-color: #0F172A;
    border: 1px solid #334155;
    border-radius: 6px;
    gridline-color: #1E293B;
    color: #F1F5F9;
}
QHeaderView::section {
    background-color: #1E3A8A;
    color: #FFFFFF;
    font-weight: bold;
    padding: 6px 4px;
    border: none;
}
QProgressBar {
    background-color: #0F172A;
    border: 1px solid #334155;
    border-radius: 5px;
    text-align: center;
    color: #F8FAFC;
    font-weight: 600;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #10B981;
    border-radius: 4px;
}
"""


def _build_stripe_thumb_bgr(frame_bgr: np.ndarray, bbox: tuple[int, int, int, int], color_bgr: tuple[int, int, int]) -> np.ndarray:
    """Cắt vùng đối tượng chuẩn tỷ lệ 1:2 (48x96) và vẽ 2 vạch chia 3 dải cơ thể (3-Stripe Re-ID)."""
    h_f, w_f = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1_c = max(0, min(w_f - 1, x1))
    y1_c = max(0, min(h_f - 1, y1))
    x2_c = max(x1_c + 1, min(w_f, x2))
    y2_c = max(y1_c + 1, min(h_f, y2))

    crop = frame_bgr[y1_c:y2_c, x1_c:x2_c]
    thumb_w, thumb_h = 46, 92
    if crop.size == 0:
        thumb = np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8)
    else:
        thumb = cv2.resize(crop, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)

    # Vẽ 2 đường kẻ nét đứt chia 3 dải ngang cơ thể: Đầu-Vai (1/3) | Thân-Áo (2/3) | Quần-Chân
    # Kèm bóng tối 1px để nổi bật rõ trên cả áo trắng lẫn áo tối màu
    for y_div in (thumb_h // 3, (2 * thumb_h) // 3):
        for x_seg in range(2, thumb_w - 2, 6):
            x_end = min(thumb_w - 2, x_seg + 3)
            cv2.line(thumb, (x_seg, y_div + 1), (x_end, y_div + 1), (15, 23, 42), 1)
            cv2.line(thumb, (x_seg, y_div), (x_end, y_div), (35, 225, 255), 1)

    # Viền màu theo định danh thành viên
    cv2.rectangle(thumb, (0, 0), (thumb_w - 1, thumb_h - 1), color_bgr, 2)
    return thumb


class VideoCanvasWidget(QWidget):
    """Khung vẽ Video giữ chuẩn tỷ lệ khung hình, tuyệt đối không làm phình hay tràn bố cục."""

    def __init__(self) -> None:
        super().__init__()
        self._qimage: QImage | None = None
        self.last_frame_bgr: np.ndarray | None = None
        self.setMinimumSize(620, 380)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_frame(self, vis_bgr: np.ndarray) -> None:
        self.last_frame_bgr = vis_bgr
        rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        # Tạo bản sao bộ nhớ an toàn cho luồng GUI
        self._qimage = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self.update()

    def clear_frame(self) -> None:
        self._qimage = None
        self.last_frame_bgr = None
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        outer = self.rect().adjusted(1, 1, -1, -1)
        painter.setBrush(QColor("#020617"))
        painter.setPen(QPen(QColor("#334155"), 2))
        painter.drawRoundedRect(outer, 10, 10)

        inner = outer.adjusted(6, 6, -6, -6)
        if self._qimage is None or self._qimage.isNull():
            painter.setPen(QColor("#94A3B8"))
            title_font = QFont("Segoe UI", 13, QFont.Weight.Bold)
            painter.setFont(title_font)
            title_rect = QRect(inner.x(), inner.center().y() - 52, inner.width(), 30)
            painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, "CHƯA MỞ NGUỒN CAMERA / VIDEO")

            sub_font = QFont("Segoe UI", 10)
            painter.setFont(sub_font)
            painter.setPen(QColor("#64748B"))
            hint_rect = QRect(inner.x() + 24, inner.center().y() - 14, inner.width() - 48, 70)
            painter.drawText(
                hint_rect,
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                "• Nhấn [🎥 Mở Webcam] hoặc [📂 Chọn File Video] ở cột bên phải để bắt đầu.\n"
                "• Mở tab [👤 4. Đăng Ký Mẫu] để chụp nhanh 12 mẫu hoặc nạp ảnh thành viên trong 5 giây.",
            )
            painter.end()
            return

        iw, ih = self._qimage.width(), self._qimage.height()
        scale = min(inner.width() / max(1, iw), inner.height() / max(1, ih))
        tw = max(1, int(round(iw * scale)))
        th = max(1, int(round(ih * scale)))
        tx = inner.x() + (inner.width() - tw) // 2
        ty = inner.y() + (inner.height() - th) // 2

        painter.drawImage(QRect(tx, ty, tw, th), self._qimage)
        painter.end()


class PersonStripeCard(QFrame):
    """Thẻ con hiển thị ảnh cắt 3-Stripe + ID + Điểm Cosine của 1 đối tượng đang được truy vết."""

    def __init__(self) -> None:
        super().__init__()
        self.setStyleSheet(
            "QFrame { background-color: #0F172A; border: 1px solid #334155; border-radius: 7px; }"
        )
        self.setFixedHeight(98)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 8, 4)
        lay.setSpacing(8)

        self.lbl_thumb = QLabel()
        self.lbl_thumb.setFixedSize(46, 88)
        self.lbl_thumb.setStyleSheet("border: none; background: transparent;")
        lay.addWidget(self.lbl_thumb)

        info_lay = QVBoxLayout()
        info_lay.setContentsMargins(0, 2, 0, 2)
        info_lay.setSpacing(3)

        self.lbl_name = QLabel("[ID:01] ---")
        self.lbl_name.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        self.lbl_name.setStyleSheet("border: none;")
        info_lay.addWidget(self.lbl_name)

        self.lbl_stripes_tag = QLabel("3-Stripe: Đầu | Áo | Quần")
        self.lbl_stripes_tag.setStyleSheet("border: none; color: #64748B; font-size: 10px;")
        info_lay.addWidget(self.lbl_stripes_tag)

        self.lbl_sim = QLabel("Cosine: 0.00")
        self.lbl_sim.setStyleSheet("border: none; color: #CBD5E1; font-size: 11px;")
        info_lay.addWidget(self.lbl_sim)

        self.bar_sim = QProgressBar()
        self.bar_sim.setRange(0, 100)
        self.bar_sim.setValue(0)
        self.bar_sim.setTextVisible(False)
        self.bar_sim.setFixedHeight(7)
        info_lay.addWidget(self.bar_sim)

        lay.addLayout(info_lay, stretch=1)

    def update_card(self, card_data: dict, theta: float) -> None:
        thumb_bgr = card_data["thumb_bgr"]
        rgb = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        q_img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self.lbl_thumb.setPixmap(QPixmap.fromImage(q_img).scaled(46, 88, Qt.AspectRatioMode.IgnoreAspectRatio))

        color_hex = card_data["color_hex"]
        tid = card_data["track_id"]
        short_name = card_data["short_name"]
        sim = card_data["similarity"]
        is_known = card_data["member_id"] != UNKNOWN_ID

        self.lbl_name.setText(f"[ID:{tid:02d}] {short_name}")
        self.lbl_name.setStyleSheet(f"border: none; color: {color_hex}; font-weight: bold;")
        self.lbl_sim.setText(f"Cosine: {sim:.2f} (θ={theta:.2f})")

        pct = max(0, min(100, int(round(sim * 100))))
        self.bar_sim.setValue(pct)
        chunk_color = color_hex if is_known else "#EF4444"
        self.bar_sim.setStyleSheet(
            f"QProgressBar {{ background-color: #1E293B; border: none; border-radius: 3px; }}"
            f"QProgressBar::chunk {{ background-color: {chunk_color}; border-radius: 3px; }}"
        )


class VideoStreamWorker(QThread):
    """Luồng xử lý video & AI độc lập tránh làm nghẽn giao diện chính."""

    frame_ready = pyqtSignal(np.ndarray, list, dict, int, float, int, bool)
    enroll_progress = pyqtSignal(int, int)
    enroll_finished = pyqtSignal(str, int)
    stream_error = pyqtSignal(str)
    stream_ended = pyqtSignal()

    def __init__(self, pipeline: TrackingPipeline) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.source: int | str = 0
        self._running = False
        self._paused = False
        self.record_output = False

        # Trạng thái thu thập mẫu nhanh (Quick Enrollment)
        self._enroll_member_id: str | None = None
        self._enroll_target_count = 12
        self._enroll_buffer: list[np.ndarray] = []
        self._enroll_frame_gap = 0

    def configure_source(self, source: int | str, record_output: bool = False) -> None:
        self.source = source
        self.record_output = record_output

    def start_quick_enroll(self, member_id: str, num_samples: int = 12) -> None:
        self._enroll_buffer = []
        self._enroll_target_count = num_samples
        self._enroll_frame_gap = 0
        self._enroll_member_id = member_id

    def toggle_pause(self) -> bool:
        self._paused = not self._paused
        return self._paused

    def stop_stream(self) -> None:
        self._running = False
        self._paused = False
        self.wait(3000)

    def run(self) -> None:
        ensure_directories()
        if isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.source)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        else:
            cap = cv2.VideoCapture(str(self.source))

        if not cap.isOpened():
            self.stream_error.emit(f"Không thể mở nguồn video/camera: {self.source}")
            return

        self.pipeline.reset_session()
        csv_logger = AttendanceCSVLogger()
        video_writer = None

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        out_fps = src_fps if (src_fps and 5.0 <= src_fps <= 60.0) else 25.0

        self._running = True
        self._paused = False

        while self._running:
            if self._paused:
                time.sleep(0.05)
                continue

            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None:
                break

            vis_frame, active_tracks, fps_val = self.pipeline.process_frame(frame_bgr)

            # Trích xuất tối đa 4 thẻ trực quan 3-Stripe cho thanh hiển thị phía dưới Camera
            crop_cards: list[dict] = []
            for trk in active_tracks[:4]:
                m_id = trk["member_id"]
                c_bgr = get_member_color_bgr(m_id)
                c_hex = MEMBERS_INFO[m_id]["color_hex"] if m_id in MEMBERS_INFO else UNKNOWN_INFO["color_hex"]
                short_name = MEMBERS_INFO[m_id]["full_name"] if m_id in MEMBERS_INFO else UNKNOWN_INFO["full_name"]
                thumb_bgr = _build_stripe_thumb_bgr(frame_bgr, trk["bbox"], c_bgr)
                crop_cards.append(
                    {
                        "track_id": trk["track_id"],
                        "member_id": m_id,
                        "short_name": short_name,
                        "similarity": trk["similarity"],
                        "color_hex": c_hex,
                        "thumb_bgr": thumb_bgr,
                    }
                )

            # Xử lý thu thập mẫu nhanh nếu đang bật Quick Enrollment
            if self._enroll_member_id is not None:
                self._enroll_frame_gap += 1
                raw_dets = self.pipeline.last_raw_detections
                if self._enroll_frame_gap >= 3 and len(raw_dets) > 0:
                    self._enroll_frame_gap = 0
                    largest_det = max(
                        raw_dets,
                        key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]),
                    )
                    self._enroll_buffer.append(largest_det["crop"].copy())
                    cur_n = len(self._enroll_buffer)
                    self.enroll_progress.emit(cur_n, self._enroll_target_count)

                    if cur_n >= self._enroll_target_count:
                        m_id = self._enroll_member_id
                        total_saved = self.pipeline.identifier.enroll_samples(
                            member_id=m_id,
                            crops_bgr=self._enroll_buffer,
                        )
                        self._enroll_member_id = None
                        self._enroll_buffer = []
                        self.enroll_finished.emit(m_id, total_saved)

            # Ghi nhật ký định kỳ mỗi 15 frame (~0.5 giây)
            if self.pipeline.frame_idx % 15 == 1 and active_tracks:
                csv_logger.log_tracks(self.pipeline.frame_idx, active_tracks)

            # Hỗ trợ bật/tắt Ghi xuất Video ngay cả khi đang chạy trực tiếp
            is_recording_now = False
            if self.record_output:
                if video_writer is None:
                    h_v, w_v = vis_frame.shape[:2]
                    ts_name = datetime.now().strftime("demo_%Y%m%d_%H%M%S.mp4")
                    out_path = OUTPUTS_DIR / ts_name
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (w_v, h_v))
                video_writer.write(vis_frame)
                is_recording_now = True
            elif video_writer is not None:
                video_writer.release()
                video_writer = None

            status_snapshot = {k: dict(v) for k, v in self.pipeline.attendance_status.items()}
            self.frame_ready.emit(
                vis_frame,
                crop_cards,
                status_snapshot,
                self.pipeline.stranger_count,
                fps_val,
                len(active_tracks),
                is_recording_now,
            )

        if video_writer is not None:
            video_writer.release()
        cap.release()
        self.stream_ended.emit()


def _make_metric_pill(text: str, bg_hex: str, fg_hex: str = "#F8FAFC") -> QLabel:
    lbl = QLabel(text)
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lbl.setStyleSheet(
        f"background-color: {bg_hex}; color: {fg_hex}; font-weight: bold; "
        f"font-size: 12px; padding: 5px 10px; border-radius: 6px;"
    )
    return lbl


class MainMonitorWindow(QMainWindow):
    """Cửa sổ chính của Hệ thống Nhận diện & Truy vết 5 Thành viên Nhóm 12."""

    def __init__(self, pipeline: TrackingPipeline) -> None:
        super().__init__()
        self.pipeline = pipeline
        # Tắt hộp HUD đen đè lên góc trái video vì giao diện đã có thanh Metric Pills sắc nét ở trên
        self.pipeline.show_hud = False
        self.worker = VideoStreamWorker(self.pipeline)

        self.setWindowTitle(
            "Nhóm 12 — Hệ thống Nhận diện & Truy vết 5 Thành viên qua Đặc điểm Hình dáng (YOLOv8 + Re-ID + DeepSORT)"
        )
        self.resize(1260, 740)
        self.setStyleSheet(DARK_STYLESHEET)

        self._build_ui()
        self._connect_signals()
        self._refresh_attendance_table()

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("centralRoot")
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(12)

        # ==================== CỘT TRÁI: MÀN HÌNH CAMERA + THANH 3-STRIPE ====================
        left_panel = QVBoxLayout()
        left_panel.setSpacing(8)

        # 1. Thanh chỉ số Metric Pills & Cảnh báo an ninh (không bao giờ bị tràn chữ)
        header_frame = QFrame()
        header_frame.setStyleSheet(
            "QFrame { background-color: #1E293B; border: 1px solid #334155; border-radius: 8px; }"
        )
        header_layout = QHBoxLayout(header_frame)
        header_layout.setContentsMargins(10, 6, 10, 6)
        header_layout.setSpacing(8)

        self.pill_fps = _make_metric_pill("⚡ FPS: 0.0", "#0F766E", "#CCFBF1")
        self.pill_tracker = _make_metric_pill("🎯 DeepSORT", "#1E40AF", "#DBEAFE")
        self.pill_reid = _make_metric_pill("🧠 MobileNetV3 (3-Stripe)", "#4338CA", "#E0E7FF")
        self.pill_active = _make_metric_pill("👥 Trong khung: 0", "#334155", "#F1F5F9")
        self.pill_rec = _make_metric_pill("● ĐANG GHI VIDEO", "#DC2626", "#FFFFFF")
        self.pill_rec.setVisible(False)

        header_layout.addWidget(self.pill_fps)
        header_layout.addWidget(self.pill_tracker)
        header_layout.addWidget(self.pill_reid)
        header_layout.addWidget(self.pill_active)
        header_layout.addWidget(self.pill_rec)
        header_layout.addStretch()

        self.lbl_alert_banner = QLabel("✓ AN NINH BÌNH THƯỜNG")
        self.lbl_alert_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_alert_banner.setMinimumWidth(220)
        self.lbl_alert_banner.setStyleSheet(
            "background-color: #065F46; color: #ECFDF5; font-weight: bold; font-size: 12px; "
            "padding: 5px 12px; border-radius: 6px; border: none;"
        )
        header_layout.addWidget(self.lbl_alert_banner)
        left_panel.addWidget(header_frame)

        # 2. Khung vẽ Video chống tràn bố cục
        self.video_canvas = VideoCanvasWidget()
        left_panel.addWidget(self.video_canvas, stretch=1)

        # 3. Thanh trực quan hóa "Live 3-Stripe Part-based Re-ID" ngay dưới Camera
        stripe_panel = QFrame()
        stripe_panel.setStyleSheet(
            "QFrame { background-color: #1E293B; border: 1px solid #334155; border-radius: 8px; }"
        )
        stripe_panel.setFixedHeight(132)
        stripe_vbox = QVBoxLayout(stripe_panel)
        stripe_vbox.setContentsMargins(10, 6, 10, 6)
        stripe_vbox.setSpacing(4)

        stripe_title_row = QHBoxLayout()
        lbl_stripe_title = QLabel(
            "🔍 Đặc Trưng Hình Dáng Trực Tiếp — Chia 3 Dải Cơ Thể (Đầu-Vai | Thân-Áo | Quần-Chân)"
        )
        lbl_stripe_title.setStyleSheet("color: #93C5FD; font-weight: bold; font-size: 12px; border: none;")
        stripe_title_row.addWidget(lbl_stripe_title)
        stripe_title_row.addStretch()

        self.lbl_snapshot_toast = QLabel("")
        self.lbl_snapshot_toast.setStyleSheet("color: #34D399; font-weight: bold; font-size: 12px; border: none;")
        stripe_title_row.addWidget(self.lbl_snapshot_toast)
        stripe_vbox.addLayout(stripe_title_row)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(8)
        self.lbl_empty_stripes = QLabel(
            "Chưa có đối tượng trong khung hình — Hãy đứng lùi xa camera 1.5 – 2.5m để thấy rõ cả 3 dải cơ thể & đường quỹ đạo bước chân."
        )
        self.lbl_empty_stripes.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_empty_stripes.setStyleSheet(
            "color: #64748B; font-style: italic; font-size: 12px; border: 1px dashed #334155; "
            "border-radius: 6px; background-color: #0F172A; padding: 12px;"
        )
        cards_row.addWidget(self.lbl_empty_stripes, stretch=1)

        self.stripe_cards: list[PersonStripeCard] = []
        for _ in range(4):
            card = PersonStripeCard()
            card.setVisible(False)
            cards_row.addWidget(card, stretch=1)
            self.stripe_cards.append(card)

        stripe_vbox.addLayout(cards_row, stretch=1)
        left_panel.addWidget(stripe_panel)

        root_layout.addLayout(left_panel, stretch=7)

        # ==================== CỘT PHẢI: ĐIỀU KHIỂN, BẢNG ĐIỂM DANH & TAB ====================
        right_container = QWidget()
        right_container.setMinimumWidth(455)
        right_container.setMaximumWidth(500)
        right_panel = QVBoxLayout(right_container)
        right_panel.setContentsMargins(0, 0, 0, 0)
        right_panel.setSpacing(10)

        # 1. Nhóm Điều khiển Nguồn Video & Xuất Minh Chứng
        grp_source = QGroupBox("1. Nguồn Camera / Video && Xuất Báo Cáo")
        src_layout = QGridLayout(grp_source)
        src_layout.setHorizontalSpacing(8)
        src_layout.setVerticalSpacing(8)

        self.btn_webcam = QPushButton("🎥 Mở Webcam")
        self.btn_open_video = QPushButton("📂 Chọn Video (.mp4)")
        self.btn_pause = QPushButton("⏸ Tạm dừng")
        self.btn_pause.setObjectName("btnSecondary")
        self.btn_pause.setEnabled(False)

        self.btn_stop = QPushButton("⏹ Dừng luồng")
        self.btn_stop.setObjectName("btnDanger")
        self.btn_stop.setEnabled(False)

        self.btn_snapshot = QPushButton("📸 Chụp Ảnh Báo Cáo")
        self.btn_snapshot.setObjectName("btnTeal")
        self.btn_open_outputs = QPushButton("📁 Mở Thư Mục outputs")
        self.btn_open_outputs.setObjectName("btnSecondary")

        self.chk_trajectory = QCheckBox("Vẽ quỹ đạo bước chân")
        self.chk_trajectory.setChecked(True)
        self.chk_record = QCheckBox("Ghi xuất Video (.mp4)")

        src_layout.addWidget(self.btn_webcam, 0, 0)
        src_layout.addWidget(self.btn_open_video, 0, 1)
        src_layout.addWidget(self.btn_pause, 1, 0)
        src_layout.addWidget(self.btn_stop, 1, 1)
        src_layout.addWidget(self.btn_snapshot, 2, 0)
        src_layout.addWidget(self.btn_open_outputs, 2, 1)
        src_layout.addWidget(self.chk_trajectory, 3, 0)
        src_layout.addWidget(self.chk_record, 3, 1)
        right_panel.addWidget(grp_source)

        # 2. Nhóm Bảng Điểm danh 5 Thành viên Nhóm 12 (giữ cuộn mượt mà)
        grp_att = QGroupBox("2. Điểm Danh 5 Thành Viên Nhóm 12")
        att_layout = QVBoxLayout(grp_att)
        att_layout.setContentsMargins(8, 10, 8, 8)

        self.tbl_members = QTableWidget(len(MEMBER_IDS), 5)
        self.tbl_members.setHorizontalHeaderLabels(["Họ và tên", "Trạng thái", "ID", "Cosine", "Mẫu"])
        self.tbl_members.setWordWrap(False)
        self.tbl_members.verticalHeader().setVisible(False)
        self.tbl_members.verticalHeader().setDefaultSectionSize(33)
        self.tbl_members.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_members.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tbl_members.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        header = self.tbl_members.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 5):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        att_layout.addWidget(self.tbl_members)
        right_panel.addWidget(grp_att, stretch=1)

        # 3 & 4. Gom Cấu hình AI và Đăng ký Mẫu vào QTabWidget gọn thoáng
        self.tabs_control = QTabWidget()

        # --- Tab 1: Cấu hình AI & Ngưỡng ---
        tab_cfg = QWidget()
        cfg_layout = QGridLayout(tab_cfg)
        cfg_layout.setHorizontalSpacing(10)
        cfg_layout.setVerticalSpacing(10)

        cfg_layout.addWidget(QLabel("Mạng Re-ID:"), 0, 0)
        self.cmb_backbone = QComboBox()
        self.cmb_backbone.addItem("MobileNetV3-Large (Nhanh ~30 FPS)", "mobilenet_v3_large")
        self.cmb_backbone.addItem("ResNet-50 (Đặc trưng sâu)", "resnet50")
        cfg_layout.addWidget(self.cmb_backbone, 0, 1)

        cfg_layout.addWidget(QLabel("Thuật toán Truy vết:"), 1, 0)
        self.cmb_tracker = QComboBox()
        self.cmb_tracker.addItem("DeepSORT (Kalman + Ngoại hình Re-ID)", "deepsort")
        self.cmb_tracker.addItem("SORT cơ sở (Chỉ dùng vị trí - Đối chứng)", "sort")
        cfg_layout.addWidget(self.cmb_tracker, 1, 1)

        self.lbl_theta = QLabel(f"Ngưỡng Cosine (θ = {self.pipeline.theta:.2f}):")
        self.sld_theta = QSlider(Qt.Orientation.Horizontal)
        self.sld_theta.setRange(35, 90)
        self.sld_theta.setValue(int(round(self.pipeline.theta * 100)))
        cfg_layout.addWidget(self.lbl_theta, 2, 0)
        cfg_layout.addWidget(self.sld_theta, 2, 1)

        self.lbl_conf = QLabel(f"Ngưỡng YOLO (conf = {self.pipeline.conf_thres:.2f}):")
        self.sld_conf = QSlider(Qt.Orientation.Horizontal)
        self.sld_conf.setRange(25, 85)
        self.sld_conf.setValue(int(round(self.pipeline.conf_thres * 100)))
        cfg_layout.addWidget(self.lbl_conf, 3, 0)
        cfg_layout.addWidget(self.sld_conf, 3, 1)

        self.tabs_control.addTab(tab_cfg, "⚙ 3. Cấu Hình AI")

        # --- Tab 2: Đăng ký nhanh Hồ sơ Mẫu (Quick Gallery Enrollment) ---
        tab_enr = QWidget()
        enr_layout = QGridLayout(tab_enr)
        enr_layout.setHorizontalSpacing(8)
        enr_layout.setVerticalSpacing(9)

        enr_layout.addWidget(QLabel("Thành viên:"), 0, 0)
        self.cmb_enroll_member = QComboBox()
        for m_id in MEMBER_IDS:
            info = MEMBERS_INFO[m_id]
            self.cmb_enroll_member.addItem(f"{info['full_name']} ({info['mssv']})", m_id)
        enr_layout.addWidget(self.cmb_enroll_member, 0, 1)

        self.btn_quick_capture = QPushButton("📸 Chụp 12 Mẫu Camera")
        self.btn_quick_capture.setObjectName("btnSuccess")
        self.btn_import_photos = QPushButton("🖼 Nạp Ảnh Từ Máy")
        enr_layout.addWidget(self.btn_quick_capture, 1, 0)
        enr_layout.addWidget(self.btn_import_photos, 1, 1)

        self.prg_enroll = QProgressBar()
        self.prg_enroll.setRange(0, 12)
        self.prg_enroll.setValue(0)
        self.prg_enroll.setFormat("Tiến độ thu thập mẫu: %v / %m")
        enr_layout.addWidget(self.prg_enroll, 2, 0, 1, 2)

        self.btn_rebuild_gallery = QPushButton("🔄 Quét dataset/gallery")
        self.btn_rebuild_gallery.setObjectName("btnSecondary")
        self.btn_clear_member = QPushButton("🗑 Xóa mẫu người chọn")
        self.btn_clear_member.setObjectName("btnDanger")
        enr_layout.addWidget(self.btn_rebuild_gallery, 3, 0)
        enr_layout.addWidget(self.btn_clear_member, 3, 1)

        self.tabs_control.addTab(tab_enr, "👤 4. Đăng Ký Mẫu")

        right_panel.addWidget(self.tabs_control)
        root_layout.addWidget(right_container, stretch=0)

    def _connect_signals(self) -> None:
        self.btn_webcam.clicked.connect(self._on_start_webcam)
        self.btn_open_video.clicked.connect(self._on_open_video_file)
        self.btn_pause.clicked.connect(self._on_toggle_pause)
        self.btn_stop.clicked.connect(self._on_stop_stream)
        self.btn_snapshot.clicked.connect(self._on_take_snapshot)
        self.btn_open_outputs.clicked.connect(self._on_open_outputs_dir)

        self.chk_trajectory.toggled.connect(self._on_toggle_trajectory)
        self.chk_record.toggled.connect(self._on_toggle_record)
        self.sld_theta.valueChanged.connect(self._on_theta_changed)
        self.sld_conf.valueChanged.connect(self._on_conf_changed)
        self.cmb_tracker.currentIndexChanged.connect(self._on_tracker_changed)
        self.cmb_backbone.currentIndexChanged.connect(self._on_backbone_changed)

        self.btn_quick_capture.clicked.connect(self._on_quick_capture)
        self.btn_import_photos.clicked.connect(self._on_import_photos)
        self.btn_rebuild_gallery.clicked.connect(self._on_rebuild_gallery)
        self.btn_clear_member.clicked.connect(self._on_clear_member_gallery)

        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.enroll_progress.connect(self._on_enroll_progress)
        self.worker.enroll_finished.connect(self._on_enroll_finished)
        self.worker.stream_error.connect(self._on_stream_error)
        self.worker.stream_ended.connect(self._on_stream_ended)

    def _start_source(self, source: int | str) -> None:
        if self.worker.isRunning():
            self.worker.stop_stream()
        self.worker.configure_source(source=source, record_output=self.chk_record.isChecked())
        self.btn_pause.setText("⏸ Tạm dừng")
        self.btn_pause.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self.lbl_snapshot_toast.setText("")
        self.worker.start()

    def _on_start_webcam(self) -> None:
        self._start_source(0)

    def _on_open_video_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn tệp Video kiểm thử",
            str(Path.cwd()),
            "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)",
        )
        if file_path:
            self._start_source(file_path)

    def _on_toggle_pause(self) -> None:
        is_paused = self.worker.toggle_pause()
        self.btn_pause.setText("▶ Tiếp tục" if is_paused else "⏸ Tạm dừng")

    def _on_stop_stream(self) -> None:
        if self.worker.isRunning():
            self.worker.stop_stream()
        self.video_canvas.clear_frame()
        self._update_stripe_strip([])
        self._on_stream_ended()

    def _on_take_snapshot(self) -> None:
        if self.video_canvas.last_frame_bgr is None:
            QMessageBox.information(
                self,
                "Chưa có hình ảnh",
                "Hãy mở Webcam hoặc File Video trước khi chụp ảnh minh chứng báo cáo!",
            )
            return
        ensure_directories()
        ts_name = datetime.now().strftime("snapshot_%Y%m%d_%H%M%S.png")
        out_path = OUTPUTS_DIR / ts_name
        ok, buf = cv2.imencode(".png", self.video_canvas.last_frame_bgr)
        if ok:
            buf.tofile(str(out_path))
            self.lbl_snapshot_toast.setText(f"✓ Đã lưu: outputs/{ts_name}")

    def _on_open_outputs_dir(self) -> None:
        ensure_directories()
        out_dir = str(OUTPUTS_DIR.resolve())
        if sys.platform.startswith("win"):
            os.startfile(out_dir)  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", out_dir])  # noqa: S603
        else:
            subprocess.Popen(["xdg-open", out_dir])  # noqa: S603

    def _on_toggle_trajectory(self, checked: bool) -> None:
        self.pipeline.draw_trajectory = checked

    def _on_toggle_record(self, checked: bool) -> None:
        self.worker.record_output = checked
        if not checked:
            self.pill_rec.setVisible(False)

    def _on_theta_changed(self, val: int) -> None:
        theta = val / 100.0
        self.pipeline.theta = theta
        self.lbl_theta.setText(f"Ngưỡng Cosine (θ = {theta:.2f}):")

    def _on_conf_changed(self, val: int) -> None:
        conf = val / 100.0
        self.pipeline.conf_thres = conf
        self.lbl_conf.setText(f"Ngưỡng YOLO (conf = {conf:.2f}):")

    def _on_tracker_changed(self) -> None:
        mode = self.cmb_tracker.currentData()
        self.pipeline.tracker.mode = mode
        self.pipeline.tracker.reset()
        self.pill_tracker.setText(f"🎯 {mode.upper()}")

    def _on_backbone_changed(self) -> None:
        was_running = self.worker.isRunning()
        src = self.worker.source
        if was_running:
            self.worker.stop_stream()
        backbone = self.cmb_backbone.currentData()
        self.pipeline.switch_backbone(backbone)
        short_b = "ResNet-50" if backbone == "resnet50" else "MobileNetV3"
        self.pill_reid.setText(f"🧠 {short_b} (3-Stripe)")
        self._refresh_attendance_table()
        if was_running:
            self._start_source(src)

    def _on_quick_capture(self) -> None:
        if not self.worker.isRunning():
            QMessageBox.information(
                self,
                "Chưa mở Camera/Video",
                "Vui lòng nhấn [🎥 Mở Webcam Trực Tiếp] hoặc [📂 Chọn File Video] trước, "
                "để người cần đăng ký đứng vào khung hình rồi bấm chụp mẫu!",
            )
            return
        member_id = self.cmb_enroll_member.currentData()
        self.prg_enroll.setValue(0)
        self.worker.start_quick_enroll(member_id=member_id, num_samples=12)

    def _on_import_photos(self) -> None:
        member_id = self.cmb_enroll_member.currentData()
        files, _ = QFileDialog.getOpenFileNames(
            self,
            f"Chọn ảnh toàn thân hoặc ảnh chụp của {MEMBERS_INFO[member_id]['full_name']}",
            str(Path.cwd()),
            "Image Files (*.jpg *.jpeg *.png *.bmp)",
        )
        if not files:
            return

        crops: list[np.ndarray] = []
        for f_path in files:
            raw = np.fromfile(f_path, dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None:
                continue
            dets = self.pipeline.detector.detect_persons(img, conf_thres=0.35)
            if dets:
                largest = max(dets, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
                crops.append(largest["crop"])
            else:
                crops.append(self.pipeline.detector.extract_person_crop(img, (0, 0, img.shape[1], img.shape[0])))

        if not crops:
            QMessageBox.warning(self, "Không hợp lệ", "Không đọc được ảnh hợp lệ nào từ các tệp đã chọn.")
            return

        total = self.pipeline.identifier.enroll_samples(member_id=member_id, crops_bgr=crops)
        self._refresh_attendance_table()
        QMessageBox.information(
            self,
            "Đăng ký mẫu thành công",
            f"Đã trích xuất và nạp {len(crops)} ảnh vào hồ sơ của {MEMBERS_INFO[member_id]['full_name']}.\n"
            f"Tổng số vector mẫu hiện có: {total}.",
        )

    def _on_rebuild_gallery(self) -> None:
        summary = self.pipeline.identifier.rebuild_gallery_from_folder()
        self._refresh_attendance_table()
        total_vecs = sum(summary.values())
        QMessageBox.information(
            self,
            "Cập nhật Gallery hoàn tất",
            f"Đã quét thư mục data/dataset/gallery/.\nTổng số vector đặc trưng hiện có: {total_vecs}.",
        )

    def _on_clear_member_gallery(self) -> None:
        member_id = self.cmb_enroll_member.currentData()
        self.pipeline.identifier.clear_gallery(member_id)
        self._refresh_attendance_table()

    def _on_enroll_progress(self, current: int, total: int) -> None:
        self.prg_enroll.setMaximum(total)
        self.prg_enroll.setValue(current)

    def _on_enroll_finished(self, member_id: str, total_saved: int) -> None:
        self._refresh_attendance_table()
        QMessageBox.information(
            self,
            "Hoàn tất chụp mẫu nhanh",
            f"Đã cập nhật hồ sơ ngoại hình cho {MEMBERS_INFO[member_id]['full_name']}!\n"
            f"Tổng số mẫu lưu trong Gallery: {total_saved}.",
        )

    def _update_stripe_strip(self, crop_cards: list[dict]) -> None:
        if not crop_cards:
            self.lbl_empty_stripes.setVisible(True)
            for card in self.stripe_cards:
                card.setVisible(False)
            return

        self.lbl_empty_stripes.setVisible(False)
        for idx, card in enumerate(self.stripe_cards):
            if idx < len(crop_cards):
                card.update_card(crop_cards[idx], theta=self.pipeline.theta)
                card.setVisible(True)
            else:
                card.setVisible(False)

    def _on_frame_ready(
        self,
        vis_bgr: np.ndarray,
        crop_cards: list,
        status_dict: dict,
        stranger_count: int,
        fps: float,
        active_count: int,
        is_recording: bool,
    ) -> None:
        self.video_canvas.set_frame(vis_bgr)
        self._update_stripe_strip(crop_cards)

        mode_str = "DeepSORT" if self.pipeline.tracker.mode == "deepsort" else "SORT"
        short_b = "ResNet-50" if self.pipeline.identifier.backbone_name == "resnet50" else "MobileNetV3"
        tag = "Fine-tuned" if self.pipeline.identifier.is_finetuned else "3-Stripe"

        self.pill_fps.setText(f"⚡ FPS: {fps:4.1f}")
        self.pill_tracker.setText(f"🎯 {mode_str}")
        self.pill_reid.setText(f"🧠 {short_b} ({tag})")
        self.pill_active.setText(f"👥 Trong khung: {active_count}")
        self.pill_rec.setVisible(is_recording)

        if stranger_count > 0:
            self.lbl_alert_banner.setText(f"⚠ CẢNH BÁO: {stranger_count} NGƯỜI LẠ (UNKNOWN)")
            self.lbl_alert_banner.setStyleSheet(
                "background-color: #DC2626; color: #FFFFFF; font-weight: bold; font-size: 12px; "
                "padding: 5px 12px; border-radius: 6px; border: none;"
            )
        else:
            self.lbl_alert_banner.setText("✓ AN NINH BÌNH THƯỜNG")
            self.lbl_alert_banner.setStyleSheet(
                "background-color: #065F46; color: #ECFDF5; font-weight: bold; font-size: 12px; "
                "padding: 5px 12px; border-radius: 6px; border: none;"
            )

        self._refresh_attendance_table(status_dict)

    def _refresh_attendance_table(self, status_dict: dict | None = None) -> None:
        if status_dict is None:
            status_dict = self.pipeline.attendance_status
        gallery_counts = self.pipeline.identifier.get_gallery_summary()

        for row_idx, m_id in enumerate(MEMBER_IDS):
            info = MEMBERS_INFO[m_id]
            st = status_dict.get(m_id, {"present": False, "similarity": 0.0, "track_id": None})
            is_present = st["present"]

            item_name = QTableWidgetItem(info["full_name"])
            item_name.setForeground(QColor(info["color_hex"]))
            item_name.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))

            status_text = "CÓ MẶT" if is_present else "Vắng mặt"
            item_status = QTableWidgetItem(status_text)
            item_status.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if is_present:
                item_status.setBackground(QColor("#065F46"))
                item_status.setForeground(QColor("#ECFDF5"))
            else:
                item_status.setForeground(QColor("#64748B"))

            trk_str = f"#{st['track_id']:02d}" if st["track_id"] is not None else "---"
            item_trk = QTableWidgetItem(trk_str)
            item_trk.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            sim_str = f"{st['similarity']:.2f}" if st["similarity"] > 0 else "---"
            item_sim = QTableWidgetItem(sim_str)
            item_sim.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            cnt_str = f"{gallery_counts.get(m_id, 0)} mẫu"
            item_cnt = QTableWidgetItem(cnt_str)
            item_cnt.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            self.tbl_members.setItem(row_idx, 0, item_name)
            self.tbl_members.setItem(row_idx, 1, item_status)
            self.tbl_members.setItem(row_idx, 2, item_trk)
            self.tbl_members.setItem(row_idx, 3, item_sim)
            self.tbl_members.setItem(row_idx, 4, item_cnt)

    def _on_stream_error(self, msg: str) -> None:
        QMessageBox.critical(self, "Lỗi luồng Video", msg)
        self._on_stream_ended()

    def _on_stream_ended(self) -> None:
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.pill_rec.setVisible(False)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.worker.isRunning():
            self.worker.stop_stream()
        super().closeEvent(event)


def launch_desktop_app(pipeline: TrackingPipeline) -> int:
    app = QApplication.instance() or QApplication([])
    win = MainMonitorWindow(pipeline)
    win.show()
    return app.exec()
