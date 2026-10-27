"""
[NHIỆM VỤ 4] Giao diện ứng dụng Desktop PyQt6 (src/app_ui.py).
Hệ thống nhận diện, tìm kiếm và truy vết đối tượng thông qua đặc điểm hình dáng (YOLOv8 + Re-ID + DeepSORT).
- Chế độ 1: Nhận diện tất cả đối tượng có mẫu trong cơ sở dữ liệu (người lạ hiển thị khung đỏ Unknown).
- Chế độ 2: Chỉ tìm kiếm 1 đối tượng mục tiêu trong đám đông (mục tiêu mang ID:01, đám đông gán ID:02+ đỏ).
- Đăng ký đối tượng mới trực tiếp (Chụp 12 ảnh hoặc nạp ảnh từ máy tính).
- Bảng theo dõi đối tượng có thanh cuộn mượt (SmoothScrollBar) mở rộng linh hoạt.
- Xử lý luồng video độc lập bằng QThread, đảm bảo độ mượt mà tối đa.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
import cv2
import numpy as np
from PyQt6.QtCore import QEasingCurve, QRect, QStringListModel, Qt, QThread, QTimer, QVariantAnimation, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QCompleter,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollBar,
    QSizePolicy,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.config import (
    CORE_MEMBER_IDS,
    MEMBER_IDS,
    MEMBERS_INFO,
    OUTPUTS_DIR,
    _strip_vietnamese,
    ensure_directories,
    register_custom_target,
    remove_custom_target,
)
from src.pipeline import AttendanceCSVLogger, TrackingPipeline


CLEAN_DARK_STYLE = """
QMainWindow, QWidget#centralRoot {
    background-color: #181A1F;
    color: #D4D7DD;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 12px;
}
QLabel, QCheckBox {
    background-color: transparent;
    color: #D4D7DD;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 12px;
}
QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 1px solid #5C6370;
    background-color: #181A1F;
}
QCheckBox::indicator:checked {
    background-color: #3B6EA5;
    border: 1px solid #4D82B8;
}
QGroupBox {
    background-color: #21252B;
    border: 1px solid #323842;
    border-radius: 5px;
    margin-top: 8px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
    color: #E5E7EB;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    background-color: #21252B;
}
QPushButton {
    background-color: #2C313A;
    color: #E5E7EB;
    border: 1px solid #3E4451;
    border-radius: 4px;
    padding: 6px 10px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #363C46;
    border: 1px solid #525965;
}
QPushButton:pressed {
    background-color: #252931;
}
QPushButton:disabled {
    background-color: #1E2227;
    color: #5C6370;
    border: 1px solid #2C313A;
}
QPushButton#btnPrimary {
    background-color: #2B5B84;
    border: 1px solid #386FA0;
    color: #FFFFFF;
}
QPushButton#btnPrimary:hover {
    background-color: #336B9B;
}
QComboBox {
    background-color: #181A1F;
    border: 1px solid #3E4451;
    border-radius: 4px;
    padding: 4px 8px;
    color: #E5E7EB;
}
QComboBox QAbstractItemView {
    background-color: #181A1F;
    color: #E5E7EB;
    selection-background-color: #2B5B84;
    border: 1px solid #3E4451;
}
QLineEdit {
    background-color: #181A1F;
    border: 1px solid #3E4451;
    border-radius: 4px;
    padding: 5px 8px;
    color: #E5E7EB;
}
QLineEdit:focus {
    border: 1px solid #3B6EA5;
}
QSlider::groove:horizontal {
    border: 1px solid #323842;
    height: 4px;
    background: #181A1F;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #4B7BEC;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #D4D7DD;
    border: 1px solid #5C6370;
    width: 12px;
    margin: -5px 0;
    border-radius: 6px;
}
QTableWidget {
    background-color: #181A1F;
    border: 1px solid #323842;
    border-radius: 4px;
    gridline-color: #262A31;
    color: #D4D7DD;
}
QHeaderView::section {
    background-color: #282C34;
    color: #CFD3DC;
    font-weight: 600;
    padding: 5px 4px;
    border: none;
    border-bottom: 1px solid #323842;
}
QScrollBar:vertical {
    background: #181A1F;
    width: 12px;
    margin: 0px;
    border-left: 1px solid #2A2F38;
}
QScrollBar::handle:vertical {
    background: #454C59;
    min-height: 28px;
    border-radius: 5px;
    margin: 2px;
}
QScrollBar::handle:vertical:hover {
    background: #5B6475;
}
QScrollBar::handle:vertical:pressed {
    background: #6E798D;
}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: transparent;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QProgressBar {
    background-color: #181A1F;
    border: 1px solid #323842;
    border-radius: 4px;
    text-align: center;
    color: #CFD3DC;
    height: 16px;
}
QProgressBar::chunk {
    background-color: #3B6EA5;
    border-radius: 3px;
}
"""


class SmoothScrollBar(QScrollBar):
    """Thanh cuộn dọc mượt mà theo từng pixel (hỗ trợ kéo trực tiếp, lăn chuột & nhấn giữ trôi từ từ)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Vertical, parent)
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(220)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_val)
        self._target = 0

        # Nhấn giữ vùng rãnh cuộn sẽ trôi mượt liên tục 60 FPS thay vì giật cục
        self._hold_dir = 0
        self._hold_timer = QTimer(self)
        self._hold_timer.setInterval(16)
        self._hold_timer.timeout.connect(self._on_hold_step)

    def _on_anim_val(self, val: int | float) -> None:
        super().setValue(int(round(val)))

    def _on_hold_step(self) -> None:
        if self._hold_dir == 0:
            self._hold_timer.stop()
            return
        nxt = max(self.minimum(), min(self.maximum(), self.value() + self._hold_dir * 2))
        super().setValue(nxt)
        self._target = nxt
        if nxt in (self.minimum(), self.maximum()):
            self._hold_timer.stop()

    def smooth_scroll_by(self, delta_px: int) -> None:
        base = self._target if self._anim.state() == QVariantAnimation.State.Running else self.value()
        target = max(self.minimum(), min(self.maximum(), base + delta_px))
        self._target = target
        self._anim.stop()
        self._anim.setStartValue(self.value())
        self._anim.setEndValue(target)
        self._anim.start()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            opt = QStyleOptionSlider()
            self.initStyleOption(opt)
            hit = self.style().hitTestComplexControl(
                QStyle.ComplexControl.CC_ScrollBar, opt, event.position().toPoint(), self
            )
            if hit == QStyle.SubControl.SC_ScrollBarSlider:
                self._anim.stop()
                self._hold_timer.stop()
                super().mousePressEvent(event)
                self._target = self.value()
                return
            if hit in (QStyle.SubControl.SC_ScrollBarAddPage, QStyle.SubControl.SC_ScrollBarAddLine):
                self._anim.stop()
                self._hold_dir = 1
                self.smooth_scroll_by(18)
                QTimer.singleShot(180, lambda: self._hold_timer.start() if self._hold_dir == 1 else None)
                event.accept()
                return
            if hit in (QStyle.SubControl.SC_ScrollBarSubPage, QStyle.SubControl.SC_ScrollBarSubLine):
                self._anim.stop()
                self._hold_dir = -1
                self.smooth_scroll_by(-18)
                QTimer.singleShot(180, lambda: self._hold_timer.start() if self._hold_dir == -1 else None)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        super().mouseMoveEvent(event)
        self._target = self.value()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._hold_dir = 0
        self._hold_timer.stop()
        super().mouseReleaseEvent(event)
        self._target = self.value()

    def wheelEvent(self, event) -> None:  # noqa: N802
        px_y = event.pixelDelta().y()
        if px_y != 0:
            self._anim.stop()
            nxt = max(self.minimum(), min(self.maximum(), self.value() - px_y))
            super().setValue(nxt)
            self._target = nxt
            event.accept()
            return
        ang_y = event.angleDelta().y()
        if ang_y != 0:
            step = -int(round((ang_y / 120.0) * 24))
            self.smooth_scroll_by(step)
            event.accept()
            return
        super().wheelEvent(event)


class SmoothTableWidget(QTableWidget):
    """Bảng dữ liệu cuộn mượt từng pixel, không bị giật hay nhảy trang đột ngột."""

    def __init__(self, rows: int, cols: int) -> None:
        super().__init__(rows, cols)
        self.smooth_vbar = SmoothScrollBar(self)
        self.setVerticalScrollBar(self.smooth_vbar)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)

    def updateGeometries(self) -> None:  # noqa: N802
        super().updateGeometries()
        vbar = self.verticalScrollBar()
        vbar.setSingleStep(4)
        vbar.setPageStep(24)

    def wheelEvent(self, event) -> None:  # noqa: N802
        self.smooth_vbar.wheelEvent(event)


class VideoCanvasWidget(QWidget):
    """Khung hiển thị luồng Video giữ chuẩn tỷ lệ khung hình, không làm tràn bố cục."""

    def __init__(self) -> None:
        super().__init__()
        self._qimage: QImage | None = None
        self.setMinimumSize(600, 400)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_frame(self, vis_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        self._qimage = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self.update()

    def clear_frame(self) -> None:
        self._qimage = None
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        outer = self.rect().adjusted(1, 1, -1, -1)
        painter.setBrush(QColor("#111317"))
        painter.setPen(QPen(QColor("#323842"), 1))
        painter.drawRoundedRect(outer, 5, 5)

        inner = outer.adjusted(4, 4, -4, -4)
        if self._qimage is None or self._qimage.isNull():
            painter.setPen(QColor("#8B929E"))
            painter.setFont(QFont("Segoe UI", 11, QFont.Weight.DemiBold))
            title_rect = QRect(inner.x(), inner.center().y() - 32, inner.width(), 24)
            painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, "Chưa có tín hiệu Camera / Video")

            painter.setFont(QFont("Segoe UI", 9))
            painter.setPen(QColor("#636A76"))
            sub_rect = QRect(inner.x() + 20, inner.center().y() - 4, inner.width() - 40, 44)
            painter.drawText(
                sub_rect,
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                "Chọn [Mở Webcam] hoặc [Chọn tệp Video] ở khung điều khiển bên phải để bắt đầu xử lý.",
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


class VideoStreamWorker(QThread):
    """Luồng xử lý video & AI độc lập tránh làm nghẽn giao diện chính."""

    frame_ready = pyqtSignal(np.ndarray, dict, int, float, int, bool)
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

            # Thu thập mẫu ngoại hình trực tiếp từ Camera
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

            if self.pipeline.frame_idx % 15 == 1 and active_tracks:
                csv_logger.log_tracks(self.pipeline.frame_idx, active_tracks)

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


class MainMonitorWindow(QMainWindow):
    """Cửa sổ chính của phần mềm Nhận diện, Tìm kiếm & Truy vết đối tượng Nhóm 12."""

    def __init__(self, pipeline: TrackingPipeline) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.pipeline.show_hud = False
        self.worker = VideoStreamWorker(self.pipeline)
        self._current_table_ids: list[str] = []

        self.setWindowTitle("Nhóm 12 - Nhận diện, Tìm kiếm và Truy vết Đối tượng (YOLOv8 + Re-ID + DeepSORT)")
        self.resize(1240, 720)
        self.setStyleSheet(CLEAN_DARK_STYLE)

        self._build_ui()
        self._populate_target_comboboxes()
        self._init_attendance_rows()
        self._connect_signals()
        self._refresh_attendance_table()

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("centralRoot")
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(10)

        # ==================== CỘT TRÁI: KHUNG VIDEO GIÁM SÁT ====================
        left_panel = QVBoxLayout()
        left_panel.setSpacing(6)

        status_bar = QFrame()
        status_bar.setStyleSheet(
            "QFrame { background-color: #21252B; border: 1px solid #323842; border-radius: 5px; }"
        )
        status_layout = QHBoxLayout(status_bar)
        status_layout.setContentsMargins(10, 5, 10, 5)

        self.lbl_metrics = QLabel("FPS: 0.0   |   Truy vết: DeepSORT   |   Mô hình: MobileNetV3   |   Đối tượng: 0")
        self.lbl_metrics.setStyleSheet("color: #CFD3DC; border: none;")
        status_layout.addWidget(self.lbl_metrics)

        status_layout.addStretch()

        self.lbl_alert = QLabel("Trạng thái: Bình thường")
        self.lbl_alert.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_alert.setMinimumWidth(190)
        self.lbl_alert.setStyleSheet(
            "background-color: #1E3329; color: #86EFAC; border: 1px solid #2D523F; "
            "padding: 3px 10px; border-radius: 4px; font-weight: 600;"
        )
        status_layout.addWidget(self.lbl_alert)
        left_panel.addWidget(status_bar)

        self.video_canvas = VideoCanvasWidget()
        left_panel.addWidget(self.video_canvas, stretch=1)

        root_layout.addLayout(left_panel, stretch=1)

        # ==================== CỘT PHẢI: BẢNG ĐIỀU KHIỂN GỌN GÀNG ====================
        right_container = QWidget()
        right_container.setFixedWidth(420)
        right_panel = QVBoxLayout(right_container)
        right_panel.setContentsMargins(0, 0, 0, 0)
        right_panel.setSpacing(8)

        # 1. Nguồn đầu vào
        grp_source = QGroupBox("1. Nguồn Video đầu vào")
        src_layout = QGridLayout(grp_source)
        src_layout.setHorizontalSpacing(8)
        src_layout.setVerticalSpacing(6)

        self.btn_webcam = QPushButton("Mở Webcam")
        self.btn_webcam.setObjectName("btnPrimary")
        self.btn_open_video = QPushButton("Chọn tệp Video")

        self.btn_pause = QPushButton("Tạm dừng")
        self.btn_pause.setEnabled(False)
        self.btn_stop = QPushButton("Dừng")
        self.btn_stop.setEnabled(False)

        self.chk_trajectory = QCheckBox("Vẽ quỹ đạo di chuyển")
        self.chk_trajectory.setChecked(True)
        self.chk_record = QCheckBox("Lưu video đầu ra (outputs/)")

        src_layout.addWidget(self.btn_webcam, 0, 0)
        src_layout.addWidget(self.btn_open_video, 0, 1)
        src_layout.addWidget(self.btn_pause, 1, 0)
        src_layout.addWidget(self.btn_stop, 1, 1)
        src_layout.addWidget(self.chk_trajectory, 2, 0)
        src_layout.addWidget(self.chk_record, 2, 1)
        right_panel.addWidget(grp_source)

        # 2. Cấu hình tham số mô hình
        grp_cfg = QGroupBox("2. Cấu hình Mô hình && Ngưỡng")
        cfg_layout = QGridLayout(grp_cfg)
        cfg_layout.setHorizontalSpacing(8)
        cfg_layout.setVerticalSpacing(7)

        cfg_layout.addWidget(QLabel("Mạng Re-ID:"), 0, 0)
        self.cmb_backbone = QComboBox()
        self.cmb_backbone.addItem("MobileNetV3-Large (Tối ưu CPU)", "mobilenet_v3_large")
        self.cmb_backbone.addItem("ResNet-50 (Đặc trưng sâu)", "resnet50")
        cfg_layout.addWidget(self.cmb_backbone, 0, 1)

        cfg_layout.addWidget(QLabel("Thuật toán:"), 1, 0)
        self.cmb_tracker = QComboBox()
        self.cmb_tracker.addItem("DeepSORT (Kalman + Ngoại hình)", "deepsort")
        self.cmb_tracker.addItem("SORT cơ sở (Đối chứng)", "sort")
        cfg_layout.addWidget(self.cmb_tracker, 1, 1)

        self.lbl_theta = QLabel(f"Ngưỡng Cosine ({self.pipeline.theta:.2f}):")
        self.sld_theta = QSlider(Qt.Orientation.Horizontal)
        self.sld_theta.setRange(35, 90)
        self.sld_theta.setValue(int(round(self.pipeline.theta * 100)))
        cfg_layout.addWidget(self.lbl_theta, 2, 0)
        cfg_layout.addWidget(self.sld_theta, 2, 1)

        self.lbl_conf = QLabel(f"Ngưỡng YOLO ({self.pipeline.conf_thres:.2f}):")
        self.sld_conf = QSlider(Qt.Orientation.Horizontal)
        self.sld_conf.setRange(25, 85)
        self.sld_conf.setValue(int(round(self.pipeline.conf_thres * 100)))
        cfg_layout.addWidget(self.lbl_conf, 3, 0)
        cfg_layout.addWidget(self.sld_conf, 3, 1)
        right_panel.addWidget(grp_cfg)

        # 3. Bảng theo dõi đối tượng có thanh cuộn mượt và chuyển đổi chế độ tìm kiếm
        grp_att = QGroupBox("3. Chế độ Tìm kiếm && Giám sát Đối tượng")
        att_layout = QVBoxLayout(grp_att)
        att_layout.setContentsMargins(8, 8, 8, 8)
        att_layout.setSpacing(6)

        # Thanh tìm kiếm nhanh họ và tên (hỗ trợ có dấu và không dấu)
        search_box = QHBoxLayout()
        search_box.setSpacing(6)
        lbl_search = QLabel("Tìm kiếm:")
        lbl_search.setFixedWidth(55)
        search_box.addWidget(lbl_search)

        self.txt_search_target = QLineEdit()
        self.txt_search_target.setPlaceholderText("Gõ họ tên đối tượng (vd: Tiến, Dũng, Khánh)...")
        self._target_completer = QCompleter(self)
        self._target_completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._target_completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.txt_search_target.setCompleter(self._target_completer)
        search_box.addWidget(self.txt_search_target, stretch=1)

        self.btn_reset_target = QPushButton("Tất cả")
        self.btn_reset_target.setToolTip("Quay lại chế độ nhận diện toàn bộ đối tượng")
        self.btn_reset_target.setFixedWidth(55)
        search_box.addWidget(self.btn_reset_target)
        att_layout.addLayout(search_box)

        # Chọn chế độ tìm kiếm qua Dropdown
        mode_box = QHBoxLayout()
        mode_box.setSpacing(6)
        lbl_mode = QLabel("Chế độ:")
        lbl_mode.setFixedWidth(55)
        mode_box.addWidget(lbl_mode)
        self.cmb_target_mode = QComboBox()
        mode_box.addWidget(self.cmb_target_mode, stretch=1)
        att_layout.addLayout(mode_box)

        self.tbl_members = SmoothTableWidget(len(MEMBER_IDS), 5)
        self.tbl_members.setHorizontalHeaderLabels(["Đối tượng", "Trạng thái", "ID", "Cosine", "Mẫu"])
        self.tbl_members.setWordWrap(False)
        self.tbl_members.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tbl_members.verticalHeader().setVisible(False)
        self.tbl_members.verticalHeader().setDefaultSectionSize(30)
        self.tbl_members.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_members.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tbl_members.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        # Khóa chiều cao gọn (~3 dòng) để thanh cuộn có hành trình trượt mượt mà, mở rộng bao nhiêu người cũng được
        self.tbl_members.setFixedHeight(120)

        header = self.tbl_members.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.tbl_members.setColumnWidth(1, 90)
        self.tbl_members.setColumnWidth(2, 42)
        self.tbl_members.setColumnWidth(3, 50)
        self.tbl_members.setColumnWidth(4, 42)
        att_layout.addWidget(self.tbl_members)

        self.chk_active_only = QCheckBox("Chỉ hiện đối tượng trong khung hình / mục tiêu")
        self.chk_active_only.setChecked(True)
        self.chk_active_only.setToolTip("Khi bật, bảng chỉ hiển thị người đang xuất hiện hoặc mục tiêu đang tìm (tối ưu khi dữ liệu có hàng nghìn người)")
        att_layout.addWidget(self.chk_active_only)

        right_panel.addWidget(grp_att)

        # 4. Quản lý mẫu ngoại hình (Gallery) & Thêm đối tượng mới
        grp_enr = QGroupBox("4. Kho Dữ liệu Mẫu && Thêm Đối tượng")
        enr_layout = QGridLayout(grp_enr)
        enr_layout.setHorizontalSpacing(8)
        enr_layout.setVerticalSpacing(6)

        enr_layout.addWidget(QLabel("Thêm mới:"), 0, 0)
        add_box = QHBoxLayout()
        self.txt_new_name = QLineEdit()
        self.txt_new_name.setPlaceholderText("Tên đối tượng mới cần tìm...")
        self.btn_add_target = QPushButton("Thêm")
        self.btn_add_target.setFixedWidth(55)
        add_box.addWidget(self.txt_new_name, stretch=1)
        add_box.addWidget(self.btn_add_target)
        enr_layout.addLayout(add_box, 0, 1)

        enr_layout.addWidget(QLabel("Chọn nạp:"), 1, 0)
        self.cmb_enroll_member = QComboBox()
        enr_layout.addWidget(self.cmb_enroll_member, 1, 1)

        self.btn_quick_capture = QPushButton("Chụp 12 mẫu từ Camera")
        self.btn_import_photos = QPushButton("Nạp ảnh từ máy")
        enr_layout.addWidget(self.btn_quick_capture, 2, 0)
        enr_layout.addWidget(self.btn_import_photos, 2, 1)

        self.prg_enroll = QProgressBar()
        self.prg_enroll.setRange(0, 12)
        self.prg_enroll.setValue(0)
        self.prg_enroll.setFormat("Tiến độ thu mẫu: %v / %m")
        enr_layout.addWidget(self.prg_enroll, 3, 0, 1, 2)

        self.btn_rebuild_gallery = QPushButton("Quét thư mục gallery")
        self.btn_clear_member = QPushButton("Xóa mẫu / Gỡ đối tượng")
        enr_layout.addWidget(self.btn_rebuild_gallery, 4, 0)
        enr_layout.addWidget(self.btn_clear_member, 4, 1)
        right_panel.addWidget(grp_enr)

        right_panel.addStretch(1)
        root_layout.addWidget(right_container, stretch=0)

    def _connect_signals(self) -> None:
        self.btn_webcam.clicked.connect(self._on_start_webcam)
        self.btn_open_video.clicked.connect(self._on_open_video_file)
        self.btn_pause.clicked.connect(self._on_toggle_pause)
        self.btn_stop.clicked.connect(self._on_stop_stream)

        self.chk_trajectory.toggled.connect(self._on_toggle_trajectory)
        self.chk_record.toggled.connect(self._on_toggle_record)
        self.sld_theta.valueChanged.connect(self._on_theta_changed)
        self.sld_conf.valueChanged.connect(self._on_conf_changed)
        self.cmb_tracker.currentIndexChanged.connect(self._on_tracker_changed)
        self.cmb_backbone.currentIndexChanged.connect(self._on_backbone_changed)

        self.btn_reset_target.clicked.connect(self._on_reset_target_mode)
        self._target_completer.activated[str].connect(self._on_search_target_selected)
        self.txt_search_target.returnPressed.connect(self._on_search_target_entered)
        self.chk_active_only.toggled.connect(self._on_toggle_active_only)
        self.cmb_target_mode.currentIndexChanged.connect(self._on_target_mode_changed)
        self.btn_add_target.clicked.connect(self._on_add_custom_target)
        self.txt_new_name.returnPressed.connect(self._on_add_custom_target)

        self.btn_quick_capture.clicked.connect(self._on_quick_capture)
        self.btn_import_photos.clicked.connect(self._on_import_photos)
        self.btn_rebuild_gallery.clicked.connect(self._on_rebuild_gallery)
        self.btn_clear_member.clicked.connect(self._on_clear_member_gallery)

        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.enroll_progress.connect(self._on_enroll_progress)
        self.worker.enroll_finished.connect(self._on_enroll_finished)
        self.worker.stream_error.connect(self._on_stream_error)
        self.worker.stream_ended.connect(self._on_stream_ended)

    def _populate_target_comboboxes(self, select_member_id: str | None = None) -> None:
        """Đồng bộ danh sách đối tượng vào ComboBox và danh sách gợi ý tìm kiếm (Auto-complete)."""
        # 1. ComboBox Chế độ tìm kiếm
        prev_target = self.cmb_target_mode.currentData() if self.cmb_target_mode.count() > 0 else None
        self.cmb_target_mode.blockSignals(True)
        self.cmb_target_mode.clear()
        self.cmb_target_mode.addItem("Tất cả (Nhận diện toàn bộ)", None)
        for m_id in MEMBER_IDS:
            name = MEMBERS_INFO[m_id]["full_name"]
            self.cmb_target_mode.addItem(f"Chỉ tìm: {name} (Gán ID:01)", m_id)

        target_idx = 0
        if prev_target is not None:
            for idx in range(self.cmb_target_mode.count()):
                if self.cmb_target_mode.itemData(idx) == prev_target:
                    target_idx = idx
                    break
        self.cmb_target_mode.setCurrentIndex(target_idx)
        self.cmb_target_mode.blockSignals(False)

        # Cập nhật danh sách gợi ý cho ô tìm kiếm
        search_candidates = ["Tất cả (Nhận diện toàn bộ)"] + [
            MEMBERS_INFO[m]["full_name"] for m in MEMBER_IDS if m in MEMBERS_INFO
        ]
        self._target_completer.setModel(QStringListModel(search_candidates, self._target_completer))

        # 2. ComboBox Nạp mẫu
        prev_enroll = self.cmb_enroll_member.currentData() if self.cmb_enroll_member.count() > 0 else None
        if select_member_id is not None:
            prev_enroll = select_member_id

        self.cmb_enroll_member.blockSignals(True)
        self.cmb_enroll_member.clear()
        for m_id in MEMBER_IDS:
            info = MEMBERS_INFO[m_id]
            self.cmb_enroll_member.addItem(info["full_name"], m_id)

        enroll_idx = 0
        if prev_enroll is not None:
            for idx in range(self.cmb_enroll_member.count()):
                if self.cmb_enroll_member.itemData(idx) == prev_enroll:
                    enroll_idx = idx
                    break
        self.cmb_enroll_member.setCurrentIndex(enroll_idx)
        self.cmb_enroll_member.blockSignals(False)

    def _find_member_by_name(self, query: str) -> str | None:
        """Tìm member_id theo họ và tên (hỗ trợ cả gõ có dấu và không dấu)."""
        q = _strip_vietnamese(query).strip().lower()
        if not q:
            return None
        # Ưu tiên 1: Khớp chính xác tên hoặc tên không dấu
        for m_id in MEMBER_IDS:
            fn = MEMBERS_INFO[m_id]["full_name"]
            fn_strip = _strip_vietnamese(fn).strip().lower()
            if q == fn.strip().lower() or q == fn_strip:
                return m_id
        # Ưu tiên 2: Khớp chuỗi con trong tên có dấu hoặc không dấu
        for m_id in MEMBER_IDS:
            fn = MEMBERS_INFO[m_id]["full_name"]
            fn_strip = _strip_vietnamese(fn).strip().lower()
            if q in fn.lower() or q in fn_strip:
                return m_id
        return None

    def _on_search_target_selected(self, text: str) -> None:
        """Khi người dùng nhấp chọn gợi ý từ ô tìm kiếm."""
        if "tất cả" in text.lower():
            self._on_reset_target_mode()
            return
        m_id = self._find_member_by_name(text)
        if m_id is not None:
            for idx in range(self.cmb_target_mode.count()):
                if self.cmb_target_mode.itemData(idx) == m_id:
                    self.cmb_target_mode.setCurrentIndex(idx)
                    break

    def _on_search_target_entered(self) -> None:
        """Khi người dùng gõ họ tên rồi nhấn Enter trong ô tìm kiếm."""
        text = self.txt_search_target.text().strip()
        if not text or "tất cả" in text.lower():
            self._on_reset_target_mode()
            return
        m_id = self._find_member_by_name(text)
        if m_id is not None:
            for idx in range(self.cmb_target_mode.count()):
                if self.cmb_target_mode.itemData(idx) == m_id:
                    self.cmb_target_mode.setCurrentIndex(idx)
                    return
        QMessageBox.information(
            self,
            "Không tìm thấy",
            f"Không tìm thấy đối tượng nào có tên chứa '{text}'.",
        )

    def _on_reset_target_mode(self) -> None:
        """Quay lại chế độ nhận diện toàn bộ đối tượng (nút [Tất cả])."""
        self.txt_search_target.blockSignals(True)
        self.txt_search_target.clear()
        self.txt_search_target.blockSignals(False)
        self.cmb_target_mode.setCurrentIndex(0)

    def _on_toggle_active_only(self, checked: bool) -> None:
        """Chuyển đổi chế độ chỉ hiển thị đối tượng đang bám vết / mục tiêu."""
        self._refresh_attendance_table()

    def _on_target_mode_changed(self) -> None:
        """Xử lý thay đổi chế độ tìm kiếm: tất cả đối tượng hoặc 1 mục tiêu duy nhất."""
        target_id = self.cmb_target_mode.currentData()
        self.pipeline.set_target_filter(target_id)
        if target_id is not None:
            t_name = MEMBERS_INFO.get(target_id, {}).get("full_name", target_id)
            self.txt_search_target.blockSignals(True)
            self.txt_search_target.setText(t_name)
            self.txt_search_target.blockSignals(False)
            self.lbl_alert.setText(f"Mục tiêu: {t_name} (ID:01)")
            self.lbl_alert.setStyleSheet(
                "background-color: #1A365D; color: #90CDF4; border: 1px solid #2B6CB0; "
                "padding: 3px 10px; border-radius: 4px; font-weight: 600;"
            )
        else:
            self.txt_search_target.blockSignals(True)
            self.txt_search_target.clear()
            self.txt_search_target.blockSignals(False)
            self.lbl_alert.setText("Chế độ: Nhận diện tất cả đối tượng")
            self.lbl_alert.setStyleSheet(
                "background-color: #1E3329; color: #86EFAC; border: 1px solid #2D523F; "
                "padding: 3px 10px; border-radius: 4px; font-weight: 600;"
            )
        self._refresh_attendance_table()

    def _on_add_custom_target(self) -> None:
        """Đăng ký đối tượng mới trực tiếp ngay trên giao diện."""
        name = self.txt_new_name.text().strip()
        if not name:
            QMessageBox.warning(self, "Thông báo", "Vui lòng nhập tên đối tượng mới cần thêm.")
            return
        try:
            new_id = register_custom_target(name)
            self.txt_new_name.clear()
            self._populate_target_comboboxes(select_member_id=new_id)
            self._init_attendance_rows()
            self._refresh_attendance_table()
            QMessageBox.information(
                self,
                "Thành công",
                f"Đã thêm đối tượng '{name}' vào hệ thống.\n"
                f"Hãy chọn [Chụp 12 mẫu từ Camera] hoặc [Nạp ảnh từ máy] để lưu mẫu nhận diện.",
            )
        except Exception as ex:
            QMessageBox.critical(self, "Lỗi", f"Không thể thêm đối tượng: {ex}")

    def _start_source(self, source: int | str) -> None:
        if self.worker.isRunning():
            self.worker.stop_stream()
        self.worker.configure_source(source=source, record_output=self.chk_record.isChecked())
        self.btn_pause.setText("Tạm dừng")
        self.btn_pause.setEnabled(True)
        self.btn_stop.setEnabled(True)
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
        self.btn_pause.setText("Tiếp tục" if is_paused else "Tạm dừng")

    def _on_stop_stream(self) -> None:
        if self.worker.isRunning():
            self.worker.stop_stream()
        self.video_canvas.clear_frame()
        self._on_stream_ended()

    def _on_toggle_trajectory(self, checked: bool) -> None:
        self.pipeline.draw_trajectory = checked

    def _on_toggle_record(self, checked: bool) -> None:
        self.worker.record_output = checked

    def _on_theta_changed(self, val: int) -> None:
        theta = val / 100.0
        self.pipeline.theta = theta
        self.lbl_theta.setText(f"Ngưỡng Cosine ({theta:.2f}):")

    def _on_conf_changed(self, val: int) -> None:
        conf = val / 100.0
        self.pipeline.conf_thres = conf
        self.lbl_conf.setText(f"Ngưỡng YOLO ({conf:.2f}):")

    def _on_tracker_changed(self) -> None:
        mode = self.cmb_tracker.currentData()
        self.pipeline.tracker.mode = mode
        self.pipeline.tracker.reset()

    def _on_backbone_changed(self) -> None:
        was_running = self.worker.isRunning()
        src = self.worker.source
        if was_running:
            self.worker.stop_stream()
        backbone = self.cmb_backbone.currentData()
        self.pipeline.switch_backbone(backbone)
        self._refresh_attendance_table()
        if was_running:
            self._start_source(src)

    def _on_quick_capture(self) -> None:
        if not self.worker.isRunning():
            QMessageBox.information(
                self,
                "Thông báo",
                "Vui lòng nhấn [Mở Webcam] hoặc [Chọn tệp Video] trước khi chụp mẫu.",
            )
            return
        member_id = self.cmb_enroll_member.currentData()
        if not member_id:
            QMessageBox.warning(self, "Thông báo", "Vui lòng chọn đối tượng để chụp mẫu.")
            return
        self.prg_enroll.setValue(0)
        self.worker.start_quick_enroll(member_id=member_id, num_samples=12)

    def _on_import_photos(self) -> None:
        member_id = self.cmb_enroll_member.currentData()
        if not member_id or member_id not in MEMBERS_INFO:
            QMessageBox.warning(self, "Thông báo", "Vui lòng chọn đối tượng để nạp ảnh.")
            return
        name = MEMBERS_INFO[member_id]["full_name"]
        files, _ = QFileDialog.getOpenFileNames(
            self,
            f"Chọn ảnh mẫu của {name}",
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
            QMessageBox.warning(self, "Lỗi", "Không đọc được ảnh hợp lệ từ các tệp đã chọn.")
            return

        total = self.pipeline.identifier.enroll_samples(member_id=member_id, crops_bgr=crops)
        self._refresh_attendance_table()
        QMessageBox.information(
            self,
            "Hoàn tất",
            f"Đã nạp {len(crops)} ảnh vào hồ sơ {name} (Tổng: {total} mẫu).",
        )

    def _on_rebuild_gallery(self) -> None:
        summary = self.pipeline.identifier.rebuild_gallery_from_folder()
        self._populate_target_comboboxes()
        self._init_attendance_rows()
        self._refresh_attendance_table()
        total_vecs = sum(summary.values())
        QMessageBox.information(
            self,
            "Hoàn tất",
            f"Đã quét thư mục data/dataset/gallery/ (Tổng: {total_vecs} mẫu, {len(summary)} đối tượng).",
        )

    def _on_clear_member_gallery(self) -> None:
        member_id = self.cmb_enroll_member.currentData()
        if not member_id or member_id not in MEMBERS_INFO:
            return
        m_name = MEMBERS_INFO[member_id]["full_name"]
        if member_id in CORE_MEMBER_IDS:
            reply = QMessageBox.question(
                self,
                "Xác nhận xóa mẫu",
                f"Bạn có chắc muốn xóa toàn bộ mẫu ngoại hình của thành viên '{m_name}'?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.pipeline.identifier.clear_gallery(member_id)
                self._refresh_attendance_table()
        else:
            reply = QMessageBox.question(
                self,
                "Xác nhận gỡ đối tượng",
                f"Gỡ hoàn toàn đối tượng mở rộng '{m_name}' khỏi hệ thống và xóa các mẫu liên quan?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.pipeline.identifier.clear_gallery(member_id)
                remove_custom_target(member_id)
                self._populate_target_comboboxes()
                self._init_attendance_rows()
                self._refresh_attendance_table()

    def _on_enroll_progress(self, current: int, total: int) -> None:
        self.prg_enroll.setMaximum(total)
        self.prg_enroll.setValue(current)

    def _on_enroll_finished(self, member_id: str, total_saved: int) -> None:
        self._refresh_attendance_table()
        QMessageBox.information(
            self,
            "Hoàn tất",
            f"Đã lưu mẫu ngoại hình cho {MEMBERS_INFO[member_id]['full_name']} (Tổng: {total_saved} mẫu).",
        )

    def _on_frame_ready(
        self,
        vis_bgr: np.ndarray,
        status_dict: dict,
        stranger_count: int,
        fps: float,
        active_count: int,
        is_recording: bool,
    ) -> None:
        self.video_canvas.set_frame(vis_bgr)

        mode_str = "DeepSORT" if self.pipeline.tracker.mode == "deepsort" else "SORT"
        short_b = "ResNet-50" if self.pipeline.identifier.backbone_name == "resnet50" else "MobileNetV3"
        rec_tag = "   |   [ĐANG LƯU VIDEO]" if is_recording else ""

        self.lbl_metrics.setText(
            f"FPS: {fps:4.1f}   |   Truy vết: {mode_str}   |   Mô hình: {short_b}   |   Đối tượng: {active_count}{rec_tag}"
        )

        # Cập nhật thông báo trạng thái theo ngữ cảnh tìm kiếm
        target_id = self.pipeline.target_member_id
        if target_id is not None:
            t_name = MEMBERS_INFO.get(target_id, {}).get("full_name", target_id)
            t_status = status_dict.get(target_id, {})
            if t_status.get("present"):
                self.lbl_alert.setText(f"MỤC TIÊU: {t_name} ĐANG BÁM VẾT (ID:01)")
                self.lbl_alert.setStyleSheet(
                    "background-color: #1E3329; color: #86EFAC; border: 1px solid #2D523F; "
                    "padding: 3px 10px; border-radius: 4px; font-weight: 600;"
                )
            else:
                self.lbl_alert.setText(f"Đang tìm: {t_name} ({stranger_count} người trong vùng)")
                self.lbl_alert.setStyleSheet(
                    "background-color: #382814; color: #FBD38D; border: 1px solid #744210; "
                    "padding: 3px 10px; border-radius: 4px; font-weight: 600;"
                )
        else:
            if stranger_count > 0:
                self.lbl_alert.setText(f"Cảnh báo: {stranger_count} người lạ (Unknown)")
                self.lbl_alert.setStyleSheet(
                    "background-color: #3B1D1D; color: #FCA5A5; border: 1px solid #692B2B; "
                    "padding: 3px 10px; border-radius: 4px; font-weight: 600;"
                )
            else:
                self.lbl_alert.setText("Trạng thái: Bình thường")
                self.lbl_alert.setStyleSheet(
                    "background-color: #1E3329; color: #86EFAC; border: 1px solid #2D523F; "
                    "padding: 3px 10px; border-radius: 4px; font-weight: 600;"
                )

        self._refresh_attendance_table(status_dict)

    def _init_attendance_rows(self, visible_ids: list[str] | None = None) -> None:
        """Khởi tạo các dòng trong bảng hiển thị danh sách đối tượng."""
        if visible_ids is None:
            visible_ids = list(MEMBER_IDS)
        self._current_table_ids = list(visible_ids)
        self.tbl_members.setRowCount(len(self._current_table_ids))
        for row_idx, m_id in enumerate(self._current_table_ids):
            info = MEMBERS_INFO.get(m_id, {"full_name": m_id})
            item_name = QTableWidgetItem(info["full_name"])
            item_name.setForeground(QColor("#E5E7EB"))
            self.tbl_members.setItem(row_idx, 0, item_name)

            for col in range(1, 5):
                it = QTableWidgetItem("-")
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl_members.setItem(row_idx, col, it)

    def _refresh_attendance_table(self, status_dict: dict | None = None) -> None:
        if status_dict is None:
            status_dict = self.pipeline.attendance_status
        gallery_counts = self.pipeline.identifier.get_gallery_summary()
        target_id = self.pipeline.target_member_id

        # Xác định danh sách ID cần hiển thị
        active_ids = [m for m in MEMBER_IDS if status_dict.get(m, {}).get("present")]
        if target_id is not None:
            # Ghim mục tiêu đang tìm kiếm lên hàng đầu tiên
            visible_ids = [target_id] + [m for m in active_ids if m != target_id]
        elif self.chk_active_only.isChecked():
            # Nếu bật lọc: chỉ hiện người đang có mặt (nếu chưa có ai thì hiện nhóm mặc định)
            visible_ids = active_ids if active_ids else list(CORE_MEMBER_IDS)
        else:
            visible_ids = list(MEMBER_IDS)

        if visible_ids != self._current_table_ids:
            self._init_attendance_rows(visible_ids)

        for row_idx, m_id in enumerate(self._current_table_ids):
            st = status_dict.get(m_id, {"present": False, "similarity": 0.0, "track_id": None})
            is_present = st["present"]
            is_target = (m_id == target_id)

            if is_target:
                status_text = "Mục tiêu (Có mặt)" if is_present else "Mục tiêu (Chờ)"
            else:
                status_text = "Đang bám vết" if is_present else "Ngoài vùng"

            item_status = self.tbl_members.item(row_idx, 1)
            if item_status is not None:
                item_status.setText(status_text)
                if is_target:
                    item_status.setBackground(QColor("#1A365D"))
                    item_status.setForeground(QColor("#90CDF4"))
                elif is_present:
                    item_status.setBackground(QColor("#1E3329"))
                    item_status.setForeground(QColor("#86EFAC"))
                else:
                    item_status.setBackground(QColor("#181A1F"))
                    item_status.setForeground(QColor("#6B7280"))

            trk_str = f"#{st['track_id']:02d}" if st["track_id"] is not None else "-"
            item_trk = self.tbl_members.item(row_idx, 2)
            if item_trk is not None and item_trk.text() != trk_str:
                item_trk.setText(trk_str)

            sim_str = f"{st['similarity']:.2f}" if st["similarity"] > 0 else "-"
            item_sim = self.tbl_members.item(row_idx, 3)
            if item_sim is not None and item_sim.text() != sim_str:
                item_sim.setText(sim_str)

            cnt_str = str(gallery_counts.get(m_id, 0))
            item_cnt = self.tbl_members.item(row_idx, 4)
            if item_cnt is not None and item_cnt.text() != cnt_str:
                item_cnt.setText(cnt_str)

    def _on_stream_error(self, msg: str) -> None:
        QMessageBox.critical(self, "Lỗi luồng Video", msg)
        self._on_stream_ended()

    def _on_stream_ended(self) -> None:
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.worker.isRunning():
            self.worker.stop_stream()
        super().closeEvent(event)


def launch_desktop_app(pipeline: TrackingPipeline) -> int:
    app = QApplication.instance() or QApplication([])
    win = MainMonitorWindow(pipeline)
    win.show()
    return app.exec()
