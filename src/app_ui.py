"""
[NHIỆM VỤ 4] Giao diện ứng dụng Desktop PyQt6 (src/app_ui.py).
- Phong cách tối giản, trung tính, chuẩn phần mềm kỹ thuật (không icon màu mè).
- Khung vẽ Video giữ đúng tỷ lệ khung hình, không tràn bố cục trên mọi độ phân giải.
- Bảng điểm danh thu gọn có thanh cuộn dọc (mở rộng linh hoạt khi số lượng thành viên tăng).
- Xử lý luồng video độc lập bằng QThread, tích hợp đăng ký mẫu ngoại hình (Gallery).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
import cv2
import numpy as np
from PyQt6.QtCore import QRect, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen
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
    QVBoxLayout,
    QWidget,
)

from src.config import (
    MEMBER_IDS,
    MEMBERS_INFO,
    OUTPUTS_DIR,
    ensure_directories,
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
    width: 10px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: #3E4451;
    min-height: 24px;
    border-radius: 4px;
    margin: 2px;
}
QScrollBar::handle:vertical:hover {
    background: #525965;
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
    """Cửa sổ chính của phần mềm Nhận diện & Truy vết thành viên Nhóm 12."""

    def __init__(self, pipeline: TrackingPipeline) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.pipeline.show_hud = False
        self.worker = VideoStreamWorker(self.pipeline)

        self.setWindowTitle("Nhóm 12 - Nhận diện và Truy vết Đối tượng (YOLOv8 + Re-ID + DeepSORT)")
        self.resize(1240, 720)
        self.setStyleSheet(CLEAN_DARK_STYLE)

        self._build_ui()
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

        # 3. Bảng điểm danh thu gọn có thanh cuộn dọc cố định (hỗ trợ mở rộng nhiều người)
        grp_att = QGroupBox("3. Danh sách Điểm danh")
        att_layout = QVBoxLayout(grp_att)
        att_layout.setContentsMargins(8, 8, 8, 8)

        self.tbl_members = QTableWidget(len(MEMBER_IDS), 5)
        self.tbl_members.setHorizontalHeaderLabels(["Họ và tên", "Trạng thái", "ID", "Cosine", "Mẫu"])
        self.tbl_members.setWordWrap(False)
        self.tbl_members.verticalHeader().setVisible(False)
        self.tbl_members.verticalHeader().setDefaultSectionSize(29)
        self.tbl_members.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_members.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tbl_members.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.tbl_members.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        # Khóa chiều cao gọn (~3.5 dòng) để luôn có thanh cuộn gọn gàng dù danh sách 5 hay 50 người
        self.tbl_members.setFixedHeight(132)

        header = self.tbl_members.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 5):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        att_layout.addWidget(self.tbl_members)
        right_panel.addWidget(grp_att)

        # 4. Quản lý mẫu ngoại hình (Gallery)
        grp_enr = QGroupBox("4. Dữ liệu Mẫu ngoại hình (Gallery)")
        enr_layout = QGridLayout(grp_enr)
        enr_layout.setHorizontalSpacing(8)
        enr_layout.setVerticalSpacing(6)

        enr_layout.addWidget(QLabel("Thành viên:"), 0, 0)
        self.cmb_enroll_member = QComboBox()
        for m_id in MEMBER_IDS:
            info = MEMBERS_INFO[m_id]
            self.cmb_enroll_member.addItem(f"{info['full_name']} ({info['mssv']})", m_id)
        enr_layout.addWidget(self.cmb_enroll_member, 0, 1)

        self.btn_quick_capture = QPushButton("Chụp 12 mẫu từ Camera")
        self.btn_import_photos = QPushButton("Nạp ảnh từ máy")
        enr_layout.addWidget(self.btn_quick_capture, 1, 0)
        enr_layout.addWidget(self.btn_import_photos, 1, 1)

        self.prg_enroll = QProgressBar()
        self.prg_enroll.setRange(0, 12)
        self.prg_enroll.setValue(0)
        self.prg_enroll.setFormat("Tiến độ thu mẫu: %v / %m")
        enr_layout.addWidget(self.prg_enroll, 2, 0, 1, 2)

        self.btn_rebuild_gallery = QPushButton("Quét thư mục gallery")
        self.btn_clear_member = QPushButton("Xóa mẫu người chọn")
        enr_layout.addWidget(self.btn_rebuild_gallery, 3, 0)
        enr_layout.addWidget(self.btn_clear_member, 3, 1)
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
        self.prg_enroll.setValue(0)
        self.worker.start_quick_enroll(member_id=member_id, num_samples=12)

    def _on_import_photos(self) -> None:
        member_id = self.cmb_enroll_member.currentData()
        files, _ = QFileDialog.getOpenFileNames(
            self,
            f"Chọn ảnh mẫu của {MEMBERS_INFO[member_id]['full_name']}",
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
            f"Đã nạp {len(crops)} ảnh vào hồ sơ {MEMBERS_INFO[member_id]['full_name']} (Tổng: {total} mẫu).",
        )

    def _on_rebuild_gallery(self) -> None:
        summary = self.pipeline.identifier.rebuild_gallery_from_folder()
        self._refresh_attendance_table()
        total_vecs = sum(summary.values())
        QMessageBox.information(
            self,
            "Hoàn tất",
            f"Đã quét thư mục data/dataset/gallery/ (Tổng: {total_vecs} mẫu).",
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

    def _refresh_attendance_table(self, status_dict: dict | None = None) -> None:
        if status_dict is None:
            status_dict = self.pipeline.attendance_status
        gallery_counts = self.pipeline.identifier.get_gallery_summary()

        # Chỉ làm mới danh sách dòng nếu số lượng thành viên thay đổi (hỗ trợ mở rộng sau này)
        if self.tbl_members.rowCount() != len(MEMBER_IDS):
            self.tbl_members.setRowCount(len(MEMBER_IDS))

        for row_idx, m_id in enumerate(MEMBER_IDS):
            info = MEMBERS_INFO[m_id]
            st = status_dict.get(m_id, {"present": False, "similarity": 0.0, "track_id": None})
            is_present = st["present"]

            item_name = QTableWidgetItem(info["full_name"])
            item_name.setForeground(QColor("#E5E7EB"))

            status_text = "Có mặt" if is_present else "Vắng"
            item_status = QTableWidgetItem(status_text)
            item_status.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if is_present:
                item_status.setBackground(QColor("#1E3329"))
                item_status.setForeground(QColor("#86EFAC"))
            else:
                item_status.setForeground(QColor("#6B7280"))

            trk_str = f"#{st['track_id']:02d}" if st["track_id"] is not None else "-"
            item_trk = QTableWidgetItem(trk_str)
            item_trk.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            sim_str = f"{st['similarity']:.2f}" if st["similarity"] > 0 else "-"
            item_sim = QTableWidgetItem(sim_str)
            item_sim.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            cnt_str = str(gallery_counts.get(m_id, 0))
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

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.worker.isRunning():
            self.worker.stop_stream()
        super().closeEvent(event)


def launch_desktop_app(pipeline: TrackingPipeline) -> int:
    app = QApplication.instance() or QApplication([])
    win = MainMonitorWindow(pipeline)
    win.show()
    return app.exec()
