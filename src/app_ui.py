"""
[NHIỆM VỤ 4] Giao diện ứng dụng Desktop PyQt6 chuyên nghiệp (src/app_ui.py).
- Xử lý luồng video bất đồng bộ bằng QThread (không gây đơ giao diện).
- Hỗ trợ Webcam trực tiếp, File Video (.mp4/.avi), ghi xuất video kết quả & nhật ký CSV.
- Bảng điểm danh thời gian thực cho 5 thành viên Nhóm 12 + Cảnh báo người lạ (Unknown).
- Tích hợp Quick Gallery Enrollment: chụp mẫu trực tiếp từ Camera HOẶC nạp ảnh từ máy tính.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
import cv2
import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPixmap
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
    QSlider,
    QTableWidget,
    QTableWidgetItem,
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
    ensure_directories,
)
from src.pipeline import AttendanceCSVLogger, TrackingPipeline


DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0F172A;
    color: #E2E8F0;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 13px;
}
QGroupBox {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 8px;
    margin-top: 10px;
    padding-top: 12px;
    font-weight: bold;
    color: #93C5FD;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QPushButton {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    padding: 7px 12px;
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
QComboBox {
    background-color: #0F172A;
    border: 1px solid #475569;
    border-radius: 5px;
    padding: 5px 8px;
    color: #F8FAFC;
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
    padding: 6px;
    border: none;
}
QProgressBar {
    background-color: #0F172A;
    border: 1px solid #334155;
    border-radius: 5px;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #10B981;
    border-radius: 4px;
}
"""


class VideoStreamWorker(QThread):
    """Luồng xử lý video & AI độc lập tránh làm nghẽn giao diện chính."""

    frame_ready = pyqtSignal(np.ndarray, dict, int, float, int)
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

            # Xử lý thu thập mẫu nhanh nếu đang bật Quick Enrollment
            if self._enroll_member_id is not None:
                self._enroll_frame_gap += 1
                raw_dets = self.pipeline.last_raw_detections
                # Lấy mẫu cách nhau mỗi 3 frame để có sự đa dạng nhẹ về tư thế
                if self._enroll_frame_gap >= 3 and len(raw_dets) > 0:
                    self._enroll_frame_gap = 0
                    # Chọn người có diện tích Bounding Box lớn nhất (đứng gần camera nhất)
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

            # Ghi nhật ký định kỳ mỗi 15 frame (~0.5 giây) để file CSV gọn nhẹ
            if self.pipeline.frame_idx % 15 == 1 and active_tracks:
                csv_logger.log_tracks(self.pipeline.frame_idx, active_tracks)

            # Ghi xuất video nếu người dùng bật tùy chọn
            if self.record_output:
                if video_writer is None:
                    h_v, w_v = vis_frame.shape[:2]
                    ts_name = datetime.now().strftime("demo_%Y%m%d_%H%M%S.mp4")
                    out_path = OUTPUTS_DIR / ts_name
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (w_v, h_v))
                video_writer.write(vis_frame)

            status_snapshot = {k: dict(v) for k, v in self.pipeline.attendance_status.items()}
            self.frame_ready.emit(
                vis_frame,
                status_snapshot,
                self.pipeline.stranger_count,
                fps_val,
                len(active_tracks),
            )

        if video_writer is not None:
            video_writer.release()
        cap.release()
        self.stream_ended.emit()


class MainMonitorWindow(QMainWindow):
    """Cửa sổ chính của Hệ thống Nhận diện & Truy vết 5 Thành viên Nhóm 12."""

    def __init__(self, pipeline: TrackingPipeline) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.worker = VideoStreamWorker(self.pipeline)

        self.setWindowTitle(
            "Nhóm 12 - Hệ thống Nhận diện & Truy vết 5 Thành viên qua Đặc điểm Hình dáng (YOLOv8 + Re-ID + DeepSORT)"
        )
        self.resize(1460, 860)
        self.setStyleSheet(DARK_STYLESHEET)

        self._build_ui()
        self._connect_signals()
        self._refresh_attendance_table()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(14)

        # ==================== CỘT TRÁI: MÀN HÌNH GIÁM SÁT VIDEO ====================
        left_panel = QVBoxLayout()
        left_panel.setSpacing(10)

        # Thanh tiêu đề & Cảnh báo người lạ
        header_frame = QFrame()
        header_frame.setStyleSheet("background-color: #1E293B; border-radius: 8px; padding: 6px;")
        header_layout = QHBoxLayout(header_frame)

        self.lbl_status_info = QLabel("Trạng thái: Sẵn sàng | Chế độ: DeepSORT | FPS: 0.0")
        self.lbl_status_info.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        header_layout.addWidget(self.lbl_status_info)

        header_layout.addStretch()

        self.lbl_alert_banner = QLabel("AN NINH BÌNH THƯỜNG")
        self.lbl_alert_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_alert_banner.setMinimumWidth(270)
        self.lbl_alert_banner.setStyleSheet(
            "background-color: #065F46; color: #ECFDF5; font-weight: bold; padding: 6px 14px; border-radius: 6px;"
        )
        header_layout.addWidget(self.lbl_alert_banner)
        left_panel.addWidget(header_frame)

        # Khung hiển thị luồng Video
        self.video_label = QLabel(
            "CHƯA MỞ NGUỒN VIDEO\n\n"
            "• Nhấn [Mở Webcam Trực Tiếp] hoặc [Chọn File Video (.mp4)] ở bảng bên phải để bắt đầu.\n"
            "• Có thể dùng [Chụp Mẫu Nhanh] hoặc [Nạp Ảnh Mẫu Từ Máy] để đăng ký ngoại hình 5 thành viên tức thì."
        )
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(860, 560)
        self.video_label.setStyleSheet(
            "background-color: #020617; border: 2px solid #334155; border-radius: 10px; color: #94A3B8; font-size: 14px;"
        )
        left_panel.addWidget(self.video_label, stretch=1)

        root_layout.addLayout(left_panel, stretch=7)

        # ==================== CỘT PHẢI: BẢNG ĐIỀU KHIỂN & ĐIỂM DANH ====================
        right_panel = QVBoxLayout()
        right_panel.setSpacing(10)

        # 1. Nhóm Điều khiển Nguồn Video
        grp_source = QGroupBox("1. Điều Khiển Nguồn Camera / Video")
        src_layout = QGridLayout(grp_source)

        self.btn_webcam = QPushButton("🎥 Mở Webcam Trực Tiếp")
        self.btn_open_video = QPushButton("📂 Chọn File Video (.mp4)")
        self.btn_pause = QPushButton("⏸ Tạm dừng")
        self.btn_pause.setObjectName("btnSecondary")
        self.btn_pause.setEnabled(False)

        self.btn_stop = QPushButton("⏹ Dừng luồng")
        self.btn_stop.setObjectName("btnDanger")
        self.btn_stop.setEnabled(False)

        self.chk_record = QCheckBox("Ghi xuất Video (outputs/)")
        self.chk_trajectory = QCheckBox("Vẽ đường quỹ đạo di chuyển")
        self.chk_trajectory.setChecked(True)

        src_layout.addWidget(self.btn_webcam, 0, 0)
        src_layout.addWidget(self.btn_open_video, 0, 1)
        src_layout.addWidget(self.btn_pause, 1, 0)
        src_layout.addWidget(self.btn_stop, 1, 1)
        src_layout.addWidget(self.chk_trajectory, 2, 0)
        src_layout.addWidget(self.chk_record, 2, 1)
        right_panel.addWidget(grp_source)

        # 2. Nhóm Cấu hình Mô hình & Ngưỡng
        grp_config = QGroupBox("2. Cấu Hình Mô Hình AI & Ngưỡng Định Danh")
        cfg_layout = QGridLayout(grp_config)

        cfg_layout.addWidget(QLabel("Mạng Re-ID (Mục 1):"), 0, 0)
        self.cmb_backbone = QComboBox()
        self.cmb_backbone.addItem("MobileNetV3-Large (Nhanh - Tối ưu CPU)", "mobilenet_v3_large")
        self.cmb_backbone.addItem("ResNet-50 (Độ chính xác cao)", "resnet50")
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

        right_panel.addWidget(grp_config)

        # 3. Nhóm Bảng Điểm danh 5 Thành viên Nhóm 12
        grp_att = QGroupBox("3. Bảng Giám Sát & Điểm Danh 5 Thành Viên Nhóm 12")
        att_layout = QVBoxLayout(grp_att)

        self.tbl_members = QTableWidget(len(MEMBER_IDS), 5)
        self.tbl_members.setHorizontalHeaderLabels(["Họ và tên", "Trạng thái", "ID", "Cosine", "Mẫu Gallery"])
        self.tbl_members.verticalHeader().setVisible(False)
        self.tbl_members.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_members.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        header = self.tbl_members.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 5):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        att_layout.addWidget(self.tbl_members)
        right_panel.addWidget(grp_att, stretch=1)

        # 4. Nhóm Đăng ký nhanh Hồ sơ Mẫu (Quick Gallery Enrollment)
        grp_enroll = QGroupBox("4. Đăng Ký Mẫu Ngoại Hình (Quick Gallery Enrollment)")
        enr_layout = QGridLayout(grp_enroll)

        enr_layout.addWidget(QLabel("Chọn thành viên:"), 0, 0)
        self.cmb_enroll_member = QComboBox()
        for m_id in MEMBER_IDS:
            info = MEMBERS_INFO[m_id]
            self.cmb_enroll_member.addItem(f"{info['full_name']} ({info['mssv']})", m_id)
        enr_layout.addWidget(self.cmb_enroll_member, 0, 1)

        self.btn_quick_capture = QPushButton("📸 Chụp 12 Mẫu Từ Camera")
        self.btn_quick_capture.setObjectName("btnSuccess")
        self.btn_import_photos = QPushButton("🖼 Nạp Ảnh Mẫu Từ Máy")
        enr_layout.addWidget(self.btn_quick_capture, 1, 0)
        enr_layout.addWidget(self.btn_import_photos, 1, 1)

        self.prg_enroll = QProgressBar()
        self.prg_enroll.setRange(0, 12)
        self.prg_enroll.setValue(0)
        self.prg_enroll.setFormat("Tiến độ thu thập mẫu: %v / %m")
        enr_layout.addWidget(self.prg_enroll, 2, 0, 1, 2)

        self.btn_rebuild_gallery = QPushButton("🔄 Quét lại thư mục dataset/gallery")
        self.btn_rebuild_gallery.setObjectName("btnSecondary")
        self.btn_clear_member = QPushButton("🗑 Xóa mẫu người chọn")
        self.btn_clear_member.setObjectName("btnDanger")
        enr_layout.addWidget(self.btn_rebuild_gallery, 3, 0)
        enr_layout.addWidget(self.btn_clear_member, 3, 1)

        right_panel.addWidget(grp_enroll)

        root_layout.addLayout(right_panel, stretch=4)

    def _connect_signals(self) -> None:
        self.btn_webcam.clicked.connect(self._on_start_webcam)
        self.btn_open_video.clicked.connect(self._on_open_video_file)
        self.btn_pause.clicked.connect(self._on_toggle_pause)
        self.btn_stop.clicked.connect(self._on_stop_stream)

        self.chk_trajectory.toggled.connect(self._on_toggle_trajectory)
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
        self._on_stream_ended()

    def _on_toggle_trajectory(self, checked: bool) -> None:
        self.pipeline.draw_trajectory = checked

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
                "Chưa mở Camera/Video",
                "Vui lòng nhấn [Mở Webcam Trực Tiếp] hoặc [Chọn File Video] trước, "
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
            # Dùng YOLOv8 tự động cắt vùng cơ thể nếu là ảnh chụp khung rộng; nếu đã là ảnh crop thì lấy trực tiếp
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

    def _on_frame_ready(
        self,
        vis_bgr: np.ndarray,
        status_dict: dict,
        stranger_count: int,
        fps: float,
        active_count: int,
    ) -> None:
        # Chuyển đổi BGR -> QPixmap hiển thị lên màn hình
        rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        q_img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        scaled_pix = QPixmap.fromImage(q_img).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(scaled_pix)

        mode_str = self.pipeline.tracker.mode.upper()
        weight_tag = "Fine-tuned" if self.pipeline.identifier.is_finetuned else "Pretrained+Stripe"
        self.lbl_status_info.setText(
            f"FPS: {fps:4.1f}  |  Tracker: {mode_str}  |  Re-ID: {weight_tag}  |  Người trong khung: {active_count}"
        )

        if stranger_count > 0:
            self.lbl_alert_banner.setText(f"⚠ CẢNH BÁO: PHÁT HIỆN {stranger_count} NGƯỜI LẠ (UNKNOWN)")
            self.lbl_alert_banner.setStyleSheet(
                "background-color: #DC2626; color: #FFFFFF; font-weight: bold; padding: 6px 14px; border-radius: 6px;"
            )
        else:
            self.lbl_alert_banner.setText("✓ AN NINH BÌNH THƯỜNG")
            self.lbl_alert_banner.setStyleSheet(
                "background-color: #065F46; color: #ECFDF5; font-weight: bold; padding: 6px 14px; border-radius: 6px;"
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

    def closeEvent(self, event) -> None:
        if self.worker.isRunning():
            self.worker.stop_stream()
        super().closeEvent(event)


def launch_desktop_app(pipeline: TrackingPipeline) -> int:
    app = QApplication.instance() or QApplication([])
    win = MainMonitorWindow(pipeline)
    win.show()
    return app.exec()
