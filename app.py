"""PySide6 desktop preview for the shared YOLO pipeline."""

import sys
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
    QPushButton, QSizePolicy, QSpinBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from detector import Options, run_detection


class DetectionWorker(QThread):
    def __init__(self, options, parent):
        super().__init__(parent)
        self.options = options
        self.latest = None
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = run_detection(self.options, self.publish, self.isInterruptionRequested)
        except Exception as error:
            self.error = str(error) or type(error).__name__

    def publish(self, result):
        self.latest = result


class Preview(QLabel):
    def __init__(self):
        super().__init__("Choose a camera, image, or video to begin.")
        self.setObjectName("preview")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 250)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.image = None

    def show_frame(self, frame):
        height, width = frame.shape[:2]
        self.image = QImage(frame.data, width, height, frame.strides[0], QImage.Format.Format_BGR888).copy()
        self.scale_frame()

    def scale_frame(self):
        if self.image is not None:
            scaled = self.image.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.setPixmap(QPixmap.fromImage(scaled))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.scale_frame()


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-Time Object Detection")
        self.resize(1060, 660)
        self.worker = self.rendered = None
        self.closing = False
        self.output = Path.cwd() / "runs"
        self.preview = Preview()
        self.metrics = QLabel("Processing FPS —    Objects —")
        self.details = QLabel("Ready")
        self.details.setWordWrap(True)

        self.camera_index = QSpinBox()
        self.camera_index.setRange(0, 9)
        self.confidence = QDoubleSpinBox()
        self.confidence.setRange(0.01, 1.0)
        self.confidence.setSingleStep(0.05)
        self.confidence.setValue(0.35)
        self.preset = QComboBox()
        self.preset.addItem("Light · 320 px · every 3rd frame", "light")
        self.preset.addItem("Balanced · 480 px · every frame", "balanced")
        self.preset.addItem("Detail · 640 px · every frame", "detail")
        self.device = QComboBox()
        self.device.addItem("Auto · CUDA if available", "auto")
        self.device.addItem("CPU", "cpu")
        self.device.addItem("Apple GPU · MPS", "mps")
        self.save_media = QCheckBox("Save annotated media")
        self.save_csv = QCheckBox("Export detections to CSV")
        self.choose_output = QPushButton("Choose output folder")
        self.choose_output.clicked.connect(self.select_output)

        self.camera = QPushButton("Start camera")
        self.camera.setObjectName("primary")
        self.camera.clicked.connect(lambda: self.start(self.camera_index.value()))
        self.open_file = QPushButton("Open image or video")
        self.open_file.clicked.connect(self.select_file)
        self.stop = QPushButton("Stop")
        self.stop.setEnabled(False)
        self.stop.clicked.connect(self.request_stop)

        self.counts = QTableWidget(0, 2)
        self.counts.setHorizontalHeaderLabels(["Class", "Count"])
        header = self.counts.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.counts.verticalHeader().hide()
        self.counts.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.counts.setSelectionMode(QTableWidget.SelectionMode.NoSelection)

        container = QWidget()
        self.setCentralWidget(container)
        outer = QVBoxLayout(container)
        outer.setContentsMargins(22, 20, 22, 18)
        outer.setSpacing(12)
        heading = QLabel("Real-Time Object Detection")
        heading.setObjectName("title")
        outer.addWidget(heading)
        columns = QHBoxLayout()
        columns.setSpacing(14)
        outer.addLayout(columns, 1)
        preview_column = QVBoxLayout()
        preview_column.addWidget(self.preview, 1)
        preview_column.addWidget(self.metrics)
        columns.addLayout(preview_column, 1)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setMinimumWidth(305)
        panel = QVBoxLayout(sidebar)
        panel.addWidget(QLabel("Detection settings"))
        form = QFormLayout()
        form.addRow("Camera index", self.camera_index)
        form.addRow("Min. confidence", self.confidence)
        form.addRow("Preset", self.preset)
        form.addRow("Device", self.device)
        panel.addLayout(form)
        for control in (self.save_media, self.save_csv, self.choose_output, self.camera, self.open_file, self.stop):
            panel.addWidget(control)
        panel.addWidget(QLabel("Objects in this frame"))
        panel.addWidget(self.counts, 1)
        columns.addWidget(sidebar)
        outer.addWidget(self.details)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh_preview)
        self.settings = (self.camera_index, self.confidence, self.preset, self.device,
                         self.save_media, self.save_csv, self.choose_output, self.camera, self.open_file)
        self.setStyleSheet("""
            QMainWindow { background: #10191e; }
            QWidget { color: #e9f3f4; font-size: 13px; }
            #title { font-size: 24px; font-weight: 700; }
            #preview { background: #070e12; border: 1px solid #30464e; border-radius: 8px; }
            #sidebar { background: #17262d; border: 1px solid #30464e; border-radius: 8px; }
            QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {
                background: #253943; border: 1px solid #3a535f; border-radius: 5px; padding: 5px;
            }
            QPushButton:hover { background: #36505a; }
            QPushButton#primary { background: #9ae8cc; color: #102c23; font-weight: 700; }
            QPushButton:disabled, QPushButton#primary:disabled { background: #243039; color: #8e9ca4; }
            QTableWidget { background: #10191e; border: 1px solid #30464e; gridline-color: #30464e; }
            QHeaderView::section { background: #253943; color: #e9f3f4; padding: 4px; border: 0; }
        """)

    def select_output(self):
        directory = QFileDialog.getExistingDirectory(self, "Choose output folder", str(self.output.parent))
        if directory:
            self.output = Path(directory)
            self.details.setText(f"Output folder: {self.output}")

    def select_file(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open an image or video", "", "Media (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff *.mp4 *.mov *.avi *.mkv *.webm *.m4v);;All files (*)"
        )
        if filename:
            self.start(filename)

    def start(self, source):
        if self.worker is not None:
            return
        options = Options(source, self.confidence.value(), self.preset.currentData(),
                          device=self.device.currentData(), save=self.save_media.isChecked(),
                          csv=self.save_csv.isChecked(), output=self.output)
        self.rendered = None
        self.preview.image = None
        self.preview.setText("Loading YOLO and opening the source…")
        self.metrics.setText("Processing FPS —    Objects —")
        self.counts.setRowCount(0)
        self.details.setText("On first run, the model weights may need to download.")
        for widget in self.settings:
            widget.setEnabled(False)
        self.stop.setEnabled(True)
        self.worker = DetectionWorker(options, self)
        self.worker.finished.connect(self.finish)
        self.worker.start()
        self.timer.start(40)

    def request_stop(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.stop.setEnabled(False)
            self.details.setText("Stopping and finishing any exports…")

    def refresh_preview(self):
        if self.worker is None:
            return
        frame = self.worker.latest
        if frame is None or frame is self.rendered:
            return
        if self.rendered is None and self.stop.isEnabled():
            self.details.setText("Detecting objects…")
        self.preview.show_frame(frame.image)
        self.metrics.setText(f"Processing FPS {frame.fps:.1f}    Objects {frame.counts.total()}")
        if self.rendered is None or self.rendered.counts != frame.counts:
            self.counts.setRowCount(len(frame.counts))
            for row, (name, count) in enumerate(frame.counts.most_common()):
                self.counts.setItem(row, 0, QTableWidgetItem(name))
                self.counts.setItem(row, 1, QTableWidgetItem(str(count)))
        self.rendered = frame

    def finish(self):
        self.timer.stop()
        self.refresh_preview()
        worker = self.worker
        self.worker = None
        if worker.error:
            self.details.setText(f"Error: {worker.error}")
        else:
            result = worker.result
            message = f"Processed {result.frames} frame(s)."
            if result.output:
                message += f" Saved to {result.output.resolve()}"
            self.details.setText(message)
        if self.rendered is None:
            self.preview.setText("Choose a camera, image, or video to begin.")
        worker.deleteLater()
        for widget in self.settings:
            widget.setEnabled(True)
        self.stop.setEnabled(False)
        if self.closing:
            self.close()

    def closeEvent(self, event):
        if self.worker is not None:
            self.closing = True
            self.request_stop()
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    window = Window()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
