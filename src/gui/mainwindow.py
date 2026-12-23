import sys

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QSplitter,
)

from gui.parameter_panel import ParameterPanel
from particleflow.config import load_config


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("ParticleFlow")
        self.resize(1100, 750)

        # Load toml config
        self.config = load_config("configs/default.toml")

        self.panel = ParameterPanel(self.config)
        self.panel.applied.connect(self.on_applied)

        preview = QLabel("Video Preview")
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Change this to adjust the parameters panel
        panel_width = 300
        splitter = QSplitter()
        splitter.addWidget(self.panel)
        splitter.addWidget(preview)

        # Keep the parameter panel width stable
        splitter.setStretchFactor(0, 0)

        # Allocate additional space to the video viewer
        splitter.setStretchFactor(1, 1)

        splitter.setSizes([
            panel_width,
            self.width() - panel_width,
        ])

        self.setCentralWidget(splitter)

    def on_applied(self, config):
        """Receive the validated configuration from the panel."""
        self.config = config
        status_bar = self.statusBar()
        if status_bar is not None:
            status_bar.showMessage("Parameters Applied", 3000)

if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = MainWindow()
    window.showMaximized()

    sys.exit(app.exec())
