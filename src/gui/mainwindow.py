import sys
from dataclasses import replace
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMenuBar,
    QSplitter,
)

from gui.parameter_panel import ParameterPanel
from gui.toolbar import Toolbar
from particleflow.config import AppConfig, load_config
from main import main

class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        self.setWindowTitle("ParticleFlow")
        self.resize(1100, 750)

        self.config = load_config("configs/default.toml")
        self.panel = ParameterPanel(self.config)
        self.panel.applied.connect(self.on_applied)

        self.preview = QLabel("Video Preview")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setTextFormat(Qt.TextFormat.PlainText)

        panel_width = 300
        splitter = QSplitter()
        splitter.addWidget(self.panel)
        splitter.addWidget(self.preview)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([panel_width, self.width() - panel_width])
        self.setCentralWidget(splitter)

        # ----------------- Toolbar Menu ----------------- #
        open_video_action = QAction("&Open Video…", self)
        open_video_action.setShortcut(QKeySequence(QKeySequence.StandardKey.Open))
        open_video_action.triggered.connect(self.open_video)

        save_param = QAction("&Save Config", self)
        save_param.triggered.connect(self.panel.save_param)

        load_param = QAction("&Load Config", self)
        load_param.triggered.connect(self.panel.load_param)

        run = QAction("&Run", self)
        run.triggered.connect(main)

        stop = QAction("&Stop", self)
        stop.triggered.connect(KeyboardInterrupt)

        toolbar = Toolbar(save_param, load_param, run, stop, self)
        self.addToolBar(toolbar)

        menu_bar = QMenuBar(self)
        self.setMenuBar(menu_bar)

        file_menu = QMenu("&File", menu_bar)
        file_menu.addAction(open_video_action)
        menu_bar.addMenu(file_menu)

        config_menu = QMenu("&Config", menu_bar)
        config_menu.addAction(save_param)
        config_menu.addAction(load_param)
        menu_bar.addMenu(config_menu)

        view_menu = QMenu("&View", menu_bar)
        view_menu.addAction(toolbar.toggleViewAction())
        menu_bar.addMenu(view_menu)

    def open_video(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Open Video",
            str(self.config.video.path.parent),
            "Video files (*.avi *.mp4 *.wmv);;All files (*)",
        )
        if not filename:
            return

        path = Path(filename)
        self.config = replace(self.config, video=replace(self.config.video, path=path))
        self.panel.config = self.config
        self.preview.setText(f"Selected video\n{path.name}")
        self.preview.setToolTip(str(path))

    def on_applied(self, config: AppConfig) -> None:
        if config.video.path != self.config.video.path:
            path = config.video.path
            self.preview.setText(f"Selected video\n{path.name}")
            self.preview.setToolTip(str(path))

        self.config = config
        status_bar = self.statusBar()
        if status_bar is not None:
            status_bar.showMessage("Parameters Applied", 3000)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.showMaximized()
    sys.exit(app.exec())