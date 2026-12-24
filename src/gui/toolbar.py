from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QToolBar, QWidget


class Toolbar(QToolBar):
    def __init__(
            self,
            save_param: QAction,
            load_param: QAction,
            run: QAction,
            stop: QAction,
            parent: QWidget | None = None,
    ) -> None:
        super().__init__("Main Toolbar", parent)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addAction(save_param)
        self.addSeparator()
        self.addAction(load_param)
        self.addSeparator()
        self.addAction(run)
        self.addSeparator()
        self.addAction(stop)
