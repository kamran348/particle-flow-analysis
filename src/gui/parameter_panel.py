import json
from dataclasses import fields
from datetime import datetime
from pathlib import Path

import tomli_w
from PyQt6.QtCore import QIODevice, QSaveFile, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from particleflow.config import AppConfig, config_from_dict, load_config

_SECTIONS = (
    "video",
    "preprocessing",
    "detection",
    "tracking",
    "selection",
    "calibration",
    "grid",
    "exclusion",
)

_LABELS = {
    "step": "Frame Step",
    "fps_override": "FPS Override",
    "median_size": "Median Size",
    "background_size": "Background (px)",
    "clahe_clip_limit": "CLAHE Clip Limit",
    "diameter": "Diameter (px)",
    "separation": "Separation",
    "search_range": "Search Range (px)",
    "min_observed_fraction": "Min. Observed Fraction",
    "mm_per_pixel": "Scale (mm/px)",
    "cell_size_px": "Cell Size (px)",
    "padding": "Padding (px)",
}

_CHOICES ={
    "speed_mode": [
        ("Per segment", "segment"),
        ("Track Median", "track_median"),
    ],
    "direction": [
        ("All", "all"),
        ("Inward", "inward"),
    ],
    "overlay_colors": [
        ("None", []),
        ("Red", ["red"]),
        ("Green", ["green"]),
        ("Red + Green", ["red", "green"]),
    ],
}


class ParameterPanel(QWidget):
    applied = pyqtSignal(object)
    def __init__(self, config: AppConfig, parent=None):
        super().__init__(parent)

        self.config = config
        self.readers = {}

        self.setMinimumWidth(200)

        # Main vertical layout
        layout = QVBoxLayout(self)
        title = QLabel("<b>PARAMETERS</b>")
        layout.addWidget(title)

        # Create parameter tree
        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)

        header = self.tree.header()
        if header is None:
            raise RuntimeError("The parameter tree has no header.")

        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        layout.addWidget(self.tree, 1)

        # Convert the current configuration into a dict.
        self._populate_tree(config)

        button = QPushButton("Apply Parameters")
        button.clicked.connect(self.apply_param)
        layout.addWidget(button)

    def _populate_tree(self, config: AppConfig) -> None:
        self.readers.clear()
        self.tree.clear()

        data = config.to_dict()
        for section in _SECTIONS:
            group = QTreeWidgetItem(self.tree, [section.title()])
            group.setFirstColumnSpanned(True)

            font = group.font(0)
            font.setBold(True)
            group.setFont(0, font)

            for field in fields(getattr(config, section)):
                key = field.name
                if key == "path":
                    continue

                label = _LABELS.get(key, key.replace("_", " ").capitalize())
                row = QTreeWidgetItem(group, [label])
                editor, read = self._editor(key, data[section][key], field.default)
                self.tree.setItemWidget(row, 1, editor)
                self.readers[section, key] = read

            group.setExpanded(section in _SECTIONS[:3])

    def _editor(self, key, value, default):
        """Create an appropriate input widget for a parameter."""

        if key in _CHOICES:
            combo = QComboBox()

            for title, option in _CHOICES[key]:
                selected = option == value

                if key == "overlay_colors":
                    selected = set(option) == set(value)

                combo.addItem(title, value if selected else option)

                if selected:
                    combo.setCurrentIndex(combo.count() - 1)
            return combo, combo.currentData

        # Integer Parameters
        if isinstance(default, int) and value <= 2_147_483_647:
            spin = QSpinBox()
            spin.setRange(0, 2_147_483_647)

            if key == "diameter":
                spin.setSingleStep(2)

            if key == "stop_frame":
                spin.setSpecialValueText("End of Video")

            if key in ("median_size", "background_size"):
                spin.setSpecialValueText("Off")
                spin.setToolTip("Use 0 to disable, or an odd integer of at least 3.")

            spin.setValue(value)
            return spin, spin.value

        # Exclusion Rectangles
        if key == "rectangles":
            edit = QLineEdit(json.dumps(value))
            edit.setToolTip(
                "Use [] or [[10, 20, 40, 60]] in pixels."
                "Coordinates are left, top, right, bottom"
            )

            def read_boxes():
                boxes = json.loads(edit.text())

                if not isinstance(boxes, list) or not all(isinstance(box, list) for box in boxes):
                    raise ValueError("Expected a list of rectangles.")

                return boxes
            return edit, read_boxes

        # Decimal parameters and large integer values
        edit = QLineEdit(str(value))

        if key in ("min_speed", "max_speed"):
            edit.setToolTip(
                "Use mm/s when calibrated, otherwise px/s. "
                "A maximum of 0 is unlimited."
            )

        if key == "mm_per_pixel":
            edit.setToolTip(
                "Set to 0 to keep pixel units."
            )

        if key == "fps_override":
            edit.setToolTip(
                "Set to 0 to use the video's frame rate."
            )

        parse = type(default)

        return edit, lambda: parse(edit.text())

    def read_config(self) -> AppConfig:
        """Read and validate the current parameter values."""
        data = self.config.to_dict()

        for (section, key), read in self.readers.items():
            try:
                data[section][key] = read()

            except ValueError as error:
                raise ValueError(f"{section}.{key}: {error}") from error
        return config_from_dict(data)

    def save_param(self) -> None:
        """Save current parameters configuration as TOML."""
        try:
            config = self.read_config()
        except ValueError as error:
            QMessageBox.warning(self, "Invalid Parameters", str(error))
            return

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        dialog = QFileDialog(self, "Save Config")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setNameFilter("TOML config (*.toml)")
        dialog.setDefaultSuffix("toml")
        config_dir = Path(__file__).resolve().parents[2] / "configs"
        dialog.setDirectory(str(config_dir))
        dialog.selectFile(f"{timestamp}.toml")

        if not dialog.exec():
            return

        data = tomli_w.dumps(config.to_dict()).encode("utf-8")
        output = QSaveFile(dialog.selectedFiles()[0])
        if not output.open(QIODevice.OpenModeFlag.WriteOnly):
            QMessageBox.critical(self, "Could Not Save Config!", output.errorString())
            return

        if output.write(data) != len(data):
            error = output.errorString()
            output.cancelWriting()
            QMessageBox.critical(self, "Could Not Save Config!", error)
            return

        if not output.commit():
            QMessageBox.critical(self, "Could Not Save Config!", output.errorString())


    def load_param(self) -> None:
        """Load a TOML configuration into the parameter panel."""
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Load Config",
            "configs",
            "TOML config (*.toml)",
        )
        if not filename:
            return

        try:
            config = load_config(filename)
        except (OSError, ValueError, TypeError, OverflowError) as error:
            QMessageBox.warning(self, "Could Not Load Config", str(error))
            return

        self._populate_tree(config)
        self.config = config

    def apply_param(self) -> None:
        """Validate the current editor values and send them to MainWindow."""
        try:
            config = self.read_config()
        except ValueError as error:
            QMessageBox.warning(self, "Invalid Parameters", str(error))
            return

        self.config = config
        self.applied.emit(config)
