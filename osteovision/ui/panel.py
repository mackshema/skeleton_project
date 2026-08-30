"""Region selector and bone info side panel (design doc sections 8-9).

Clicking a region button dims every bone outside that region and expands
labelling to cover every bone within it, turning the overlay from a
general skeleton view into a focused teaching diagram for that area.
"""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QButtonGroup, QLabel, QPushButton, QVBoxLayout, QWidget

from core.skeleton import Bone
from render import theme
from render.labels import BoneCatalog


def apply_region_focus(bones: list[Bone], focus_region: str | None) -> None:
    """Sets each bone's opacity_multiplier in place: full opacity when
    unfocused or in the focused region, dimmed otherwise (design doc
    section 8, view mode 2)."""
    for bone in bones:
        bone.opacity_multiplier = 1.0 if focus_region is None or bone.group == focus_region else theme.DIMMED_ALPHA


class RegionPanel(QWidget):
    """One button per anatomical region plus a "Full skeleton" reset.
    Emits `region_selected(region_or_None)` on click and shows a
    description of a specific bone via `show_bone_info`."""

    region_selected = Signal(object)  # str | None

    def __init__(self, catalog: BoneCatalog | None = None, parent=None) -> None:
        super().__init__(parent)
        self._catalog = catalog or BoneCatalog()
        self._active_region: str | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        title = QLabel("Region focus")
        title.setStyleSheet("font-weight: bold; font-size: 14px; color: white;")
        layout.addWidget(title)

        self._button_group = QButtonGroup(self)
        self._button_group.setExclusive(True)

        all_button = QPushButton("Full skeleton")
        all_button.setCheckable(True)
        all_button.setChecked(True)
        all_button.clicked.connect(lambda: self._select(None))
        self._button_group.addButton(all_button)
        layout.addWidget(all_button)

        for region in theme.FOCUS_REGIONS:
            button = QPushButton(region)
            button.setCheckable(True)
            button.clicked.connect(lambda _checked, r=region: self._select(r))
            self._button_group.addButton(button)
            layout.addWidget(button)

        self._info_label = QLabel("Select a region to see details.")
        self._info_label.setWordWrap(True)
        self._info_label.setStyleSheet("color: rgb(210, 210, 210); padding-top: 10px;")
        layout.addWidget(self._info_label)
        layout.addStretch(1)

    def _select(self, region: str | None) -> None:
        self._active_region = region
        self._info_label.setText("Select a region to see details." if region is None else f"Focused on: {region}")
        self.region_selected.emit(region)

    @property
    def active_region(self) -> str | None:
        return self._active_region

    def show_bone_info(self, bone: Bone) -> None:
        info = self._catalog.lookup(bone.id)
        if info is None:
            return
        self._info_label.setText(
            f"<b>{info['english']}</b> (<i>{info['latin']}</i>)<br>{info['description']}"
        )
