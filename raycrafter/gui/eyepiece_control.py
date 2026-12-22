"""The eyepiece control every telescope instrument shares (#419).

One block of controls, in the Newtonian's dialog and in the refractor's and the SCT's: the
eyepiece (none for the focal plane, a generated Plössl, Kellner or Erfle with the magnification
it gives, or a form at a focal length of the user's), the view (focal plane, eyepiece or
eyepiece and eye) and, for a telescope without a barrel input of its own, the eyepiece size.
It reads and writes the inputs of ``raycrafter.core.eyepieces`` (``values``, ``set_values``);
the dialog that holds it rebuilds the instrument on OK. The magnification, true field, exit
pupil and the warnings are shown under it (``readout``), worked out by
``raycrafter.core.eyepieces.readout``.

The focal length box of a custom eyepiece keeps its room when it is not wanted, so that
choosing a standard eyepiece moves nothing.

``EyepieceBar`` is the compact version on the context bar (#459): the eyepiece and the view
only, each choice rebuilding the instrument at once.
"""

from __future__ import annotations

from collections.abc import Mapping

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QWidget

from raycrafter import palette
from raycrafter.core import eyepieces
from raycrafter.core.instrument_kinds import InstrumentResult
from raycrafter.core.state import InstrumentInput
from raycrafter.gui.bar_controls import drop_down, number_box, page_row

NONE_TEXT = "None (focal plane)"
FOCAL_PLANE_LABEL = "Focal plane"
VIEW_LABELS = {
    eyepieces.FOCAL_PLANE: FOCAL_PLANE_LABEL,
    **dict(zip(eyepieces.VIEWS, eyepieces.VIEW_LABELS, strict=True)),
}
CUSTOM_PREFIX = "custom:"
BOX_WIDTH_PX = 233
READOUT_HEIGHT_LINES = 7  # room for the figures and every warning under them
BAR_EYEPIECE_WIDTH_PX = 160  # holds "15 mm Erfle, 14403×" (the Hubble's) on the context bar
BAR_VIEW_WIDTH_PX = 136  # holds "Eyepiece and eye"


class EyepieceControl(QWidget):
    """The eyepiece, its view and (optionally) its size.

    Parameters
    ----------
    with_barrel : bool
        Also ask for the eyepiece size (``eyepiece_barrel``): for a telescope with no barrel
        input of its own.

    Signals
    -------
    changed
        Any choice changed.
    """

    changed = pyqtSignal()

    def __init__(self, with_barrel: bool = False) -> None:
        super().__init__()
        self.telescope_focal_length_mm: float | None = None
        self._last_view = eyepieces.EYEPIECE_VIEW
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setVerticalSpacing(9)
        form.setHorizontalSpacing(10)

        self.eyepiece = drop_down(BOX_WIDTH_PX)
        self.eyepiece.setToolTip("Eyepiece")
        self.eyepiece.addItem(NONE_TEXT, eyepieces.NO_EYEPIECE)
        for form_key, focal_length_mm, _text in eyepieces.entries(100.0):
            self.eyepiece.addItem("", f"{form_key}:{focal_length_mm:g}")
        for form_key, eyepiece_form in eyepieces.FORMS.items():
            self.eyepiece.addItem(f"Custom {eyepiece_form.label}…", CUSTOM_PREFIX + form_key)
        form.addRow("Eyepiece", self.eyepiece)

        self.custom_label = QLabel("Focal length")
        self.custom = number_box(126, eyepieces.FOCAL_LENGTH_RANGE_MM, 1, " mm")
        self.custom.setSingleStep(1.0)
        self.custom.setKeyboardTracking(True)
        self.custom.setValue(eyepieces.DEFAULT_FOCAL_LENGTH_MM)
        self.custom.setToolTip("Eyepiece focal length")
        for widget in (self.custom_label, self.custom):
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True)  # choosing a standard eyepiece moves nothing
            widget.setSizePolicy(policy)
        # In a row of its own that is always shown: a form layout drops the room of a hidden
        # row, a box layout keeps it.
        custom_row = QWidget()
        row = QHBoxLayout(custom_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        row.addWidget(self.custom_label)
        row.addStretch()
        row.addWidget(self.custom)
        form.addRow(custom_row)

        self.view = drop_down(BOX_WIDTH_PX)
        self.view.setToolTip("What the instrument shows")
        for key, label in VIEW_LABELS.items():
            self.view.addItem(label, key)
        form.addRow("View", self.view)

        self.barrel = None
        if with_barrel:
            self.barrel = drop_down(BOX_WIDTH_PX)
            self.barrel.setToolTip("Largest eyepiece")
            for name in eyepieces.BARRELS:
                self.barrel.addItem(name, name)
            form.addRow("Eyepiece size", self.barrel)

        self.results = QLabel()
        self.results.setWordWrap(True)
        self.results.setFixedHeight(READOUT_HEIGHT_LINES * self.results.fontMetrics().lineSpacing())
        self.results.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        form.addRow(self.results)

        self._show_entry_texts()
        self._update_custom_box()
        self.eyepiece.currentIndexChanged.connect(self._eyepiece_changed)
        self.view.currentIndexChanged.connect(self._view_changed)
        self.custom.valueChanged.connect(self.changed)
        if self.barrel is not None:
            self.barrel.currentIndexChanged.connect(self.changed)

    # ------------------------------------------------------------------ what it shows

    def set_telescope_focal_length(self, focal_length_mm: float | None) -> None:
        """Put the magnification of each standard eyepiece in its entry (None: leave it out,
        as the telescope cannot be made)."""
        self.telescope_focal_length_mm = focal_length_mm
        self._show_entry_texts()

    def _show_entry_texts(self) -> None:
        for index in range(self.eyepiece.count()):
            data = str(self.eyepiece.itemData(index))
            if data == eyepieces.NO_EYEPIECE or data.startswith(CUSTOM_PREFIX):
                continue
            self.eyepiece.setItemText(index, _entry_text(data, self.telescope_focal_length_mm))

    def readout(self, results: list[InstrumentResult]) -> None:
        """Show the magnification, true field and exit pupil in ``results`` (an empty list for
        the focal plane, which shows nothing), and any warning under them in the warning
        colour."""
        figures = [
            result.text()
            for result in results
            if result.name in ("magnification", "true_field_deg", "exit_pupil_mm")
        ]
        warnings = [result.text() for result in results if result.warning]
        text = ", ".join(figures)
        if warnings:
            text += "\n" + "\n".join(warnings)
        self.results.setText(text)
        self.results.setToolTip(text)
        self.results.setStyleSheet(f"color: {palette.WARNING_TEXT};" if warnings else "")

    # ------------------------------------------------------------------ the inputs

    def values(self) -> dict[str, InstrumentInput]:
        """The inputs the controls show: ``eyepiece``, ``eyepiece_focal_length_mm``,
        ``eyepiece_view`` (and ``eyepiece_barrel`` if asked for)."""
        data = str(self.eyepiece.currentData())
        if data == eyepieces.NO_EYEPIECE:
            form_key, focal_length_mm = eyepieces.NO_EYEPIECE, self.custom.value()
        elif data.startswith(CUSTOM_PREFIX):
            form_key, focal_length_mm = data[len(CUSTOM_PREFIX) :], self.custom.value()
        else:
            form_key, focal = data.split(":")
            focal_length_mm = float(focal)
        view = self.view.currentData()
        values: dict[str, InstrumentInput] = {
            "eyepiece": form_key,
            "eyepiece_focal_length_mm": focal_length_mm,
            "eyepiece_view": self._last_view if view == eyepieces.FOCAL_PLANE else view,
        }
        if self.barrel is not None:
            values["eyepiece_barrel"] = self.barrel.currentData()
        return values

    def set_values(self, inputs: Mapping[str, InstrumentInput]) -> None:
        """Show these inputs (those missing are the defaults), without emitting ``changed``."""
        form_key = str(inputs.get("eyepiece", eyepieces.NO_EYEPIECE))
        focal_length_mm = float(
            inputs.get("eyepiece_focal_length_mm", eyepieces.DEFAULT_FOCAL_LENGTH_MM)
        )
        self._last_view = str(inputs.get("eyepiece_view", eyepieces.EYEPIECE_VIEW))
        self.blockSignals(True)
        for box in (self.eyepiece, self.view, self.custom, *([self.barrel] if self.barrel else [])):
            box.blockSignals(True)
        self.custom.setValue(focal_length_mm)
        standard = f"{form_key}:{focal_length_mm:g}"
        if form_key == eyepieces.NO_EYEPIECE:
            data = eyepieces.NO_EYEPIECE
        elif self.eyepiece.findData(standard) >= 0:
            data = standard
        else:
            data = CUSTOM_PREFIX + form_key
        self.eyepiece.setCurrentIndex(self.eyepiece.findData(data))
        shown = eyepieces.view_of({"eyepiece": form_key, "eyepiece_view": self._last_view})
        self.view.setCurrentIndex(self.view.findData(shown))
        if self.barrel is not None:
            barrel = str(inputs.get("eyepiece_barrel", eyepieces.BARRELS[0]))
            self.barrel.setCurrentIndex(self.barrel.findData(barrel))
        for box in (self.eyepiece, self.view, self.custom, *([self.barrel] if self.barrel else [])):
            box.blockSignals(False)
        self.blockSignals(False)
        self._update_custom_box()

    # ------------------------------------------------------------------ the user's choices

    def _update_custom_box(self) -> None:
        wanted = str(self.eyepiece.currentData()).startswith(CUSTOM_PREFIX)
        self.custom.setVisible(wanted)
        self.custom_label.setVisible(wanted)

    def _eyepiece_changed(self) -> None:
        """An eyepiece with the focal plane shown brings up the view last used; none goes
        back to the focal plane."""
        data = str(self.eyepiece.currentData())
        none = data == eyepieces.NO_EYEPIECE
        if not none and not data.startswith(CUSTOM_PREFIX):
            self.custom.blockSignals(True)  # a custom eyepiece starts from this one
            self.custom.setValue(float(data.split(":")[1]))
            self.custom.blockSignals(False)
        self.view.blockSignals(True)
        if none:
            self.view.setCurrentIndex(self.view.findData(eyepieces.FOCAL_PLANE))
        elif self.view.currentData() == eyepieces.FOCAL_PLANE:
            self.view.setCurrentIndex(self.view.findData(self._last_view))
        self.view.blockSignals(False)
        self._update_custom_box()
        self.changed.emit()

    def _view_changed(self) -> None:
        """The focal plane means no eyepiece; any other view needs one (the last chosen, else
        a 25 mm Plössl)."""
        view = self.view.currentData()
        self.eyepiece.blockSignals(True)
        if view == eyepieces.FOCAL_PLANE:
            self.eyepiece.setCurrentIndex(self.eyepiece.findData(eyepieces.NO_EYEPIECE))
        else:
            self._last_view = view
            if self.eyepiece.currentData() == eyepieces.NO_EYEPIECE:
                default = f"plossl:{eyepieces.DEFAULT_FOCAL_LENGTH_MM:g}"
                self.eyepiece.setCurrentIndex(self.eyepiece.findData(default))
        self.eyepiece.blockSignals(False)
        self._update_custom_box()
        self.changed.emit()


class EyepieceBar(QWidget):
    """The eyepiece and the view on the context bar (#459): two drop-downs, for switching
    without opening the telescope's dialog.

    The eyepiece drop-down lists None (the focal plane) and the standard eyepieces with their
    magnification; a custom eyepiece on the instrument is listed after them while it is there
    (it is made in the dialog). The view drop-down is that of ``EyepieceControl``, with the
    same pairing: the focal plane means no eyepiece, an eyepiece brings back the view last
    used, and a view with no eyepiece takes a 25 mm Plössl.

    Signals
    -------
    changed(dict)
        The user chose: the ``eyepiece*`` inputs to rebuild with (``eyepieces``).
    """

    changed = pyqtSignal(dict)

    def __init__(self) -> None:
        super().__init__()
        self.telescope_focal_length_mm: float | None = None
        self._last_view = eyepieces.EYEPIECE_VIEW
        self._custom_data: str | None = None  # the entry of a custom eyepiece, while listed
        layout = page_row(self)

        self.eyepiece = drop_down(BAR_EYEPIECE_WIDTH_PX)
        self.eyepiece.setToolTip("Eyepiece")
        self.eyepiece.addItem(NONE_TEXT, eyepieces.NO_EYEPIECE)
        for form_key, focal_length_mm, _text in eyepieces.entries(100.0):
            self.eyepiece.addItem("", f"{form_key}:{focal_length_mm:g}")
        layout.addWidget(self.eyepiece)

        self.view = drop_down(BAR_VIEW_WIDTH_PX)
        self.view.setToolTip("What the instrument shows")
        for key, label in VIEW_LABELS.items():
            self.view.addItem(label, key)
        layout.addWidget(self.view)

        self.eyepiece.currentIndexChanged.connect(self._eyepiece_changed)
        self.view.currentIndexChanged.connect(self._view_changed)

    def set_values(
        self, inputs: Mapping[str, InstrumentInput], telescope_focal_length_mm: float | None
    ) -> None:
        """Show the instrument's eyepiece inputs and the magnifications its focal length
        gives (None: leave them out), without emitting ``changed``."""
        self.telescope_focal_length_mm = telescope_focal_length_mm
        form_key = str(inputs.get("eyepiece", eyepieces.NO_EYEPIECE))
        focal_length_mm = float(
            inputs.get("eyepiece_focal_length_mm", eyepieces.DEFAULT_FOCAL_LENGTH_MM)
        )
        self._last_view = str(inputs.get("eyepiece_view", eyepieces.EYEPIECE_VIEW))
        data = (
            eyepieces.NO_EYEPIECE
            if form_key == eyepieces.NO_EYEPIECE
            else f"{form_key}:{focal_length_mm:g}"
        )
        for box in (self.eyepiece, self.view):
            box.blockSignals(True)
        self._list_custom(data)
        self._show_entry_texts()
        self.eyepiece.setCurrentIndex(self.eyepiece.findData(data))
        shown = eyepieces.view_of({"eyepiece": form_key, "eyepiece_view": self._last_view})
        self.view.setCurrentIndex(self.view.findData(shown))
        for box in (self.eyepiece, self.view):
            box.blockSignals(False)

    def _list_custom(self, data: str) -> None:
        """List the instrument's eyepiece last if it is none of the standard ones; drop the
        custom entry listed before."""
        if self._custom_data is not None:
            self.eyepiece.removeItem(self.eyepiece.findData(self._custom_data))
            self._custom_data = None
        if self.eyepiece.findData(data) < 0:
            self.eyepiece.addItem("", data)
            self._custom_data = data

    def _show_entry_texts(self) -> None:
        for index in range(self.eyepiece.count()):
            data = str(self.eyepiece.itemData(index))
            if data != eyepieces.NO_EYEPIECE:
                self.eyepiece.setItemText(index, _entry_text(data, self.telescope_focal_length_mm))

    def _eyepiece_changed(self) -> None:
        """None shows the focal plane; an eyepiece, the view last used."""
        data = str(self.eyepiece.currentData())
        if data == eyepieces.NO_EYEPIECE:
            self.changed.emit({"eyepiece": eyepieces.NO_EYEPIECE})
            return
        form_key, focal = data.split(":")
        self.changed.emit(
            {
                "eyepiece": form_key,
                "eyepiece_focal_length_mm": float(focal),
                "eyepiece_view": self._last_view,
            }
        )

    def _view_changed(self) -> None:
        """The focal plane takes the eyepiece out; another view needs one (the one chosen, else
        a 25 mm Plössl)."""
        view = str(self.view.currentData())
        if view == eyepieces.FOCAL_PLANE:
            self.changed.emit({"eyepiece": eyepieces.NO_EYEPIECE})
            return
        data = str(self.eyepiece.currentData())
        if data == eyepieces.NO_EYEPIECE:
            data = f"plossl:{eyepieces.DEFAULT_FOCAL_LENGTH_MM:g}"
        form_key, focal = data.split(":")
        self.changed.emit(
            {
                "eyepiece": form_key,
                "eyepiece_focal_length_mm": float(focal),
                "eyepiece_view": view,
            }
        )


def _entry_text(data: str, telescope_focal_length_mm: float | None) -> str:
    """The text of an eyepiece entry ("form:focal length"): "25 mm Plössl", with ", 40×"
    if the telescope's focal length is known."""
    form_key, focal = data.split(":")
    text = f"{float(focal):g} mm {eyepieces.FORMS[form_key].label}"
    if telescope_focal_length_mm:
        power = eyepieces.magnification(telescope_focal_length_mm, float(focal))
        text += f", {eyepieces.power_text(power)}×"
    return text
