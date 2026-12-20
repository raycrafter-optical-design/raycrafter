"""The controls for a datasheet objective (#355): in the context bar for a selected one, and
in the custom parts drawer for the one being placed (``in_drawer``, #368).

Its focal length, NA, the medium the object is in, working distance and back aperture size,
and a button for the rest (where the back aperture is and the field limit), which opens
``ObjectiveLimitsDialog``. The limits on what can be made are those of
``raycrafter.core.objective``; a refused value is explained by the tool actions, which then
show the objective as it really is.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from raycrafter.core.objective import AplanaticObjective, FieldLimitType
from raycrafter.core.objective_field_limit import FieldFalloff, FrontAperture
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, drop_down, group, number_box, page_row
from raycrafter.gui.custom_parts_panel import QWIDGETSIZE_MAX, grid_form

NUMBER_BOX_WIDTH_PX = 70
SIZE_BOX_WIDTH_PX = 108  # holds "1000.00 mm", with room for Linux's wider serif
MEDIUM_BOX_WIDTH_PX = 74
LIMITS_BUTTON_WIDTH_PX = 74
FOCAL_LENGTH_RANGE_MM = (0.01, 1000.0)
NA_RANGE = (0.01, 2.5)
INDEX_RANGE = (1.0, 2.5)
SIZE_RANGE_MM = (0.0, 500.0)  # 0 is "not given": see NOT_GIVEN_TEXT
NOT_GIVEN_TEXT = {"working_distance_mm": "not stated", "pupil_diameter_mm": "auto"}
# The media of the usual objectives, with the index each is chosen at.
MEDIA = (("Air", 1.0), ("Water", 1.333), ("Oil", 1.515))
OTHER_MEDIUM = "Other"
MEDIUM_MATCH_TOLERANCE = 5e-4

# The field limit's kinds, as the dialog's drop-down lists them.
NO_LIMIT, FRONT_APERTURE, FALLOFF = "none", "front aperture", "fall-off"
LIMIT_KINDS = (
    (NO_LIMIT, "No field limit"),
    (FRONT_APERTURE, "Front aperture"),
    (FALLOFF, "Fall-off table"),
)
FALLOFF_HINT = "A row per height: the height in mm, then the share of the NA cone accepted"


def medium_name(index: float) -> str:
    """The name of the usual medium whose index this is (``MEDIA``), else "Other"."""
    for name, usual_index in MEDIA:
        if abs(index - usual_index) <= MEDIUM_MATCH_TOLERANCE:
            return name
    return OTHER_MEDIUM


def objective_settings_of(objective: AplanaticObjective) -> dict:
    """An objective's values, as keyword arguments of ``AplanaticObjective``."""
    return {
        "focal_length_mm": objective.focal_length_mm,
        "numerical_aperture": objective.numerical_aperture,
        "object_index": objective.object_index,
        "working_distance_mm": objective.working_distance_mm,
        "pupil_diameter_mm": objective.pupil_diameter_mm,
        "pupil_distance_mm": objective.pupil_distance_mm,
        "field_limit": objective.field_limit,
    }


def falloff_text(falloff: FieldFalloff) -> str:
    """A fall-off table as the dialog's text: a row of "height share" per height."""
    return "\n".join(
        f"{height:g}  {share:g}" for height, share in zip(falloff.heights_mm, falloff.shares)
    )


def falloff_from_text(text: str) -> FieldFalloff:
    """The fall-off table in a block of text (``falloff_text``'s form; commas or spaces
    separate the two numbers).

    Raises
    ------
    ValueError
        If a row is not two numbers, or the table is not a valid fall-off.
    """
    heights, shares = [], []
    for row in text.splitlines():
        words = row.replace(",", " ").split()
        if not words:
            continue
        if len(words) != 2:
            raise ValueError(f'A fall-off row is a height and a share, not "{row.strip()}"')
        try:
            heights.append(float(words[0]))
            shares.append(float(words[1]))
        except ValueError:
            raise ValueError(f'"{row.strip()}" is not two numbers') from None
    return FieldFalloff(tuple(heights), tuple(shares))


class ObjectiveSettings(QWidget):
    """The settings of one datasheet objective.

    Parameters
    ----------
    in_drawer : bool
        True to lay the boxes out in rows for the custom parts drawer; False (the default)
        for one row in the context bar.

    Signals
    -------
    settings_changed(dict)
        The user changed a setting: some of the keyword arguments of ``AplanaticObjective``
        (``focal_length_mm``, ``numerical_aperture``, ``object_index``,
        ``working_distance_mm``, ``pupil_diameter_mm``, ``pupil_distance_mm``,
        ``field_limit``). A size of 0 in the box is ``None`` (not given) in the dict.
    """

    settings_changed = pyqtSignal(dict)

    def __init__(self, in_drawer: bool = False) -> None:
        super().__init__()
        self.objective: AplanaticObjective | None = None  # as last shown

        self.focal_length_box = number_box(SIZE_BOX_WIDTH_PX, FOCAL_LENGTH_RANGE_MM, 2, " mm")
        self.focal_length_box.setToolTip("Focal length")
        self.focal_length_box.valueChanged.connect(
            lambda value: self.settings_changed.emit({"focal_length_mm": value})
        )
        self.na_box = number_box(NUMBER_BOX_WIDTH_PX, NA_RANGE, 2)
        self.na_box.setToolTip("Numerical aperture")
        self.na_box.valueChanged.connect(
            lambda value: self.settings_changed.emit({"numerical_aperture": value})
        )
        self.medium_box = drop_down(MEDIUM_BOX_WIDTH_PX)
        for name, index in MEDIA:
            self.medium_box.addItem(name, index)
        self.medium_box.addItem(OTHER_MEDIUM, None)
        self.medium_box.setToolTip("What the object is in")
        self.medium_box.activated.connect(self._on_medium_chosen)
        self.index_box = number_box(NUMBER_BOX_WIDTH_PX, INDEX_RANGE, 3)
        self.index_box.setToolTip("Refractive index of the medium")
        self.index_box.valueChanged.connect(
            lambda value: self.settings_changed.emit({"object_index": value})
        )
        self.working_distance_box = self._size_box("working_distance_mm")
        self.working_distance_box.setToolTip("Working distance, object to front (0: not stated)")
        self.pupil_diameter_box = self._size_box("pupil_diameter_mm")
        self.pupil_diameter_box.setToolTip("Back aperture diameter (0: 2 f NA)")
        self.limits_button = QPushButton("Limits…")
        self.limits_button.setFixedSize(LIMITS_BUTTON_WIDTH_PX, BOX_HEIGHT_PX)
        self.limits_button.clicked.connect(self.ask_limits)

        if in_drawer:  # the Objective tool's, in the custom parts drawer (#368)
            # A drawer's button, as tall as its others (the bar's slim height clips its text).
            self.limits_button.setMinimumHeight(0)
            self.limits_button.setMaximumHeight(QWIDGETSIZE_MAX)
            grid_form(
                self,
                [
                    [("f =", self.focal_length_box), ("NA", self.na_box)],
                    [("in", self.medium_box), ("n =", self.index_box)],
                    [("WD =", self.working_distance_box), ("⌀ =", self.pupil_diameter_box)],
                    [("", self.limits_button)],
                ],
            )
            return
        layout = page_row(self)  # a selected objective's, in the context bar
        layout.addWidget(QLabel("Objective"))
        layout.addWidget(group("f =", self.focal_length_box))
        layout.addWidget(group("NA", self.na_box))
        layout.addWidget(group("in", self.medium_box, self.index_box))
        layout.addWidget(group("WD =", self.working_distance_box))
        layout.addWidget(group("⌀ =", self.pupil_diameter_box))
        layout.addWidget(self.limits_button)

    def _size_box(self, key: str) -> QDoubleSpinBox:
        """A box in mm for the setting ``key`` (0 shows its "not given" text)."""
        box = number_box(SIZE_BOX_WIDTH_PX, SIZE_RANGE_MM, 2, " mm")
        box.setSpecialValueText(NOT_GIVEN_TEXT[key])
        box.valueChanged.connect(
            lambda value, key=key: self.settings_changed.emit({key: value or None})
        )
        return box

    def _on_medium_chosen(self, row: int) -> None:
        """A usual medium was chosen: its index (Other keeps the index as it is)."""
        index = self.medium_box.itemData(row)
        if index is not None:
            self.settings_changed.emit({"object_index": index})

    def show_objective(self, lens_or_objective) -> None:
        """Show an objective's settings (of a ``PlacedLens`` or an ``AplanaticObjective``),
        without emitting ``settings_changed``."""
        objective = getattr(lens_or_objective, "objective", lens_or_objective)
        assert isinstance(objective, AplanaticObjective), "only an objective has these settings"
        self.objective = objective
        for box, value in (
            (self.focal_length_box, objective.focal_length_mm),
            (self.na_box, objective.numerical_aperture),
            (self.index_box, objective.object_index),
            (self.working_distance_box, objective.working_distance_mm or 0.0),
            (self.pupil_diameter_box, objective.pupil_diameter_mm or 0.0),
        ):
            if box.value() != round(value, box.decimals()):
                box.blockSignals(True)
                box.setValue(value)
                box.blockSignals(False)
        name = medium_name(objective.object_index)
        self.medium_box.setCurrentIndex(max(self.medium_box.findText(name), 0))
        self.limits_button.setToolTip(limits_summary(objective))

    def ask_limits(self) -> None:
        """Open the dialog for the back aperture's distance and the field limit, and send what
        was chosen."""
        if self.objective is None:
            return
        dialog = ObjectiveLimitsDialog(self, self.objective)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.settings_changed.emit(dialog.settings())


def limits_summary(objective: AplanaticObjective) -> str:
    """A short text on what an objective's limits are, for the button's tooltip."""
    limit = objective.field_limit
    if isinstance(limit, FrontAperture):
        field = f"front aperture ⌀{limit.diameter_mm:g} mm"
    elif isinstance(limit, FieldFalloff):
        field = f"fall-off to {limit.field_radius_mm:g} mm"
    else:
        field = "no field limit"
    return f"Back aperture distance and field limit: {field}"


class ObjectiveLimitsDialog(QDialog):
    """Asks where the back aperture is and how the field is limited.

    Parameters
    ----------
    parent : QWidget or None
        The window the dialog belongs to.
    objective : AplanaticObjective
        The objective; its present values fill the boxes.
    """

    def __init__(self, parent: QWidget | None, objective: AplanaticObjective) -> None:
        super().__init__(parent)
        self.setWindowTitle("Objective limits")
        self.objective = objective
        self.pupil_distance_box = number_box(SIZE_BOX_WIDTH_PX, SIZE_RANGE_MM, 2, " mm")
        self.pupil_distance_box.setSpecialValueText("at f")
        self.pupil_distance_box.setToolTip("From the principal plane (0: the back focal plane)")
        self.pupil_distance_box.setValue(objective.pupil_distance_mm or 0.0)

        self.kind_box = drop_down(150)
        for kind, text in LIMIT_KINDS:
            self.kind_box.addItem(text, kind)
        self.diameter_box = number_box(SIZE_BOX_WIDTH_PX, (0.001, 500.0), 3, " mm")
        self.distance_box = number_box(SIZE_BOX_WIDTH_PX, (0.001, 500.0), 3, " mm")
        self.falloff_edit = QPlainTextEdit()
        self.falloff_edit.setToolTip(FALLOFF_HINT)
        self.falloff_edit.setFixedHeight(110)
        self.message = QLabel("")
        self.message.setWordWrap(True)

        limit = objective.field_limit
        distance_mm = objective.working_distance_mm or 0.5 * objective.front_limit_distance_mm
        sin_theta = objective.sin_theta_max
        cone_radius = distance_mm * sin_theta / (1.0 - sin_theta**2) ** 0.5
        self.diameter_box.setValue(2.0 * cone_radius)
        self.distance_box.setValue(distance_mm)
        field_radius_mm = max(cone_radius, 0.1)
        self.falloff_edit.setPlainText(f"0  1\n{field_radius_mm:g}  0")
        kind = NO_LIMIT
        if isinstance(limit, FrontAperture):
            kind = FRONT_APERTURE
            self.diameter_box.setValue(limit.diameter_mm)
            self.distance_box.setValue(limit.distance_mm)
        elif isinstance(limit, FieldFalloff):
            kind = FALLOFF
            self.falloff_edit.setPlainText(falloff_text(limit))
        self.kind_box.setCurrentIndex(self.kind_box.findData(kind))
        self.kind_box.activated.connect(lambda _row: self._enable_for_kind())

        form = QFormLayout()
        form.addRow("Back aperture at", self.pupil_distance_box)
        form.addRow("Field limit", self.kind_box)
        form.addRow("Front aperture ⌀", self.diameter_box)
        form.addRow("Front aperture at", self.distance_box)
        form.addRow("Fall-off table", self.falloff_edit)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.message)
        layout.addWidget(buttons)
        self._enable_for_kind()

    def _enable_for_kind(self) -> None:
        """Enable the boxes of the chosen kind of field limit and no others (none moves)."""
        kind = self.kind_box.currentData()
        self.diameter_box.setEnabled(kind == FRONT_APERTURE)
        self.distance_box.setEnabled(kind == FRONT_APERTURE)
        self.falloff_edit.setEnabled(kind == FALLOFF)

    def field_limit(self) -> FieldLimitType | None:
        """The field limit as the boxes have it.

        Raises
        ------
        ValueError
            If the fall-off table is not valid.
        """
        kind = self.kind_box.currentData()
        if kind == FRONT_APERTURE:
            return FrontAperture(self.diameter_box.value(), self.distance_box.value())
        if kind == FALLOFF:
            return falloff_from_text(self.falloff_edit.toPlainText())
        return None

    def settings(self) -> dict:
        """What the dialog sets: ``pupil_distance_mm`` (None for the back focal plane) and
        ``field_limit``."""
        return {
            "pupil_distance_mm": self.pupil_distance_box.value() or None,
            "field_limit": self.field_limit(),
        }

    def _accept_if_valid(self) -> None:
        """Close with the values, or say what is wrong with the table and stay."""
        try:
            self.field_limit()
        except ValueError as error:
            self.message.setText(str(error))
            return
        self.accept()
