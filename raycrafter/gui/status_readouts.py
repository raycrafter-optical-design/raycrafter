"""The status bar's readouts: of the image, or of a collimated output, and stop warnings."""

from __future__ import annotations

import math
import re
from dataclasses import replace

from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PyQt6.QtWidgets import QLabel, QPushButton

from raycrafter import palette
from raycrafter.core.analysis import FastTrace
from raycrafter.core.arm_clashes import clash_text, clashes, short_clash_text
from raycrafter.core.beam_profile import airy_name, airy_note
from raycrafter.core.black_box_notes import BoxNote, black_box_notes
from raycrafter.core.clear_aperture import LightOutside
from raycrafter.core.collimation import CollimationResult
from raycrafter.core.cylinder_focus import SectionSummaries
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.detector_parts import (
    elements_in_housing,
    housing_warnings,
    short_housing_warning,
)
from raycrafter.core.glass_path import extrapolated_index_warnings
from raycrafter.core.immersion import immersion_warnings
from raycrafter.core.light_guide import POINT_HEIGHTS
from raycrafter.core.light_guide_image import core_image_from_spots, guide_point_shares
from raycrafter.core.model import OpticalModel
from raycrafter.core.plate_tilt import tilted_plates
from raycrafter.core.plot_geometry import (
    F_NUMBER_HELP,
    collimation_status_texts,
    f_number_text,
    focal_length_text,
    image_point_text,
    magnification_text,
    outside_clear_warnings,
    rms_radius_text,
    stop_warnings,
)
from raycrafter.core.scanner_parts import scanner_warnings
from raycrafter.core.spots import airy_ring
from raycrafter.core.state import AnyField
from raycrafter.gui.steady_text import SteadyWidths, draw_steady

EP_MARK = " at EP"  # after the readouts worked out at a separate evaluation plane
SECTION_MARKS = {"y": " (y)", "x": " (x)"}  # after a number of one section (#365)

READOUT_SEPARATOR = "   "
VALUE_GAP_PX = 6  # between a label and its value
DIVIDER_PX = 22  # between two readouts, with the line in its middle
# The readouts that are a label and a value with no "=" between them
FOOTER_LABELS = (
    "Glass/coatings",
    "Polarisation",
    "GDD",
    "Light delivered",
    "On the detector",
    "At the image",
    "Phantom light",
)
MORE_MARK = " …"  # at the end of a line that had readouts dropped to fit


def _parts(text: str) -> tuple[str, str]:
    """Split only the first label, leaving units, qualifiers and warnings intact."""
    if text.startswith("f/"):
        return "Ratio", text
    for label in FOOTER_LABELS:
        if text.startswith(label + " "):
            return label, text[len(label) + 1 :]
    label, _, value = text.partition("=")
    return label, value


def _name(item: str) -> str:
    """What a readout is called while its number changes: its label or, without one, its words."""
    label, value = _parts(item)
    return label if value else re.sub(r"[-\u2212\d.,]+", "#", label)


def readout_widths(
    items: list[str], widget: QLabel | QPushButton, metrics: QFontMetrics, values: QFontMetrics
) -> list[int]:
    """The room of each readout: its label, the gap and its bold value. It stays the same while
    the numbers change (``steady_text``), so that nothing beside them moves."""
    steady = getattr(widget, "steady_widths", None)
    if steady is None:
        steady = widget.steady_widths = SteadyWidths()
    font = widget.font().toString()
    widths = []
    for item in items:
        label, value = _parts(item)
        if value:
            room = steady.width(_name(item), value, values, font)
            widths.append(metrics.horizontalAdvance(label) + VALUE_GAP_PX + room)
        else:
            widths.append(steady.width(_name(item), label, metrics, font, is_value=False))
    return widths


def _metrics(widget: QLabel | QPushButton) -> tuple[QFont, QFontMetrics, QFontMetrics]:
    """The bold font of the values, and the sizes of the labels' font and of it."""
    bold = QFont(widget.font())
    bold.setBold(True)
    return bold, QFontMetrics(widget.font()), QFontMetrics(bold)


def readouts_that_fit(widget: QLabel | QPushButton, width_px: int) -> list[tuple[str, int]]:
    """The whole readouts that fit into ``width_px``, each with its room; the first always counts.
    There is room behind them for ``MORE_MARK`` if any are left out."""
    _, labels, values = _metrics(widget)
    items = widget.text().split(READOUT_SEPARATOR)
    fitted = list(zip(items, readout_widths(items, widget, labels, values), strict=True))
    mark_px = max(labels.horizontalAdvance(MORE_MARK), values.horizontalAdvance(MORE_MARK))
    remaining = width_px
    for index, (_, width) in enumerate(fitted):
        remaining -= width + (DIVIDER_PX if index else 0)
        reserve = mark_px if index < len(fitted) - 1 else 0
        if index and remaining < reserve:
            return fitted[:index]
    return fitted


def footer_width(widget: QLabel | QPushButton) -> int:
    """Width of the supplementary readouts, including their divider."""
    _, labels, values = _metrics(widget)
    items = widget.text().split(READOUT_SEPARATOR)
    return sum(readout_widths(items, widget, labels, values)) + DIVIDER_PX * (len(items) - 1) + 4


def paint_readouts(widget: QLabel | QPushButton) -> None:
    """Paint whole readouts and reserve room for an ellipsis before dropping any."""
    painter = QPainter(widget)
    area = widget.contentsRect()
    normal = widget.font()
    bold, labels, values = _metrics(widget)
    fitted = readouts_that_fit(widget, area.width())
    x = area.left()
    y = area.center().y()
    baseline = y + (labels.ascent() - labels.descent()) // 2
    for index, (item, width) in enumerate(fitted):
        label, value = _parts(item)
        if index:
            painter.setPen(QColor(palette.BORDER))
            painter.drawLine(x + DIVIDER_PX // 2, y - 8, x + DIVIDER_PX // 2, y + 8)
            x += DIVIDER_PX
        painter.setFont(normal)
        painter.setPen(QColor(palette.TEXT_SECONDARY if value else palette.TEXT))
        if value:
            painter.drawText(x, baseline, label)
            value_x = x + labels.horizontalAdvance(label) + VALUE_GAP_PX
            painter.setFont(bold)
            painter.setPen(QColor(palette.WARM_CHARCOAL))
            draw_steady(painter, value_x, baseline, value, values)
        else:
            draw_steady(painter, x, baseline, label, labels)
        x += width
    if len(fitted) < len(widget.text().split(READOUT_SEPARATOR)):
        painter.drawText(x, baseline, MORE_MARK)


COLLIMATED_TOOLTIP = (
    "The output is collimated (below 1 mrad), so spots and other image-plane plots say "
    "little.\nShown for the selected field after the last lens: RMS divergence, with the "
    "diffraction angle as the limit;\nbeam diameter (output over input); angular "
    "magnification."
)


class StatusReadouts(QLabel):
    """One line of readouts: those of the image at the image plane or, while the
    output is collimated and they mean little, of the output; then any stop warnings.

    Some readouts take extra traces. During a drag their last values stay on show. The
    f-number and the output also keep them until changes settle (``show_settled``), so that
    holding a spin box's arrow does not recompute them at each step (#13). What clips before
    the stop does not: it names an element, which the change may have removed. Nor do the
    black-box warnings, which name a box: they take a build and a trace of every field, so are
    worked out at each change but not during a drag, which moves elements but removes none. So
    are the immersion warnings (``immersion_warnings``): a drag changes no gap's medium, those of a
    glass beyond its formula's wavelengths (``extrapolated_index_warnings``), those of
    lenses in one another's way at a beam splitter cube (``arm_clashes``, #592), and of elements
    inside a named detector's housing (``detector_parts``, #593). The light
    outside a lens's stated clear aperture (#145) is weighed when no drag is on, and only if the
    trace shown found any; during a drag a lens with none any more drops out.
    """

    def __init__(self) -> None:
        super().__init__()
        # A label is otherwise never narrower than its text, so a long warning would widen the
        # window, perhaps beyond the screen. In a narrow window the end is cut off instead.
        self.setMinimumWidth(1)
        self.forget()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        """Draw the readouts that fit, whole ones; ``text()`` is still the whole line."""
        paint_readouts(self)

    def forget(self) -> None:
        """Drop the values kept through drags, e.g. when another design replaces this one."""
        self._f_number: str | None = None
        self._output: CollimationResult | None = None
        self._stop_clipped_by: int | None = None
        self._black_box_notes: list[BoxNote] = []  # a box used beyond its fit (#575)
        self._immersion_warnings: list[str] = []  # objectives whose water is missing (#318)
        self._scanner_warnings: list[str] = []  # two fast scanners (#451)
        self._index_warnings: list[str] = []  # a glass beyond its formula's wavelengths
        self._clashes: list[tuple[int, int]] = []  # lenses in one another's way at a cube (#592)
        self._in_housing: list[int] = []  # elements inside a named detector's housing (#593)
        self._outside_clear: list[LightOutside] = []  # beyond a stated clear aperture (#145)
        self._warning_count = 0  # how many of the readouts, the first ones, warn of something
        self._measured = False  # whether the f-number and output have been computed
        # Afocal but for a little (#130, #459): its focal lengths are shown as infinite
        self._nearly_afocal = False
        # With a cylindrical lens (#365): both sections' first-order properties, once settled
        self._sections: SectionSummaries | None = None
        self._fast_trace: FastTrace | None = None  # as last shown
        self._evaluated_trace: FastTrace | None = None  # the same, at the evaluation plane
        # A light guide's image of its whole core (#331): its RMS radius once settled, else None
        self._core_rms_um: float | None = None

    def warnings_width(self) -> int:
        """The room that the warnings in front need to be shown whole; 0 without any."""
        if not self._warning_count:
            return 0
        _, labels, values = _metrics(self)
        items = self.text().split(READOUT_SEPARATOR)
        widths = readout_widths(items, self, labels, values)[: self._warning_count]
        mark_px = max(labels.horizontalAdvance(MORE_MARK), values.horizontalAdvance(MORE_MARK))
        return sum(widths) + DIVIDER_PX * (len(widths) - 1) + mark_px

    @property
    def output_is_collimated(self) -> bool:
        """Whether the selected field's output was collimated when last looked at."""
        return self._output is not None and self._output.is_collimated

    def show_trace(
        self,
        model: OpticalModel,
        fast_trace: FastTrace,
        dragging: bool,
        evaluated_trace: FastTrace | None = None,
    ) -> None:
        """Show the readouts of the design as just traced.

        ``evaluated_trace`` is the trace of the design cut at the evaluation plane, given
        (already computed, as the spot panel's) only while that plane is separate from the image
        plane. The spot's readouts then come from it, marked "at EP" (#283).
        """
        if not dragging:
            if not self._measured:  # a new design: there is nothing earlier to keep showing
                self._measure(model)
            self._stop_clipped_by = model.stop_clipped_by()
            self._black_box_notes = black_box_notes(model.state)
            self._immersion_warnings = immersion_warnings(model.state)
            self._scanner_warnings = scanner_warnings(model.state)
            self._index_warnings = extrapolated_index_warnings(model.state)
            self._clashes = clashes(model.state)
            self._in_housing = elements_in_housing(model.state)
            lit_outside = bool(fast_trace.lit_outside_clear)
            self._outside_clear = model.compute_light_outside_clear() if lit_outside else []
        elif not fast_trace.stop_values:
            self._stop_clipped_by = None
        if dragging:
            self._outside_clear = [
                light
                for light in self._outside_clear
                if light.element_index in fast_trace.lit_outside_clear
            ]
        self._fast_trace = fast_trace
        self._evaluated_trace = evaluated_trace
        self._core_rms_um = None  # until settled: that of the guide's own points meanwhile
        self._show(model, fast_trace)

    def show_settled(self, model: OpticalModel) -> None:
        """Bring the f-number and the output up to date, for the design last shown."""
        if self._fast_trace is None:
            return
        self._measure(model)
        if model.state.light_guide is not None:
            self._core_rms_um = model.compute_core_image().rms_radius_um
        self._show(model, self._fast_trace)

    def _measure(self, model: OpticalModel) -> None:
        """Compute the output and, where it has an image to show one for, the f-number: of
        each section with a cylindrical lens (#365)."""
        self._output = model.compute_collimation()
        self._f_number = None
        self._sections = model.compute_section_summaries()
        self._nearly_afocal = not self._output.is_collimated and model.is_nearly_afocal(
            self._output
        )
        if not self._output.is_collimated and not self._nearly_afocal:
            sections = self._sections
            if sections is None:
                f_number = model.compute_f_number()
                self._f_number = None if f_number is None else f_number_text(f_number)
            else:
                texts = [
                    f_number_text(f_number) + SECTION_MARKS[name]
                    for name, f_number in (("y", sections.y_f_number), ("x", sections.x_f_number))
                    if f_number is not None
                ]
                self._f_number = READOUT_SEPARATOR.join(texts) or None
        self._measured = True

    def _show(self, model: OpticalModel, fast_trace: FastTrace) -> None:
        """Write the line of readouts."""
        state = model.state
        output = self._output
        collimated = output is not None and output.is_collimated

        # A box used beyond its fit comes first: the line cuts off its end, and this says what
        # no other readout can (#575). The sentences in full are in the tooltip.
        readouts: list[str] = [note.short for note in self._black_box_notes if note.short]
        if self._clashes:  # cut off as easily, and as hard to see elsewhere (#592)
            readouts.append(short_clash_text(self._clashes))
        if self._in_housing:
            readouts.append(short_housing_warning(self._in_housing))
        if self._outside_clear:  # likewise (#145): the lens with the most of it, in a few words
            more = len(self._outside_clear) - 1
            short = self._outside_clear[0].short_text()
            readouts.append(short + (f" (and {more} more)" if more else ""))
        self._warning_count = len(readouts)
        # (not the image plane's z: the ruler's zero is arbitrary, #454)
        if output is not None and output.is_collimated:
            readouts += collimation_status_texts(output)
        else:
            readouts += self._image_readouts(model, fast_trace)
        readouts += stop_warnings(state, fast_trace.stop_values, self._stop_clipped_by)
        readouts += self._immersion_warnings + self._scanner_warnings + self._index_warnings
        self.setText(READOUT_SEPARATOR.join(readouts))
        if collimated:
            tip = COLLIMATED_TOOLTIP
        else:
            tip = F_NUMBER_HELP if self._f_number is not None else ""
        in_full = [note.full for note in self._black_box_notes]
        in_full += [clash_text(state, *pair) for pair in self._clashes]
        in_full += housing_warnings(state) if self._in_housing else []
        in_full += outside_clear_warnings(state, self._outside_clear)
        self.setToolTip("\n".join(in_full + ([tip] if tip else [])))

    def _image_readouts(self, model: OpticalModel, fast_trace: FastTrace) -> list[str]:
        """The readouts of the image: RMS spot radius, first-order properties, Airy radius.

        While the evaluation plane is separate, the RMS, image height and Airy radius are its
        (the spot panel's); the first-order ones are the whole design's. With a light guide,
        the RMS radius is of the image of its core, and there is no image height or Airy
        radius, which are of one point (#331).
        """
        state = model.state
        evaluated = self._evaluated_trace
        spot_trace = fast_trace if evaluated is None else evaluated
        at_ep = "" if evaluated is None else EP_MARK
        guide = state.light_guide is not None
        if guide:
            readouts = [f"core image RMS={self._core_rms_text(spot_trace, state.fields)}{at_ep}"]
        else:
            readouts = [f"RMS={rms_radius_text(spot_trace.spot)}{at_ep}"]

        summary = fast_trace.summary
        if summary is not None and self._nearly_afocal:
            infinite = float("inf")
            summary = replace(summary, effective_focal_length=infinite, back_focal_length=infinite)
        sections = self._sections
        if summary is not None and has_cylinders(state):
            # Two sections (#365): y live, as the side view; x as last settled.
            x = None if sections is None else sections.x
            x_efl = "…" if x is None else focal_length_text(x.effective_focal_length)
            x_bfl = "…" if x is None else focal_length_text(x.back_focal_length)
            readouts += [
                f"EFL y={focal_length_text(summary.effective_focal_length)} x={x_efl}",
                f"BFL y={focal_length_text(summary.back_focal_length)} x={x_bfl}",
            ]
            if summary.magnification is not None:
                x_magnification = None if x is None else x.magnification
                x_text = "…" if x_magnification is None else magnification_text(x_magnification)
                y_text = magnification_text(summary.magnification)
                readouts.append(f"{y_text}{SECTION_MARKS['y']} {x_text}{SECTION_MARKS['x']}")
        elif summary is not None:
            # Paraxial values take a tilted plate as straight (#425): it has no power, but it
            # moves the focus a little along the axis, so the BFL says so.
            untilted = " (plates straight)" if tilted_plates(state) else ""
            readouts += [
                f"EFL={focal_length_text(summary.effective_focal_length)}",
                f"BFL={focal_length_text(summary.back_focal_length)}{untilted}",
            ]
            if summary.magnification is not None:
                readouts.append(magnification_text(summary.magnification))
        if state.has_finite_object and not guide:
            # The real image height: where the selected field's chief ray lands.
            image_x, image_y = spot_trace.chief_ray_image_points[state.selected_field_index]
            readouts.append(image_point_text(image_x, image_y) + at_ep)
        if self._f_number is not None:
            readouts.append(self._f_number)
        airy = None if guide else airy_ring(state, spot_trace.spot)  # a core is not a point
        if airy is not None:
            # A cylinder's ring is an ellipse: both half widths (#477)
            readouts.append(f"{airy_name(airy_note(state))}={airy.text_um()}{at_ep}")
        return readouts

    def _core_rms_text(self, spot_trace: FastTrace, fields: list[AnyField]) -> str:
        """A light guide's core image's RMS radius: of the whole core once settled, else of its
        own points in ``spot_trace`` (as the spot diagram shows meanwhile)."""
        rms_um = self._core_rms_um
        if rms_um is None:
            rms_um = core_image_from_spots(
                spot_trace.spots, len(POINT_HEIGHTS), guide_point_shares(fields)
            ).rms_radius_um
        return "no light" if math.isnan(rms_um) else f"{rms_um:.2f} µm"
