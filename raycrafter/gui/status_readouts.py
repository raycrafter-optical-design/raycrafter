"""The status bar's readouts: of the image, or of a collimated output, and stop warnings."""

from __future__ import annotations

import math

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFontMetrics, QPainter
from PyQt6.QtWidgets import QLabel

from raycrafter.core.analysis import FastTrace, airy_radius
from raycrafter.core.beam_profile import airy_name, airy_note
from raycrafter.core.black_box_notes import black_box_warnings
from raycrafter.core.collimation import CollimationResult
from raycrafter.core.cylinder_focus import SectionSummaries
from raycrafter.core.cylinders import has_cylinders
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
    rms_radius_text,
    stop_warnings,
)
from raycrafter.core.state import AnyField

EP_MARK = " at EP"  # after the readouts worked out at a separate evaluation plane
SECTION_MARKS = {"y": " (y)", "x": " (x)"}  # after a number of one section (#365)

READOUT_SEPARATOR = "   "
MORE_MARK = " …"  # at the end of a line that had readouts dropped to fit


def fitted_readouts(line: str, width_px: int, metrics: QFontMetrics) -> str:
    """The readouts of ``line`` (separated by ``READOUT_SEPARATOR``) that fit in ``width_px``, whole
    ones only (never a word cut in half), ending ``MORE_MARK`` if any are left out. The first is
    always kept, cut by the label's edge if it alone is too wide."""
    readouts = line.split(READOUT_SEPARATOR)
    for kept in range(len(readouts), 1, -1):
        text = READOUT_SEPARATOR.join(readouts[:kept])
        text += MORE_MARK if kept < len(readouts) else ""
        if metrics.horizontalAdvance(text) <= width_px:
            return text
    return readouts[0] + (MORE_MARK if len(readouts) > 1 else "")


COLLIMATED_TOOLTIP = (
    "The output is collimated (below 1 mrad), so spots and other image-plane plots say "
    "little.\nShown for the selected field after the last lens: RMS divergence, with the "
    "diffraction angle as the limit;\nbeam diameter (output over input); angular "
    "magnification."
)


class StatusReadouts(QLabel):
    """One line of readouts: the image plane, then those of the image there or, while the
    output is collimated and they mean little, of the output; then any stop warnings.

    Some readouts take extra traces. During a drag their last values stay on show. The
    f-number and the output also keep them until changes settle (``show_settled``), so that
    holding a spin box's arrow does not recompute them at each step (#13). What clips before
    the stop does not: it names an element, which the change may have removed. Nor do the
    black-box warnings, which name a box: they take a build and a trace of every field, so are
    worked out at each change but not during a drag, which moves elements but removes none. So
    are the immersion warnings (``immersion_warnings``): a drag changes no gap's medium.
    """

    def __init__(self) -> None:
        super().__init__()
        # A label is otherwise never narrower than its text, so a long warning would widen the
        # window, perhaps beyond the screen. In a narrow window the end is cut off instead.
        self.setMinimumWidth(1)
        self.forget()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        """Draw the readouts that fit, whole ones; ``text()`` is still the whole line."""
        painter = QPainter(self)
        painter.setPen(self.palette().windowText().color())
        area = self.contentsRect()
        text = fitted_readouts(self.text(), area.width(), self.fontMetrics())
        painter.drawText(
            area, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), text
        )

    def forget(self) -> None:
        """Drop the values kept through drags, e.g. when another design replaces this one."""
        self._f_number: str | None = None
        self._output: CollimationResult | None = None
        self._stop_clipped_by: int | None = None
        self._black_box_warnings: list[str] = []
        self._immersion_warnings: list[str] = []  # objectives whose water is missing (#318)
        self._measured = False  # whether the f-number and output have been computed
        # With a cylindrical lens (#365): both sections' first-order properties, once settled
        self._sections: SectionSummaries | None = None
        self._fast_trace: FastTrace | None = None  # as last shown
        self._evaluated_trace: FastTrace | None = None  # the same, at the evaluation plane
        # A light guide's image of its whole core (#331): its RMS radius once settled, else None
        self._core_rms_um: float | None = None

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
            self._black_box_warnings = black_box_warnings(model.state)
            self._immersion_warnings = immersion_warnings(model.state)
        elif not fast_trace.stop_values:
            self._stop_clipped_by = None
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
        if not self._output.is_collimated:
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

        readouts = [f"image z={state.image_z:.1f} mm"]
        if output is not None and output.is_collimated:
            readouts += collimation_status_texts(output)
        else:
            readouts += self._image_readouts(model, fast_trace)
        readouts += stop_warnings(state, fast_trace.stop_values, self._stop_clipped_by)
        readouts += self._black_box_warnings + self._immersion_warnings
        self.setText(READOUT_SEPARATOR.join(readouts))
        if collimated:
            self.setToolTip(COLLIMATED_TOOLTIP)
        else:
            self.setToolTip(F_NUMBER_HELP if self._f_number is not None else "")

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
        airy = None if guide else airy_radius(spot_trace.spot)  # a core is not a point
        if airy is not None:
            readouts.append(f"{airy_name(airy_note(state))}={airy * 1000:.1f} µm{at_ep}")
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
