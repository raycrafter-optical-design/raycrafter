"""The status bar's readouts: of the image, or of a collimated output, and stop warnings."""

from __future__ import annotations

from PyQt6.QtWidgets import QLabel

from raycrafter.core.analysis import FastTrace, airy_radius
from raycrafter.core.collimation import CollimationResult
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import (
    collimation_status_texts,
    f_number_text,
    focal_length_text,
    image_point_text,
    magnification_text,
    rms_radius_text,
    stop_warnings,
)

COLLIMATED_TOOLTIP = (
    "The output is collimated (below 1 mrad), so spots and other image-plane plots say "
    "little.\nShown for the selected field after the last lens: RMS divergence, with the "
    "diffraction angle as the limit;\nbeam diameter (output over input); angular "
    "magnification."
)


class StatusReadouts(QLabel):
    """One line of readouts: the image plane, then those of the image there or, while the
    output is collimated and they mean little, of the output; then any stop warnings.

    Some readouts take extra traces (the f-number, the output, what clips before the stop):
    during a drag their last values stay on show.
    """

    def __init__(self) -> None:
        super().__init__()
        # A label is otherwise never narrower than its text, so a long warning would widen the
        # window, perhaps beyond the screen. In a narrow window the end is cut off instead.
        self.setMinimumWidth(1)
        self.forget()

    def forget(self) -> None:
        """Drop the values kept through drags, e.g. when another design replaces this one."""
        self._f_number: str | None = None
        self._output: CollimationResult | None = None
        self._stop_clipped_by: int | None = None

    @property
    def output_is_collimated(self) -> bool:
        """Whether the selected field's output was collimated when last looked at."""
        return self._output is not None and self._output.is_collimated

    def show_trace(self, model: OpticalModel, fast_trace: FastTrace, dragging: bool) -> None:
        """Show the readouts of the design as just traced."""
        state = model.state
        if not dragging:
            self._output = model.compute_collimation()
            self._stop_clipped_by = model.stop_clipped_by()
        elif not fast_trace.stop_values:
            self._stop_clipped_by = None
        output = self._output
        collimated = output is not None and output.is_collimated

        readouts = [f"image z={state.image_z:.1f} mm"]
        if output is not None and output.is_collimated:
            readouts += collimation_status_texts(output)
        else:
            readouts += self._image_readouts(model, fast_trace, dragging)
        readouts += stop_warnings(state, fast_trace.stop_values, self._stop_clipped_by)
        self.setText("   ".join(readouts))
        self.setToolTip(COLLIMATED_TOOLTIP if collimated else "")

    def _image_readouts(
        self, model: OpticalModel, fast_trace: FastTrace, dragging: bool
    ) -> list[str]:
        """The readouts of the image: RMS spot radius, first-order properties, Airy radius."""
        state = model.state
        readouts = [f"RMS={rms_radius_text(fast_trace.spot)}"]

        summary = fast_trace.summary
        if summary is not None:
            readouts += [
                f"EFL={focal_length_text(summary.effective_focal_length)}",
                f"BFL={focal_length_text(summary.back_focal_length)}",
            ]
            if summary.magnification is not None:
                readouts.append(magnification_text(summary.magnification))
        if state.has_finite_object:
            # The real image height: where the selected field's chief ray lands.
            image_x, image_y = fast_trace.chief_ray_image_points[state.selected_field_index]
            readouts.append(image_point_text(image_x, image_y))
        if not dragging:
            f_number = model.compute_f_number()
            self._f_number = None if f_number is None else f_number_text(f_number)
        if self._f_number is not None:
            readouts.append(self._f_number)
        airy = airy_radius(fast_trace.spot)
        if airy is not None:
            readouts.append(f"Airy radius={airy * 1000:.1f} um")
        return readouts
