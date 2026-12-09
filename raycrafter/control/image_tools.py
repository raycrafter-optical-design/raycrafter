"""The agent tool for image simulation: a picture as the design images it.

``DesignTools`` (``raycrafter.control.tools``) inherits it. It is kept apart from that
module to keep it a manageable size.
"""

from __future__ import annotations

from raycrafter.core import image_simulation
from raycrafter.core.availability import light_guide_reason
from raycrafter.core.model import OpticalModel
from raycrafter.report import figures, image_figures


class ImageTools:
    """Image simulation, for ``DesignTools`` to inherit."""

    model: OpticalModel

    def get_image_simulation(
        self,
        picture_path: str | None = None,
        width: float | None = None,
        pixels: int = image_figures.PLOT_PIXELS,
    ) -> bytes:
        """A picture (PNG) of a source picture beside the design's image of it: blur,
        distortion, colour fringes and shading at once. Geometric, so no diffraction.

        picture_path is an image file on this computer (a chessboard if left out). width is
        the picture's width, in degrees for beams or mm on a finite object (by default its
        corners reach the farthest field). pixels is the image's width; more takes longer.
        Focus first (autofocus). A collimated output has no image. While an evaluation plane is
        set the picture is imaged there, and the figure says so. With a light guide the
        picture only says that it does not apply (#331).
        """
        reason = light_guide_reason(self.model.state, "image_simulation")
        if reason:
            return figures.figure_to_png_bytes(figures.not_applicable_figure(reason))
        picture = None
        if picture_path is not None:
            picture = image_simulation.load_picture(picture_path)
        result = image_simulation.compute_image_simulation(
            self.model.state, picture, width, pixels=pixels
        )
        return figures.figure_to_png_bytes(image_figures.draw_image_simulation(result))
