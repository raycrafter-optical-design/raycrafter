"""The agent tools for pictures of what the design images: image simulation, the star
pictures (#379) and the eyepiece view (#417).

``DesignTools`` (``raycrafter.control.tools``) inherits it. It is kept apart from that
module to keep it a manageable size.
"""

from __future__ import annotations

import base64

from raycrafter.core import eyepiece_sky, image_simulation, star_field, star_test
from raycrafter.core.model import OpticalModel
from raycrafter.core.seeing import DEFAULT_PICKERING
from raycrafter.report import figures, image_figures, star_figures


class ImageTools:
    """Image simulation and the star pictures, for ``DesignTools`` to inherit."""

    model: OpticalModel

    def get_image_simulation(
        self,
        picture_path: str | None = None,
        width: float | None = None,
        pixels: int = image_figures.PLOT_PIXELS,
    ) -> dict:
        """A picture (PNG) of a source picture beside the design's image of it: blur,
        distortion, colour fringes and shading at once. Geometric, so no diffraction.

        picture_path is an image file on this computer, or "Swiss Alps" or "London dog days"
        (photographs RayCrafter has); a chessboard if left out. width is the picture's width,
        in degrees for beams or mm on a finite object (by default its corners reach the
        farthest field). pixels is the image's width; more takes longer.
        Focus first (autofocus). A collimated output has no image. While an evaluation plane is
        set the picture is imaged there, and the figure says so. With a light guide the
        picture only says that it does not apply (#331).

        With the picture come pixel_um, the side of one pixel of the image on the image plane,
        and spots_smaller_than_pixel: true if the RMS spot radius is smaller than that for the
        selected field and everywhere in the picture, so that the blur seen is the pixels' and
        not the lens's (use a smaller width or more pixels). Both are null where there is no
        image, and the second where no ray of the field arrives.
        """
        picture = None
        if picture_path is not None:
            picture = image_simulation.load_picture(picture_path)
        result = image_simulation.compute_image_simulation(
            self.model.state, picture, width, pixels=pixels
        )
        png = figures.figure_to_png_bytes(image_figures.draw_image_simulation(result))
        return {
            "png_base64": base64.b64encode(png).decode("ascii"),
            "pixel_um": result.pixel_um,
            "spots_smaller_than_pixel": result.spots_smaller_than_pixel,
        }

    def get_star_field(
        self, width_deg: float | None = None, magnification: float | None = None
    ) -> dict:
        """The numbers of a field of stars at infinity as the design images them (#379): each
        star traced (geometric, so no diffraction), coma, vignetting and colour. For the picture
        call get_plot("star_field").

        width_deg is the square patch of sky's width (by default its corners reach the farthest
        field, or with every field on the axis the angle where vignetting takes half the
        light). magnification enlarges each star's image about its centre in the picture (by
        default chosen so the largest blur shows). Gives largest_blur_um (95 % of a star's rays
        within it, true size), least_light (the dimmest star's light against one on the axis
        with no vignetting), stars_with_no_light and the notes. A design imaging a near object
        has no stars; a collimated output no image.
        """
        return star_field.compute_star_field(self.model.state, width_deg, magnification).summary()

    def get_star_test(
        self, largest_defocus_waves: float = star_test.DEFAULT_LARGEST_DEFOCUS_WAVES
    ) -> dict:
        """The numbers of the star test (#379): one star at the selected field's wavelength, on
        the axis (and at the selected field if it is off the axis), at the best focus and at
        steps either side of it up to largest_defocus_waves (waves of defocus at the rim of the
        pupil), from the PSF with diffraction: the obstruction's hole out of focus, the spider's
        spikes in focus. For the picture call get_plot("star_test").

        Gives the steps in waves and mm (+ behind the focus), each frame's width (um), the peak
        in focus of each star (the Strehl ratio on the frame's pixels), best_focus_mm (from the
        image plane) and the notes.
        """
        return star_test.compute_star_test(self.model.state, largest_defocus_waves).summary()

    def get_eyepiece_view(
        self,
        target: str = "albireo",
        pickering: int | None = DEFAULT_PICKERING,
        zoom: float | None = None,
    ) -> bytes:
        """A picture (PNG) of the view through the telescope's eyepiece (#417): a double star or
        Jupiter and its moons now, in the eyepiece's round field (north up, east left), through
        the design's own pupil (obstruction, spider, aberrations) and the seeing. Its corner
        gives the true and apparent field and the magnification, its notes what is shown.
        Needs a telescope with an eyepiece (add_instrument).

        target is one of: albireo, mizar, almach, eta_cas, iota_cas, mesarthim, castor, izar,
        delta_cyg, double_double, zeta_her, 52_ori, lambda_cyg, eta_crb, jupiter. pickering is
        the seeing, 1 (worst) to 10 (perfect); 0 or none for none. zoom is 1 for the whole
        field, more to enlarge (2, 4, 8, ...); none fits the target.
        """
        result = eyepiece_sky.compute_eyepiece_view(
            self.model.state, target, pickering or None, zoom
        )
        return figures.figure_to_png_bytes(star_figures.draw_eyepiece_view(result))
