"""The ``Bench`` methods for pictures of what the design images: image simulation (a picture
as the design images it), the star pictures (#379) and the eyepiece view (#417).

``Bench`` (``raycrafter.api``) inherits them. It is kept apart from ``raycrafter.api`` to keep
that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench()
>>> _ = bench.autofocus()
>>> result = bench.image_simulation(pixels=100)  # a chessboard
>>> result.image.shape
(100, 100, 3)
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from raycrafter.core.eyepiece_sky import (
    AUTOMATIC,
    EyepieceViewResult,
    compute_eyepiece_view,
)
from raycrafter.core.eyepiece_sky import (
    DEFAULT_PIXELS as EYEPIECE_PIXELS,
)
from raycrafter.core.image_simulation import (
    DEFAULT_PIXELS,
    ImageSimulationResult,
    compute_image_simulation,
    load_picture,
)
from raycrafter.core.seeing import DEFAULT_PICKERING
from raycrafter.core.star_field import StarFieldResult, compute_star_field
from raycrafter.core.star_test import (
    DEFAULT_LARGEST_DEFOCUS_WAVES,
    StarTestResult,
    compute_star_test,
)

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState


class ImageMethods:
    """Image simulation and the star pictures, for ``Bench`` to inherit; computed on a copy of
    the design."""

    if TYPE_CHECKING:  # provided by Bench

        def _state(self, field_index: int | None = None) -> OpticalState: ...

    def image_simulation(
        self,
        picture: str | Path | np.ndarray | None = None,
        width: float | None = None,
        wavelengths_nm: tuple[float, ...] | None = None,
        pixels: int = DEFAULT_PIXELS,
        field_index: int | None = None,
    ) -> ImageSimulationResult:
        """A picture as the design images it, on the current image plane (the evaluation
        plane while it is separate, ``evaluation_plane``). It takes a few
        seconds, and is geometric (no diffraction); see ``raycrafter.core.image_simulation``.

        The result has ``image`` (rows x columns x 3, the light on the image plane, 1 for a
        white picture next to the axis), ``shown`` (the same as a screen shows it, for
        saving as a picture), ``source``, ``half_width_mm``, ``half_height_mm``,
        ``wavelengths_nm`` and ``notes``. An image that lands upside down is turned upright,
        to stand as the picture does (``turned_upright``). With no image to give,
        ``unavailable_reason`` says why.

        ``pixel_um`` is the side of one pixel of ``image`` on the image plane, and
        ``spots_smaller_than_pixel`` is True if the RMS spot radius is smaller than that for the
        selected field (``rms_spot_radius_um``) and everywhere in the picture
        (``widest_rms_spot_um``, its colours together), so that the lens's own blur cannot be
        seen (a smaller ``width`` or more ``pixels`` shows it); None where not known.
        ``shown_source`` is the picture on the image's number of pixels, to set beside it.

        Parameters
        ----------
        picture : str, Path or numpy.ndarray, optional
            An image file, the name of a photograph RayCrafter has ("Swiss Alps" or "London
            dog days"), or an array of rows x columns (grey or colour); a chessboard if left
            out.
        width : float, optional
            The picture's width: degrees for beams, mm on a finite object. By default its
            corners reach the design's farthest field.
        wavelengths_nm : tuple of float, optional
            For red, green and blue, or one, shown in grey. By default white light (656.3,
            587.6, 486.1) if all the design's wavelengths are visible, else the design's.
        pixels : int
            Across the image.
        field_index : int, optional
            The field whose width or NA lights the picture (default: selected).

        Raises
        ------
        ValueError
            If the picture cannot be read, or a setting is out of range.

        Example
        -------
        >>> from matplotlib.image import imsave  # doctest: +SKIP
        >>> imsave("image.png", bench.image_simulation("photo.jpg").shown)  # doctest: +SKIP
        """
        if isinstance(picture, str | Path):
            picture = load_picture(picture)
        return compute_image_simulation(
            self._state(field_index), picture, width, wavelengths_nm, pixels
        )

    def star_field(
        self, width_deg: float | None = None, magnification: float | None = None
    ) -> StarFieldResult:
        """A field of stars at infinity as the design images them (#379): each star traced
        (geometric: no diffraction), so coma, vignetting and colour show, whatever the design's
        symmetry.

        ``width_deg`` is the width of the square patch of sky (by default its corners reach the
        farthest field, or, with every field on the axis, the angle at which vignetting takes
        half the light); ``magnification`` enlarges each star's image about its centre (by
        default so that the largest blur shows). The result has ``image`` (light, the
        brightest pixel 1; ``shown`` for a screen), ``half_width_mm``, and for each star
        ``centres_mm``, ``blur_um`` and ``light``; ``summary()`` gives the numbers. See
        ``raycrafter.core.star_field``.

        Example
        -------
        >>> result = Bench().star_field()
        >>> result.image.shape
        (500, 500, 3)
        """
        return compute_star_field(self._state(), width_deg, magnification)

    def star_test(
        self,
        largest_defocus_waves: float = DEFAULT_LARGEST_DEFOCUS_WAVES,
        field_index: int | None = None,
    ) -> StarTestResult:
        """The star test (#379): one star in focus and at steps either side, up to
        ``largest_defocus_waves`` of defocus, from the PSF (diffraction, the obstruction's
        hole, the spider's spikes). A row for the star on the axis, and one at the field
        (default: selected) if it is off the axis, at its wavelength.

        The result's ``rows`` hold ``StarTestFrame``s (``defocus_waves``, ``defocus_mm`` from the
        best focus, ``x_um``, ``y_um``, ``intensity``: 1 is a perfect wavefront's peak in focus;
        ``shown`` as drawn); ``summary()`` gives the numbers. See ``raycrafter.core.star_test``.

        Raises
        ------
        ValueError
            If there is no such field, or the defocus is out of range.
        """
        return compute_star_test(self._state(field_index), largest_defocus_waves)

    def eyepiece_view(
        self,
        target: str = "albireo",
        pickering: int | None = DEFAULT_PICKERING,
        zoom: float | None = AUTOMATIC,
        frame: int = 0,
        when: datetime | None = None,
        pixels: int = EYEPIECE_PIXELS,
        aspect: float = 1.0,
    ) -> EyepieceViewResult:
        """The view through a telescope's eyepiece (#417): a double star or Jupiter in the
        eyepiece's field, north up and east left, through the design's own pupil (obstruction,
        spider, aberrations) and the seeing. Needs a telescope with an eyepiece.

        ``target`` is a key of ``raycrafter.core.eyepiece_sky.target_names()`` (the double
        stars, e.g. "albireo", "double_double", "eta_crb", and "jupiter"); ``pickering`` the
        seeing, 1 (worst) to 10 (perfect), or None for none; ``zoom`` 1 for the whole field,
        more to enlarge, None to fit the target; ``frame`` the frame of the seeing's animation
        (0.2 s each); ``when`` Jupiter's moment (UTC; now by default). The result has
        ``picture`` (``light``; ``shown`` for a screen), ``setup`` (magnification, true and
        apparent field), ``corner_lines()`` and ``notes``; ``summary()`` gives the numbers. See
        ``raycrafter.core.eyepiece_sky``.

        Raises
        ------
        ValueError
            If the target, the seeing or the zoom is unknown.
        """
        return compute_eyepiece_view(
            self._state(), target, pickering, zoom, pixels, aspect, frame, when=when
        )
