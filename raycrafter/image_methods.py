"""The ``Bench`` method for image simulation: a picture as the design images it.

``Bench`` (``raycrafter.api``) inherits it. It is kept apart from ``raycrafter.api`` to keep
that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench()
>>> _ = bench.autofocus()
>>> result = bench.image_simulation(pixels=100)  # a chessboard
>>> result.image.shape
(100, 100, 3)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from raycrafter.core.image_simulation import (
    DEFAULT_PIXELS,
    ImageSimulationResult,
    compute_image_simulation,
    load_picture,
)

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState


class ImageMethods:
    """Image simulation, for ``Bench`` to inherit; computed on a copy of the design."""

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
        ``wavelengths_nm`` and ``notes``. With no image to give, ``unavailable_reason``
        says why.

        Parameters
        ----------
        picture : str, Path or numpy.ndarray, optional
            An image file, or an array of rows x columns (grey or colour); a chessboard if
            left out.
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
