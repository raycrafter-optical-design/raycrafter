"""The tangent plane of a curved image surface, in which the PSF and MTF are laid out (#570).

A detector on a curved image is the surface, so the PSF and MTF belong on its tangent plane at
P, the chief ray's point: a pattern in the plane across the axis, z = constant through P, is the
wrong one. A plane wave along direction (L, M, N) has the frequencies (L, M) / wavelength there
and (d . e1, d . e2) / wavelength on the tangent plane, e1 and e2 being unit vectors in it. Along
the tilt the frequency scales by k = cos(chief ray, normal) / cos(chief ray, z); across it, not
at all. Zemax's Huygens MTF is given on that plane, and its FFT MTF with a tilt correction
(Ansys KA-01496). On a flat image (or at P on the axis of a curved one) the planes are the same
and ``PupilWave.tangent`` is ``None``: nothing changes, bit for bit.

The axes are those of x and y, turned into the plane about the normal n: e1 = unit(x - (x . n) n)
and e2 = n x e1, which is unit(y - (y . n) n) as long as n has no x component or no y component
(always, for an image whose field lies in one meridian) and is square to e1 where it has both.
The rays' landing points (``PupilWave.image_mm``, on the surface) go onto the plane too where
an analysis that sits beside the PSF or MTF measures distances between them
(``on_plane_mm``): the geometric MTF, the geometric encircled energy and the Strehl bound.
The NA (the Airy radius) is measured from the rays' cosines on the plane as well, and the
encircled energy's limit is the same pupil with no aberrations summed there (#574): a perfect
lens's spot on the plane is an ellipse, with local NAs n' sin(theta) across the tilt and
n' sin(theta) cos(beta) along it, beta being the chief ray's angle to the normal.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TangentPlane:
    """The tangent plane of the image surface at P: its normal and the two axes in it.

    Attributes
    ----------
    normal : numpy.ndarray
        The unit normal (x, y, z), pointing towards +z.
    axes : numpy.ndarray
        The two unit vectors of the plane, as rows (2 x 3): the images of the x and y axes.
    forward : float
        +1 where the light travels towards +z, -1 where it travels back (after a fold): the sign
        of the component of the waves' directions along z (the sign of N in (L, M, N)).
    """

    normal: np.ndarray
    axes: np.ndarray
    forward: float = 1.0

    @staticmethod
    def at(normal: np.ndarray, forward: float = 1.0) -> TangentPlane:
        """The tangent plane with this unit normal."""
        along_x = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
        first = along_x / np.linalg.norm(along_x)
        second = np.cross(normal, first)
        return TangentPlane(normal, np.array([first, second]), forward)

    def cosines(
        self, cosine_l: np.ndarray, cosine_m: np.ndarray, image_index: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The direction cosines of waves along the tangent plane's axes, given their (optical)
        cosines (L, M) along x and y: those of the waves' directions (L, M, N) with N the
        remaining one of ``image_index`` (the optical cosines' length)."""
        cosine_n = self.forward * np.sqrt(
            np.maximum(image_index**2 - cosine_l**2 - cosine_m**2, 0.0)
        )
        first, second = self.axes
        return (
            cosine_l * first[0] + cosine_m * first[1] + cosine_n * first[2],
            cosine_l * second[0] + cosine_m * second[1] + cosine_n * second[2],
        )

    def offsets(self, x_mm: np.ndarray, y_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where the points of the plane that are (x, y) from P in the plane across the axis lie
        along the plane's axes (mm): the point of the plane over (x, y) has its z set by the
        tilt."""
        z_mm = -(self.normal[0] * x_mm + self.normal[1] * y_mm) / self.normal[2]
        first, second = self.axes
        return (
            x_mm * first[0] + y_mm * first[1] + z_mm * first[2],
            x_mm * second[0] + y_mm * second[1] + z_mm * second[2],
        )


def on_plane_mm(
    points_mm: np.ndarray, plane: TangentPlane | None, origin_mm: tuple[float, float]
) -> np.ndarray:
    """Points of the image surface given by their x and y (mm, n x 2) as offsets along the axes
    of ``plane`` from ``origin_mm`` (P), so that the distances between them are those on the
    image: along its tilt they are 1 / n_z longer than their x and y say. With no plane (a flat
    image) the points are returned as they are."""
    if plane is None:
        return points_mm
    along_first, along_second = plane.offsets(
        points_mm[:, 0] - origin_mm[0], points_mm[:, 1] - origin_mm[1]
    )
    return np.column_stack([along_first, along_second])
