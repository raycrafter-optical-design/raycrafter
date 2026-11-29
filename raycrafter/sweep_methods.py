"""The ``Bench`` methods for the whole field of view: the footprint on the image plane, and
spot size against field angle.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. They are
kept apart from ``raycrafter.api`` to keep that file a manageable size.

A 4f scan relay in front of a 16 mm objective, with the scanner at the source plane and the
image plane at the objective's focal plane:

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> for focal_length_mm, front_z_mm in [(50, 100), (200, 350), (16, 550)]:
...     _ = bench.add_paraxial_lens(focal_length_mm, front_z_mm)
>>> bench.lock_source_gap(False)
>>> bench.set_source_gap(50)
>>> bench.set_image_z(616)  # the lenses moved with the source gap
>>> _ = bench.set_field(0, diameter_mm=3)
>>> result = bench.footprint(max_angle_deg=5)
>>> round(result.field_of_view_x_mm, 4), round(result.field_of_view_y_mm, 4)  # mm
(0.6999, 0.6999)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core import field_sweep

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState


class SweepMethods:
    """The footprint and RMS against field angle, for ``Bench`` to inherit.

    The analyses run here on a copy of the design (``Bench._state``), so they work the same
    on a headless bench and on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _state(self, field_index: int | None = None) -> OpticalState: ...

    def footprint(
        self,
        field_index: int | None = None,
        max_angle_deg: float | None = None,
        points: int = field_sweep.FOOTPRINT_POINTS,
    ) -> field_sweep.FootprintResult:
        """Where the light lands on the image plane, and the field of view there.

        One field (default: selected) is swung up and down from -``max_angle_deg`` to
        +``max_angle_deg``: a beam about the point where it crosses the source plane (put the
        source plane at a scanner), or about the aperture stop while the fields fill it. Its
        chief ray is also scanned over a grid of x and y angles.

        The result has ``field_of_view_x_mm`` and ``field_of_view_y_mm`` (the length of the
        chief ray's path, NaN if it is blocked at either end), ``corner_chief_ray_mm``,
        ``grid_angles_deg`` and ``grid_chief_ray_points`` (indexed [y angle, x angle]),
        ``max_radius_mm`` (the farthest any ray of the y scan lands), ``angles_deg``,
        ``scan_chief_ray_points`` and ``scan_spots`` for the y scan, and
        ``field_chief_ray_points`` and ``field_spots`` for the design's own fields. Positions
        are in mm from the axis; a spot's true ones are ``position_x`` and ``position_y``.

        Parameters
        ----------
        field_index : int, optional
            The field that is swung.
        max_angle_deg : float, optional
            If left out, the largest angle of the design's fields, or 10 degrees if all are
            on the axis.
        points : int
            Angles in the scan.

        Raises
        ------
        ValueError
            If there is no such field, or the angle or number of points is out of range.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> _ = bench.add_paraxial_lens(50, 20)
        >>> bench.set_image_z(70)
        >>> result = bench.footprint(max_angle_deg=2)
        >>> round(float(result.scan_chief_ray_points[-1, 1]), 3)  # f tan(2 degrees), mm
        1.746
        """
        return field_sweep.compute_footprint(self._state(field_index), max_angle_deg, points)

    def rms_vs_field(
        self,
        field_index: int | None = None,
        max_angle_deg: float | None = None,
        points: int = field_sweep.RMS_VS_FIELD_POINTS,
    ) -> field_sweep.RmsVsFieldResult:
        """RMS spot radius on the image plane for angles from 0 to ``max_angle_deg``.

        One field (default: selected) is swung as for ``footprint``, at every wavelength of
        the design's fields. Focus first (``autofocus``) to compare designs.

        The result has ``angles_deg``, ``wavelengths_nm``, ``rms_radius`` (mm, one row per
        wavelength; about each spot's own centroid; NaN where no light gets through),
        ``vignetted`` (the same shape: True where some of the light is cut off) and
        ``airy_radius`` (mm per wavelength, on the axis; NaN for a parallel beam).

        Parameters
        ----------
        field_index : int, optional
            The field that is swung.
        max_angle_deg : float, optional
            As for ``footprint``.
        points : int
            Angles from 0 to the largest.

        Raises
        ------
        ValueError
            As ``footprint``.

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.autofocus()
        >>> bench.rms_vs_field(max_angle_deg=5, points=3).angles_deg.tolist()
        [0.0, 2.5, 5.0]
        """
        return field_sweep.compute_rms_vs_field(self._state(field_index), max_angle_deg, points)
