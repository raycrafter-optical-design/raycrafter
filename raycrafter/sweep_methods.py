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

from collections.abc import Sequence
from typing import TYPE_CHECKING

from raycrafter.core import field_sweep
from raycrafter.core.footprint_diagram import (
    FootprintDiagramResult,
    FootprintSurface,
    compute_footprint_diagram,
    footprint_surfaces,
)
from raycrafter.core.state import ElementRef, plain_reference
from raycrafter.core.vignetting import (
    VIGNETTING_POINTS,
    VignettingResult,
    compute_vignetting,
)

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState


class SweepMethods:
    """Footprints, the back aperture and RMS against field angle, for ``Bench`` to inherit.

    The analyses run here on a copy of the design (``Bench._state``), so they work the same
    on a headless bench and on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _state(self, field_index: int | None = None) -> OpticalState: ...

        def _evaluated(self, field_index: int | None = None) -> OpticalState: ...

        def _call(self, tool_name: str, **arguments) -> dict: ...

    def footprint(
        self,
        field_index: int | None = None,
        max_angle_deg: float | None = None,
        points: int = field_sweep.FOOTPRINT_POINTS,
    ) -> field_sweep.FootprintResult:
        """Where the light lands on the image plane, and the field of view there (the window's
        "Field of view" tab; for the rays of each field on any surface, see
        ``footprint_diagram``).

        One field (default: selected) is swung up and down from -``max_angle_deg`` to
        +``max_angle_deg``: a beam about the point where it crosses the source plane (put the
        source plane at a scanner), or about the aperture stop while the fields fill it. Its
        chief ray is also scanned over a grid of x and y angles.

        The result has ``field_of_view_x_mm`` and ``field_of_view_y_mm`` (the length of the
        chief ray's path along each, NaN if blocked at either end or not scanned),
        ``corner_chief_ray_mm``, ``grid_angles_deg`` and ``grid_chief_ray_points`` (indexed [y angle, x angle]),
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
        return field_sweep.compute_footprint(self._evaluated(field_index), max_angle_deg, points)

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
        return field_sweep.compute_rms_vs_field(self._evaluated(field_index), max_angle_deg, points)

    def vignetting(
        self,
        field_index: int | None = None,
        max_angle_deg: float | None = None,
        points: int = VIGNETTING_POINTS,
    ) -> VignettingResult:
        """The share of the light transmitted and the relative illumination for angles from 0
        to ``max_angle_deg``.

        One field (default: selected) is swung as for ``footprint``. The result has
        ``angles_deg``, ``transmitted`` (the share of the light launched that reaches the
        image plane), ``blockers`` (each element that stops light: ``name``,
        ``element_index`` and the ``fraction`` it stops at each angle;
        ``blocked_at(i)`` lists them for one angle) and ``relative_illumination`` (how bright
        the image of an evenly bright scene is, compared with on the axis, with the aperture
        filled; NaN where there is none, see ``illumination_note``). The stop it fills is the
        one chosen, else a datasheet objective's back aperture or the front of the first lens
        (``stop_name``, ``stop_chosen``, ``stop_stand_in``). With scanning mirrors it is the
        brightness of a scan at an even rate with the beam as it is set (``of_scanned_beam``).
        Losses in the glass are not included (see ``transmission``).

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
        >>> bench = Bench(empty=True)  # a thin lens that is the stop: the cos^4 law
        >>> _ = bench.add_paraxial_lens(50, 100, diameter_mm=1)
        >>> bench.set_image_z(150)
        >>> result = bench.vignetting(max_angle_deg=20, points=3)
        >>> [round(float(value), 2) for value in result.relative_illumination]
        [1.0, 0.94, 0.78]
        """
        return compute_vignetting(self._evaluated(field_index), max_angle_deg, points)

    def set_back_aperture(self, element: int | str | None) -> None:
        """Mark the lens or aperture the beams are looked at on, or none (None).

        It changes no optics. It is saved with the design.

        Raises
        ------
        ValueError
            If there is no such element, or it is a mirror or an obstruction.
        """
        self._call(
            "set_back_aperture",
            element=None if element is None else plain_reference(element),
        )

    def back_aperture_footprint(
        self,
        element: int | str | None = None,
        field_index: int | None = None,
        max_angle_deg: float | None = None,
        points: int = field_sweep.FOOTPRINT_POINTS,
    ) -> field_sweep.BackApertureResult:
        """The beams on the back aperture, and how far the beam moves as it is scanned.

        The result has ``field_footprints``, one for each of the design's fields (``x`` and
        ``y`` of its rays in mm, ``rim_x`` and ``rim_y`` round its outline, ``centre``,
        ``chief_ray_point`` and ``fraction_inside`` the clear aperture), and for the scan of
        one field (default: selected) ``angles_deg``, ``scan_footprints``, ``scan_centres``,
        ``walk_mm`` (how far the centre is from where it is at 0 degrees) and
        ``max_walk_mm``. With no element given or marked, ``unavailable_reason`` says so.

        Parameters
        ----------
        element : int or str, optional
            The element to look at, by index or id; the marked back aperture if left out.
        field_index : int, optional
            The field that is scanned.
        max_angle_deg : float, optional
            As for ``footprint``.
        points : int
            Angles in the scan; odd.

        Raises
        ------
        ValueError
            If there is no such element or field, or the angle or number of points is out of
            range.

        Example
        -------
        A scanner relayed 4 times larger onto a back aperture 200 mm behind a second lens:

        >>> bench = Bench(empty=True)
        >>> _ = bench.add_paraxial_lens(50, 100), bench.add_paraxial_lens(200, 350)
        >>> _ = bench.add_aperture(550)
        >>> bench.lock_source_gap(False)
        >>> bench.set_source_gap(50)
        >>> _ = bench.set_field(0, diameter_mm=3)
        >>> bench.set_back_aperture(2)
        >>> result = bench.back_aperture_footprint(max_angle_deg=5)
        >>> round(result.max_walk_mm, 6)
        0.0
        >>> round(float(2 * result.field_footprints[0].rim_y.max()), 3)  # beam width, mm
        12.0
        """
        state = self._state(field_index)
        element_index = None if element is None else state.element_index(element)
        return field_sweep.compute_back_aperture(state, element_index, max_angle_deg, points)

    def footprint_diagram(
        self,
        element: ElementRef | None = None,
        surface: int | None = None,
        fields: Sequence[int] | None = None,
        wavelengths_nm: Sequence[float] | None = None,
    ) -> FootprintDiagramResult:
        """Where every field's rays cross one surface: Zemax's Footprint Diagram.

        The result has ``footprints``, one per field (and wavelength): ``x`` and ``y`` of every
        ray that reaches the surface (mm from the axis; those cut off by the surface's clear
        aperture too, with ``inside`` saying which are within it; ``on_rim`` marks those round the
        edge of the beam, the ones Zemax and ``bench.plot("footprint_diagram")`` draw, and
        ``rays_drawn(footprint, fill_beams=True)`` gives every one), ``chief_ray_point`` and
        ``fraction_inside``. The surface's clear radius is ``radius_mm`` (``None`` if it has
        none, as an open aperture and an image plane with no opening), and, as Zemax
        prints them, ``ray_x_range_mm`` and ``ray_y_range_mm`` (least and greatest), ``max_radius_mm``
        and ``aperture_diameter_mm``. ``wavelengths_nm`` lists those traced. If no light
        reaches the surface ``unavailable_reason`` says so.

        Parameters
        ----------
        element : int or str, optional
            The element to look at, by index, id or name; ``"image"`` for the image plane. If
            left out: the one marked as the back aperture, else the stop, else the front of
            the first lens, else the image plane. ``footprint_surfaces`` lists every choice.
        surface : int, optional
            Which surface of a lens, counted from 0 at its front: the front if left out (the
            stop's own surface for the stop).
        fields : sequence of int, optional
            The fields to show, by index; all by default.
        wavelengths_nm : sequence of float, optional
            Trace every field at each of these, instead of at its own wavelength.

        Raises
        ------
        ValueError
            If there is no such element, surface or field, the name fits more than one
            element, or the element is a fold mirror (its face is tilted).

        Example
        -------
        A 6 mm beam on a lens of 10 mm clear diameter:

        >>> bench = Bench(empty=True)
        >>> _ = bench.add_paraxial_lens(50, 100, diameter_mm=10)
        >>> bench.set_image_z(150)
        >>> _ = bench.set_field(0, diameter_mm=6)
        >>> result = bench.footprint_diagram(0)
        >>> result.aperture_diameter_mm, round(result.max_radius_mm, 3)
        (10.0, 3.0)
        >>> result.fraction_inside
        1.0
        """
        return compute_footprint_diagram(
            self._state(None), element, surface, fields, wavelengths_nm
        )

    def footprint_surfaces(self) -> list[FootprintSurface]:
        """Every surface ``footprint_diagram`` can look at, in order, with the label the
        window's drop-down gives it: each element (each surface of a lens) and the image
        plane. Fold mirrors are left out."""
        return footprint_surfaces(self._state(None))
