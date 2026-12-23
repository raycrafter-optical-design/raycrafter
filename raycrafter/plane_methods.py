"""The ``Bench`` methods for planes: key planes (focal points and foci), putting elements on
them, the shape of the image surface, and the evaluation plane.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. They are
kept apart from ``raycrafter.api`` to keep that file a manageable size.

An objective is put with its rear focal plane on a tube lens's front focal point like this:

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> objective = bench.add_paraxial_lens(10.0)  # at z = 100 mm
>>> tube = bench.add_paraxial_lens(200.0)
>>> bench.set_image_z(600.0)
>>> bench.move_element_to(tube.index, front_z_mm=330.0).front_z_mm
330.0
>>> (target,) = [p for p in bench.key_planes() if p.label == "F of Paraxial f=+200 mm"]
>>> target.z_mm
130.0
>>> bench.move_element_to(objective.index, front_z_mm=target.z_mm - 10.0).front_z_mm
120.0
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from raycrafter.core.key_planes import KeyPlane
from raycrafter.core.state import plain_reference

if TYPE_CHECKING:
    from raycrafter.api import ElementInfo


class PlaneMethods:
    """Finding key planes and moving elements onto them, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        @property
        def elements(self) -> list[ElementInfo]: ...

    def key_planes(self) -> list[KeyPlane]:
        """Every focal point and focus, left to right (see ``raycrafter.core.key_planes``).

        Each has ``z_mm``, ``kind``, ``owner``, ``element_indices``, ``distance_mm`` (of a
        focal point, from the glass) and ``label``, e.g. ``"F\u2032 of AC254-100-A"``.

        Example
        -------
        >>> bench = Bench()
        >>> rear = bench.key_planes()[2]
        >>> rear.label, round(rear.distance_mm, 1)
        ('F\u2032 of ACT508-200-A', 190.8)
        """
        return [
            KeyPlane(
                z_mm=plane["z_mm"],
                kind=plane["kind"],
                element_indices=tuple(plane["element_indices"]),
                owner=plane["owner"],
                distance_mm=plane["distance_mm"],
            )
            for plane in self._call("get_key_planes")["planes"]
        ]

    def set_image_radius(
        self,
        radius_mm: float | None,
        sagittal_radius_mm: float | None = None,
        conic: float = 0.0,
        aspheric_coefficients: Sequence[float] = (),
    ) -> None:
        """Curve the image surface, or make it flat (``None`` or 0).

        With one radius (mm) it is a bowl (a sphere). ``sagittal_radius_mm`` gives the x-z
        plane its own radius (0: flat there), and ``radius_mm`` is then the tangential (y-z)
        one: a toroid. Positive puts a centre beyond the image, negative towards the lenses.

        A surface with one radius may have a ``conic`` constant (-1: a paraboloid) and
        ``aspheric_coefficients``, those of r^2, r^4, ... r^16 as in Zemax's EVENASPH, which may
        also stand on a flat radius. Each call sets the whole shape: without them it is a
        sphere.

        Raises
        ------
        ValueError
            If a radius is under 1 mm, there are more than eight terms, or a toroid is given
            a conic constant or aspheric terms; nothing is changed then.

        Example
        -------
        >>> bench = Bench()
        >>> bench.set_image_radius(-120.0)
        >>> bench.image_tangential_radius_mm, bench.image_sagittal_radius_mm
        (-120.0, -120.0)
        >>> bench.set_image_radius(-120.0, sagittal_radius_mm=0)
        >>> bench.image_tangential_radius_mm, bench.image_sagittal_radius_mm
        (-120.0, inf)
        >>> bench.set_image_radius(-120.0, conic=-1.0, aspheric_coefficients=[0.0, 2e-7])
        >>> bench.image_conic, bench.image_aspheric_coefficients
        (-1.0, (0.0, 2e-07))
        >>> bench.set_image_radius(None)
        >>> bench.image_tangential_radius_mm
        inf
        """

        def sent(radius: float | None) -> float:
            return 0.0 if radius is None or radius == float("inf") else float(radius)

        sagittal = None if sagittal_radius_mm is None else sent(sagittal_radius_mm)
        self._call(
            "set_image_radius",
            radius_mm=sent(radius_mm),
            sagittal_radius_mm=sagittal,
            conic=float(conic),
            aspheric_coefficients=[float(value) for value in aspheric_coefficients],
        )

    def set_image_semi_aperture(self, radius_mm: float | None) -> None:
        """Give the image surface a round clear opening of this radius (mm), centred on the
        axis, or take it away (``None`` or 0).

        Rays that reach the image outside it are stopped, as by a sensor's edge, a field stop
        at the image, a pinhole or a fibre core; every analysis counts them as blocked. It
        belongs to the image: autofocus and through focus move it too. ZMX export writes it as
        the image surface's clear aperture.

        Raises
        ------
        ValueError
            If the radius is negative; nothing is changed then.

        Example
        -------
        >>> bench = Bench()
        >>> bench.set_image_semi_aperture(2.5)
        >>> bench.image_semi_aperture_mm
        2.5
        >>> bench.set_image_semi_aperture(None)
        >>> bench.image_semi_aperture_mm is None
        True
        """
        self._call("set_image_semi_aperture", radius_mm=0.0 if radius_mm is None else radius_mm)

    def move_element_to(self, element: int | str, front_z_mm: float) -> ElementInfo:
        """Put an element's front exactly at ``front_z_mm`` and return its snapshot.

        Raises
        ------
        ValueError
            If it cannot get exactly there; nothing is changed then.

        Example
        -------
        >>> bench = Bench()
        >>> bench.move_element_to(0, front_z_mm=60.0).front_z_mm
        60.0
        """
        result = self._call(
            "move_element_to", element=plain_reference(element), front_z_mm=float(front_z_mm)
        )
        return self.elements[result["moved_element_index"]]

    # ------------------------------------------------------------------ the evaluation plane

    @property
    def evaluation_plane(self) -> float | None:
        """z (mm) of the evaluation plane, where the spot, through-focus, PSF, MTF, ray fan,
        field curvature, distortion, the sweeps against field, the colour analyses and the spot
        sizes and chief rays of ``summary`` are worked out (#245, #282); None while that is the
        image plane.

        Set it to a z to cut the design off there (the elements behind are left out; a stop
        behind it still sets the pupil), or to None to go back to the image plane. The image
        plane, detector, footprint diagram, back aperture and the first-order properties of
        ``summary`` (focal lengths, f-number) stay as they are.
        ``plot`` follows it too, and says so in the plot's title (the Seidel plot then shows the
        surfaces in front of the plane); so does ``image_simulation``.

        Raises
        ------
        ValueError
            On setting a z inside a lens or in front of the back of the first lens; nothing is
            changed then. Behind the image plane is allowed: the light goes on as if nothing
            were there.

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.autofocus()
        >>> bench.evaluation_plane is None
        True
        >>> bench.evaluation_plane = 250.0
        >>> bench.evaluation_plane
        250.0
        >>> round(bench.spots()[0].rms_radius, 2)  # mm, well out of focus there
        1.04
        >>> bench.evaluation_plane = None  # the image plane again
        """
        return self._call("get_design")["evaluation_plane"]["z_mm"]

    @evaluation_plane.setter
    def evaluation_plane(self, z_mm: float | None) -> None:
        if z_mm is None:
            self._call("couple_evaluation_plane")
        else:
            self._call("set_evaluation_plane", z_mm=float(z_mm))

    def separate_evaluation_plane(self) -> float:
        """Make the evaluation plane separate from the image plane again, where it last was
        (the first time, half-way from the back of the first lens to the image plane), and
        return its z (mm)."""
        return self._call("set_evaluation_plane")["evaluation_plane"]["z_mm"]

    def move_evaluation_plane_to_nearest_focus(self) -> float:
        """Put the evaluation plane on the selected field's real focus nearest it, e.g. the
        intermediate image of a 4f relay, and return its z (mm). The image plane stays.

        Raises
        ------
        ValueError
            If that field comes to no focus between the first lens and the image plane.
        """
        return self._call("move_evaluation_plane_to_nearest_focus")["evaluation_plane"]["z_mm"]
