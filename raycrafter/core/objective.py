"""The aplanatic virtual objective: sine-condition pupil mapping, a stigmatic focus, a true path (#355).

A microscope objective described by what a datasheet gives: focal length ``f``, maximum NA, the
refractive index ``n`` of the medium the object sits in (air 1, water 1.33, oil 1.515), the size
and place of the back aperture, the working distance. It has no lenses. It sends every ray
through the Abbe sine condition and gives it the optical path of a perfect objective, so that
wavefront analyses (OPD, Strehl, PSF, MTF) of whatever is built around it are right. Ported from
the prototype of 2p_tissue_phantom (``virtual_objective``, its issues #6 and #7), for the
infinite conjugate only: the objective of a bench is followed by a collimated beam.

The frame of this module: the object (focal) plane is z = 0, the axis is z, light travels
towards +z, the objective is at z > 0; x, y, z in millimetres. The objective's Optiland
surface (``raycrafter.core.objective_optiland``) and ``trace`` are the same function.

The mapping
-----------
``f`` is the objective's focal length as the manufacturer states it (tube-lens focal length
divided by the magnification): the image-side focal length, in air. In the object medium the
focal length is n f. The sine condition, n y sin(theta) = y' sin(theta'), holds for a perfect
objective. With the image side collimated it says that a ray leaving the focus at angle theta
to the axis, in the medium of index n, crosses the back aperture at the height

    h = n f sin(theta)          (a thin ideal lens would give f tan(theta))

The marginal ray has n sin(theta) = NA, so **the back-aperture radius is f NA whatever n is**,
and the diameter 2 f NA is the default of ``pupil_diameter_mm``. The index sits inside the NA;
it does not make the back aperture larger. Example: f = 9 mm, NA 0.94 in water (n = 1.333):
h_max = f NA = 8.46 mm and theta_max = 45 degrees in the water. At NA 0.8 in air a tangent
mapping would put the marginal ray at f tan(theta) = 1.33 f against the sine mapping's 0.8 f.

For an object point off the axis, at Y = (Y_x, Y_y) in the focal plane, a ray of direction
u = (L, M, N) (unit; angle theta to the axis, azimuth phi) leaves the objective at the
transverse position

    P_exit = Y + n f (L, M)        (n f sin(theta) from the point's own chief ray)

The chief ray (L = M = 0) is parallel to the axis in object space and leaves at Y: the
objective is telecentric on the object side, as microscope objectives are (the stop sits at
the back focal plane). Measured from the chief ray the height is n f sin(theta), and each
ray keeps its azimuth. The beam is collimated and tilted by the paraxial angle

    tan(alpha) = |Y| / (n' f),   direction d = (-Y_x, -Y_y, n' f) / norm

(the image is inverted; f tan(alpha) is the image height of a lens of focal length f, so no
distortion is added). n' is the index of the medium behind the objective, 1 for air (what a
datasheet's f means); another medium divides the slope by n', as Optiland's ideal lens does.
Y is taken from the ray itself (where its line crosses z = 0), so any ray is handled,
including rays from points off the focal plane (defocus).

The path
--------
Two reference surfaces: the object-side sphere S_o, centre F = (0, 0, 0), radius rho = n f,
vertex at z = rho (the principal plane); and the image side, the plane z = rho. A ray gets the
path of a perfect objective: the Debye path to the plane through F + rho u normal to u,
n (rho - s . u) for a ray starting at s (``plane_path_correction_mm`` is what to add to n times
the distance to S_o). On axis every ray leaves the plane z = rho parallel to the axis with
the same path: the wavefront is a plane, exactly, a stigmatic focus with zero OPD at any NA, not
just paraxially. Off axis the terms linear in the field cancel (that is the sine condition
written in paths: with d_xy = -Y / f and P_exit = Y + rho (L, M), -d . P_exit = Y^2 / f +
n Y.u, and the path to S_o is n (rho - Y.u) to first order), so there is no coma linear in the
field; with the plane path every field point's wavefront is a plane, tilt and piston only, and
the rays are normal to it (Malus). The prototype's other path, the two-reference-sphere one,
leaves (Y.u)^2 / (2 f) of field aberration (26 waves peak to valley at the Olympus 20x's
0.66 mm field) that contradicts its own stigmatic rays and that no real objective shows
(prototype issue #7): not carried over.

Limits (all must pass for a ray to be accepted)
-----------------------------------------------
It reaches S_o going forward from inside it; it passes the NA, n sin(theta) <= NA (theta the
ray's own angle to the axis); it passes the back aperture, a circle of diameter
``back_aperture_diameter_mm`` centred on the axis, in the plane ``pupil_distance_mm`` beyond the
principal plane; and it passes the optional field limit
(``raycrafter.core.objective_field_limit``). By default the back aperture is at the back focal
plane (``pupil_distance_mm`` = f, where an objective's stop sits) and 2 f NA across; there it
cuts exactly the NA cone of every field point, so the pure model accepts the whole NA cone from
every object point. Move the aperture and the beam of a field point, tilted, slides across it,
and vignettes.

Light that goes to the sample
-----------------------------
On the bench the objective can be turned round (``PlacedLens.flipped``). Light from in front of it
is then sent to the sample by the same sine condition (``raycrafter.core.sine_lens``), and
``accepts_to_sample`` applies the same limits. They hold for a ray whichever way it goes, so the
back aperture is then in *front* of the principal plane, and the field limit is asked about the
same ray travelled backwards, from the sample. The index of the sample's medium is then the gap's
own, not ``object_index``. Light traced out of the objective and back through the turned one comes
back to the point it left, but for the difference between f sin and f tan of the beam's angle (a tilted
beam leaves for its point Y at tan(alpha) = Y / f and lands at f sin(alpha)): 0.1 % of Y at 2.5 degrees.

The working distance is the distance from the object plane to the front of the objective. The
model has no lenses, so it does not change any path. It is checked against the geometry (the
front must lie before the principal sphere) and is where the side view draws the front.

What the model is not
---------------------
It is exact for the sine condition and the on-axis focus. A real objective's residual design
is not given by a first-order model (best-focus wavefront 0.1 to 0.5 waves from the real
patent objectives', prototype issue #7), and its pupil mapping across the field differs from
the sine mapping by 1 to 4 % of f NA. Sources far off the focal plane are only paraxially right
(the Herschel condition is incompatible with the sine condition). The index is one number: no
dispersion. There is no transmission loss, apodisation or polarisation. Refractive only.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from raycrafter.core.objective_field_limit import (
    AutomaticFieldLimit,
    FieldFalloff,
    FrontAperture,
    cone_directions,
    field_limit_from_dict,
)

FieldLimitType = AutomaticFieldLimit | FrontAperture | FieldFalloff
# The automatic field limit assumes a field number of 22 mm behind a 180 mm tube lens, which
# gives the field's radius in the sample as this share of the focal length.
AUTOMATIC_FIELD_RADIUS_PER_FOCAL_LENGTH = 22.0 / 2.0 / 180.0
# The catalogue's fidelity tier of an objective made of datasheet numbers
# (``raycrafter.lenscatalog.catalog.PROVENANCE_MEANINGS``)
OBJECTIVE_PROVENANCE = "datasheet-only"
# Rounding of a ray's own angle and position, when comparing with the NA and the aperture.
_LIMIT_TOLERANCE = 1e-12


# The front is taken to be at this share of the longest working distance the NA allows, where the
# datasheet gives none.
UNSTATED_WORKING_DISTANCE = 0.25


@dataclass(frozen=True)
# Note: the exit pupil position follows the sine mapping for an image index n' of 1. With n' != 1
# (the gap behind filled with a medium) and the default pupil distance f, the NA cone slides across
# the back aperture (Y (1 - 1/n') shift), so it vignettes: set pupil_distance_mm to suit.
class AplanaticObjective:
    """A microscope objective by its datasheet values, with the sine condition built in.

    Attributes
    ----------
    focal_length_mm : float
        The objective's focal length f (tube-lens focal length / magnification), as stated.
    numerical_aperture : float
        Maximum NA = n sin(theta_max); must be below ``object_index``.
    object_index : float
        Refractive index n of the medium the object sits in (1.0 air, 1.333 water, 1.515 oil).
        The bench's gap in front of the objective holds that medium (``raycrafter.core.immersion``
        warns until it does).
    working_distance_mm : float or None
        Distance from the object plane to the front of the objective; where the side view draws
        the front, and checked against the geometry. None: not stated.
    pupil_diameter_mm : float or None
        Diameter of the back aperture; None for what the on-axis marginal ray needs: 2 f NA,
        which follows from the sine condition (see the module docstring).
    pupil_distance_mm : float or None
        Where the back aperture is, measured from the principal plane toward the image side;
        None for ``focal_length_mm``, the back focal plane, where an objective's stop is.
    field_limit : AutomaticFieldLimit or FrontAperture or FieldFalloff or None
        A limit on the field the objective accepts (None: off).
    """

    focal_length_mm: float
    numerical_aperture: float
    object_index: float = 1.0
    working_distance_mm: float | None = None
    pupil_diameter_mm: float | None = None
    pupil_distance_mm: float | None = None
    field_limit: FieldLimitType | None = None

    def __post_init__(self) -> None:
        for name in ("focal_length_mm", "numerical_aperture", "object_index"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be a number")
        if not self.focal_length_mm > 0:
            raise ValueError("The focal length of an objective must be positive")
        if not self.object_index >= 1.0:
            raise ValueError("The index of the object medium must be at least 1")
        if not 0 < self.numerical_aperture < self.object_index:
            raise ValueError(
                f"The numerical aperture must be above 0 and below the object index "
                f"({self.object_index:g}), not {self.numerical_aperture:g}"
            )
        for name in ("pupil_diameter_mm", "pupil_distance_mm", "working_distance_mm"):
            value = getattr(self, name)
            if value is not None and not (0 < value < math.inf):
                raise ValueError(f"{name} must be positive (or not given)")
        front_limit = self.front_limit_distance_mm
        if self.working_distance_mm is not None and self.working_distance_mm >= front_limit:
            raise ValueError(
                f"The working distance {self.working_distance_mm:g} mm is not in front of the "
                f"principal sphere's rim ({front_limit:.3f} mm from the focus)"
            )
        if (
            isinstance(self.field_limit, FrontAperture)
            and self.field_limit.distance_mm >= front_limit
        ):
            raise ValueError("The front aperture must lie in front of the principal sphere")

    # ---- derived geometry -------------------------------------------------------------------

    @property
    def sin_theta_max(self) -> float:
        """sin of the largest ray angle in the object medium: NA / n."""
        return self.numerical_aperture / self.object_index

    @property
    def object_sphere_radius_mm(self) -> float:
        """Radius of the object-side reference sphere, n f: the focal length in the object
        medium, and the distance from the focus to the principal plane."""
        return self.object_index * self.focal_length_mm

    @property
    def pupil_plane_distance_mm(self) -> float:
        """Where the back aperture is, beyond the principal plane: ``pupil_distance_mm``, or f."""
        return self.focal_length_mm if self.pupil_distance_mm is None else self.pupil_distance_mm

    @property
    def back_aperture_diameter_mm(self) -> float:
        """The back aperture's diameter: ``pupil_diameter_mm``, or 2 f NA (what the on-axis
        marginal ray needs at any plane behind the objective, as its output is collimated)."""
        if self.pupil_diameter_mm is not None:
            return self.pupil_diameter_mm
        return 2.0 * self.focal_length_mm * self.numerical_aperture

    @property
    def front_limit_distance_mm(self) -> float:
        """How far from the focus along the axis the NA cone's rim reaches the principal
        sphere: anything in object space in front of it is crossed before the sphere (the limit
        of the working distance and of a front aperture's distance)."""
        return self.object_sphere_radius_mm * math.sqrt(1.0 - self.sin_theta_max**2)

    @property
    def drawn_working_distance_mm(self) -> float:
        """The working distance, or where the datasheet gives none a share
        (``UNSTATED_WORKING_DISTANCE``) of the longest the NA allows."""
        if self.working_distance_mm is not None:
            return self.working_distance_mm
        return UNSTATED_WORKING_DISTANCE * self.front_limit_distance_mm

    @property
    def front_behind_plane_mm(self) -> float:
        """How far the front face is from the principal plane, towards the sample."""
        return self.object_sphere_radius_mm - self.drawn_working_distance_mm

    def focus_behind_plane_mm(self, index_outside: float) -> float:
        """How far the paraxial focus is from the principal plane with a medium of this index at the
        front, in place of the objective's own: the light is bent at the flat front face."""
        outside_mm = self.drawn_working_distance_mm * index_outside / self.object_index
        return self.front_behind_plane_mm + outside_mm

    @property
    def automatic_front_aperture(self) -> FrontAperture:
        """The front aperture that passes the whole NA cone from every point of the estimated
        field: at the working distance (or half way to the principal sphere's rim), of radius
        the on-axis cone's plus the field's. Further out the cone is cut off gradually."""
        distance_mm = self.working_distance_mm or 0.5 * self.front_limit_distance_mm
        cone_radius_mm = distance_mm * math.tan(math.asin(self.sin_theta_max))
        field_radius_mm = AUTOMATIC_FIELD_RADIUS_PER_FOCAL_LENGTH * self.focal_length_mm
        return FrontAperture(2.0 * (cone_radius_mm + field_radius_mm), distance_mm)

    @property
    def applied_field_limit(self) -> FrontAperture | FieldFalloff | None:
        """The field limit that cuts the rays: ``field_limit``, the automatic one worked out."""
        if isinstance(self.field_limit, AutomaticFieldLimit):
            return self.automatic_front_aperture
        return self.field_limit

    # ---- serialisation ----------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Plain-data form (round-trips through ``from_dict``); the project file's."""
        return {
            "focal_length_mm": self.focal_length_mm,
            "numerical_aperture": self.numerical_aperture,
            "object_index": self.object_index,
            "working_distance_mm": self.working_distance_mm,
            "pupil_diameter_mm": self.pupil_diameter_mm,
            "pupil_distance_mm": self.pupil_distance_mm,
            "field_limit": None if self.field_limit is None else self.field_limit.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> AplanaticObjective:
        """Rebuild from ``to_dict`` output (or ``dataclasses.asdict``'s form of it).

        Raises
        ------
        ValueError
            For a value that is not valid (``__post_init__``) or a missing or unknown key.
        """
        known = set(cls.__dataclass_fields__)
        if set(data) - known or not {"focal_length_mm", "numerical_aperture"} <= set(data):
            raise ValueError(f"An objective needs the keys of {sorted(known)}")
        values = dict(data)
        values["field_limit"] = field_limit_from_dict(data.get("field_limit"))
        return cls(**values)

    # ---- the mapping ------------------------------------------------------------------------

    def leave(
        self,
        field_xy_mm: np.ndarray,
        directions: np.ndarray,
        image_index: float | np.ndarray = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The aplanatic hand-over: where and how a ray leaves the principal plane.

        Parameters
        ----------
        field_xy_mm : numpy.ndarray
            (N, 2) the object point (focal plane, z = 0) each ray belongs to: where its line
            crosses that plane.
        directions : numpy.ndarray
            (N, 3) unit directions of the rays in object space.
        image_index : float or numpy.ndarray
            The index of the medium behind the objective (1: air, the datasheet's), one number
            or one for each ray.

        Returns
        -------
        (numpy.ndarray, numpy.ndarray)
            Exit positions (N, 3) on the principal plane, same frame, and unit exit directions
            (collimated: one direction for all the rays of a field point).
        """
        exit_positions = np.empty((len(directions), 3))
        # The sine condition: height n f sin(theta) from the field point's own chief ray.
        exit_positions[:, :2] = field_xy_mm + self.object_sphere_radius_mm * directions[:, :2]
        exit_positions[:, 2] = self.object_sphere_radius_mm
        index = np.broadcast_to(np.asarray(image_index, dtype=float), (len(directions),))
        exit_directions = np.concatenate(
            [-field_xy_mm / (index[:, None] * self.focal_length_mm), np.ones((len(directions), 1))],
            axis=1,
        )
        exit_directions = exit_directions / np.linalg.norm(exit_directions, axis=1, keepdims=True)
        return exit_positions, exit_directions

    def at_pupil_plane(self, positions: np.ndarray, directions: np.ndarray) -> np.ndarray:
        """(N, 2) where rays that left at ``positions`` in ``directions`` cross the plane of the
        back aperture (the principal plane + ``pupil_plane_distance_mm``)."""
        plane_z = self.object_sphere_radius_mm + self.pupil_plane_distance_mm
        return (
            positions[:, :2]
            + directions[:, :2] * ((plane_z - positions[:, 2]) / directions[:, 2])[:, None]
        )

    def limits(
        self,
        hit_points_mm: np.ndarray,
        directions: np.ndarray,
        reached: np.ndarray,
        image_index: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Map rays met on the object sphere, and say which pass each limit.

        Parameters
        ----------
        hit_points_mm, directions : numpy.ndarray
            (N, 3) points on the object sphere (focal-plane frame) and unit directions there.
        reached : numpy.ndarray
            (N,) boolean: which rays really met the sphere (the others are given a placeholder
            point and are never accepted).
        image_index : float
            The index of the medium behind the objective.

        Returns
        -------
        tuple
            Exit positions (N, 3), exit directions (N, 3), positions in the back-aperture plane
            (N, 2), and three boolean arrays: passes the NA, the back aperture, the field limit.
        """
        placeholder = [0.0, 0.0, self.object_sphere_radius_mm]
        safe_hit = np.where(reached[:, None], hit_points_mm, placeholder)
        safe_direction = np.where(reached[:, None], directions, [0.0, 0.0, 1.0])
        # Where the ray's line crosses the focal plane z = 0: the field point it belongs to.
        field_xy = safe_hit[:, :2] - safe_direction[:, :2] * (
            safe_hit[:, 2:3] / safe_direction[:, 2:3]
        )
        exit_positions, exit_directions = self.leave(field_xy, safe_direction, image_index)
        at_pupil = self.at_pupil_plane(exit_positions, exit_directions)
        inside_na = reached & (
            self.object_index * np.hypot(safe_direction[:, 0], safe_direction[:, 1])
            <= self.numerical_aperture * (1 + _LIMIT_TOLERANCE)
        )
        inside_pupil = reached & (
            np.hypot(at_pupil[:, 0], at_pupil[:, 1])
            <= self.back_aperture_diameter_mm / 2.0 * (1 + _LIMIT_TOLERANCE)
        )
        field_limit = self.applied_field_limit
        if field_limit is None:
            inside_field = reached.copy()
        else:
            inside_field = reached & field_limit.accepts(
                field_xy, safe_direction, self.sin_theta_max
            )
        return exit_positions, exit_directions, at_pupil, inside_na, inside_pupil, inside_field

    def accepts_to_sample(
        self,
        positions_mm: np.ndarray,
        directions: np.ndarray,
        focus_xy_mm: np.ndarray,
        cosines_behind: np.ndarray,
        sample_index: np.ndarray,
    ) -> np.ndarray:
        """Which rays on their way to the sample pass the NA, the back aperture and the field limit.

        Parameters
        ----------
        positions_mm, directions : numpy.ndarray
            (N, 2) where the rays arrive at the principal plane, and (N, 3) their unit directions.
        focus_xy_mm : numpy.ndarray
            (N, 2) where they cross the focal plane, in the sample.
        cosines_behind : numpy.ndarray
            (N, 2) their optical direction cosines there, n (L, M).
        sample_index : numpy.ndarray
            (N,) the index n of the medium they are in there.

        Returns
        -------
        numpy.ndarray
            (N,) boolean; False for a ray that is not a number.
        """
        # Back along each ray to the plane of the back aperture, in front of the principal plane
        slopes = directions[:, :2] / directions[:, 2:3]
        at_pupil = positions_mm - self.pupil_plane_distance_mm * slopes
        inside_na = np.hypot(cosines_behind[:, 0], cosines_behind[:, 1]) <= (
            self.numerical_aperture * (1 + _LIMIT_TOLERANCE)
        )
        inside_pupil = np.hypot(at_pupil[:, 0], at_pupil[:, 1]) <= (
            self.back_aperture_diameter_mm / 2.0 * (1 + _LIMIT_TOLERANCE)
        )
        accepted = inside_na & inside_pupil
        field_limit = self.applied_field_limit
        if field_limit is None or not accepted.any():
            return accepted
        sines = cosines_behind[accepted] / sample_index[accepted, None]
        # The same ray from the sample to the objective, which is then at z > 0
        backwards = np.column_stack([-sines, np.sqrt(1.0 - np.sum(sines**2, axis=1))])
        accepted[accepted] = field_limit.accepts(
            focus_xy_mm[accepted], backwards, self.sin_theta_max
        )
        return accepted

    def plane_path_correction_mm(
        self, hit_points_mm: np.ndarray, directions: np.ndarray
    ) -> np.ndarray:
        """What the path to the object sphere lacks for the Debye path: n (rho - P.u) for a ray
        meeting the sphere at P (focal-plane frame) with unit direction u. Add it to n times
        the distance to the sphere."""
        return self.object_index * (
            self.object_sphere_radius_mm - np.sum(hit_points_mm * directions, axis=1)
        )

    def trace(
        self, positions_mm: np.ndarray, directions: np.ndarray, image_index: float = 1.0
    ) -> TracedRays:
        """Trace rays through the objective, from object space to the objective's output.

        Parameters
        ----------
        positions_mm : array-like
            (N, 3) starting points of the rays in object space (x, y, z in mm; the focal plane
            is z = 0, the objective at z > 0; a ray should start inside the object sphere).
        directions : array-like
            (N, 3) directions (any length; the z component must be positive to be accepted).
        image_index : float
            The index of the medium behind the objective (1: air).

        Returns
        -------
        TracedRays
            Exit positions and directions, the optical path from each start to its exit point,
            and which rays were accepted and which limit stopped the others.
        """
        starts = np.atleast_2d(np.asarray(positions_mm, dtype=float))
        unit = np.atleast_2d(np.asarray(directions, dtype=float))
        unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
        radius = self.object_sphere_radius_mm
        # Forward intersection with the sphere |P| = radius, from a start inside it.
        along = np.sum(starts * unit, axis=1)
        discriminant = along**2 - (np.sum(starts**2, axis=1) - radius**2)
        reached = (unit[:, 2] > 0) & (np.sum(starts**2, axis=1) < radius**2) & (discriminant >= 0)
        distance = np.where(reached, -along + np.sqrt(np.where(reached, discriminant, 0.0)), 0.0)
        hit_points = starts + unit * distance[:, None]
        exit_positions, exit_directions, at_pupil, inside_na, inside_pupil, inside_field = (
            self.limits(hit_points, unit, reached, image_index)
        )
        optical_path = self.object_index * distance + self.plane_path_correction_mm(
            hit_points, unit
        )
        return TracedRays(
            positions_mm=exit_positions,
            directions=exit_directions,
            optical_path_mm=optical_path,
            pupil_positions_mm=at_pupil,
            reached=reached,
            inside_numerical_aperture=inside_na,
            inside_pupil=inside_pupil,
            inside_field_limit=inside_field,
        )

    def opd_mm(self, traced: TracedRays, reference_index: int | None = None) -> np.ndarray:
        """The wavefront error (OPD, mm) of traced rays against a perfect wavefront.

        The perfect wavefront is the plane normal to the reference ray, through the reference
        ray's exit point. The OPD of a ray is its optical path to that plane minus the
        reference ray's: positive when it is longer. Zero for every ray of an aberration free
        beam. Rays that were not accepted give NaN. Whatever is added after the objective is a
        separate matter; this is the objective's own wavefront.

        Parameters
        ----------
        traced : TracedRays
            From ``trace`` (all the rays of one field point).
        reference_index : int, optional
            Which ray is the reference (the chief ray). Default: the accepted ray whose position
            at the back aperture is nearest the axis.
        """
        accepted = traced.accepted
        if reference_index is None:
            radius = np.hypot(*traced.pupil_positions_mm.T)
            reference_index = int(np.argmin(np.where(accepted, radius, np.inf)))
        path = traced.optical_path_mm
        positions, directions = traced.positions_mm, traced.directions
        origin, reference_direction = positions[reference_index], directions[reference_index]
        # Distance from each exit point, along its own direction, to the plane through the
        # reference ray's exit point normal to the reference direction.
        to_plane = ((origin - positions) @ reference_direction) / (directions @ reference_direction)
        opd = path + to_plane - path[reference_index]
        return np.where(accepted, opd, np.nan)

    @cached_property
    def sampling_directions(self) -> tuple[np.ndarray, np.ndarray]:
        """Directions filling the NA cone and their solid-angle weights (``cone_directions``)."""
        return cone_directions(self.sin_theta_max)


@dataclass(frozen=True)
class TracedRays:
    """Rays after the objective (from ``AplanaticObjective.trace``), in the focal-plane frame.

    Attributes
    ----------
    positions_mm : numpy.ndarray
        (N, 3) where each ray leaves the objective, on the principal plane. Meaningless for
        rays that did not reach.
    directions : numpy.ndarray
        (N, 3) unit directions after the objective.
    optical_path_mm : numpy.ndarray
        Optical path from the ray's start to its exit point (index times length, mm, with the
        Debye correction of ``AplanaticObjective.plane_path_correction_mm``).
    pupil_positions_mm : numpy.ndarray
        (N, 2) where the ray crosses the back-aperture plane: the pupil mapping.
    reached, inside_numerical_aperture, inside_pupil, inside_field_limit : numpy.ndarray
        Boolean (N,): the ray met the object sphere going forward from inside it, and passed
        the NA, the back aperture and the field limit (each includes ``reached``).
    """

    positions_mm: np.ndarray
    directions: np.ndarray
    optical_path_mm: np.ndarray
    pupil_positions_mm: np.ndarray
    reached: np.ndarray
    inside_numerical_aperture: np.ndarray
    inside_pupil: np.ndarray
    inside_field_limit: np.ndarray

    @property
    def accepted(self) -> np.ndarray:
        """The rays that passed every limit."""
        return (
            self.reached
            & self.inside_numerical_aperture
            & self.inside_pupil
            & self.inside_field_limit
        )


def trace_rays(
    objective: AplanaticObjective,
    positions_mm: np.ndarray,
    directions: np.ndarray,
    image_index: float = 1.0,
) -> TracedRays:
    """Trace rays (positions in mm, directions) through ``objective``: see
    ``AplanaticObjective.trace``. The entry point for comparisons and validation."""
    return objective.trace(positions_mm, directions, image_index)


def acceptance_share(objective: AplanaticObjective, heights_mm: np.ndarray) -> np.ndarray:
    """The measured accepted share of the NA cone at each object height.

    An isotropic emitter in the focal plane at each height (on the x axis) radiates into the
    cone of half-angle asin(NA / n) about the axis; the share is the fraction of that solid angle
    traced through the whole objective (NA, back aperture and field limit). Compare with the
    field limit's own table to see what the pupil clips add.
    """
    directions, weights = objective.sampling_directions
    shares = []
    for height in np.atleast_1d(np.asarray(heights_mm, dtype=float)):
        starts = np.tile([height, 0.0, 0.0], (len(directions), 1))
        shares.append(float(np.sum(weights * objective.trace(starts, directions).accepted)))
    return np.array(shares)
