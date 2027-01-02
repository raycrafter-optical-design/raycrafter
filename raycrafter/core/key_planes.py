"""Key planes on the bench, and putting an element exactly on one.

These planes are found:

- The **focal points** of every lens, and of every assembly taken as one optic (a Plossl
  pair has one pair of focal points, not two): F in front and F′ behind, paraxial, at the
  selected field's wavelength, with their distance from the outermost glass. A lens or
  assembly with a cylindrical lens has those of each section, the y-z and the x-z (#404),
  each marked with its section (``KeyPlane.section``); a section with no power has none. A telescope's
  eyepiece and eye are optics of their own, apart from the telescope (#459). An assembly that
  is nearly afocal (``is_nearly_afocal``: an afocal telescope at a wavelength other than its
  design's) has none, rather than points kilometres away. An off-axis parabola (#495) has
  its own pair, one reflected focal length (RFL) either side of where the axis meets it
  along the path (``off_axis_focal_planes``): paraxially about the path it is a thin lens of
  focal length RFL, whichever way round it is used, so a relay of OAPs is laid out as a 4f
  relay of lenses is, and its scanners snap onto the OAPs' foci.
- The **source plane**, where it is a thing to build on: the object plane
  (#260) or the pivot of beams at several angles (#286). Only a lens's focal points go on it,
  and only while it stays where it is.
- The **scanners** part way along the path (#483): each scanning mirror, and the midpoint
  between the two mirrors of a close-coupled pair (a catalogue part, #451), where a relay's
  lens puts its focal point. As on the source plane, only focal points go on them.
  Dragged, a pair's mirror can put its partner or the pair's midpoint on a plane too.
- The **scan planes** of black-box scan lenses (#529): where the vendor puts the scan mirror
  (``whitebox.scan_mirror_distance_mm``), for a lens by itself and the way round it was fitted.
  For scanners it replaces the lens's F, which is not quite there: a scanner snaps to the scan
  plane and not to F, and the lens puts its scan plane, not its F, on a scanner.
- The **least beam walk** of a scan (``least_walk_plane``): where, behind the last lens, the scanned
  beams move least across the light. An objective's back aperture goes there, or the next scanner. It
  is 1f behind a tube lens only for small scan angles: the lenses' aberrations bring it nearer.
- The **foci** of the selected field: in each air space after a lens or aperture, where its
  traced rays come to their smallest spot, if they do come to one there.

An element can be put on a plane by itself (e.g. an aperture at a focus) or by one of its own
focal points (e.g. an objective's rear focal plane on a tube lens's focal point): these are
its **anchors**. ``snap`` finds the anchor and plane that nearly coincide as an element is
dragged, and ``move_to`` puts it there exactly.

It has no Qt code.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, fields, replace

import numpy as np
from scipy.optimize import minimize_scalar

from raycrafter.core import (
    emitter_view,
    evaluation_plane,
    eyepieces,
    gaps,
    moving,
    placement,
    return_pass,
)
from raycrafter.core.beam_profile import weighted_mean
from raycrafter.core.best_focus import best_focus_offset
from raycrafter.core.cylinders import has_cylinders, x_section_state
from raycrafter.core.fields import diverging_point_distance_mm, has_angled_beams
from raycrafter.core.media import image_index, medium_index
from raycrafter.core.optic_builder import build_optic, is_afocal, objective_medium_is_wrong
from raycrafter.core.plate_tilt import first_vertex_local_z
from raycrafter.core.ray_launch import (
    join_rays,
    launch_rays,
    trace_rays,
    trace_reference_rays,
)
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.scanners import pair_partner, scanning_mirrors
from raycrafter.core.spot_pupil import quadrature_pupil
from raycrafter.core.state import (
    AnyElement,
    ObjectPoint,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    bends_nothing,
    is_focusing,
)
from raycrafter.core.stop import back_aperture_behind_mm, filled_stop
from raycrafter.core.transmission import objective_elements
from raycrafter.core.windows import is_window
from raycrafter.lenscatalog import whitebox

FRONT_FOCAL = "front focal point"
REAR_FOCAL = "rear focal point"
FOCUS = "focus"
SCANNER = "scanner"
SOURCE = "source plane"
SCAN_PLANE = "scan plane"  # where a scan lens's vendor puts the scan mirror
SCAN_PLANE_ANCHOR = "its scan plane"
LEAST_WALK = "least beam walk"
BACK_APERTURE_ANCHOR = "its back aperture"
ITSELF = "itself"  # the anchor that is an element's own plane

# Rays count as coming to a focus in a space if their spot shrinks to this fraction of its
# size as they enter it. A nearly collimated beam has a faint minimum that is no focus.
FOCUS_SHRINK = 0.25
FOCUS_REACH_MM = 2000.0  # a focus further than this behind the last element is not offered
MOVE_TOLERANCE_MM = 1e-6
WALK_SHRINK = 0.5  # the beams of a scan come together if their walk shrinks to this share
SAME_PLACE_MM = 0.01  # the least beam walk is found to within this
IN_LIQUID_FROM = 1.05  # a lower index at the image is a gas's
NO_GAP_MM = 1e-6  # a source gap this small is none
# An assembly whose focal length is this many times its strongest lens's is afocal but for a
# rounding or a little colour (#459); its lenses are looked at only past NEARLY_AFOCAL_FROM_MM.
NEARLY_AFOCAL_RATIO = 1000.0
NEARLY_AFOCAL_FROM_MM = 10_000.0

# ``_paraxial_foci`` of the last few benches, each with its bench.
_known_foci: deque[tuple[OpticalState, tuple[float, float, float]]] = deque(maxlen=8)


@dataclass(frozen=True)
class KeyPlane:
    """A plane across the axis worth knowing about.

    Attributes
    ----------
    z_mm : float
        Where it is.
    kind : str
        FRONT_FOCAL, REAR_FOCAL, FOCUS, SOURCE, SCANNER, SCAN_PLANE or LEAST_WALK.
    element_indices : tuple of int
        The lenses whose focal point it is; for a focus, the element the rays last left; for
        the source plane, the first lens if its lock ties the plane to it, else none; for a
        scanner, its mirror, or a pair's two mirrors for their midpoint.
    owner : str
        The lens's or assembly's name; for a focus, the field's; for the source plane,
        "scanner", "object plane" or "source plane"; for a scanner, its mirror's name, or
        "midpoint of" and the pair's assembly name; for the least beam walk, what that is.
    distance_mm : float or None
        Of a focal point: from the outermost glass vertex on that side, counted away from
        the glass (negative for a focal point inside or beyond it, as a diverging lens's).
    section : str
        Of a focal point of a lens or assembly with a cylindrical lens (#404): "y" for the y-z
        section's, "x" for the x-z section's; "" otherwise.
    scan_plane_z_mm : float or None
        Of the F of a lens with a scan plane (``scan_plane_z_mm``): where that is.
    is_back_aperture : bool
        Of the focal point of a datasheet objective whose back aperture is there.
    """

    z_mm: float
    kind: str
    element_indices: tuple[int, ...]
    owner: str
    distance_mm: float | None = None
    section: str = ""
    scan_plane_z_mm: float | None = None
    is_back_aperture: bool = False

    @property
    def symbol(self) -> str:
        """ "F", "F′", "focus", "scan plane", "scanner", "object plane" or "source plane"; a
        scanning mirror's name (e.g. "GVS002 fast"); a section's focal point with its section, e.g. "F′ (x-z)"."""
        if self.kind in (SOURCE, SCANNER, LEAST_WALK):
            return self.owner
        symbols = {FRONT_FOCAL: "F", REAR_FOCAL: "F′", FOCUS: "focus", SCAN_PLANE: SCAN_PLANE}
        symbol = symbols[self.kind]
        if self.is_back_aperture:
            return f"{symbol}, back aperture"
        return f"{symbol} ({self.section}-z)" if self.section else symbol

    @property
    def label(self) -> str:
        """What it is, e.g. "F′ of AC254-100-A", "focus of Field 0", "the scanner" or
        "the GVS002 fast"."""
        if self.kind in (SOURCE, SCANNER, LEAST_WALK):
            return f"the {self.owner}"
        return f"{self.symbol} of {self.owner}"


@dataclass(frozen=True)
class Anchor:
    """A point of an element that can be put on a plane.

    Attributes
    ----------
    offset_mm : float
        Behind the element's front vertex (negative: in front of it).
    name : str
        "itself" (an aperture, a thin lens's or a mirror's own plane), "its F" or "its F′";
        for a mirror of a close-coupled scanner pair also "its partner" and "its pair's
        midpoint"; for a scan lens also "its scan plane".
    is_scanner : bool
        The element is a scanning mirror.
    yields_to_scan_plane : bool
        It is the F of a lens with a scan plane, which takes its place on a scanner.
    takes_scanned_beams : bool
        It is where scanned beams are meant to stand still: a back aperture, or a lens's F, where an
        objective's is; an aperture or a mirror itself.
    """

    offset_mm: float
    name: str
    is_scanner: bool = False
    yields_to_scan_plane: bool = False
    takes_scanned_beams: bool = False


# ---------------------------------------------------------------------- finding planes


def lens_unit(state: OpticalState, element_index: int) -> tuple[int, ...]:
    """The lenses that act with this one as one optic: those of its assembly, or itself.

    Empty for an aperture that is in no assembly. A live telescope's eyepiece and eye are each
    one optic of their own (``eyepieces.separate_optics_behind``); its other elements' are
    the telescope's lenses, unless it has mirrors: then its lenses are correctors (a Schmidt
    plate, focal points 100 m away), which have none.
    """
    element = state.elements[element_index]
    if element.assembly_id is None:
        return (element_index,) if isinstance(element, PlacedLens) else ()
    members = [
        index
        for index, other in enumerate(state.elements)
        if other.assembly_id == element.assembly_id
    ]
    instrument = state.instruments.get(element.assembly_id)
    separate = 0 if instrument is None else eyepieces.separate_optics_behind(instrument.inputs)
    if separate and element_index in members[-separate:]:
        return (element_index,)
    in_front = members[: len(members) - separate]
    is_telescope = instrument is not None and "eyepiece" in instrument.inputs
    if is_telescope and any(isinstance(state.elements[index], PlacedMirror) for index in in_front):
        return ()
    return tuple(index for index in in_front if isinstance(state.elements[index], PlacedLens))


def scan_plane_z_mm(state: OpticalState, indices: tuple[int, ...]) -> float | None:
    """Where (z in mm) the vendor of the lenses ``indices`` (``lens_unit``) puts the scan
    mirror: for a black-box scan lens by itself, the way round it was fitted; else None."""
    if len(indices) != 1:
        return None
    lens = state.elements[indices[0]]
    if not isinstance(lens, PlacedLens) or lens.flipped:
        return None
    distance_mm = whitebox.scan_mirror_distance_mm(lens.black_box)
    return None if distance_mm is None else lens.z - distance_mm


def focal_planes(state: OpticalState, indices: tuple[int, ...]) -> list[KeyPlane]:
    """The two focal points of the lenses ``indices`` taken as one optic; with a cylindrical
    lens among them, those of the y-z section, then those of the x-z section (#404).

    Empty if there are none (no lens, or no power, as an afocal pair has).
    """
    lenses = [state.elements[index] for index in indices]
    if any(isinstance(lens, PlacedLens) and lens.is_cylindrical for lens in lenses):
        return [
            *_focal_planes(state, indices, "y"),
            *_focal_planes(x_section_state(state), indices, "x"),
        ]
    return _focal_planes(state, indices, "")


def _focal_planes(state: OpticalState, indices: tuple[int, ...], section: str) -> list[KeyPlane]:
    """The focal points of ``focal_planes`` in the y-z section of ``state`` (the design, or
    ``x_section_state`` of it for the x-z section), marked with ``section``."""
    lenses = [state.elements[index] for index in indices]
    glass = [lens for lens in lenses if isinstance(lens, PlacedLens)]
    if not glass:
        return []
    first, last = glass[0], glass[-1]
    wavelength_nm = state.selected_field.wavelength_nm
    # The media either side count (#188): a focus in water is n times as far away.
    in_front = state.medium_behind(indices[0] - 1)
    # A cylinder's catalogue focal length is of its power section: its sections are traced.
    if len(glass) == 1 and first.paraxial_focal_length_mm is not None and not section:
        focal_length_mm = first.paraxial_focal_length_mm
        front_z = first.z - medium_index(in_front, wavelength_nm) * focal_length_mm
        if first.objective is not None and not first.flipped:
            # The sample's focus is where the datasheet's medium puts it
            front_z = first.z - first.objective.object_sphere_radius_mm
        index_behind = medium_index(first.medium_after, wavelength_nm)
        rear_z = first.z + index_behind * focal_length_mm
        objective = first.objective if first.flipped else None
        if objective is not None and objective_medium_is_wrong(objective, first.medium_after):
            rear_z = first.z + objective.focus_behind_plane_mm(index_behind)
    else:
        alone = lenses_alone(glass, wavelength_nm, in_front)
        # Optiland gives the front focal point relative to the first surface, and the rear one
        # relative to the image surface.
        front_mm, rear_mm, focal_length_mm = _paraxial_foci(alone)
        front_z, rear_z = first.z + front_mm, alone.image_z + rear_mm
        if is_afocal(focal_length_mm):
            return []
        if is_nearly_afocal(glass, focal_length_mm, wavelength_nm, in_front):
            return []
    if len(indices) == 1:
        owner = first.name
    else:
        assembly_id = state.elements[indices[0]].assembly_id
        assert assembly_id is not None  # several lenses act as one only in an assembly
        owner = state.assembly_names[assembly_id]
    found = [
        KeyPlane(
            front_z,
            FRONT_FOCAL,
            indices,
            owner,
            first.z - front_z,
            section,
            scan_plane_z_mm(state, indices),
        ),
        KeyPlane(rear_z, REAR_FOCAL, indices, owner, rear_z - last.back_z, section),
    ]
    if first.is_objective:
        pupil_z = first.z + back_aperture_behind_mm(first)
        found = [
            replace(plane, is_back_aperture=abs(plane.z_mm - pupil_z) <= MOVE_TOLERANCE_MM)
            for plane in found
        ]
    return [plane for plane in found if np.isfinite(plane.z_mm)]


def _paraxial_foci(alone: OpticalState) -> tuple[float, float, float]:
    """Optiland's F1, F2 and f2 (mm) of lenses on a bench of their own (``lenses_alone``).

    Remembered for the last few such benches: the side view asks for those of the lens selected
    at every redraw, and several times for one change, mostly of the same lenses."""
    for bench, foci in list(_known_foci):
        if bench == alone:
            return foci
    with np.errstate(divide="ignore", invalid="ignore"):
        paraxial = build_optic(alone).paraxial
        foci = (
            float(np.squeeze(paraxial.F1())),
            float(np.squeeze(paraxial.F2())),
            float(np.squeeze(paraxial.f2())),
        )
    _known_foci.append((alone, foci))  # copies of the lenses, which nobody else has
    return foci


def one_section(planes: list[KeyPlane]) -> list[KeyPlane]:
    """The focal points of one lens or assembly (``focal_planes``) in one section: all of them
    for a round one; with a cylindrical lens, the y-z section's, or the x-z section's if the
    y-z section has none (a cylinder with its power in x)."""
    in_y = [plane for plane in planes if plane.section in ("", "y")]
    return in_y or [plane for plane in planes if plane.section == "x"]


def is_nearly_afocal(
    lenses: list[PlacedLens], focal_length_mm: float, wavelength_nm: float, in_front: str
) -> bool:
    """True if several lenses of focal length ``focal_length_mm`` together are afocal but for
    a little: it is ``NEARLY_AFOCAL_RATIO`` times their strongest lens's or more, as an afocal
    refractor's is at a wavelength other than its design's (tens of metres)."""
    if len(lenses) < 2 or not abs(focal_length_mm) > NEARLY_AFOCAL_FROM_MM:
        return False
    strongest_mm = np.inf
    for lens in lenses:
        alone = lenses_alone([lens], wavelength_nm, in_front)
        with np.errstate(divide="ignore", invalid="ignore"):
            own_mm = abs(float(np.squeeze(build_optic(alone).paraxial.f2())))
        if np.isfinite(own_mm):
            strongest_mm = min(strongest_mm, own_mm)
    return abs(focal_length_mm) >= NEARLY_AFOCAL_RATIO * strongest_mm


def off_axis_focal_planes(state: OpticalState, element_index: int) -> list[KeyPlane]:
    """The focal points of an off-axis parabola (#495): F one RFL in front of where the axis
    meets it, F′ one RFL behind, along the path; empty for any other element. Paraxially about
    the path an OAP is a thin lens of focal length RFL (``PlacedMirror.focal_length_mm``),
    focusing or collimating, so its parent focus is F (``collimates``) or F′ (focusing): where a
    scanner goes in a relay. Unlike a lens's, a mirror's focus is one RFL away in any medium."""
    mirror = state.elements[element_index]
    if not isinstance(mirror, PlacedMirror) or not mirror.is_off_axis:
        return []
    rfl_mm = mirror.focal_length_mm
    return [
        KeyPlane(mirror.z - rfl_mm, FRONT_FOCAL, (element_index,), mirror.name, rfl_mm),
        KeyPlane(mirror.z + rfl_mm, REAR_FOCAL, (element_index,), mirror.name, rfl_mm),
    ]


def own_focal_planes(state: OpticalState, element_index: int) -> list[KeyPlane]:
    """The focal points an element is held by: its lens's or assembly's (``lens_unit``), or an
    off-axis parabola's own (``off_axis_focal_planes``)."""
    return off_axis_focal_planes(state, element_index) or focal_planes(
        state, lens_unit(state, element_index)
    )


def all_focal_planes(state: OpticalState) -> list[KeyPlane]:
    """The focal points of every lens outside an assembly, of every assembly and of every
    off-axis parabola."""
    units = dict.fromkeys(lens_unit(state, index) for index in range(len(state.elements)))
    return [plane for unit in units for plane in focal_planes(state, unit)] + [
        plane
        for index in range(len(state.elements))
        for plane in off_axis_focal_planes(state, index)
    ]


def foci(state: OpticalState) -> list[KeyPlane]:
    """Where the selected field's rays come to a focus, in each space after an element. With a
    cylinder (#365), where they come to none, a line focus in either section counts: one for a
    lone cylinder, one in each section for two crossed ones (``_line_foci``)."""
    # A fold mirror or an obstruction bends nothing: a focus is found in the whole space after
    # a lens, aperture or curved mirror, up to the next of them, with those looked through.
    surfaced = [
        index
        for index, element in enumerate(state.elements)
        if element.surface_count and not bends_nothing(element)
    ]
    if not surfaced:
        return []
    optic = build_optic(state)
    pattern = quadrature_pupil()
    pupil_x, pupil_y = pattern.x, pattern.y
    trace_rays(optic, launch_rays(state, state.selected_field, optic, pupil_x, pupil_y))
    records = {
        name: np.asarray(getattr(optic.surfaces, name), dtype=float)
        for name in ("x", "y", "z", "L", "M", "N", "intensity")
    }
    # Optiland's z has its own origin, anchored on the first surface.
    bench_offset = state.first_surface_z() - first_vertex_local_z(state, optic)
    field_number = state.selected_field_index
    weights = pattern.weights(state, state.selected_field)
    cylinders = has_cylinders(state)

    found = []
    for position, element_index in enumerate(surfaced):
        element = state.elements[element_index]
        last_surface = state.surface_range(element_index)[1]
        is_last = position == len(surfaced) - 1
        # Behind the last element the focus may lie beyond the image plane.
        space_end = (
            element.back_z + FOCUS_REACH_MM if is_last else state.elements[surfaced[position + 1]].z
        )
        leaving = {name: values[last_surface] for name, values in records.items()}
        z_mm = _smallest_spot_z(leaving, bench_offset, element.back_z, weights)
        if z_mm is not None:
            candidates = [(z_mm, f"Field {field_number}")]
        elif cylinders:  # perhaps a line focus in either section, or one in each
            candidates = [
                (line_z_mm, f"Field {field_number}, {section} line")
                for section, line_z_mm in _line_foci(leaving, bench_offset, element.back_z, weights)
            ]
        else:
            candidates = []
        for focus_z_mm, label in candidates:
            if element.back_z < focus_z_mm < space_end:
                found.append(KeyPlane(focus_z_mm, FOCUS, (element_index,), label))
    return found


def _line_foci(
    rays: dict[str, np.ndarray], bench_offset_mm: float, start_z: float, weights: np.ndarray
) -> list[tuple[str, float]]:
    """Where straight rays, given as they leave a surface, come to a line focus in the x-z or
    y-z section (#365): each section whose spread (along x, or along y) shrinks to
    ``FOCUS_SHRINK`` of what it is at ``start_z``, as ("x" or "y", z). With every cylinder
    turned by 0 or 90 degrees the two sections are independent, so a cylinder's line focus is
    where the spread across it is least."""
    alive = (rays["intensity"] > 0) & np.isfinite(rays["x"]) & np.isfinite(rays["y"])
    alive &= np.isfinite(rays["N"]) & (rays["N"] != 0)
    if alive.sum() < 3:
        return []
    z = rays["z"][alive] + bench_offset_mm
    weights = weights[alive]
    found = []
    for section, position, direction in (("x", "x", "L"), ("y", "y", "M")):
        slope = rays[direction][alive] / rays["N"][alive]
        at_zero = rays[position][alive] - slope * z
        slope_variance = _variance(slope, weights)
        if slope_variance < 1e-14:
            continue  # parallel in this section
        # The spread var(at_zero + slope z) is least where its derivative in z is zero.
        covariance = weighted_mean(
            (at_zero - weighted_mean(at_zero, weights)) * (slope - weighted_mean(slope, weights)),
            weights,
        )
        line_z = -covariance / slope_variance
        if _variance(at_zero + slope * line_z, weights) <= FOCUS_SHRINK**2 * _variance(
            at_zero + slope * start_z, weights
        ):
            found.append((section, float(line_z)))
    return found


def _smallest_spot_z(
    rays: dict[str, np.ndarray], bench_offset_mm: float, start_z: float, weights: np.ndarray
) -> float | None:
    """The z where straight rays, given as they leave a surface, make their smallest spot,
    each counted by its weight; None if too few get there or they do not shrink to a focus."""
    alive = (rays["intensity"] > 0) & np.isfinite(rays["x"]) & np.isfinite(rays["y"])
    alive &= np.isfinite(rays["N"]) & (rays["N"] != 0)
    if alive.sum() < 3:
        return None
    z = rays["z"][alive] + bench_offset_mm
    slope_x = rays["L"][alive] / rays["N"][alive]
    slope_y = rays["M"][alive] / rays["N"][alive]
    # Each ray as position = at_zero + slope * z.
    x_at_zero = rays["x"][alive] - slope_x * z
    y_at_zero = rays["y"][alive] - slope_y * z
    weights = weights[alive]
    if _variance(slope_x, weights) + _variance(slope_y, weights) < 1e-14:
        return None  # parallel rays
    best_z = best_focus_offset((x_at_zero, y_at_zero), (slope_x, slope_y), weights)

    def size(at_z: float) -> float:
        return _variance(x_at_zero + slope_x * at_z, weights) + _variance(
            y_at_zero + slope_y * at_z, weights
        )

    if size(best_z) > FOCUS_SHRINK**2 * size(start_z):
        return None
    return best_z


def _variance(values: np.ndarray, weights: np.ndarray) -> float:
    """The variance of the rays' ``values``, each counted by its weight."""
    return weighted_mean((values - weighted_mean(values, weights)) ** 2, weights)


# ---------------------------------------------------------------------- the evaluation plane


def evaluation_plane_targets(state: OpticalState) -> list[KeyPlane]:
    """The planes the evaluation plane (#245) snaps to as it is dragged: the focal points of
    every lens and assembly (in a 4f system, 1f behind the scan lens) and the selected field's
    foci, where the plane may go (``evaluation_plane.check_evaluation_z``)."""
    if not state.focusing_elements:
        return []
    return [
        plane
        for plane in all_focal_planes(state) + foci(state)
        if abs(evaluation_plane.allowed_evaluation_z(state, plane.z_mm) - plane.z_mm)
        <= MOVE_TOLERANCE_MM
    ]


def nearest_focus_z(state: OpticalState) -> float:
    """z (mm) of the real focus of the selected field nearest the evaluation plane (or the image
    plane, while that is the evaluation plane), where the evaluation plane may go. The image
    plane is not moved: this is where to put the evaluation plane.

    Raises
    ------
    ValueError
        If the selected field comes to no focus where the evaluation plane may go.
    """
    current_z = evaluation_plane.evaluation_z(state)
    if current_z is None:
        current_z = state.image_z
    planes = [plane for plane in evaluation_plane_targets(state) if plane.kind == FOCUS]
    if not planes:
        raise ValueError(
            "The selected field comes to no focus between the first lens and the image plane"
        )
    return min(planes, key=lambda plane: abs(plane.z_mm - current_z)).z_mm


# ---------------------------------------------------------------------- putting on planes


def moving_with(state: OpticalState, element_index: int) -> tuple[int, ...]:
    """The elements that move when this one is dragged: its block, and what a return pass moves
    with it (``return_pass.moves_with``)."""
    return tuple(return_pass.moves_with(state, gaps.block_indices(state, element_index)))


def anchors(state: OpticalState, element_index: int) -> list[Anchor]:
    """The anchors of an element on the bench."""
    element = state.elements[element_index]
    paired = isinstance(element, PlacedMirror) and pair_partner(state, element) is not None
    return _anchors_of(element, own_focal_planes(state, element_index), paired)


def new_element_anchors(
    state: OpticalState, new_element: AnyElement, paired: bool = True
) -> list[Anchor]:
    """The anchors of an element not yet on the bench. ``paired`` is False for one mirror of a
    scanner pair placed alone: it has no partner or midpoint to snap by."""
    return _anchors_of(new_element, new_element_focal_planes(state, new_element), paired)


def new_element_focal_planes(state: OpticalState, new_element: AnyElement) -> list[KeyPlane]:
    """The focal points of an element not yet on the bench, taken by itself, where it is now;
    empty for anything but a lens or an off-axis parabola."""
    is_off_axis = isinstance(new_element, PlacedMirror) and new_element.is_off_axis
    if not isinstance(new_element, PlacedLens) and not is_off_axis:
        return []
    trial = replace(state, elements=[copy.copy(new_element)], assembly_names={})
    trial.elements[0].assembly_id = None
    return own_focal_planes(trial, 0)


def _anchors_of(element: AnyElement, own_planes: list[KeyPlane], paired: bool) -> list[Anchor]:
    """Itself, for an aperture, a thin lens or a mirror; then a lens's (or its assembly's) or
    an off-axis parabola's F and F′, or a close-coupled scanner pair's partner and midpoint.
    ``paired``: whether a scanner's mirror is part of a pair (``scanners.pair_partner``)."""
    found = []
    if element.thickness == 0.0:
        found.append(Anchor(0.0, ITSELF, takes_scanned_beams=not isinstance(element, PlacedLens)))
    if isinstance(element, PlacedLens) or (
        isinstance(element, PlacedMirror) and element.is_off_axis
    ):
        for plane in own_planes:
            scan_z_mm = plane.scan_plane_z_mm
            found.append(
                Anchor(
                    plane.z_mm - element.z,
                    f"its {plane.symbol}",
                    yields_to_scan_plane=scan_z_mm is not None,
                    takes_scanned_beams=plane.is_back_aperture
                    or (plane.kind == FRONT_FOCAL and not _is_datasheet_objective(element)),
                )
            )
            if scan_z_mm is not None:
                found.append(Anchor(scan_z_mm - element.z, SCAN_PLANE_ANCHOR))
    if _is_datasheet_objective(element) and not any(plane.is_back_aperture for plane in own_planes):
        found.append(
            Anchor(back_aperture_behind_mm(element), BACK_APERTURE_ANCHOR, takes_scanned_beams=True)
        )
    if isinstance(element, PlacedMirror) and paired:
        found += _pair_anchors(element)
    if isinstance(element, PlacedMirror) and element.scan is not None:
        found = [replace(anchor, is_scanner=True) for anchor in found]
    return found


def _is_datasheet_objective(element: AnyElement) -> bool:
    return isinstance(element, PlacedLens) and element.is_objective


def _pair_anchors(mirror: PlacedMirror) -> list[Anchor]:
    """A close-coupled pair's partner and midpoint, from this mirror; none for any other
    mirror. The pair's gap is locked to the part's (``scanner_parts.internal_gap_mm``), so the
    catalogue gives it, also for a pair not yet on the bench."""
    from raycrafter.core import scanner_parts  # it needs this module's neighbours: import late

    entry = scanner_parts.entry_of(mirror)
    if entry is None or not entry.is_pair or mirror.scan is None or mirror.scan.part is None:
        return []
    gap_mm = scanner_parts.internal_gap_mm(entry)
    # The first mirror's partner is behind it, the second's in front.
    to_partner_mm = gap_mm if mirror.scan.part.mirror_index == 0 else -gap_mm
    return [
        Anchor(to_partner_mm, "its partner"),
        Anchor(0.5 * to_partner_mm, "its pair's midpoint"),
    ]


def targets(state: OpticalState, moving_indices: tuple[int, ...] = ()) -> list[KeyPlane]:
    """The planes something can be put on while the elements ``moving_indices`` move.

    Left out are the planes that would move with them: the focal points of a lens or assembly
    among them, the foci behind the first lens among them, and a source plane locked to one
    of them.
    """
    moving_lenses = [
        index for index in moving_indices if isinstance(state.elements[index], PlacedLens)
    ]
    first_moving = min(moving_lenses, default=len(state.elements))
    steady = [
        plane
        for plane in all_focal_planes(state)
        if not set(plane.element_indices) & set(moving_indices)
    ]
    behind = [plane for plane in foci(state) if plane.element_indices[0] < first_moving]
    scan_planes = [
        KeyPlane(plane.scan_plane_z_mm, SCAN_PLANE, plane.element_indices, plane.owner)
        for plane in steady
        if plane.scan_plane_z_mm is not None
    ]
    return (
        steady
        + scan_planes
        + behind
        + source_planes(state, moving_indices)
        + scanner_planes(state, moving_indices)
        + least_walk_plane(state, moving_indices)
    )


def _bends_scanned_beams(element: AnyElement) -> bool:
    """A lens or a curved mirror; a window only shifts the light."""
    return is_focusing(element) and not is_window(element)


def _scans(element: AnyElement) -> bool:
    return isinstance(element, PlacedMirror) and element.scan is not None


def least_walk_plane(state: OpticalState, moving_indices: tuple[int, ...] = ()) -> list[KeyPlane]:
    """Where the middles of the scanned beams move least across the light behind the last lens, as if
    the first lens or scanner of ``moving_indices`` and all behind it were not there: in a list of one,
    or empty if nothing scans or the beams do not come together there. The walk is the furthest any goes from
    their mean, over the scan positions on the bench; any whose middle is blocked is left out, and
    the plane's name says how many."""
    acting = [
        index
        for index in moving_indices
        if _bends_scanned_beams(state.elements[index]) or _scans(state.elements[index])
    ]
    bench = state
    if acting:
        bench = replace(state, elements=state.elements[: min(acting)])
    last = max(
        (i for i, each in enumerate(bench.elements) if _bends_scanned_beams(each)), default=-1
    )
    lights = [light for light in state.fields if light.scan_angles_deg]
    if last < 0 or len(lights) < 2 or not scanning_mirrors(bench):
        return []
    # The light is straight from each of these to the next: a window or a scanner may follow the lens.
    surfaced = [
        index
        for index, element in enumerate(bench.elements)
        if index >= last
        and element.surface_count
        and (_scans(element) or not bends_nothing(element))
    ]
    # Only behind the last scanner has the beam the whole of its scan.
    whole_from = max(i for i, each in enumerate(surfaced) if i == 0 or _scans(bench.elements[each]))
    optic = build_optic(bench)
    bench_offset = bench.first_surface_z() - first_vertex_local_z(bench, optic)
    bundles = [launch_rays(bench, light, optic, np.zeros(1), np.zeros(1)) for light in lights]
    trace_reference_rays(optic, join_rays(bundles))
    numbers = [bench.surface_range(index)[1] for index in surfaced]
    x, y, z, cos_x, cos_y, cos_z, lit = (
        np.asarray(getattr(optic.surfaces, name), dtype=float)[numbers]
        for name in ("x", "y", "z", "L", "M", "N", "intensity")
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        slopes = np.stack([cos_x, cos_y], axis=-1) / cos_z[..., None]
    at_zero = np.stack([x, y], axis=-1) - slopes * (z + bench_offset)[..., None]
    arrive = np.all((lit > 0.0) & np.isfinite(at_zero).all(axis=-1), axis=0)
    if arrive.sum() < 2:
        return []

    def walk_mm(z_mm: float, stretch: int) -> float:
        places = at_zero[stretch, arrive] + slopes[stretch, arrive] * z_mm
        return float(np.hypot(*(places - places.mean(axis=0)).T).max())

    start_z = bench.elements[last].back_z
    at_lens_mm = walk_mm(start_z, 0)
    best_z, least_mm = start_z, float("inf")
    for stretch, index in list(enumerate(surfaced))[whole_from:]:
        from_z = bench.elements[index].back_z
        is_last = stretch == len(surfaced) - 1
        to_z = start_z + FOCUS_REACH_MM if is_last else bench.elements[surfaced[stretch + 1]].z
        if to_z <= from_z:
            continue
        found = minimize_scalar(walk_mm, bounds=(from_z, to_z), args=(stretch,), method="bounded")
        if float(found.fun) < least_mm:
            best_z, least_mm = float(found.x), float(found.fun)
    if not least_mm < WALK_SHRINK * at_lens_mm or start_z + FOCUS_REACH_MM - best_z < 1.0:
        return []
    blocked = int(arrive.size - arrive.sum())
    of_all = f" ({blocked} of {arrive.size} positions blocked)" if blocked else ""
    return [KeyPlane(best_z, LEAST_WALK, (last,), f"{LEAST_WALK}, {least_mm:.2f} mm{of_all}")]


def least_walk_at_objective(state: OpticalState) -> list[KeyPlane]:
    """``least_walk_plane`` where the objective on the bench should have its back aperture, as if it
    were not there: one from its datasheet or an ideal lens, if it is the last lens; one that is
    known or marked (``transmission.objective_elements``); or what focuses into a liquid. With none
    of them, behind the last lens."""
    bending = [i for i, each in enumerate(state.elements) if _bends_scanned_beams(each)]
    if not bending:
        return []
    last = bending[-1]
    lens = state.elements[last]
    known = [index for index in bending if index in objective_elements(state)]
    if isinstance(lens, PlacedLens) and (lens.is_objective or lens.is_ideal_thin_lens):
        return least_walk_plane(state, (last,))
    if last in known:
        return least_walk_plane(state, tuple(known))
    if image_index(state, state.selected_field.wavelength_nm) >= IN_LIQUID_FROM:
        return least_walk_plane(state, lens_unit(state, last) or (last,))
    return least_walk_plane(state)


def scanner_planes(state: OpticalState, moving_indices: tuple[int, ...] = ()) -> list[KeyPlane]:
    """Each scanning mirror part way along the path, and the midpoint between the two mirrors
    of each close-coupled pair (#483), as planes to put a lens's (or an off-axis parabola's)
    focal point on; leaving out
    those that move with ``moving_indices``. A scanner's plane is where the path's axis meets
    its face (its ``z``)."""
    found = []
    pairs: list[tuple[int, int]] = []  # the indices of each pair's first and second mirror
    for index, element in enumerate(state.elements):
        if not isinstance(element, PlacedMirror) or element.scan is None:
            continue
        if index not in moving_indices:
            found.append(KeyPlane(element.z, SCANNER, (index,), element.name))
        partner = pair_partner(state, element)
        if partner is not None and element.scan.part is not None:
            if element.scan.part.mirror_index == 0:
                other = next(i for i, each in enumerate(state.elements) if each is partner)
                pairs.append((index, other))
    for pair in pairs:
        if set(pair) & set(moving_indices):
            continue
        first, second = (state.elements[number] for number in pair)
        name = first.name
        if first.assembly_id is not None:
            name = state.assembly_names.get(first.assembly_id, name)
        found.append(
            KeyPlane(
                0.5 * (first.z + second.z),
                SCANNER,
                pair,
                f"midpoint of {name}",
            )
        )
    return found


def light_looks_from_z_mm(state: OpticalState) -> float:
    """The z (mm), seen from the first lens, of what the light starts from: the source plane, or
    with a tissue phantom its emitter, at the middle of its thickness, where the smallest spot of
    its unscattered rays looks to be (``emitter_view.best_focus_z_mm``)."""
    light = state.fields[0] if state.fields else None
    if not isinstance(light, ObjectPoint) or light.in_tissue is None:
        return state.source_z
    axial = replace(light, height_x_mm=0.0, height_y_mm=0.0)
    numerical_aperture = light.numerical_aperture
    if filled_stop(state) is not None:  # the stop says how wide the cone is, not the point
        edge = launch_rays(state, axial, build_optic(state), np.zeros(1), np.ones(1))
        index_above = medium_index(state.medium_at_source(), light.wavelength_nm)
        numerical_aperture = index_above * float(np.hypot(edge.L[0], edge.M[0]))
    return emitter_view.best_focus_z_mm(state, axial, numerical_aperture)


def source_planes(state: OpticalState, moving_indices: tuple[int, ...] = ()) -> list[KeyPlane]:
    """The source, as a plane to put a lens's focal point on: in a list of one if it is the
    object plane, the pivot of beams at several angles (#286) or the point
    that diverging beams come from (#300), and stays put while ``moving_indices`` move, else
    empty. Beams at several angles with the plane on the first lens by a lock with no gap
    offer nothing. Collimated beams at one angle have no place to build on, so offer nothing."""
    source_z = light_looks_from_z_mm(state)
    if state.has_finite_object:
        owner = "object plane" if state.tissue_phantom is None else "emitter"
    elif has_angled_beams(state):
        owner = "source plane"
    elif (distance_mm := diverging_point_distance_mm(state)) is not None:
        owner, source_z = "point source", state.source_z - distance_mm
    else:
        return []
    tied_to: tuple[int, ...] = ()
    if placement.source_gap_holds(state):  # so there is a lens: this source has a place
        first_lens = state.elements.index(state.focusing_elements[0])
        if first_lens in moving_indices:
            return []
        if owner == "source plane" and state.focusing_elements[0].z - state.source_z <= NO_GAP_MM:
            return []  # held on the first lens: not a plane anyone built on
        tied_to = (first_lens,)
    return [KeyPlane(source_z, SOURCE, tied_to, owner)]


def takes(plane: KeyPlane, anchor: Anchor) -> bool:
    """Whether this anchor can be put on this plane: on the source plane or a scanner only a
    focal point or an objective's back aperture, as an element itself (or a pair's mirror) would
    stand in the scanner or the object. A scan lens with a scan plane puts that, not its F, on a scanner, and a scanner
    goes on the scan plane, not on that F (#529)."""
    if plane.kind == LEAST_WALK:
        return anchor.takes_scanned_beams
    if plane.kind == SCAN_PLANE:
        return anchor.is_scanner
    if anchor.name == SCAN_PLANE_ANCHOR:
        return plane.kind == SCANNER
    if anchor.is_scanner and plane.scan_plane_z_mm is not None:
        return False
    is_focal = anchor.name.startswith("its F") or anchor.name == BACK_APERTURE_ANCHOR
    if plane.kind == SCANNER:
        return is_focal and not anchor.yields_to_scan_plane
    return plane.kind != SOURCE or is_focal


def snap(
    front_z: float, own_anchors: list[Anchor], planes: list[KeyPlane], tolerance_mm: float
) -> tuple[float, Anchor, KeyPlane] | None:
    """The front z that puts an anchor on a plane, if one is within ``tolerance_mm`` of it.

    Returns
    -------
    tuple of (float, Anchor, KeyPlane), or None
        The nearest such front z, with the anchor and the plane that meet there.
    """
    candidates = [
        (abs(plane.z_mm - anchor.offset_mm - front_z), plane.z_mm - anchor.offset_mm, anchor, plane)
        for anchor in own_anchors
        for plane in planes
        if takes(plane, anchor)
    ]
    close = [candidate for candidate in candidates if candidate[0] <= tolerance_mm]
    if not close:
        return None
    # Of a focal point and the least beam walk in one place, as in a perfect relay, the exact one
    _distance, snapped_z, anchor, plane = min(
        close, key=lambda each: each[0] + (SAME_PLACE_MM if each[3].kind == LEAST_WALK else 0.0)
    )
    return snapped_z, anchor, plane


def move_to(state: OpticalState, element_index: int, front_z: float) -> list[int] | None:
    """Put an element's front exactly at ``front_z``, moving it as dragging it there would.

    Returns
    -------
    list of int or None
        The new order as a list of old indices, or None if it is unchanged.

    Raises
    ------
    ValueError
        If it cannot get there (it would overlap something, or a locked gap or the front of
        the bench holds it). Nothing is changed then.
    """
    trial = copy.deepcopy(replace(state, imported_from=None))  # the import record is large
    order = list(range(len(state.elements)))
    index = element_index
    # A drag carried past a neighbour swaps with it and then slides on: repeat until still.
    for _ in range(len(state.elements) + 1):
        before = trial.elements[index].z
        step = moving.move_element(trial, index, front_z)
        if step is not None:
            order = [order[old] for old in step]
            index = step.index(index)
        if abs(trial.elements[index].z - front_z) <= MOVE_TOLERANCE_MM:
            break
        if abs(trial.elements[index].z - before) <= MOVE_TOLERANCE_MM and step is None:
            break
    if abs(trial.elements[index].z - front_z) > MOVE_TOLERANCE_MM:
        box_reason = moving.box_move_refusal(trial, index, front_z)  # a box needs air (#270)
        if box_reason is not None:
            raise ValueError(box_reason)
        raise ValueError(
            "There is no room to put it there: something is in the way, or a locked gap holds it"
        )
    for state_field in fields(OpticalState):
        if state_field.name != "imported_from":
            setattr(state, state_field.name, getattr(trial, state_field.name))
    return order if order != list(range(len(order))) else None
