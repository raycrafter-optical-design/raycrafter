"""Catalogue scanners on the bench (#451): a galvo, a resonant scanner or a close-coupled pair.

A placed scanner is not a new kind of element. It is one scanning mirror (``PlacedMirror`` with
a ``MirrorScan``, #375), or two in a locked assembly named after the part, whose face is the
mirror measured from the vendor's CAD (``lenscatalog.scanners``: a polygon, or an ellipse for a
resonant mirror) and whose scan carries the part (``MirrorScan.part``), its measured pivot depth
and, as its largest angle, the part's own maximum (``scanners.check_part_limit``). Tracing,
fields and files are those of any scanning mirror. Each mirror is named at placement (its
``label``): a single by the part number, a pair's mirrors "<part> fast" and "<part> slow" (the
first, smaller mirror is the fast one of a close-coupled pair, the second the slow; the words
mean nothing for separate scanners), a mirror of a pair placed alone "<part> mirror 1" or
"<part> mirror 2". Fields, legends and reports name a scanner by that name.

**The outline in the bench mirror's axes.** The catalogue's axes ``(u, v)`` run along the
shaft (from the motor to the mirror) and across it, counter-clockwise seen from the front
(``u x v`` = the outward normal ``n``). A bench mirror's (``fold_mirrors.face_axes``) are
different: ``v`` runs along the tilt, towards the side the light travels along the face (the
component of its direction in the face), ``u`` across it, and ``u x v`` = -``n`` (the normal
points the way the unfolded light goes on). Where the light runs along the catalogue's ``v``
(``ScannerMirror.travel_sign`` s = +1) or against it (-1), a mirror's own ``v`` is ``s v_c``, and
its ``u`` is whichever way makes the pair a right-handed set with that normal: ``-s u_c``.
That is for a mirror with an even number of mirrors before it on the path. After an odd number
the whole path's axes are the mirror images of those in front (``fold_path``: "the axes after a
mirror are mirror images"), so the same face needs the other ``u``: ``+s u_c``. In all:

    (u, v) = (sign * u_c, s * v_c),  sign = -s if the mirrors before it are even in number, else s.

The second mirror of a pair also has an odd number of mirrors (the first one) before it more
than the first has, so its ``sign`` is the other. The pair's own second ``turn_deg`` is the
catalogue's (270 for every pair measured, the unit's handedness, in the axes after the first
fold) plus the unit's rotation, or minus the catalogue's if the mirrors before the pair are odd
in number: a part is one physical object, and a mirror in front of it turns it over.

This was checked, not trusted: ``tests/test_unit/test_scanner_parts.py`` puts the plates of
every pair in space (``fold_path``) and fits them to the CAD's by a rigid motion (the origins,
shafts and normals measured in the vendors' STEP files are copied into the test). With 0, 1 or 2
mirrors in front, and the unit turned to each rotation, they agree to about a millimetre (the CAD
is not at exactly 45 degrees); one plate with its u or v negated, or the second turn the other
way, misses by several. The ``travel_sign`` is itself measured: ``scripts/measure_scanners.py``.

**Rigid hardware.** A part stays physically right whatever is added, removed or moved in front
of it: the outlines and a pair's second ``turn_deg`` are derived, not free values. ``resync_parts``
recomputes them from the part, the unit's rotation (the first mirror's ``turn_deg``, which stays
the user's: to turn a unit, turn its first mirror) and the number of mirrors in front, wherever
the fields are made again (``scanners.sync_fields``), so after every edit, undo, file load and
part insert. Editing a pair's second ``turn_deg`` is refused (``fold_mirrors``). A single's turn
is free.

**A pair is a pair only while its two mirrors are next to each other in one assembly**
(``scanners.pair_partner``).
Once the assembly is split (``assemblies.split_assembly``), or for one mirror of a pair placed
alone (``make_scanner(..., mirror_index=...)``, #487), each mirror is a single scanner: its turn is
its own and free, and its outline stays the part's, per mirror (``face_settings``). The pair
rules (the second's derived turn, the midpoint plane, the fast axis rule b) stop with the
assembly.

**The gap of a pair** is the distance along the beam between where its axis meets the two faces,
as for any two mirrors. The catalogue's ``pivot_spacing_mm`` is that between the two shafts,
which the pivots' depths shorten: each shaft is its depth behind its face, and the beam meets
the face at 45 degrees, so  gap = pivot_spacing - (depth_1 + depth_2) cos 45 degrees. (The
catalogue's ``face_spacing_mm`` is the straight distance between the two points on the faces
above the shafts, a little more: the beam of the CAD does not leave one face at 45 degrees to
reach the other at 45 degrees exactly.)

Which scanner is the design's one fast axis is not a property of a part but of the design
(``scanners.fast_number``).

It has no Qt code.
"""

from __future__ import annotations

import functools
import math
from dataclasses import replace

import numpy as np

from raycrafter.core import fields, fold_mirrors, phantom_settings, placement, scanners
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.scan_fold_plane import fold_plane_warnings
from raycrafter.core.state import (
    AnyElement,
    AnyField,
    BeamField,
    BeamProfile,
    MirrorScan,
    MirrorShape,
    OpticalState,
    PlacedMirror,
    ScannerPart,
    ScanPattern,
)
from raycrafter.lenscatalog import scanners as scanner_catalogue
from raycrafter.lenscatalog.scanners import ScannerEntry, ScannerMirror

ROTATIONS_DEG = (0.0, 90.0, 180.0, 270.0)
# A single scanner is turned by default so that it turns the light up, as a new fold mirror does
# (``PlacedMirror.turn_deg``): it then scans in the side view's y-z plane, where it is seen (Rob,
# 261220). A pair is not turned: its fast mirror scans across, its slow one in y-z.
SINGLE_DEFAULT_ROTATION_DEG = 90.0
PAIR_DEFAULT_ROTATION_DEG = 0.0
PAIR_WORDS = ("fast", "slow")  # a pair's first and second mirror
INCIDENCE_DEG = 45.0  # at rest
DEFAULT_MAX_ANGLE_DEG = 5.0  # a new scanner scans this far, or its part's maximum if that is less
DEFAULT_ANGLE_COUNT = 3


def default_rotation_deg(entry: ScannerEntry, mirror_index: int | None = None) -> float:
    """The rotation a new scanner of this part gets unless one is chosen: a single scanner
    (or one mirror of a pair placed alone, ``mirror_index`` given) turns the light up and scans
    in the side view's plane, a pair is not turned."""
    if entry.is_pair and mirror_index is None:
        return PAIR_DEFAULT_ROTATION_DEG
    return SINGLE_DEFAULT_ROTATION_DEG


def _check_choices(rotation_deg: float) -> None:
    """ValueError unless the rotation is one a part can be turned to."""
    if rotation_deg not in ROTATIONS_DEG:
        raise ValueError(f"A scanner is turned by 0, 90, 180 or 270 degrees, not {rotation_deg!r}")


def mirror_label(entry: ScannerEntry, mirror_index: int, alone: bool = False) -> str:
    """What a catalogue scanner's mirror is called at placement: the part number, and for a pair
    the part number and "fast" or "slow"; for one mirror of a pair placed ``alone``, the part
    number and "mirror 1" or "mirror 2" (module docstring)."""
    if not entry.is_pair:
        return entry.part_number
    if alone:
        return f"{entry.part_number} mirror {mirror_index + 1}"
    return f"{entry.part_number} {PAIR_WORDS[mirror_index]}"


def _unique_labels(state: OpticalState | None, labels: list[str]) -> list[str]:
    """The labels, each with " 2", " 3", ... added if the bench has an element of that name
    already (a second scanner of the same part), the pair's two kept apart by their words."""
    if state is None:
        return labels
    taken = {element.name for element in state.elements}
    suffix = 1
    while any((label if suffix == 1 else f"{label} {suffix}") in taken for label in labels):
        suffix += 1
    return [label if suffix == 1 else f"{label} {suffix}" for label in labels]


def face_settings(mirror: ScannerMirror, mirrors_before: int) -> dict[str, object]:
    """The settings (for ``fold_mirrors.make_mirror``) that give a bench mirror the face of a
    catalogue mirror, with ``mirrors_before`` mirrors in front of it on the path (module
    docstring: the outline's axes)."""
    outline = mirror.outline
    if outline.kind == "ellipse":
        # An ellipse is its own mirror image, so its axes need no care.
        return {
            "shape": MirrorShape.ELLIPSE_FREE,
            "width_mm": outline.width_mm,
            "length_mm": outline.length_mm,
        }
    side = float(mirror.travel_sign)
    across = -side if mirrors_before % 2 == 0 else side
    vertices = tuple((across * u_cat, side * v_cat) for u_cat, v_cat in outline.vertices_mm)
    return {"shape": MirrorShape.POLYGON, "outline_mm": vertices}


def internal_gap_mm(entry: ScannerEntry) -> float:
    """The distance (mm) along the beam between a pair's two faces (module docstring)."""
    assert entry.pivot_spacing_mm is not None
    depths_mm = sum(mirror.pivot_depth_mm for mirror in entry.mirrors)
    return entry.pivot_spacing_mm - depths_mm * math.cos(math.radians(INCIDENCE_DEG))


def unit_turns_deg(entry: ScannerEntry, rotation_deg: float, mirrors_before: int) -> list[float]:
    """Each mirror's ``turn_deg`` when the unit is turned by ``rotation_deg`` about the light that
    arrives, with ``mirrors_before`` mirrors in front of it (module docstring)."""
    turns = [rotation_deg % 360.0]
    if entry.is_pair:
        sense = 1.0 if mirrors_before % 2 == 0 else -1.0
        turns.append((rotation_deg + sense * entry.mirrors[1].turn_deg) % 360.0)
    return turns


def make_scanner(
    entry: ScannerEntry,
    z: float,
    rotation_deg: float | None = None,
    mirrors_before: int = 0,
    state: OpticalState | None = None,
    mirror_index: int | None = None,
) -> list[PlacedMirror]:
    """The mirrors of a catalogue scanner, not yet on the bench: one, or two in beam order.

    Parameters
    ----------
    entry : ScannerEntry
        The part (``lenscatalog.scanners.find_scanner``).
    z : float
        Where the axis meets the first mirror's face (mm); a pair's second is
        ``internal_gap_mm`` behind it.
    rotation_deg : float, optional
        0, 90, 180 or 270: the unit turned about the light that arrives; the first mirror's
        ``turn_deg``. By default ``default_rotation_deg``.
    mirrors_before : int
        How many mirrors there are before it on the path (module docstring).
    state : OpticalState, optional
        The bench it is for: the mirrors' names then differ from those already on it
        (``_unique_labels``).
    mirror_index : int, optional
        For a pair: make only this mirror (0 or 1), a single scanner with the part's face,
        angle limit and rated beam for that mirror (#487). By default a pair is made whole.

    Raises
    ------
    ValueError
        For a rotation the part does not have, or a mirror the part has not.
    """
    if mirror_index is not None and not 0 <= mirror_index < len(entry.mirrors):
        raise ValueError(f"The {entry.part_number} has no mirror {mirror_index}")
    alone = mirror_index is not None
    if rotation_deg is None:
        rotation_deg = default_rotation_deg(entry, mirror_index)
    _check_choices(rotation_deg)
    wanted = [] if mirror_index is None else [mirror_index]
    wanted = wanted or list(range(len(entry.mirrors)))
    labels = _unique_labels(state, [mirror_label(entry, number, alone) for number in wanted])
    if mirror_index is not None:
        turns = {mirror_index: rotation_deg % 360.0}  # a lone mirror's turn is its own
    else:
        turns = dict(enumerate(unit_turns_deg(entry, rotation_deg, mirrors_before)))
    placed = []
    for number, mirror in enumerate(entry.mirrors):
        if number not in wanted:
            continue
        scan = MirrorScan(
            max_angle_deg=min(DEFAULT_MAX_ANGLE_DEG, mirror.max_optical_angle_deg),
            angle_count=DEFAULT_ANGLE_COUNT,
            pivot_depth_mm=mirror.pivot_depth_mm,
            part=ScannerPart(entry.maker, entry.part_number, number),
        )
        new_mirror = fold_mirrors.make_mirror(
            z + (internal_gap_mm(entry) if number and not alone else 0.0),
            incidence_deg=INCIDENCE_DEG,
            turn_deg=turns[number],
            scan=scan,
            **face_settings(mirror, mirrors_before + number),
        )
        new_mirror.label = labels[wanted.index(number)]
        placed.append(new_mirror)
    return placed


def light_is_beams(state: OpticalState) -> bool:
    """True if the light is beams, as scanners need: no object points, light guide or tissue
    phantom (#487)."""
    return not (
        state.has_finite_object or state.light_guide is not None or state.tissue_phantom is not None
    )


def switch_light_to_beams(state: OpticalState) -> None:
    """Make the light beams that scanners can take (#487): take away a tissue phantom and a
    light guide, make object points beams, and make each beam enter straight and centred (the
    scanners set its angle and offset), one beam for each width, all of the first wavelength
    (scanning has one wavelength, ``scanners.keep_first_wavelength``). Nothing changes
    if the light is beams already.

    Rob (261220): the window does this without asking on an empty bench, and asks first on one
    that is not empty, before a scanner is placed.
    """
    if light_is_beams(state):
        return
    if state.tissue_phantom is not None:
        phantom_settings.clear_tissue_phantom(state)
    fields.set_finite_object(state, False)  # also takes the light guide away
    straight: list[AnyField] = []
    first_wavelength_nm = state.fields[0].wavelength_nm
    for light in state.fields:
        assert isinstance(light, BeamField)
        if light.wavelength_nm != first_wavelength_nm:
            continue
        light = replace(light, angle_deg=0.0, angle_x_deg=0.0, offset_mm=0.0, offset_x_mm=0.0)
        if light not in straight:
            straight.append(light)
    state.fields = straight
    state.selected_field_index = 0


def resync_parts(state: OpticalState) -> None:
    """Make each catalogue scanner's plates and pair turn what the part is for the mirrors now in
    front of it (module docstring: "Rigid hardware"). Run by ``scanners.sync_fields`` after any
    edit, undo, file load and part insert, and by ``set_mirror`` and ``moving.move_element``.

    A tagged mirror's ``outline_mm`` (or ellipse size) is derived from the part and the number of
    mirrors before it; a pair's second ``turn_deg`` from the first's (the unit's rotation) and the
    number of mirrors before the first. A value that is already right is left alone.
    """
    catalogue = scanner_catalogue.load_scanners()  # cached
    mirrors_before = 0
    before_each: dict[int, int] = {}  # by the id() of each mirror passed so far
    for element in state.elements:
        if not isinstance(element, PlacedMirror):
            continue
        part = None if element.scan is None else element.scan.part
        if part is not None and part.part_number in catalogue:
            entry = catalogue[part.part_number]
            wanted = face_settings(entry.mirrors[part.mirror_index], mirrors_before)
            for name, value in wanted.items():
                if getattr(element, name) != value:
                    setattr(element, name, value)
            # Only a pair's second mirror follows its first: a split or lone mirror is single.
            first = scanners.pair_partner(state, element) if part.mirror_index == 1 else None
            if first is not None and id(first) in before_each:
                turn = unit_turns_deg(entry, first.turn_deg, before_each[id(first)])[1]
                if element.turn_deg != turn:
                    element.turn_deg = turn
        before_each[id(element)] = mirrors_before
        mirrors_before += 1


def mirrors_in_front(state: OpticalState, front_z: float) -> int:
    """How many mirrors the path meets before ``front_z`` (the count a new scanner there is
    made for)."""
    return sum(
        isinstance(element, PlacedMirror) and element.z < front_z - placement.Z_TOLERANCE_MM
        for element in state.elements
    )


def place_scanner(
    state: OpticalState,
    entry: ScannerEntry,
    rotation_deg: float | None = None,
    mirror_index: int | None = None,
) -> list[int]:
    """Put a scanner just behind the last element (as ``placement.append_element`` does one
    element), and make the fields (``insert_scanner``). Returns the new elements' indices.

    Raises
    ------
    ValueError
        As ``make_scanner`` and ``insert_scanner``, or if the gap to the image plane is locked,
        or there is no room.
    """
    # Behind the last element, so not in front of it because that gap is locked (#521)
    placement.refuse_if_image_gap_locked(state, "add an element behind the last one")
    trial: list[AnyElement] = list(
        make_scanner(entry, 0.0, rotation_deg, state=state, mirror_index=mirror_index)
    )  # for its length
    wanted_z = (
        placement.INITIAL_LENS_Z
        if not state.elements
        else state.elements[-1].back_z + placement.LENS_GAP_MM
    )
    front_z = placement.free_front_z(state, trial, wanted_z, into_locked_gaps=False)
    if front_z is None:
        raise ValueError("There is no room for the scanner")
    return insert_scanner(state, entry, front_z, rotation_deg, mirror_index=mirror_index)


def insert_scanner(
    state: OpticalState,
    entry: ScannerEntry,
    z: float,
    rotation_deg: float | None = None,
    max_image_z: float = np.inf,
    mirror_index: int | None = None,
) -> list[int]:
    """Put a scanner on the bench with its first mirror's face at ``z`` (mm), as
    ``placement.insert_elements`` does a run of elements, then make the fields
    (``scanners.sync_fields``). A pair becomes a locked assembly named after the part; with
    ``mirror_index`` only that mirror of a pair is placed, a single scanner (``make_scanner``).

    Returns
    -------
    list of int
        The indices of the new mirrors.

    Raises
    ------
    ValueError
        As ``make_scanner``; if the design cannot have a scanner (a light guide, object points:
        ``scanners.check_design_may_scan``); or as
        ``placement.insert_elements`` (overlap, a locked gap). Nothing is changed then.
    """
    new_mirrors: list[AnyElement] = list(
        make_scanner(
            entry,
            z,
            rotation_deg,
            mirrors_before=mirrors_in_front(state, z),
            state=state,
            mirror_index=mirror_index,
        )
    )
    whole_pair = entry.is_pair and mirror_index is None
    return placement.insert_elements(
        state, new_mirrors, max_image_z, assembly_name=entry.part_number if whole_pair else None
    )


def scanner_warnings(state: OpticalState) -> list[str]:
    """What is odd about the scanners on the bench (not wrong): a beam wider than a part is rated
    for (``beam_warnings``), and a scan in the plane the off-axis parabolas behind it fold in
    (``scan_fold_plane.fold_plane_warnings``)."""
    return beam_warnings(state) + fold_plane_warnings(state)


def beam_warnings(state: OpticalState) -> list[str]:
    """A sentence for each catalogue scanner (a pair counts once) that the beam is wider than it
    passes unclipped at the scan range set (``passing_beam_mm``).

    In front of anything with power (a lens or a curved mirror) the beam's width is the widest
    diameter the fields describe. Behind one it is that width scaled by the paraxial marginal
    ray (``_beam_width_behind_power_mm``, #485): the light at rest, on the axis, so a beam that
    the field angle or the scan moves across the face is not counted wider. Object points
    have no beam diameter.
    """
    if state.has_finite_object:
        return []
    diameters_mm = [getattr(light, "diameter_mm", 0.0) for light in state.fields]
    widest_mm = max(diameters_mm, default=0.0)
    if widest_mm <= 0.0:
        return []
    first_power_z = min((element.z for element in state.focusing_elements), default=math.inf)
    marginal_heights = None  # traced only if a scanner is behind something with power
    warnings = []
    for name, passing_mm, mirror in _scanner_units(state):
        if mirror.z < first_power_z:
            width_mm, width_text = widest_mm, f"{widest_mm:g}"
        else:
            if marginal_heights is None:
                marginal_heights = _marginal_ray_heights(state)
            width_mm = _beam_width_behind_power_mm(state, mirror, widest_mm, marginal_heights)
            width_text = f"about {width_mm:.3g}"
        if width_mm > passing_mm:
            warnings.append(
                f"{name}: the beam is {width_text} mm across, more than the {passing_mm:g} mm "
                "it passes at this scan range"
            )
    return warnings


def _marginal_ray_heights(state: OpticalState) -> np.ndarray | None:
    """The paraxial marginal ray's height (mm) at each surface of the built design, and the
    entrance pupil's radius as the first entry; None where Optiland cannot trace it.

    Only a warning rests on it, which must not stop the window: a design Optiland's paraxial
    trace refuses (a black box, an object point) is passed over, as before #485.
    """
    try:
        optic = build_optic(state)
        if optic.aperture.ap_type != "EPD":
            return None
        heights, _ = optic.paraxial.marginal_ray()
    except Exception:  # noqa: BLE001 (see the docstring)
        return None
    return np.concatenate([[optic.aperture.value / 2.0], np.ravel(heights)])


def _beam_width_behind_power_mm(
    state: OpticalState, mirror: PlacedMirror, widest_mm: float, heights: np.ndarray | None
) -> float:
    """The widest beam's width (mm) at a mirror behind a lens or curved mirror: its width in
    front, scaled by the paraxial marginal ray's height at the mirror over the entrance pupil's
    radius (``_marginal_ray_heights``); 0 (no warning) where that is not known."""
    if heights is None or heights[0] <= 0.0:
        return 0.0
    first_surface = state.surface_range(state.elements.index(mirror))[0]
    return widest_mm * abs(float(heights[1 + first_surface])) / float(heights[0])


def fit_beams_to_scanners(state: OpticalState, new_elements: list[AnyElement]) -> None:
    """Make every beam as wide as the scanners just placed pass at their scan range
    (``rated_beam_mm``; Rob, 261220): narrower or wider, so that a newly placed part is filled.
    The user may change the width afterwards; this happens only when a catalogue scanner is put
    on the bench.

    Only scanners the beam meets before anything with power count (``beam_warnings``: behind
    a lens the beam's size there is not known). With several such parts the beam takes the
    smallest of their diameters. Object points have no width and are left alone.
    """
    if (
        _probing
        or state.has_finite_object
        or not any(
            isinstance(element, PlacedMirror) and element.scan and element.scan.part
            for element in new_elements
        )
    ):
        return
    rated_mm = rated_beam_mm(state)
    if rated_mm is None:
        return
    state.fields = [
        replace(light, diameter_mm=rated_mm) if isinstance(light, BeamField) else light
        for light in state.fields
    ]


def rated_beam_mm(state: OpticalState) -> float | None:
    """The widest beam (mm) the catalogue scanners on the bench pass unclipped at the scan ranges
    set: the smallest ``passing_beam_mm`` of those the beam meets before anything with power,
    for ``fit_beams_to_scanners``. None if there is no such scanner, or
    the light is object points. The window caps the beam's width there; scripts may set wider."""
    if state.has_finite_object:
        return None
    first_power_z = min((element.z for element in state.focusing_elements), default=math.inf)
    passing = [
        passing_mm
        for _name, passing_mm, mirror in _scanner_units(state)
        if mirror.z < first_power_z
    ]
    return min(passing) if passing else None


def _scanner_units(state: OpticalState) -> list[tuple[str, float, PlacedMirror]]:
    """Each catalogue scanner on the bench as a unit (a whole pair still in one assembly, or one
    mirror): its name, ``passing_beam_mm`` at the scan range set on its mirrors, and the mirror
    the beam meets first."""
    units: dict[object, list[PlacedMirror]] = {}
    for mirror in scanners.scanning_mirrors(state):
        part = None if mirror.scan is None else mirror.scan.part
        if part is None or scanner_catalogue.load_scanners().get(part.part_number) is None:
            continue
        partner = scanners.pair_partner(state, mirror)
        key = id(mirror) if partner is None else frozenset((id(mirror), id(partner)))
        units.setdefault(key, []).append(mirror)
    result = []
    for mirrors in units.values():
        scans = [mirror.scan for mirror in mirrors if mirror.scan is not None]
        part = scans[0].part
        assert part is not None  # only catalogue mirrors were gathered
        angles = tuple(scan.max_angle_deg for scan in scans)
        alone: int | None = None if len(mirrors) > 1 else part.mirror_index
        entry = scanner_catalogue.find_scanner(part.part_number)
        if len(mirrors) == 1 and not entry.is_pair:
            alone = None
        name = part.part_number if alone is None else mirrors[0].name
        first = min(mirrors, key=lambda mirror: mirror.z)
        result.append((name, passing_beam_mm(part.part_number, alone, angles), first))
    return result


# Searching for the widest beam that passes: to this precision (mm), from a start well above the
# largest part's mirrors. Each step is one trace of a few fields (~15 ms).
PASSING_PRECISION_MM = 0.05
PASSING_SEARCH_LIMIT_MM = 100.0
_probing = False  # True while a probe bench is built, so that placing it does not fit its beam


@functools.lru_cache(maxsize=256)
def passing_beam_mm(
    part_number: str, mirror_index: int | None, max_angles_deg: tuple[float, ...]
) -> float:
    """The widest beam (mm, rounded down to 0.1 mm) that a catalogue scanner passes with no ray
    lost, its mirrors scanning to ``max_angles_deg`` (optical, each side; one per mirror placed).

    Rob (261221): a part's rating must be realistic, for the scan it does, so it is worked out
    by trace, not taken from the datasheet: the part alone on a bench (a whole pair, or the
    mirror ``mirror_index`` of a pair alone, or a single), a round beam of one wavelength
    entering on the axis, every combination of each mirror's ends and centre (a grid of three
    angles each: a pair's corners are where its second mirror is missed first), traced in 3D
    rings with the rim. The widest beam whose every ray reaches the image plane is found by
    bisection. No margin is taken off. 0 if not even the thinnest beam passes.

    Cached: it depends only on the part and the angles.
    """
    from raycrafter.core.analysis import trace_ray_bundles  # here: analysis imports this

    global _probing
    entry = scanner_catalogue.find_scanner(part_number)
    probe = OpticalState(elements=[], fields=[BeamField(diameter_mm=1.0)], image_z=310.0)
    _probing = True
    try:
        insert_scanner(probe, entry, 30.0, mirror_index=mirror_index)
    finally:
        _probing = False
    for index, angle_deg in zip(range(len(probe.elements)), max_angles_deg, strict=True):
        scanners.change_scan(probe, index, True, {"max_angle_deg": angle_deg, "angle_count": 3})
    probe.scan_pattern = ScanPattern.GRID
    # Placing the scanner made the beam Gaussian, whose rays go out beyond its width: the rating
    # is for a beam with a sharp edge.
    probe.beam_profile = BeamProfile.UNIFORM
    scanners.sync_fields(probe)

    def cut_by_first_face(light: AnyField) -> bool:
        """Whether the first face is seen narrower than the beam: its rays would then be launched
        across the face, not across the beam, and all pass (#507)."""
        window = scanners.face_window(probe, light)
        if window is None:
            return False
        return min(window) < 1.0 or scanners.is_cut_to_outline(probe, light)

    def passes(diameter_mm: float) -> bool:
        probe.fields = [
            replace(light, diameter_mm=diameter_mm) if isinstance(light, BeamField) else light
            for light in probe.fields
        ]
        if any(cut_by_first_face(light) for light in probe.fields):
            return False
        return all(
            np.isfinite(paths.z[-1]).all() and np.isfinite(paths.y[-1]).all()
            for paths in trace_ray_bundles(probe, PASSING_RINGS)
        )

    low_mm, high_mm = 0.0, PASSING_SEARCH_LIMIT_MM
    if not passes(0.1):
        return 0.0
    while high_mm - low_mm > PASSING_PRECISION_MM:
        middle_mm = 0.5 * (low_mm + high_mm)
        low_mm, high_mm = (middle_mm, high_mm) if passes(middle_mm) else (low_mm, middle_mm)
    return math.floor(low_mm * 10.0 + 1e-9) / 10.0


@functools.lru_cache(maxsize=256)
def part_beam_fill(part_number: str, beam_mm: float, profile: str) -> scanners.BeamFill | None:
    """How a beam would fill a catalogue scanner: ``scanners.beam_fill`` of a bench with the part
    alone (#635), so that a lens search and the bench say the same of the same beam.

    Parameters
    ----------
    part_number : str
    beam_mm : float
        Its width, a Gaussian beam's at 1/e^2.
    profile : str
        A ``BeamProfile``.
    """
    bench = OpticalState(elements=[], fields=[BeamField()], image_z=310.0)
    insert_scanner(bench, scanner_catalogue.find_scanner(part_number), 30.0)
    # Placing the scanner gave the beam the width and the profile that suit it
    bench.beam_profile = BeamProfile(profile)
    bench.fields = [
        replace(light, diameter_mm=beam_mm)
        for light in bench.fields
        if isinstance(light, BeamField)
    ]
    return scanners.beam_fill(bench)


PASSING_RINGS = 8  # rings of rays across the beam, the rim among them


def entry_of(mirror: PlacedMirror) -> ScannerEntry | None:
    """The catalogue part a mirror is of, or None for a plain mirror."""
    if mirror.scan is None or mirror.scan.part is None:
        return None
    return scanner_catalogue.find_scanner(mirror.scan.part.part_number)
