"""Planes that sit on a lens's focal point, and noticing when an edit takes one off it.

A 4f relay, or an infinity-corrected objective, relies on a plane being on a focal point:
the source (or object) plane on F of the first lens, the image plane on F' of the last, an
aperture on F or F' of the lens beside it. A lens made of several parts counts as one when
they are an assembly. Two things help the user see this (#57):

- ``gap_notes`` says, for the label of the gap between such a plane and its lens, that the
  plane is on the focal point, or that it is close to it but not on it.
  A scanning mirror in front of every lens takes the source plane's part: it belongs on F of
  the first lens (the scan lens), and its gap label says so however far off it is (#501).
  A black-box scan lens's vendor states where the scan mirror goes, which is not quite F: for
  such a lens by itself, the way round it was fitted, the scanner belongs on that *scan plane*
  instead, at every wavelength (``key_planes.scan_plane_z_mm``, #529).
- ``FocusWatch`` notices when an edit that changes a lens (replacing or flipping it, making a
  Plossl pair) takes a plane off a focal point it was on; ``put_back_on_focus`` moves it back.

Focal points are paraxial, at the selected field's wavelength (as ``key_planes``). Relative to
the glass they depend only on the lenses, so they are worked out once for each lens and then
looked up: asking is cheap enough for every step of a drag.

It has no Qt code.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from dataclasses import astuple, dataclass, fields, replace

from raycrafter.core import key_planes, phantom_settings, placement, scanners
from raycrafter.core.fields import has_one_beam_angle
from raycrafter.core.gaps import (
    MIN_IMAGE_GAP_MM,
    SOURCE_GAP_INDEX,
    block_indices,
    fixed_in_assembly_reason,
    minimum_gap_mm,
    minimum_image_gap_mm,
)
from raycrafter.core.scattered_collection import coverslip_element
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    bends_nothing,
)

SOURCE = "source"
IMAGE = "image"
APERTURE = "aperture"
SCANNER = "scanner"  # the first scanning mirror, when it stands in front of every lens
FRONT = "F"
REAR = "F′"

# A plane is on a focal point within this (mm), or within ON_FOCUS_SHARE of the focal
# distance if that is less (a short objective), but never asking more than ON_FOCUS_MIN_MM.
ON_FOCUS_MM = 0.1
ON_FOCUS_SHARE = 0.002
ON_FOCUS_MIN_MM = 0.005
# A plane off a focal point by less than this share of the focal distance is close to it:
# near enough that it was probably meant to be on it.
NEAR_SHARE = 0.25
# The emitter of a tissue phantom is put on a focal point to within this (mm), in at most so many
# steps. (0.1 um: an objective of NA 1 is in focus over about 1 um.)
EMITTER_TOLERANCE_MM = 1e-4
EMITTER_ON_FOCUS_MM = 1e-3  # and counts as on it within this
MOST_EMITTER_STEPS = 8
SHOWN_IN_UM_MM = 0.01  # a distance shorter than this is given in um
CACHE_SIZE = 256  # lenses whose focal distances are remembered

# (plane, aperture's number along the axis or None, side): which relation a link is.
LinkKey = tuple[str, int | None, str]

_focal_distance_cache: dict[tuple, tuple[float, float] | None] = {}


def on_focus_tolerance_mm(focal_distance_mm: float) -> float:
    """How close (mm) a plane must be to a focal point to count as on it."""
    share = ON_FOCUS_SHARE * abs(focal_distance_mm)
    return min(ON_FOCUS_MM, max(ON_FOCUS_MIN_MM, share))


def _short_length(length_mm: float) -> str:
    """A length with its unit: "9.17 mm", or in um where that would read "0.00 mm"."""
    if length_mm < SHOWN_IN_UM_MM:
        return f"{1000.0 * length_mm:.1f} µm"
    return f"{length_mm:.2f} mm"


@dataclass(frozen=True)
class FocalLink:
    """A plane beside a lens, and how far it is from that lens's focal point on its side."""

    plane: str  # SOURCE, SCANNER, IMAGE or APERTURE
    side: str  # FRONT or REAR
    owner: str  # the lens or assembly whose focal point it is
    plane_name: str  # e.g. "Source plane"
    plane_z_mm: float
    focus_z_mm: float
    focal_distance_mm: float  # from the glass to the focal point
    gap_index: int | None  # the gap between the two, if they are side by side
    element_index: int | None = None  # the aperture's, or the first scanning mirror's
    aperture_number: int | None = None  # which aperture, counted along the axis
    # The scanner's target is the scan lens's scan plane, not F (``focus_z_mm`` is that
    # plane and ``focal_distance_mm`` its distance from the glass).
    is_scan_plane: bool = False
    # How near counts as on it; None for ``on_focus_tolerance_mm``. A tissue phantom's emitter has
    # its own: it is often less deep than that, and fills an objective of a high NA.
    tolerance_mm: float | None = None

    @property
    def key(self) -> LinkKey:
        """What the link relates, which stays the same when a lens is changed."""
        return (self.plane, self.aperture_number, self.side)

    @property
    def offset_mm(self) -> float:
        """Positive when the plane is further along the axis than the focal point."""
        return self.plane_z_mm - self.focus_z_mm

    @property
    def is_on(self) -> bool:
        """Whether the plane is on the focal point."""
        tolerance_mm = self.tolerance_mm
        if tolerance_mm is None:
            tolerance_mm = on_focus_tolerance_mm(self.focal_distance_mm)
        return abs(self.offset_mm) <= tolerance_mm

    @property
    def is_near(self) -> bool:
        """Whether the plane is close to the focal point, but not on it."""
        return not self.is_on and abs(self.offset_mm) <= NEAR_SHARE * self.focal_distance_mm

    @property
    def short_name(self) -> str:
        """What the plane belongs on, for a label: "F", "F′" or "scan plane"."""
        return "scan plane" if self.is_scan_plane else self.side

    @property
    def target_name(self) -> str:
        """What the plane belongs on, in a sentence: "F", "F′" or "the scan plane"."""
        return "the scan plane" if self.is_scan_plane else self.side

    @property
    def where_text(self) -> str:
        """E.g. "9.17 mm in front of F of Plossl pair" or "on F of Plossl pair"."""
        if self.is_on:
            return f"on {self.target_name} of {self.owner}"
        direction = "behind" if self.offset_mm > 0 else "in front of"
        return (
            f"{_short_length(abs(self.offset_mm))} {direction} {self.target_name} of {self.owner}"
        )


@dataclass(frozen=True)
class GapNote:
    """What to add to a gap's label about a focal point."""

    text: str  # e.g. "= F" or "9.2 off F"
    is_warning: bool  # True when the plane is close to the focal point but not on it
    explanation: str  # a sentence, for a tooltip


def focal_links(state: OpticalState) -> list[FocalLink]:
    """The source plane, apertures and image plane, each against the focal point beside it.

    With a scanning mirror in front of every lens there is no SOURCE link: there is a SCANNER
    link instead (see ``_scanner_reference``).
    With a curved mirror in front of every lens there is neither, as the first lens's focal point
    is then not where the light starts from (the parabolic scan engine).

    A focal point that is not on the far side of the glass from the lens (as a diverging
    lens's) is left out, as nothing can usefully be put there.
    """
    units = _lens_units(state)
    if not units:
        return []
    links: list[FocalLink] = []

    def add(unit: tuple[int, ...], side: str, plane: str, name: str, z: float, **where) -> None:
        first, last = state.elements[unit[0]], state.elements[unit[-1]]
        if plane == SCANNER:
            target = _scanner_target(state, unit)
            if target is None:
                return
            focus_z, distance, where["is_scan_plane"] = target
        else:
            distances = _focal_distances(state, unit)
            if distances is None:
                return
            if side == FRONT:
                distance, focus_z = distances[0], first.z - distances[0]
            else:
                distance, focus_z = distances[1], last.back_z + distances[1]
            if distance <= 0.0:
                return
        owner = first.name
        if len(unit) > 1:
            assert first.assembly_id is not None  # several lenses act as one only in an assembly
            owner = state.assembly_names[first.assembly_id]
        links.append(FocalLink(plane, side, owner, name, z, focus_z, distance, **where))

    scanner = _front_scanner(state)
    if state.focusing_elements[0] is not state.elements[units[0][0]]:
        pass  # a curved mirror comes first: it bends the light on its way to the first lens
    elif scanner is None:
        # Behind a coverslip on a tissue phantom it is the first lens that focuses, not that window
        lens = state.first_lens_behind_windows() if state.tissue_phantom is not None else None
        unit = units[0] if lens is None else key_planes.lens_unit(state, _index_of(state, lens))
        if unit:
            z = key_planes.light_looks_from_z_mm(state)
            tolerance_mm = None if state.tissue_phantom is None else EMITTER_ON_FOCUS_MM
            source = dict(gap_index=SOURCE_GAP_INDEX, tolerance_mm=tolerance_mm)
            add(unit, FRONT, SOURCE, _source_name(state), z, **source)
    else:
        z, gap_index = _scanner_reference(state, scanner, units[0])
        add(units[0], FRONT, SCANNER, "Scanner", z, gap_index=gap_index, element_index=scanner)

    apertures = [
        index
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedAperture) and element.assembly_id is None
    ]
    unit_of = {index: unit for unit in units for index in unit}
    for number, index in enumerate(apertures):
        z = state.elements[index].z
        where = dict(element_index=index, aperture_number=number)
        # A fold mirror between them is looked through: distances are along the path.
        in_front = _past_mirrors(state, index - 1, -1)
        if in_front in unit_of:
            add(unit_of[in_front], REAR, APERTURE, "Aperture", z, gap_index=index - 1, **where)
        behind = _past_mirrors(state, index + 1, 1)
        if behind in unit_of:
            add(unit_of[behind], FRONT, APERTURE, "Aperture", z, gap_index=index, **where)

    last_element = len(state.elements) - 1
    beside = _past_mirrors(state, last_element, -1)  # None if an aperture is in between
    add(
        units[-1],
        REAR,
        IMAGE,
        "Image plane",
        state.image_z,
        gap_index=last_element if beside in unit_of else None,
    )
    return links


def _source_name(state: OpticalState) -> str:
    """What the light starts from, where no scanner stands in front of the lenses: a tissue
    phantom's emitter, the object plane or the source plane."""
    if state.tissue_phantom is not None:
        return "Emitter"
    return "Object plane" if state.has_finite_object else "Source plane"


def _index_of(state: OpticalState, element: AnyElement) -> int:
    """Where an element is in the design (by identity: two equal lenses are two elements)."""
    return next(index for index, each in enumerate(state.elements) if each is element)


def _front_scanner(state: OpticalState) -> int | None:
    """The index of the first scanning mirror if it stands in front of every lens (and curved
    mirror), so that the first lens is its scan lens; else None."""
    if not state.focusing_elements:
        return None
    mirrors = scanners.scanning_mirrors(state)
    if not mirrors:
        return None
    index = state.elements.index(mirrors[0])
    return index if index < state.elements.index(state.focusing_elements[0]) else None


def _scanner_target(state: OpticalState, unit: tuple[int, ...]) -> tuple[float, float, bool] | None:
    """Where a front scanner belongs before the lenses ``unit``: its z (mm), how far that is in
    front of the glass (mm), and whether it is a scan plane rather than F. None if neither."""
    front_z = state.elements[unit[0]].z
    scan_z = key_planes.scan_plane_z_mm(state, unit)
    if scan_z is not None:
        return scan_z, front_z - scan_z, True
    distances = _focal_distances(state, unit)
    if distances is None or distances[0] <= 0.0:
        return None
    return front_z - distances[0], distances[0], False


def _scanner_reference(state: OpticalState, index: int, unit: tuple[int, ...]) -> tuple[float, int]:
    """Where (z in mm) the scanner at ``index`` is compared with its target before the lenses
    ``unit`` (``_scanner_target``), and the gap (the one behind the scanner) that says so.

    A mirror's place is where the axis meets its face, as for snapping
    (``key_planes.scanner_planes``). A close-coupled pair is compared by its midpoint; it
    counts as on the target also with either mirror on it, as a lens may be snapped to any of
    the three.
    """
    z, gap_index = state.elements[index].z, index
    for plane in key_planes.scanner_planes(state):
        if len(plane.element_indices) == 2 and index in plane.element_indices:
            pair_z = [plane.z_mm, *(state.elements[each].z for each in plane.element_indices)]
            z, gap_index = plane.z_mm, max(plane.element_indices)
            target = _scanner_target(state, unit)
            if target is not None:
                focus_z, distance_mm, _is_scan_plane = target
                tolerance = on_focus_tolerance_mm(distance_mm)
                z = next((each for each in pair_z if abs(each - focus_z) <= tolerance), z)
    return z, gap_index


def _past_mirrors(state: OpticalState, index: int, step: int) -> int | None:
    """The index of the first element from ``index`` on, going ``step`` (1 or -1) at a time,
    that is not a fold mirror or an obstruction (they bend nothing); None if the bench ends
    first."""
    while 0 <= index < len(state.elements):
        if not bends_nothing(state.elements[index]):
            return index
        index += step
    return None


def planes_matter(state: OpticalState, output_is_collimated: bool) -> bool:
    """Whether being nearly on a focal point is worth pointing out.

    It is when the output is collimated and comes from beams at two or more angles, or from
    object points: a relay or an infinity-corrected system. For a lens that brings light to a
    focus, the best focus is not quite on F' and no mistake; for one beam angle no plane
    behind the lenses is special.
    """
    return output_is_collimated and not has_one_beam_angle(state)


def gap_notes(state: OpticalState, point_out_near: bool) -> dict[int, GapNote]:
    """The notes for the gap labels, by the gap's index (``gaps.SOURCE_GAP_INDEX`` for the
    source gap): where a plane is on a focal point and, if ``point_out_near`` (see
    ``planes_matter``), where one is close to it.

    A scanner in front of the lenses is pointed out however far off F (or the scan plane) it
    is, whatever ``point_out_near`` says (Rob, #279).
    """
    notes = {}
    for link in focal_links(state):
        if link.gap_index is None:
            continue
        sentence = f"{link.plane_name} is {link.where_text}."
        if link.is_scan_plane:
            sentence += " The scan plane is the vendor's scan mirror position."
        if link.is_on:
            notes[link.gap_index] = GapNote(f"= {link.short_name}", False, sentence)
            continue
        is_scanner = link.plane == SCANNER
        if is_scanner and not link.is_scan_plane:
            sentence += " A scanner normally sits on the front focal point (F) of the scan lens."
        if is_scanner or (point_out_near and link.is_near):
            offset = abs(link.offset_mm)
            shown = f"{offset:.1f}" if offset >= 1.0 else f"{offset:.2f}"
            shown = shown if offset >= SHOWN_IN_UM_MM else _short_length(offset)
            notes[link.gap_index] = GapNote(f"{shown} off {link.short_name}", True, sentence)
    return notes


def source_link(state: OpticalState) -> FocalLink | None:
    """What the light starts from against the front focal point of the first lens or assembly:
    the source (or object) plane, or the scanner in front of the lenses (against a scan lens's
    scan plane where it has one). None if there is no lens, or nothing to compare with (a
    diverging one has no front focal point in front of its glass)."""
    return next((link for link in focal_links(state) if link.plane in (SOURCE, SCANNER)), None)


def source_noun(state: OpticalState) -> str:
    """What ``source_link`` is about, in a sentence: "scanner", "emitter", "object plane" or
    "source plane"."""
    if _front_scanner(state) is not None:
        return "scanner"
    return _source_name(state).lower()


def put_source_on_focus_text(state: OpticalState) -> str | None:
    """The words of the action ``put_source_on_focus``, e.g. "Put source plane on F of Thorlabs
    SL50-2P2"; None if there is nothing to do (no front focal point, or already on it)."""
    link = source_link(state)
    if link is None or link.is_on:
        return None
    return f"Put {source_noun(state)} on {link.target_name} of {link.owner}"


def put_source_on_focus(state: OpticalState) -> None:
    """Move the source plane (or the object plane), or the scanner in front of the lenses, onto
    the front focal point of the first lens or assembly (F, in front of its glass), so that
    each beam leaves it collimated: the start of a 4f relay (#279). A scanner goes to a
    black-box scan lens's scan plane instead, the vendor's place for it (#529).

    Only the source plane moves, and the gap from it is kept as it ends up. A locked source
    gap holds the plane to the lens, so it is refused, as is a focal point in front of the
    start of the axis (or, for an object plane, in front of what stands there). A scanner
    moves as when dragged, with what locked gaps join to it (a pair's other mirror, #501).

    With a tissue phantom it is its emitter, not the tissue's top, that goes on F: the middle of
    its thickness, where its unscattered rays look to come from, refracted at the tissue's top
    (the smallest spot, ``emitter_view.best_focus_z_mm``: where autofocus finds the light in
    focus). The tissue moves, with the coverslip on it.

    Raises
    ------
    ValueError
        If the first lens has no front focal point, or the plane cannot get there, saying why.
        Nothing is changed then.
    """
    noun = source_noun(state)
    link = source_link(state)
    if link is None:
        raise ValueError(f"The first lens has no front focal point to put the {noun} on")
    if link.is_on:
        return
    if link.plane == SCANNER:
        _move_scanner_onto(state, link, may_shift_design=False)
        return
    if state.tissue_phantom is not None:
        _put_emitter_on_focus(state, link)
        return
    if state.source_gap_locked:
        raise ValueError(
            f"The gap from the {noun} is locked, which holds it to the first lens: unlock it "
            f"to put it on F of {link.owner}"
        )
    if link.focus_z_mm < AXIS_START_Z:
        raise ValueError(
            f"F of {link.owner} is {AXIS_START_Z - link.focus_z_mm:.1f} mm in front of the "
            f"start of the axis, so the {noun} cannot go there: move the lenses back first"
        )
    placement.set_source_z(state, link.focus_z_mm)


def _put_emitter_on_focus(
    state: OpticalState, link: FocalLink, even_in_locked_gap: bool = False
) -> None:
    """``put_source_on_focus`` with a tissue phantom: the tissue moves, with its coverslip.

    Raises
    ------
    ValueError
        If something holds the tissue, or it has no room. Nothing is changed then.
    """
    trial = copy.deepcopy(replace(state, imported_from=None))  # the record is large
    trial_link: FocalLink | None = link
    # A cone that fills a lens changes with the distance, and where its light is in focus with it
    for _step in range(MOST_EMITTER_STEPS):
        if trial_link is None or abs(trial_link.offset_mm) < EMITTER_TOLERANCE_MM:
            break
        _move_tissue(trial, -trial_link.offset_mm, link.owner, even_in_locked_gap)
        phantom_settings.follow_emitter(trial)
        trial_link = source_link(trial)
    state.source_z, state.fields = trial.source_z, trial.fields
    for element, moved in zip(state.elements, trial.elements, strict=True):
        element.z = moved.z


def _move_tissue(
    state: OpticalState, shift_mm: float, owner: str, even_in_locked_gap: bool
) -> None:
    """Move a phantom's tissue along the axis: the source plane, and the coverslip on it.

    Raises
    ------
    ValueError
        If a locked gap holds it to the lens, or there is no room.
    """
    source_z, coverslip = state.source_z + shift_mm, coverslip_element(state)
    if coverslip is not None and state.elements[coverslip].assembly_id is not None:
        raise ValueError(fixed_in_assembly_reason(state, coverslip))
    held = (
        state.source_gap_locked if coverslip is None else state.elements[coverslip].locked_to_next
    )
    if held and not even_in_locked_gap:
        raise ValueError(
            f"A locked gap holds the tissue to the first lens: unlock it to put the emitter on F "
            f"of {owner}"
        )
    if source_z < AXIS_START_Z:
        raise ValueError(
            f"With the emitter on F of {owner} the tissue would be {AXIS_START_Z - source_z:.1f} mm "
            "in front of the start of the axis: move the lenses back first"
        )
    if coverslip is None:
        highest_z = placement.highest_source_z(state)
    else:
        window, behind = state.elements[coverslip], state.elements[coverslip + 1]
        room_mm = behind.z - window.back_z - minimum_gap_mm(state, coverslip)
        highest_z = state.source_z + max(room_mm, 0.0)
    if source_z > highest_z + placement.Z_TOLERANCE_MM:
        raise ValueError(
            f"The emitter cannot reach F of {owner}: the tissue would touch what is in front of it "
            "by then. Make the emitter less deep"
        )
    state.source_z = min(source_z, highest_z)
    if coverslip is not None:
        state.elements[coverslip].z += state.source_z - source_z + shift_mm


class FocusWatch:
    """Remembers which planes were on a focal point, to notice an edit that moves them off.

    ``update`` is called with the bench after each settled change. A plane is reported when a
    lens has changed (the number of lenses or assemblies staying the same) and the plane was
    on a focal point before and no longer is; it stays reported until it is back on it, or
    ``dismiss`` is called. Dragging a plane or typing a gap changes no lens, so is never
    reported. Another design on the bench (a new state object, as opening, undoing or
    choosing a named design gives) starts afresh.
    """

    def __init__(self) -> None:
        self._state: OpticalState | None = None
        self._lenses: tuple = ()
        self._on: dict[LinkKey, str] = {}  # what each was on (``FocalLink.target_name``)
        self._reported: dict[LinkKey, str] = {}
        self._apertures = 0  # on the bench

    def update(self, state: OpticalState, include_image: bool) -> list[FocalLink]:
        """The links to report now. The image plane is left out unless ``include_image``
        (false when it belongs elsewhere than on F', see ``planes_matter``)."""
        links = {link.key: link for link in focal_links(state)}
        lenses = _lens_summary(state)
        apertures = sum(isinstance(element, PlacedAperture) for element in state.elements)
        if apertures != self._apertures:  # their numbers may now mean other apertures
            self._apertures = apertures
            self._on = {key: was for key, was in self._on.items() if key[0] != APERTURE}
            self._reported = {key: was for key, was in self._reported.items() if key[0] != APERTURE}
        if state is not self._state:
            self._reported = {}
        elif lenses != self._lenses and len(lenses) == len(self._lenses):
            self._reported |= self._on

        self._reported = {
            key: was
            for key, was in self._reported.items()
            if key in links and not links[key].is_on and (include_image or key[0] != IMAGE)
        }
        self._state, self._lenses = state, lenses
        self._on = {key: link.target_name for key, link in links.items() if link.is_on}
        return [link for key, link in links.items() if key in self._reported]

    def was_on(self, link: FocalLink) -> str:
        """What a reported link's plane was on: "F", "F′" or "the scan plane" (a new lens may
        have changed which it belongs on)."""
        return self._reported[link.key]

    def dismiss(self) -> None:
        """Stop reporting what is reported now."""
        self._reported = {}


def put_back_on_focus(state: OpticalState, keys: Iterable[LinkKey]) -> None:
    """Move each plane of ``keys`` (``FocalLink.key``) onto its focal point.

    A scanner moves as ``put_source_on_focus`` moves it, except that the whole design moves
    along where F is too near the start of the axis.

    The source plane moves, even in a locked gap, which keeps its new length; if the focal
    point is in front of the start of the axis, the lenses and what follows them move along
    instead. An aperture moves by itself, even in a locked gap; to get past another element
    it must be free to go alone, as when dragged. Room is made for it where needed: for a
    focal point too near the start of the axis, or in front of it, the whole design moves
    along; for one at or beyond the image plane, the image plane moves back behind it
    (unless the gap to it is locked). The image plane moves.

    Raises
    ------
    ValueError
        If one of them cannot get there. Nothing is changed then.
    """
    wanted = set(keys)
    # Tried on a copy first, so that nothing changes if one of them is refused.
    _move_all(copy.deepcopy(replace(state, imported_from=None)), wanted)  # the record is large
    _move_all(state, wanted)


def _move_all(state: OpticalState, wanted: set[LinkKey]) -> None:
    """Move the planes of ``wanted`` onto their focal points, one after another."""
    # In this order: moving the source or an aperture may move what the later ones refer to.
    for plane in (SOURCE, SCANNER, APERTURE, IMAGE):
        for key in [each for each in wanted if each[0] == plane]:
            link = next((each for each in focal_links(state) if each.key == key), None)
            if link is None:
                raise ValueError("There is no longer a focal point to move it to")
            if not link.is_on:
                _move_onto(state, link)


def _move_onto(state: OpticalState, link: FocalLink) -> None:
    """Move one link's plane to its focal point (see ``put_back_on_focus``)."""
    if link.plane == APERTURE:
        assert link.element_index is not None
        _move_aperture_onto(state, link.element_index, link)
    elif link.plane == SCANNER:
        _move_scanner_onto(state, link, may_shift_design=True)
    elif link.plane == IMAGE:
        if link.focus_z_mm < state.last_back_z() + minimum_image_gap_mm(state):
            raise ValueError(f"{link.side} of {link.owner} is not behind the last element")
        state.image_z = link.focus_z_mm
    else:
        # The plane itself, or with a tissue phantom its emitter, which looks to be below it
        wanted_z = state.source_z - link.offset_mm
        shortfall_mm = max(0.0, AXIS_START_Z - wanted_z)
        _shift_design(state, shortfall_mm)
        if state.tissue_phantom is not None:
            _put_emitter_on_focus(state, link, even_in_locked_gap=True)
            return
        state.source_z = link.focus_z_mm + shortfall_mm
        problem = placement.source_plane_problem(state)
        if problem:
            raise ValueError(problem)


def _move_scanner_onto(state: OpticalState, link: FocalLink, may_shift_design: bool) -> None:
    """Move the scanner of ``link`` to its focal point, as dragging it would.

    Raises
    ------
    ValueError
        If the scanner is locked to the lens, F is off the front of the bench (unless
        ``may_shift_design``, which moves the whole design along) or something is in the way.
        Nothing is changed then.
    """
    index = link.element_index
    assert index is not None
    elements = state.elements
    lens_index = elements.index(state.focusing_elements[0])
    block = block_indices(state, index)
    if lens_index in block:
        _refuse_held_scanner(state, index, lens_index, link)
    shift_mm = link.focus_z_mm - link.plane_z_mm
    shortfall_mm = max(0.0, placement.FIRST_ELEMENT_MIN_Z - (elements[block[0]].z + shift_mm))
    if shortfall_mm > 0.0 and not may_shift_design:
        raise ValueError(
            f"{_capitalised(link.target_name)} of {link.owner} is too near the start of the "
            "axis for the scanner: move the lenses back first"
        )
    trial = copy.deepcopy(replace(state, imported_from=None))  # the record is large
    if shortfall_mm > 0.0:
        _shift_design(trial, shortfall_mm)
    if block[0] == 0 and trial.elements[0].z + shift_mm < trial.source_z - placement.Z_TOLERANCE_MM:
        raise ValueError(
            f"{_capitalised(link.target_name)} of {link.owner} is in front of the source "
            "plane for the scanner: move the source plane back first"
        )
    mirrors = [mirror.element_id for mirror in scanners.scanning_mirrors(trial)]
    key_planes.move_to(trial, index, trial.elements[index].z + shift_mm)
    if [
        mirror.element_id for mirror in scanners.scanning_mirrors(trial)
    ] != mirrors or _front_scanner(trial) is None:
        raise ValueError(
            f"Something stands between the scanner and {link.target_name} of {link.owner}"
        )
    for state_field in fields(OpticalState):
        if state_field.name != "imported_from":
            setattr(state, state_field.name, getattr(trial, state_field.name))


def _refuse_held_scanner(state: OpticalState, index: int, lens_index: int, link: FocalLink) -> None:
    """Say why a scanner joined to its lens by locked gaps cannot move on its own.

    Raises
    ------
    ValueError
        Always.
    """
    assembly_id = state.elements[index].assembly_id
    if assembly_id is not None and assembly_id == state.elements[lens_index].assembly_id:
        raise ValueError(fixed_in_assembly_reason(state, index))
    raise ValueError(
        f"A locked gap joins the scanner to {link.owner}, so it cannot be moved to "
        f"{link.target_name} on its own: unlock the gap first"
    )


def _capitalised(words: str) -> str:
    """``words`` to start a sentence with: "the scan plane" -> "The scan plane", "F′" as it is."""
    return words[:1].upper() + words[1:]


def _move_aperture_onto(state: OpticalState, index: int, link: FocalLink) -> None:
    """Move an aperture to a link's focal point, first making room for it there if the
    focal point is off either end of the bench (see ``put_back_on_focus``)."""
    elements, z = state.elements, link.focus_z_mm
    if state.has_finite_object and z < state.source_z:
        raise ValueError(f"{link.side} of {link.owner} is in front of the object plane")
    shortfall_mm = placement.FIRST_ELEMENT_MIN_Z - z
    if shortfall_mm > 0.0:
        _shift_design(state, shortfall_mm)
        z = placement.FIRST_ELEMENT_MIN_Z
    if z > state.image_z - MIN_IMAGE_GAP_MM:
        if state.image_gap_locked:
            raise ValueError(
                f"{link.side} of {link.owner} is beyond the image plane, and the gap to it is "
                "locked: unlock that gap first"
            )
        state.image_z = z + placement.IMAGE_CLEARANCE_MM
    lowest = elements[index - 1].back_z if index > 0 else placement.FIRST_ELEMENT_MIN_Z
    if index == 0 and state.has_finite_object:  # nothing goes in front of an object plane
        lowest = max(lowest, state.source_z)
    is_last = index == len(elements) - 1
    highest = state.image_z - MIN_IMAGE_GAP_MM if is_last else elements[index + 1].z
    if lowest <= z <= highest:  # between the same neighbours: only the gaps beside it change
        elements[index].z = z
    elif len(block_indices(state, index)) == 1:
        key_planes.move_to(state, index, z)
    else:
        raise ValueError(
            f"A locked gap joins the aperture to what is beside it, so it cannot be moved to "
            f"{link.side} of {link.owner}: unlock the gap first"
        )


def _shift_design(state: OpticalState, shift_mm: float) -> None:
    """Move the source plane, every element and the image plane along the axis together."""
    for element in state.elements:
        element.z += shift_mm
    state.source_z += shift_mm
    state.image_z += shift_mm


def _lens_units(state: OpticalState) -> list[tuple[int, ...]]:
    """The element indices of each lens or assembly, left to right."""
    units = dict.fromkeys(
        key_planes.lens_unit(state, index) for index in range(len(state.elements))
    )
    return [unit for unit in units if unit]


def _focal_distances(state: OpticalState, unit: tuple[int, ...]) -> tuple[float, float] | None:
    """From the glass of the lenses ``unit``: how far F is in front and F' behind (mm); None
    if they have none (no power)."""
    lenses = _lenses(state, unit)
    key = (
        state.selected_field.wavelength_nm,
        state.medium_behind(unit[0] - 1),  # the media either side count (#188)
        tuple(
            (*_lens_key(lens), lens.medium_after, round(lens.z - lenses[0].z, 9)) for lens in lenses
        ),
    )
    if key not in _focal_distance_cache:
        planes = key_planes.one_section(key_planes.focal_planes(state, unit))
        distances = [plane.distance_mm for plane in planes]
        front_and_rear = [distance for distance in distances if distance is not None]
        if len(_focal_distance_cache) >= CACHE_SIZE:
            _focal_distance_cache.clear()
        _focal_distance_cache[key] = (
            (front_and_rear[0], front_and_rear[1]) if len(front_and_rear) == 2 else None
        )
    return _focal_distance_cache[key]


def _lenses(state: OpticalState, unit: tuple[int, ...]) -> list[PlacedLens]:
    """The lenses of a unit (``key_planes.lens_unit``)."""
    elements = [state.elements[index] for index in unit]
    return [element for element in elements if isinstance(element, PlacedLens)]


def _lens_key(lens: PlacedLens) -> tuple:
    """What of a lens decides its optics. The turn matters for a cylinder (#365): turned a
    quarter turn its power moves from the y-z section to the x-z."""
    surfaces = tuple(astuple(surface) for surface in lens.surfaces)
    return (
        surfaces,
        lens.flipped,
        lens.paraxial_focal_length_mm,
        lens.objective,
        lens.rotation_deg,
    )


def _lens_summary(state: OpticalState) -> tuple:
    """The optics of each lens or assembly, in an order that dragging does not change."""
    return tuple(
        sorted(
            repr([_lens_key(lens) for lens in _lenses(state, unit)]) for unit in _lens_units(state)
        )
    )
