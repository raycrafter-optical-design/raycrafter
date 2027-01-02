"""Reading and editing a design's tolerance set (#252): each lens's tolerances and their basis.

The tolerance set itself (``tolerance_set.ToleranceSet``, ``OpticalState.tolerances``) holds
only what the user has chosen. ``lens_tolerances`` fills in the rest: the mounting defaults of
the set, and the manufacturing tolerances of the lens's vendor (``vendor_tolerances``). Each
value comes with its basis, which the report quotes. The mounting tolerances may be set by kind
of mount (``mount_presets``). ``source_tolerances`` does the same for the placing of the source
(#254), and says which of its tolerances mean nothing for the design;
``mirror_tolerances`` for a mirror (#613), and ``return_mirror_tolerances`` for the one that sends
the light back (#588).

The editing rules (``set_tolerances``, ``set_element_tolerances``) check every value and raise
``ValueError`` with a reason; ``OpticalModel`` wraps them. It has no Qt code.

**Centring** (#259). A lens's wedge is the angle its back surface is turned by
(``perturbation``). A vendor may give its centring as that, or as the deviation of the light,
which is (n - 1) times smaller; ``_wedge`` turns a deviation into the wedge with the lens's own
glass.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core import assembly_errors
from raycrafter.core.cylinders import is_shaped
from raycrafter.core.glass_path import dispersion_range_nm, refractive_index
from raycrafter.core.model_glass import D_LINE_UM
from raycrafter.core.mount_presets import (
    CUSTOM_MACHINED,
    MOUNT_PRESETS,
    matching_mount,
    mount_preset,
)
from raycrafter.core.perturbation import SOURCE_INDEX, glass_count, is_known_only_as_a_whole
from raycrafter.core.return_pass import layout, part_index
from raycrafter.core.sealed_parts import part_name, sealed_indices
from raycrafter.core.state import (
    BeamField,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    is_beam_splitter_cube,
)
from raycrafter.core.tolerance_set import (
    DEFAULT_OBJECTIVE_DECENTRE_MM,
    DEFAULT_RETURN_MIRROR_TILT_DEG,
    DEFAULT_SOURCE_DECENTRE_MM,
    DEFAULT_SOURCE_GAP_MM,
    DEFAULT_SOURCE_TILT_DEG,
    DEFAULT_TURN_DEG,
    INCLUDED_NAMES,
    MAX_MONTE_CARLO_BUILDS,
    MOUNTING_TOLERANCE_NAMES,
    SOURCE_TOLERANCE_OF,
    TOLERANCE_NAMES,
    ElementTolerances,
    ToleranceSet,
)
from raycrafter.lenscatalog.whitebox import is_objective as is_boxed_objective

THORLABS = "Thorlabs"
EDMUND = "Edmund Optics"
ARCMIN_DEG = 1.0 / 60.0

# The kinds of lens a vendor states its tolerances for (``lens_kind``).
SINGLET = "singlet"
DOUBLET = "doublet"  # more than one glass: a cemented doublet or triplet
SMALL_PLANO_CONVEX = "small plano-convex"  # Thorlabs' LA1 lenses of Ø3 mm or less
SMALL_LENS_MAX_DIAMETER_MM = 3.0


@dataclass(frozen=True)
class VendorTolerances:
    """A vendor's manufacturing tolerances for one kind of lens, and where each comes from
    (the ``*_basis`` text, quoted by the report beside the value).

    Its centring is either ``wedge_deg``, the angle of the glass, or ``beam_deviation_deg``, the
    angle it turns the light by (module docstring); the other is None.
    """

    focal_length_percent: float
    centre_thickness_mm: float
    wedge_deg: float | None
    focal_length_basis: str
    thickness_basis: str
    wedge_basis: str
    beam_deviation_deg: float | None = None

    def to_dict(self) -> dict:
        """The figures and their bases, for scripts and agents; the centring under the name of
        what it is."""
        centring = "wedge_deg" if self.beam_deviation_deg is None else "beam_deviation_deg"
        return {
            "focal_length_percent": self.focal_length_percent,
            "centre_thickness_mm": self.centre_thickness_mm,
            centring: getattr(self, centring),
            "basis": {
                "focal_length_percent": self.focal_length_basis,
                "centre_thickness_mm": self.thickness_basis,
                centring: self.wedge_basis,
            },
        }


# The vendors' stated tolerances by kind of lens (#259). Sources:
# - Thorlabs: the LA1 plano-convex (objectgroup 112), LB bi-convex (4847, LB1471 drawing) and
#   LE meniscus (130) pages, f +-1 %, CT +-0.1 mm, centration < 3'; Ø2-3 mm LA1 lenses CT
#   +-0.03 mm but centration <= 5'. AC achromats (120): f +-1 %, < 3', and the AC127-050-A
#   drawing CT +-0.20 mm. Read from 2024 Wayback copies, since thorlabs.com serves no plain
#   HTML. Thorlabs states no centre thickness for its best-form lenses or aspheres: they take
#   the singlets' figure, and the basis says whose it is. No page of Thorlabs' was found that
#   says what the angle of its centration is of: it is taken as the wedge of the glass.
# - Edmund Optics: #2366 plano-convex, f +-1 %, CT +-0.10 mm, centring < 1'; #9763 VIS-NIR
#   achromat, f +-2 %, CT +-0.2 mm, centring < 1' (edmundoptics.com product pages). Its
#   drawings (49321 achromat; 18253, 87929 plano-convex) say the 1' is the beam deviation (half
#   angle) at 587.6 nm, not the wedge.
VENDOR_TOLERANCES: dict[str, dict[str, VendorTolerances]] = {
    THORLABS: {
        SINGLET: VendorTolerances(
            focal_length_percent=1.0,
            centre_thickness_mm=0.1,
            wedge_deg=3.0 * ARCMIN_DEG,
            focal_length_basis="Thorlabs spec: focal length ±1%",
            thickness_basis="Thorlabs spec (LA1, LB1, LE1 singlets): centre thickness ±0.1 mm",
            wedge_basis="Thorlabs spec: centration < 3′ (taken as the wedge of the glass)",
        ),
        SMALL_PLANO_CONVEX: VendorTolerances(
            focal_length_percent=1.0,
            centre_thickness_mm=0.03,
            wedge_deg=5.0 * ARCMIN_DEG,
            focal_length_basis="Thorlabs spec: focal length ±1%",
            thickness_basis="Thorlabs spec (Ø2-3 mm LA1 lenses): centre thickness ±0.03 mm",
            wedge_basis=(
                "Thorlabs spec (Ø2-3 mm LA1 lenses): centration ≤ 5′ (taken as the wedge of the "
                "glass)"
            ),
        ),
        DOUBLET: VendorTolerances(
            focal_length_percent=1.0,
            centre_thickness_mm=0.2,
            wedge_deg=3.0 * ARCMIN_DEG,
            focal_length_basis="Thorlabs spec: focal length ±1%",
            thickness_basis="Thorlabs drawing (AC127-050-A): doublet centre thickness ±0.2 mm",
            wedge_basis="Thorlabs spec: centration < 3′ (taken as the wedge of the glass)",
        ),
    },
    EDMUND: {
        SINGLET: VendorTolerances(
            focal_length_percent=1.0,
            centre_thickness_mm=0.1,
            wedge_deg=None,
            beam_deviation_deg=1.0 * ARCMIN_DEG,
            focal_length_basis="Edmund spec (plano-convex lenses): focal length ±1%",
            thickness_basis="Edmund spec (plano-convex lenses): centre thickness ±0.1 mm",
            wedge_basis="Edmund spec (plano-convex lenses): beam deviation < 1′",
        ),
        DOUBLET: VendorTolerances(
            focal_length_percent=2.0,
            centre_thickness_mm=0.2,
            wedge_deg=None,
            beam_deviation_deg=1.0 * ARCMIN_DEG,
            focal_length_basis="Edmund spec (achromats): focal length ±2%",
            thickness_basis="Edmund spec (achromats): centre thickness ±0.2 mm",
            wedge_basis="Edmund spec (achromats): beam deviation < 1′",
        ),
    },
}
# Every other lens: typical catalogue figures (those of Thorlabs), but assumed. Check the
# vendor's own.
TYPICAL_TOLERANCES = {
    SINGLET: VendorTolerances(
        focal_length_percent=1.0,
        centre_thickness_mm=0.1,
        wedge_deg=3.0 * ARCMIN_DEG,
        focal_length_basis="assumed: a typical catalogue focal length ±1% (check the vendor's spec)",
        thickness_basis="assumed: a typical singlet's ±0.1 mm (check the vendor's spec)",
        wedge_basis="assumed: a typical centration < 3′ (check the vendor's spec)",
    ),
    DOUBLET: VendorTolerances(
        focal_length_percent=1.0,
        centre_thickness_mm=0.2,
        wedge_deg=3.0 * ARCMIN_DEG,
        focal_length_basis="assumed: a typical catalogue focal length ±1% (check the vendor's spec)",
        thickness_basis="assumed: a typical doublet's ±0.2 mm (check the vendor's spec)",
        wedge_basis="assumed: a typical centration < 3′ (check the vendor's spec)",
    ),
}
IDEAL_BASIS = "an ideal lens has no glass"
# Its plain map breaks the sine condition, so a tilt gives blur that no real lens has (#611)
IDEAL_TILT_BASIS = "an ideal lens says nothing of how a real one takes a tilt"
FLAT_BASIS = "a flat element has no power"
MOUNTING_BASIS = "the design's mounting tolerance"
OWN_BASIS = "set for this lens"
BLACK_BOX_BASIS = "a black box is known only as fitted"
BOUGHT_OBJECTIVE_BASIS = "a bought objective is taken as well made"
# What a black box's own errors would change, which its surrogate cannot: always 0
BLACK_BOX_FIXED = ("focal_length_percent", "centre_thickness_mm", "wedge_deg")
CUBE_BASIS = "a beam splitter cube is taken as perfectly made and placed"
# The source's (#254): its defaults' assumptions, as ``tolerance_set`` explains them.
SOURCE_BASIS = {
    "decentre_mm": "assumed: the source placed across the axis to 0.1 mm (on a post or in a cage)",
    "tilt_deg": "assumed: the source aligned to 1.5 mrad (5′), as through two irises 200 mm apart",
    "gap_mm": "assumed: the source's distance to the first lens measured to 0.5 mm",
}
SOURCE_DEFAULTS = {
    "decentre_mm": DEFAULT_SOURCE_DECENTRE_MM,
    "tilt_deg": DEFAULT_SOURCE_TILT_DEG,
    "gap_mm": DEFAULT_SOURCE_GAP_MM,
}
SOURCE_OWN_BASIS = "set for the design's source"
STOP_FILLED_BASIS = "the fields fill the stop: the light is a scene, not a placed source"
OBJECT_TILT_BASIS = (
    "left out: it changes nothing for one point, but would bring points off the axis nearer or "
    "further, by their height times the tilt"
)
SOURCE_ON_LENS_BASIS = "the source plane is on the first lens"
TURN_BASIS = "assumed: its axis set to 30′ (by eye, or against its holder's flat)"
ROUND_TURN_BASIS = "a round lens: turning it changes nothing"
MIRROR_MET_AGAIN_BASIS = "the same mirror on the way back: its errors are those of its first pass"
MET_AGAIN_BASIS = "the same lens on the way back: its errors are those of its first pass"
MIRROR_MOUNT_BASIS = "assumed: a mirror is placed as well as the lenses are"
MIRROR_ANGLE_BASIS = "assumed: what coarse alignment leaves of a mirror's angles"
MIRROR_FOCAL_LENGTH_BASIS = (
    "assumed: a typical catalogue focal length ±1% (check the vendor's spec)"
)
MIRROR_OWN_BASIS = "set for this mirror"
TYPICAL_MIRROR_FOCAL_LENGTH_PERCENT = 1.0
FLAT_MIRROR_BASIS = "a flat mirror has no focal length"
SQUARE_MIRROR_BASIS = "a mirror square to the axis: turning it about the axis changes nothing"
IMAGE_GAP_BASIS = "the gap to the image plane is refocused"
OBJECTIVE_BASIS = "assumed: an objective up to 1 mm off in its own mount"
RETURN_MIRROR_BASIS = "assumed: a mirror turned up to 10′ in its mount"
RETURN_MIRROR_OWN_BASIS = "set for this mirror"
NOT_A_LENS_BASIS = ""  # the source or a mirror has no focal length, thickness or wedge: no footnote
# The bases of a source tolerance that means nothing for the design.
NOT_APPLICABLE_BASES = (STOP_FILLED_BASIS, OBJECT_TILT_BASIS, SOURCE_ON_LENS_BASIS)


@dataclass(frozen=True)
class LensTolerances:
    """Every tolerance of one lens or mirror (± each), with the basis of each (``TOLERANCE_NAMES``).

    A tolerance that means nothing for the lens is 0: an ideal (paraxial) lens has no thickness
    or wedge, a flat window no focal length, and the last element no gap behind it (the gap to
    the image plane is refocused). Only a cylindrical or rectangular lens has a turn (#402).
    """

    decentre_mm: float
    tilt_deg: float
    gap_mm: float
    focal_length_percent: float
    centre_thickness_mm: float
    wedge_deg: float
    turn_deg: float
    basis: dict[str, str]

    def to_dict(self) -> dict:
        """The tolerances and their bases, for scripts and agents."""
        return {name: getattr(self, name) for name in TOLERANCE_NAMES} | {"basis": dict(self.basis)}


def lens_kind(lens: PlacedLens) -> str:
    """The kind of lens its vendor states tolerances for: ``DOUBLET`` for more than one glass,
    ``SMALL_PLANO_CONVEX`` for a Thorlabs LA1 lens of Ø3 mm or less, else ``SINGLET``."""
    if glass_count(lens) > 1:
        return DOUBLET
    small = 2.0 * lens.outside_semi_diameter_mm <= SMALL_LENS_MAX_DIAMETER_MM + 1e-9
    if lens.vendor == THORLABS and lens.part_number.upper().startswith("LA1") and small:
        return SMALL_PLANO_CONVEX
    return SINGLET


def vendor_tolerances(lens: PlacedLens) -> VendorTolerances:
    """The manufacturing tolerances its vendor states for a lens of this kind
    (``TYPICAL_TOLERANCES``, marked assumed, if the vendor is not in ``VENDOR_TOLERANCES``, or for a
    catalogue wave plate or polariser, which the vendor's figures for lenses do not cover)."""
    kind = lens_kind(lens)
    vendor = "" if lens.window is not None else lens.vendor or ""
    by_kind = VENDOR_TOLERANCES.get(vendor, TYPICAL_TOLERANCES)
    return by_kind.get(kind) or by_kind[SINGLET]


def _wedge(lens: PlacedLens, vendor: VendorTolerances) -> tuple[float, str]:
    """A lens's wedge and its basis. A beam deviation is divided by n - 1 of the glass behind
    which the back surface is turned (the last the light meets; the whole of a singlet)."""
    if vendor.beam_deviation_deg is None:
        assert vendor.wedge_deg is not None  # it is one or the other
        return vendor.wedge_deg, vendor.wedge_basis
    index = _centring_index(lens.surfaces_in_use()[-2].material_after)
    wedge_deg = vendor.beam_deviation_deg / (index - 1.0)
    return wedge_deg, (
        f"{vendor.wedge_basis}, so a wedge of {wedge_deg / ARCMIN_DEG:.1f}′ in glass of index "
        f"{index:.3f}"
    )


def _centring_index(material: str) -> float:
    """The index a centring is stated at: that of the d line (587.6 nm), or of the nearest
    wavelength the glass has data for (germanium and silicon pass no visible light)."""
    wavelength_nm = D_LINE_UM * 1000.0
    limits_nm = dispersion_range_nm(material)
    if limits_nm is not None:
        wavelength_nm = float(np.clip(wavelength_nm, *limits_nm))
    return float(refractive_index(material, wavelength_nm)[0])


def _whole_basis(lens: PlacedLens) -> str:
    return BLACK_BOX_BASIS if lens.is_black_box else BOUGHT_OBJECTIVE_BASIS


SEALED_BASIS = "inside a part in one housing, taken as well made: the part is off its place as one"
INSIDE_BASIS = "inside an assembly moved as one body: as machined holders, against each other"
BODY_BASIS = "an assembly has a decentre and a tilt as one body; the rest is in its lenses"


def is_objective(lens: PlacedLens) -> bool:
    """True for an objective, from its datasheet, its published lenses or as a black box: it has a mount
    of its own."""
    if lens.is_black_box:
        return is_boxed_objective(lens.part_number)
    return lens.is_objective or is_known_only_as_a_whole(lens)


def lens_tolerances(state: OpticalState, element_index: int) -> LensTolerances:
    """The tolerances of one lens: its own where set, else the defaults (module docstring).

    Raises
    ------
    ValueError
        If the element is not a lens.

    Notes
    -----
    A lens met again on the way back of a return pass (#588) has none of its own: only the gap
    behind the last return element is not one of the first pass.
    """
    lens = _lens(state, element_index)
    tolerances = state.tolerances
    own = tolerances.element_tolerances.get(lens.element_id, ElementTolerances())
    vendor = vendor_tolerances(lens)
    # A bought objective's own errors are not known: only how it is mounted is toleranced
    is_bought_whole = is_known_only_as_a_whole(lens)
    fixed = (0.0, _whole_basis(lens)) if is_bought_whole else (0.0, IDEAL_BASIS)
    ideal = lens.is_paraxial or is_bought_whole
    has_power = lens.is_paraxial or any(math.isfinite(s.radius) for s in lens.surfaces)
    thickness = (vendor.centre_thickness_mm, vendor.thickness_basis)
    defaults = {
        name: (getattr(tolerances, name), _mounting_basis(tolerances, name))
        for name in MOUNTING_TOLERANCE_NAMES
    } | {
        "focal_length_percent": (
            fixed
            if is_bought_whole
            else (vendor.focal_length_percent, vendor.focal_length_basis)
            if has_power
            else (0.0, FLAT_BASIS)
        ),
        "centre_thickness_mm": fixed if ideal else thickness,
        "wedge_deg": fixed if ideal else _wedge(lens, vendor),
        "turn_deg": (DEFAULT_TURN_DEG, TURN_BASIS) if is_shaped(lens) else (0.0, ROUND_TURN_BASIS),
    }
    if is_objective(lens):
        defaults["decentre_mm"] = (
            tolerances.objective_decentre_mm,
            OBJECTIVE_BASIS
            if tolerances.objective_decentre_mm == DEFAULT_OBJECTIVE_DECENTRE_MM
            else MOUNTING_BASIS,
        )
    for body in assembly_errors.bodies_toleranced(state).values():
        if element_index in body:  # its lenses are off against each other by less (#611)
            for name in MOUNTING_TOLERANCE_NAMES:
                inside = getattr(CUSTOM_MACHINED, name)
                is_behind_it = name == "gap_mm" and element_index == body[-1]
                if not is_behind_it and inside < defaults[name][0]:
                    defaults[name] = (inside, INSIDE_BASIS)
    if lens.is_paraxial and lens.objective is None:
        defaults["tilt_deg"] = (0.0, IDEAL_TILT_BASIS)
    values, basis = {}, {}
    if is_beam_splitter_cube(lens):  # its diagonal would turn the light (#592): only its gap
        for name in TOLERANCE_NAMES:
            if name != "gap_mm":
                defaults[name] = (0.0, CUBE_BASIS)
        own = ElementTolerances(gap_mm=own.gap_mm)
    for name in TOLERANCE_NAMES:
        own_value = getattr(own, name)
        if is_bought_whole and name in BLACK_BOX_FIXED:
            own_value = None  # not applied (``perturbation._changed_lens``), so not shown
        if name == "turn_deg" and not is_shaped(lens):
            own_value = None  # a round lens turned is the same lens
        values[name], basis[name] = defaults[name] if own_value is None else (own_value, OWN_BASIS)
    if (members := sealed_indices(state, element_index)) is not None:
        for name in TOLERANCE_NAMES:
            if name != "gap_mm" or element_index != members[-1]:
                values[name], basis[name] = 0.0, SEALED_BASIS
    if element_index == len(state.elements) - 1:
        values["gap_mm"], basis["gap_mm"] = 0.0, IMAGE_GAP_BASIS
    places = layout(state)
    if places is not None and places.is_return(element_index):
        for name in TOLERANCE_NAMES:
            if name != "gap_mm" or element_index != places.last:
                values[name], basis[name] = 0.0, MET_AGAIN_BASIS
    return LensTolerances(**values, basis=basis)


def body_tolerances(state: OpticalState, body: int) -> LensTolerances:
    """The tolerances of an assembly moved as one body (its key): the mount's decentre and tilt; no
    others. One with an objective in it is off centre as an objective is. A part in one housing
    (``sealed_parts``) has its own decentre and tilt where set (``set_element_tolerances``), and the gap
    behind it."""
    tolerances = state.tolerances
    values = {name: 0.0 for name in TOLERANCE_NAMES}
    basis = {name: BODY_BASIS for name in TOLERANCE_NAMES}
    for name in ("decentre_mm", "tilt_deg"):
        values[name], basis[name] = getattr(tolerances, name), _mounting_basis(tolerances, name)
    members = [state.elements[index] for index in assembly_errors.bodies(state)[body]]
    if any(isinstance(each, PlacedLens) and is_objective(each) for each in members):
        values["decentre_mm"] = tolerances.objective_decentre_mm
        is_default = tolerances.objective_decentre_mm == DEFAULT_OBJECTIVE_DECENTRE_MM
        basis["decentre_mm"] = OBJECTIVE_BASIS if is_default else MOUNTING_BASIS
    if (indices := assembly_errors.sealed_bodies(state).get(body)) is not None:
        for name in ("decentre_mm", "tilt_deg"):
            given = [
                getattr(own, name)
                for each in members
                if (own := tolerances.element_tolerances.get(each.element_id)) is not None
                and getattr(own, name) is not None
            ]
            if given:  # an older file may have one for each element
                values[name], basis[name] = max(given), OWN_BASIS
        behind = lens_tolerances(state, indices[-1])
        values["gap_mm"], basis["gap_mm"] = behind.gap_mm, behind.basis["gap_mm"]
    return LensTolerances(**values, basis=basis)


def _mounting_basis(tolerances: ToleranceSet, name: str) -> str:
    """The basis of a mounting tolerance: that of the mount with this value, whatever the other
    two are (a cage has Thorlabs' decentre and tilt with a wider gap), else the user's own."""
    value = getattr(tolerances, name)
    for preset in MOUNT_PRESETS.values():
        if math.isclose(value, getattr(preset, name)):
            return preset.basis(name)
    return MOUNTING_BASIS


def source_name(state: OpticalState) -> str:
    """What the source of the design's light is called in a tolerance analysis: "Object" for
    object points, else "Input beam"."""
    return "Object" if state.has_finite_object else "Input beam"


def source_tolerances(state: OpticalState) -> LensTolerances:
    """The tolerances of the placing of the source (#254), with the basis of each: decentre,
    tilt and its distance to the first lens (as ``gap_mm``, the gap behind it). One that means
    nothing for the design is 0, with the reason as its basis: all of them while beams fill the
    stop (a scene at infinity, aimed through the stop: it has no place to be off), the tilt of
    an object (left out: every object point is on the one source plane), and the distance while the
    source plane is on the first lens. Focal length, thickness and wedge are always 0."""
    tolerances = state.tolerances
    values = {name: 0.0 for name in TOLERANCE_NAMES}
    basis = {name: NOT_A_LENS_BASIS for name in TOLERANCE_NAMES}
    for name, setting in SOURCE_TOLERANCE_OF.items():
        value = getattr(tolerances, setting)
        values[name] = value
        basis[name] = SOURCE_BASIS[name] if value == SOURCE_DEFAULTS[name] else SOURCE_OWN_BASIS
    is_beam = isinstance(state.fields[0], BeamField) if state.fields else True
    if is_beam and state.fields_fill_stop:
        for name in SOURCE_TOLERANCE_OF:
            values[name], basis[name] = 0.0, STOP_FILLED_BASIS
    if not is_beam:
        values["tilt_deg"], basis["tilt_deg"] = 0.0, OBJECT_TILT_BASIS
    if state.focusing_elements and state.first_lens_z() - state.source_z <= 0.0:
        values["gap_mm"], basis["gap_mm"] = 0.0, SOURCE_ON_LENS_BASIS
    return LensTolerances(**values, basis=basis)


def mirror_tolerances(state: OpticalState, element_index: int) -> LensTolerances:
    """The tolerances of one mirror (#613), flat, scanning, curved or off-axis: its own where set,
    else the lenses' decentre and gap, the design's ``mirror_coarse_tilt_deg`` for its tilt and its turn
    about the axis (``has_fine_alignment``: what fine alignment leaves), and a typical ±1 % of
    a curved one's focal length. No vendor states how well a mirror is placed, so each basis says it
    is assumed.

    One that means nothing for the mirror is 0, with the reason as its basis: a flat one's focal
    length, and the turn of one square to the axis. A fold mirror met again on the way back of a
    return pass (#588) has none of its own but the gap behind the last return element. The mirror
    that sends the light back is ``return_mirror_tolerances``.

    Raises
    ------
    ValueError
        If the element is not a mirror.
    """
    mirror = state.elements[element_index]
    if not isinstance(mirror, PlacedMirror):
        raise ValueError(f"Element {element_index} ({mirror.name}) is not a mirror")
    tolerances = state.tolerances
    own = tolerances.element_tolerances.get(mirror.element_id, ElementTolerances())
    turns = mirror.incidence_deg != 0.0 or mirror.is_off_axis or mirror.is_tilted
    defaults = {
        name: (getattr(tolerances, name), MIRROR_MOUNT_BASIS) for name in MOUNTING_TOLERANCE_NAMES
    } | {
        "tilt_deg": (tolerances.mirror_coarse_tilt_deg, MIRROR_ANGLE_BASIS),
        "turn_deg": (tolerances.mirror_coarse_tilt_deg, MIRROR_ANGLE_BASIS),
        "focal_length_percent": (TYPICAL_MIRROR_FOCAL_LENGTH_PERCENT, MIRROR_FOCAL_LENGTH_BASIS),
    }
    left_out = {"centre_thickness_mm": NOT_A_LENS_BASIS, "wedge_deg": NOT_A_LENS_BASIS}
    if not mirror.is_curved:
        left_out["focal_length_percent"] = FLAT_MIRROR_BASIS
    if not turns:
        left_out["turn_deg"] = SQUARE_MIRROR_BASIS
    if element_index == len(state.elements) - 1:
        left_out["gap_mm"] = IMAGE_GAP_BASIS
    places = layout(state)
    if places is not None and places.is_return(element_index):
        left_out |= {
            name: MIRROR_MET_AGAIN_BASIS
            for name in TOLERANCE_NAMES
            if name != "gap_mm" or element_index != places.last
        }
    values, basis = {}, {}
    for name in TOLERANCE_NAMES:
        own_value = getattr(own, name)
        if name in left_out:
            values[name], basis[name] = 0.0, left_out[name]
        elif own_value is not None:
            values[name], basis[name] = own_value, MIRROR_OWN_BASIS
        else:
            values[name], basis[name] = defaults[name]
    return LensTolerances(**values, basis=basis)


def has_aligned_mirrors(state: OpticalState) -> bool:
    """True if a mirror's angles come from how it is aligned (``mirror_tolerances``), so that the two
    angles of the set apply: not if the only mirror is the one that sends the light back."""
    places = layout(state)
    return any(
        isinstance(element, PlacedMirror)
        and not (places is not None and index == places.mirror)
        and mirror_tolerances(state, index).basis["tilt_deg"] != MIRROR_MET_AGAIN_BASIS
        for index, element in enumerate(state.elements)
    )


def has_fine_alignment(state: OpticalState, element_index: int, error: str) -> bool:
    """True if an error is an angle of a mirror that fine alignment makes smaller
    (``ToleranceSet.mirror_fine_tilt_deg``, #642): not one with a tolerance of the mirror's own, nor of the
    mirror that sends the light back."""
    tolerances = state.tolerances
    if error not in ("tilt_x_deg", "tilt_y_deg", "turn_deg") or element_index < 0:
        return False
    if not tolerances.mirror_fine_tilt_deg < tolerances.mirror_coarse_tilt_deg:
        return False
    element, places = state.elements[element_index], layout(state)
    if not isinstance(element, PlacedMirror) or (
        places is not None and element_index == places.mirror
    ):
        return False
    own = tolerances.element_tolerances.get(element.element_id, ElementTolerances())
    return (own.turn_deg if error == "turn_deg" else own.tilt_deg) is None


def return_mirror_tolerances(state: OpticalState) -> LensTolerances | None:
    """The tolerances of the mirror that sends the light back (#588): its tilt, with its basis,
    and 0 for every other; None for a design without a return pass. The gap behind it is the one
    in front of it, met again."""
    if layout(state) is None:
        return None
    tilt_deg = state.tolerances.return_mirror_tilt_deg
    is_default = math.isclose(tilt_deg, DEFAULT_RETURN_MIRROR_TILT_DEG)
    values = {name: 0.0 for name in TOLERANCE_NAMES} | {"tilt_deg": tilt_deg}
    basis = {name: NOT_A_LENS_BASIS for name in TOLERANCE_NAMES}
    basis["tilt_deg"] = RETURN_MIRROR_BASIS if is_default else RETURN_MIRROR_OWN_BASIS
    return LensTolerances(**values, basis=basis)


def set_tolerances(
    state: OpticalState,
    decentre_mm: float | None = None,
    tilt_deg: float | None = None,
    gap_mm: float | None = None,
    compensator_gaps: list[int] | None = None,
    auto_pick_gap: bool | None = None,
    included_tolerances: list[str] | None = None,
    monte_carlo_builds: int | None = None,
    seed: int | None = None,
    wavelengths_nm: list[float] | None = None,
    strehl_drop: float | None = None,
    source_decentre_mm: float | None = None,
    source_tilt_deg: float | None = None,
    source_gap_mm: float | None = None,
    mount: str | None = None,
    return_mirror_tilt_deg: float | None = None,
    objective_decentre_mm: float | None = None,
    assemblies_as_one: bool | None = None,
    mirror_coarse_tilt_deg: float | None = None,
    mirror_fine_tilt_deg: float | None = None,
) -> None:
    """Change the design's tolerance set; each value left as None stays as it is.

    Parameters
    ----------
    decentre_mm, tilt_deg, gap_mm : float, optional
        The mounting tolerances of every lens without its own (± each, >= 0); decentre and gap
        are the mirrors' too.
    mirror_coarse_tilt_deg, mirror_fine_tilt_deg : float, optional
        How far the angles of every mirror without its own are left off, after coarse alignment
        only and after fine alignment (± each, >= 0). The results are given for both.
    compensator_gaps : list of int, optional
        Element indices: the gap behind each is shimmed at assembly. [] for none (then the
        image plane alone is refocused, unless ``auto_pick_gap``). A gap behind the last
        element is the image plane's, always refocused, so it cannot be one.
    auto_pick_gap : bool, optional
        Pick the gap that best takes up focal-length errors when none is chosen.
    included_tolerances : list of str, optional
        Which kinds of tolerance to draw errors from (``INCLUDED_NAMES``: those of
        ``TOLERANCE_NAMES`` and "source", for its placing).
    monte_carlo_builds : int, optional
        How many builds to simulate (0 for none, to MAX_MONTE_CARLO_BUILDS).
    seed : int, optional
        Of the random numbers.
    wavelengths_nm : list of float, optional
        The criterion's wavelengths; [] for that of the field the field grid is made from.
    strehl_drop : float, optional
        The loss of Strehl ratio each error may cause in the holder spec (0 to 1).
    source_decentre_mm, source_tilt_deg, source_gap_mm : float, optional
        The placing of the source (± each, >= 0): across the axis, turned, and its distance to
        the first lens (``source_tolerances``).
    mount : str, optional
        A kind of mount (a key of ``mount_presets.MOUNT_PRESETS``): sets decentre, tilt and gap
        to its values, but for any of them given too.
    objective_decentre_mm : float, optional
        How far an objective may be off the axis, in place of ``decentre_mm``.
    assemblies_as_one : bool, optional
        Move every assembly of lenses as one body, its lenses off by less against each other.
    return_mirror_tilt_deg : float, optional
        The tilt of the mirror that sends the light back (±, >= 0; ``return_mirror_tolerances``).

    Raises
    ------
    ValueError
        For a value out of range or an unknown mount; nothing is changed then.
    """
    tolerances = replace(state.tolerances)
    if mount is not None:
        preset = mount_preset(mount)
        for name in MOUNTING_TOLERANCE_NAMES:
            setattr(tolerances, name, getattr(preset, name))
    for name, value in (
        ("decentre_mm", decentre_mm),
        ("tilt_deg", tilt_deg),
        ("gap_mm", gap_mm),
        ("source_decentre_mm", source_decentre_mm),
        ("source_tilt_deg", source_tilt_deg),
        ("source_gap_mm", source_gap_mm),
        ("return_mirror_tilt_deg", return_mirror_tilt_deg),
        ("objective_decentre_mm", objective_decentre_mm),
        ("mirror_coarse_tilt_deg", mirror_coarse_tilt_deg),
        ("mirror_fine_tilt_deg", mirror_fine_tilt_deg),
    ):
        if value is not None:
            setattr(tolerances, name, _checked_tolerance(name, value))
    if tolerances.mirror_fine_tilt_deg > tolerances.mirror_coarse_tilt_deg:
        raise ValueError(
            "Fine alignment (mirror_fine_tilt_deg) cannot leave mirrors further off than coarse "
            "alignment (mirror_coarse_tilt_deg)"
        )
    if compensator_gaps is not None:
        tolerances.compensator_gaps = [
            state.elements[index].element_id for index in _checked_gaps(state, compensator_gaps)
        ]
    if assemblies_as_one is not None:
        tolerances.assemblies_as_one = bool(assemblies_as_one)
    if auto_pick_gap is not None:
        tolerances.auto_pick_gap = bool(auto_pick_gap)
    if included_tolerances is not None:
        unknown = [name for name in included_tolerances if name not in INCLUDED_NAMES]
        if unknown:
            raise ValueError(
                f"Unknown kinds of tolerance {unknown}: choose from {', '.join(INCLUDED_NAMES)}"
            )
        tolerances.included_tolerances = [n for n in INCLUDED_NAMES if n in included_tolerances]
    if monte_carlo_builds is not None:
        if not 0 <= int(monte_carlo_builds) <= MAX_MONTE_CARLO_BUILDS:
            raise ValueError(f"The number of builds must be from 0 to {MAX_MONTE_CARLO_BUILDS}")
        tolerances.monte_carlo_builds = int(monte_carlo_builds)
    if seed is not None:
        tolerances.seed = int(seed)
    if wavelengths_nm is not None:
        if any(not value > 0.0 for value in wavelengths_nm):
            raise ValueError("Every wavelength must be above 0 nm")
        tolerances.wavelengths_nm = [float(value) for value in wavelengths_nm]
    if strehl_drop is not None:
        if not 0.0 < strehl_drop < 1.0:
            raise ValueError("The loss of Strehl ratio must be above 0 and below 1")
        tolerances.strehl_drop = float(strehl_drop)
    state.tolerances = tolerances


def set_element_tolerances(
    state: OpticalState, element_index: int, reset: bool = False, **values: float | None
) -> None:
    """Give one lens or mirror its own tolerances (± each, ``TOLERANCE_NAMES`` as keywords); a value left
    out or None stays as it is. With ``reset`` its own values are cleared first, so it takes the
    defaults again for every one not given. The mirror that sends the light back has a tilt alone
    (``tilt_deg``), the design's ``return_mirror_tilt_deg``.

    Raises
    ------
    ValueError
        If the element is neither a lens nor a mirror, a mirror is given one it has no use for, a
        name is unknown or a value is negative, or a black box is given its own non-zero ``BLACK_BOX_FIXED`` tolerance.
    """
    unknown = [name for name in values if name not in TOLERANCE_NAMES]
    if unknown:
        raise ValueError(
            f"Unknown kinds of tolerance {unknown}: choose from {', '.join(TOLERANCE_NAMES)}"
        )
    places = layout(state)
    if places is not None and element_index == places.mirror:
        _set_return_mirror_tolerances(state, reset, values)
        return
    if 0 <= element_index < len(state.elements):
        element_index = part_index(state, element_index)  # one part met twice has one set
        element = state.elements[element_index]
        if isinstance(element, PlacedMirror):
            _check_mirror_tolerances(element, values)
            _set_own(state, element.element_id, reset, values)
            return
    lens = _lens(state, element_index)
    if (members := sealed_indices(state, element_index)) is not None:
        _set_own_of_sealed(state, members, reset, values)
        return
    if is_known_only_as_a_whole(lens):
        fixed = [name for name in BLACK_BOX_FIXED if values.get(name)]
        if fixed:
            what = (
                "is a black box, known only as fitted"
                if lens.is_black_box
                else "is one bought objective, whose lenses are aligned by its maker"
            )
            raise ValueError(
                f"{lens.name} {what}: its {', '.join(fixed)} cannot be toleranced, only how it is "
                "mounted"
            )
    if is_beam_splitter_cube(lens):
        others = [name for name, value in values.items() if name != "gap_mm" and value]
        if others:
            raise ValueError(
                f"{CUBE_BASIS[0].upper()}{CUBE_BASIS[1:]}: only the gap behind "
                f"it (gap_mm) has a tolerance, not {', '.join(others)}"
            )
    _set_own(state, lens.element_id, reset, values)


def _set_own_of_sealed(
    state: OpticalState, members: list[int], reset: bool, values: Mapping[str, float | None]
) -> None:
    """``set_element_tolerances`` of a part in one housing, asked of any of its elements: how it is
    mounted is kept with its first element, and the gap behind it with its last."""
    made = [
        name for name, value in values.items() if name not in MOUNTING_TOLERANCE_NAMES and value
    ]
    if made:
        raise ValueError(
            f"{part_name(state, members[0])} is one part in its housing: its {', '.join(made)} cannot "
            "be toleranced, only how it is mounted"
        )
    ids = [state.elements[index].element_id for index in members]
    mounted = {name: values.get(name) for name in ("decentre_mm", "tilt_deg")}
    for name, value in values.items():
        if value is not None:
            _checked_tolerance(name, value)  # before anything is changed
    if reset:
        for element_id in ids:
            _set_own(state, element_id, True, {})
    # One that an older file gives to each of its elements gives way to the part's
    own = dict(state.tolerances.element_tolerances)
    for element_id in ids[1:]:
        if element_id in own:
            kept = replace(
                own[element_id], **{n: None for n, v in mounted.items() if v is not None}
            )
            own.pop(element_id) if kept.is_empty else own.update({element_id: kept})
    state.tolerances = replace(state.tolerances, element_tolerances=own)
    _set_own(state, ids[0], False, mounted)
    _set_own(state, ids[-1], False, {"gap_mm": values.get("gap_mm")})


def _check_mirror_tolerances(mirror: PlacedMirror, values: Mapping[str, float | None]) -> None:
    """Refuse a mirror a tolerance it has no use for (ValueError)."""
    unused = ["centre_thickness_mm", "wedge_deg"]
    if not mirror.is_curved:
        unused.append("focal_length_percent")
    given = [name for name in unused if values.get(name)]
    if given:
        kind = "a curved mirror" if mirror.is_curved else "a flat mirror"
        raise ValueError(f"{mirror.name} is {kind}: it has no {', '.join(given)} to tolerance")


def _set_own(
    state: OpticalState, element_id: str, reset: bool, values: Mapping[str, float | None]
) -> None:
    """Put an element's own tolerances in the design's set (``set_element_tolerances``)."""
    own = dict(state.tolerances.element_tolerances)
    if reset:
        own.pop(element_id, None)
    current = own.get(element_id, ElementTolerances())
    changes = {
        name: _checked_tolerance(name, value) for name, value in values.items() if value is not None
    }
    updated = replace(current, **changes)
    if updated.is_empty:
        own.pop(element_id, None)
    else:
        own[element_id] = updated
    state.tolerances = replace(state.tolerances, element_tolerances=own)


def _set_return_mirror_tolerances(
    state: OpticalState, reset: bool, values: Mapping[str, float | None]
) -> None:
    """``set_element_tolerances`` of the mirror that sends the light back."""
    others = [name for name, value in values.items() if name != "tilt_deg" and value]
    if others:
        raise ValueError(
            "The mirror that sends the light back has a tolerance of its tilt (tilt_deg) alone, "
            f"not {', '.join(others)}"
        )
    tilt_deg = values.get("tilt_deg")
    if tilt_deg is None and reset:
        tilt_deg = DEFAULT_RETURN_MIRROR_TILT_DEG
    set_tolerances(state, return_mirror_tilt_deg=tilt_deg)


def with_tolerances(
    state: OpticalState,
    settings: Mapping[str, object] | None = None,
    element_settings: Mapping[int, Mapping[str, float | None]] | None = None,
) -> OpticalState:
    """A copy of the design with its tolerance set changed, for a run with other inputs; the
    design itself (and its saved set) is not changed.

    Parameters
    ----------
    state : OpticalState
        The design.
    settings : mapping, optional
        Keyword arguments of ``set_tolerances``.
    element_settings : mapping of int to mapping, optional
        By element index, keyword arguments of ``set_element_tolerances`` (``reset`` too).

    Raises
    ------
    ValueError
        As ``set_tolerances`` and ``set_element_tolerances`` do.
    """
    changed = copy.copy(state)  # the set is replaced, never changed in place, so this will do
    if settings:
        set_tolerances(changed, **settings)  # type: ignore[arg-type]
    for index, values in (element_settings or {}).items():
        values = dict(values)
        reset = bool(values.pop("reset", False))
        set_element_tolerances(changed, int(index), reset, **values)
    return changed


def compensator_gap_indices(state: OpticalState) -> list[int]:
    """The element indices of the gaps chosen as compensators that are still on the bench, and
    not the last (whose gap, to the image plane, is always refocused)."""
    return [
        index
        for index, element in enumerate(state.elements[:-1])
        if element.element_id in state.tolerances.compensator_gaps
    ]


def tolerance_set_summary(state: OpticalState) -> dict:
    """The whole tolerance set in plain numbers, every lens's tolerances resolved, for scripts
    and agents (and the report's assumptions)."""
    tolerances = state.tolerances
    mount = matching_mount(tolerances.decentre_mm, tolerances.tilt_deg, tolerances.gap_mm)
    places, mirror = layout(state), return_mirror_tolerances(state)
    return_mirror = {}  # only a design with a return pass has one
    if places is not None and mirror is not None:
        name = state.elements[places.mirror].name
        return_mirror = {
            "return_mirror": {"element": places.mirror, "name": name, **mirror.to_dict()}
        }
    return {
        "mount": None if mount is None else mount.key,
        "decentre_mm": tolerances.decentre_mm,
        "tilt_deg": tolerances.tilt_deg,
        "gap_mm": tolerances.gap_mm,
        "mirror_coarse_tilt_deg": tolerances.mirror_coarse_tilt_deg,
        "mirror_fine_tilt_deg": tolerances.mirror_fine_tilt_deg,
        "compensator_gaps": compensator_gap_indices(state),
        "auto_pick_gap": tolerances.auto_pick_gap,
        "included_tolerances": list(tolerances.included_tolerances),
        "monte_carlo_builds": tolerances.monte_carlo_builds,
        "seed": tolerances.seed,
        "wavelengths_nm": list(tolerances.wavelengths_nm),
        "strehl_drop": tolerances.strehl_drop,
        "source": {
            "element": SOURCE_INDEX,
            "name": source_name(state),
            **source_tolerances(state).to_dict(),
        },
        **return_mirror,
        "assemblies_as_one": tolerances.assemblies_as_one,
        "assemblies": [
            {
                "element": index,
                "name": assembly_errors.body_name(state, index),
                "elements": members,
                "is_one_part": index in assembly_errors.sealed_bodies(state),
                **body_tolerances(state, index).to_dict(),
            }
            for index, members in assembly_errors.bodies_toleranced(state).items()
        ],
        "lenses": [
            {"element": index, "name": element.name, **lens_tolerances(state, index).to_dict()}
            for index, element in enumerate(state.elements)
            if isinstance(element, PlacedLens)
            and part_index(state, index) == index
            and sealed_indices(state, index) is None  # one of ``assemblies``
        ],
        "mirrors": [
            {"element": index, "name": element.name, **mirror_tolerances(state, index).to_dict()}
            for index, element in enumerate(state.elements)
            if isinstance(element, PlacedMirror)
            and part_index(state, index) == index
            and (places is None or index != places.mirror)
        ],
    }


def _lens(state: OpticalState, element_index: int) -> PlacedLens:
    """The lens at an index; ValueError for no element or one that is not a lens."""
    if not 0 <= element_index < len(state.elements):
        raise ValueError(f"There is no element {element_index}")
    element = state.elements[element_index]
    if not isinstance(element, PlacedLens):
        raise ValueError(
            f"Element {element_index} ({element.name}) is not a lens: it has no tolerances"
        )
    return element


def _checked_tolerance(name: str, value: float) -> float:
    """A tolerance as a float; ValueError if it is negative or not a number."""
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"The tolerance {name} must be a number of at least 0, not {value!r}")
    return number


def _checked_gaps(state: OpticalState, indices: list[int]) -> list[int]:
    """The element indices of compensator gaps; ValueError for one that is not a gap."""
    checked = []
    for index in indices:
        if not 0 <= index < len(state.elements):
            raise ValueError(f"There is no element {index}")
        if index == len(state.elements) - 1:
            raise ValueError(
                "The gap behind the last element is the image plane's, which is always refocused"
            )
        places = layout(state)
        checked.append(int(index) if places is None else places.first_pass_gap(int(index)))
    return sorted(set(checked))
