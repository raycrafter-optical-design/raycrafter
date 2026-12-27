"""The design's tissue phantom and emitter: setting them, and their form in a project file.

A design may hold a scattering tissue phantom (``OpticalState.tissue_phantom``) and the
emitter in it (``OpticalState.emitter``), for the tissue-phantom analyses
(``scattered_collection``, ``scattered_rays_at``, ``ray_export``; 2p_tissue_phantom WP2).
Neither changes the sequential optics: every other analysis ignores them, and a ZMX file
leaves them out (``zmx_left_out``).

Where the tissue is: its top is the source plane, or the front of a coverslip window on it
(``scattered_collection.tissue_top``). With a coverslip the source gap holds the tissue, so
setting a phantom fills it with the phantom's medium (``phantom_medium``). With none (a phantom
without a coverslip) the source gap is what is above the tissue, the immersion or air for a
dry objective, and the light leaves the tissue straight into it; setting a phantom leaves it as
it is, or puts back the medium it replaced if a coverslip has been taken away since.

The emitter left unset (None) is ``default_emitter``: a disc of 500 um radius, 5 um thick,
100 um deep. With a phantom the emitter is the design's light: the fields are its unscattered
rays, from its middle on the axis and at its edge, filling the objective (``follow_emitter``,
``emitter_points``), and nothing else sets them.

It has no Qt code.
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import fields as dataclass_fields
from dataclasses import replace
from typing import Any

from raycrafter.core import fields, light_guide, media, scanners
from raycrafter.core.emitter_points import (
    NA_DECIMALS,
    emitter_points,
    on_source_plane,
    unscattered_rays_text,
)
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.materials import material_label
from raycrafter.core.scattered_collection import (
    coverslip_element,
    has_coverslip,
    phantom_medium,
    phantom_unavailable_reason,
)
from raycrafter.core.state import AnyField, ObjectPoint, OpticalState, PlacedLens
from raycrafter.core.tissue_scattering import (
    NON_SCATTERING,
    UM_PER_MM,
    ZINTER_2011_LS50,
    ZINTER_2011_LS75,
    ZINTER_2011_LS100,
    Emitter,
    TissuePhantom,
    scaled_to_wavelength,
)

# The phantoms offered by name (as ``set_tissue_phantom``'s ``preset``).
PRESETS: dict[str, TissuePhantom] = {
    "ZINTER_2011_LS50": ZINTER_2011_LS50,
    "ZINTER_2011_LS75": ZINTER_2011_LS75,
    "ZINTER_2011_LS100": ZINTER_2011_LS100,
    "NON_SCATTERING": NON_SCATTERING,
}
CUSTOM_NAME = "Custom phantom"
DEFAULT_EMITTER_THICKNESS_UM = 5.0
DEFAULT_EMITTER_RADIUS_UM = 500.0
DEFAULT_EMITTER_DEPTH_UM = 100.0
SUMMARY_NAME_CHARS = 20  # of the phantom's name in the status bar, which must fit 1150 px

PHANTOM_KEYS = [each.name for each in dataclass_fields(TissuePhantom)]
EMITTER_KEYS = [each.name for each in dataclass_fields(Emitter)]
# Lengths that may be infinite; JSON has no infinity, so a file holds null for it.
_INFINITE_KEYS = ("scattering_length_um", "absorption_length_um")


# ---------------------------------------------------------------- the phantom


def preset_phantom(preset: str) -> TissuePhantom:
    """The preset phantom of this name (``PRESETS``, or a preset's own name; any case).

    Raises
    ------
    ValueError
        If there is none.
    """
    wanted = preset.strip().casefold()
    for name, phantom in PRESETS.items():
        if wanted in (name.casefold(), phantom.name.casefold()):
            return phantom
    raise ValueError(f"There is no preset phantom {preset!r}; there are {', '.join(PRESETS)}")


def preset_at_wavelength(preset: str, wavelength_nm: float) -> TissuePhantom:
    """The preset phantom with its scattering scaled from 520 nm to ``wavelength_nm``.

    The assumptions and the law are in ``tissue_scattering.scaled_to_wavelength``.

    Raises
    ------
    ValueError
        If there is no such preset, or the wavelength is outside 400 to 1300 nm.
    """
    return scaled_to_wavelength(preset_phantom(preset), wavelength_nm)


def preset_of(phantom: TissuePhantom) -> str | None:
    """The key in ``PRESETS`` of the preset this phantom is, as published or scaled to its own
    wavelength (``preset_at_wavelength``); None if a value has been changed from that."""
    for key in PRESETS:
        try:
            if preset_at_wavelength(key, phantom.wavelength_nm) == phantom:
                return key
        except ValueError:  # a wavelength the presets cannot be scaled to
            if PRESETS[key] == phantom:
                return key
    return None


def set_tissue_phantom(
    state: OpticalState,
    preset: str | None = None,
    *,
    name: str | None = None,
    scattering_length_um: float | None = None,
    anisotropy_g: float | None = None,
    refractive_index: float | None = None,
    absorption_length_um: float | None = None,
    wavelength_nm: float | None = None,
    fresnel: bool | None = None,
) -> list[str]:
    """Give the design a tissue phantom, or change its own; return warnings for the user.

    The phantom starts from ``preset`` if given, else from the design's phantom; with neither,
    ``scattering_length_um``, ``anisotropy_g`` and ``refractive_index`` must all be given.
    Each other value given replaces the one it started from (None keeps it). A changed preset
    is renamed ``CUSTOM_NAME`` unless ``name`` is given. A ``preset`` with ``wavelength_nm`` is
    scaled to that wavelength (``preset_at_wavelength``; the name says so); without a preset,
    ``wavelength_nm`` only changes the wavelength recorded. With a coverslip on the source plane
    the source gap (the tissue) is filled with ``phantom_medium``. Without one the source gap
    is what is above the tissue and is kept, except that the tissue's medium put there under a
    coverslip since taken away is replaced by the medium it replaced (``_restore_source_gap``).

    The phantom is then the design's light, so its wavelength is the design's: every field
    takes it, as one wavelength (``fields.set_wavelengths``; Rob, 2026-12-09).

    Returns
    -------
    list of str
        What the user should know: the source gap's medium put back, or why the phantom cannot
        be used with this design as it is.

    Raises
    ------
    ValueError
        If the phantom is incomplete or its values are out of range, the medium cannot fill
        the source gap (``media.set_gap_medium``), or a black box or medium has no data at its
        wavelength. Nothing is changed then.
    """
    scanners.check_light_may_change(state)  # a scanner needs beams (#487)
    scaled = False
    if preset is not None and wavelength_nm is not None:
        scaled = True
        start = preset_at_wavelength(preset, wavelength_nm)
    elif preset is not None:
        start = preset_phantom(preset)
    elif state.tissue_phantom is not None:
        start = state.tissue_phantom
    else:
        if None in (scattering_length_um, anisotropy_g, refractive_index):
            raise ValueError(
                "Give a preset phantom, or scattering_length_um, anisotropy_g and "
                f"refractive_index for a custom one; the presets are {', '.join(PRESETS)}"
            )
        start = replace(NON_SCATTERING, name=CUSTOM_NAME)
    changes: dict[str, Any] = {
        key: value
        for key, value in (
            ("scattering_length_um", scattering_length_um),
            ("anisotropy_g", anisotropy_g),
            ("refractive_index", refractive_index),
            ("absorption_length_um", absorption_length_um),
            ("wavelength_nm", wavelength_nm),
            ("fresnel", fresnel),
        )
        if value is not None
    }
    if wavelength_nm is not None and not wavelength_nm > 0:
        raise ValueError("wavelength_nm must be positive")
    changed = any(getattr(start, key) != value for key, value in changes.items())
    if name is not None:
        changes["name"] = name
    elif changed and (scaled or start.name in {phantom.name for phantom in PRESETS.values()}):
        changes["name"] = CUSTOM_NAME
    phantom = replace(start, **changes)  # TissuePhantom checks its values
    _check_emitter_fits(phantom, state.emitter)
    # The fields take the phantom's wavelength first: it may be refused, and then nothing changes.
    old_fields, old_selected = state.fields, state.selected_field_index
    fields.set_wavelengths(state, [phantom.wavelength_nm])
    if has_coverslip(state):
        before = state.source_medium
        try:
            media.set_gap_medium(state, SOURCE_GAP_INDEX, phantom_medium(phantom))
        except ValueError:
            state.fields, state.selected_field_index = old_fields, old_selected
            raise
        if state.source_medium_before_phantom is None and before != state.source_medium:
            state.source_medium_before_phantom = before  # for clear_tissue_phantom
        state.source_gap_tissue = state.source_medium  # the gap is the tissue while it holds this
        restored = ""
    else:
        # A medium the user chose since is no news here: only a medium put back is said
        restored = _restore_source_gap(state, say_kept=False)
    if state.tissue_phantom is None:
        light_guide.clear_light_guide(state)  # the emitter is the light now
        fields.set_finite_object(state, True)
        state.fields_before_phantom = tuple(copy.deepcopy(state.fields))
    state.tissue_phantom = phantom
    follow_emitter(state)
    return ([restored] if restored else []) + phantom_warnings(state)


def clear_tissue_phantom(state: OpticalState) -> str:
    """Take the phantom and the emitter off the design, and put back the source gap's medium
    if ``set_tissue_phantom`` filled it with the tissue and it still holds it. Returns what
    became of that medium, in words ("" if the phantom never changed it)."""
    note = _restore_source_gap(state)
    state.tissue_phantom = None
    state.emitter = None
    if state.fields_before_phantom:  # the user's own points come back (this session only)
        state.fields = list(state.fields_before_phantom)
        state.fields_before_phantom = ()
        state.selected_field_index = min(state.selected_field_index, len(state.fields) - 1)
    state.fields = [
        on_source_plane(light)
        if isinstance(light, ObjectPoint) and light.in_tissue is not None
        else light
        for light in state.fields
    ]
    state.source_gap_tissue = None  # no phantom, no tissue: whatever is left is a medium
    return note


def _restore_source_gap(state: OpticalState, *, say_kept: bool = True) -> str:
    """Put back the source gap's medium that ``set_tissue_phantom`` replaced with the tissue
    (under a coverslip), if the gap still holds the tissue; forget it either way. Returns what
    became of it, in words ("" if there was none to put back, or, with ``say_kept`` False,
    if the gap holds a medium chosen since)."""
    phantom, before = state.tissue_phantom, state.source_medium_before_phantom
    state.source_medium_before_phantom = None
    if state.source_gap_tissue is not None and state.source_medium != state.source_gap_tissue:
        state.source_gap_tissue = None  # changed by hand since: no longer the tissue
    if before is None:
        return ""
    if phantom is None or state.source_medium != phantom_medium(phantom):
        if not say_kept:
            return ""
        return "The source gap's medium was changed after the phantom was set, so it is kept"
    try:
        media.set_gap_medium(state, SOURCE_GAP_INDEX, before)
    except ValueError as error:
        return f"The source gap keeps the tissue's medium: {before} cannot fill it again ({error})"
    state.source_gap_tissue = None
    return f"The source gap holds {material_label(before)} again, as before the phantom"


def phantom_warnings(state: OpticalState) -> list[str]:
    """What the user should know about the design's phantom (empty with none)."""
    phantom = state.tissue_phantom
    if phantom is None:
        return []
    warnings = []
    reason = phantom_unavailable_reason(state, phantom)
    if reason:
        warnings.append(f"The phantom's light cannot be followed through this design yet: {reason}")
    return warnings


def phantom_summary(state: OpticalState) -> str:
    """One short line naming the design's phantom, e.g. "Tissue phantom: Zinter 2011 l_s 100";
    "" with none."""
    phantom = state.tissue_phantom
    if phantom is None:
        return ""
    name = (
        phantom.name
        if len(phantom.name) <= SUMMARY_NAME_CHARS
        else (phantom.name[: SUMMARY_NAME_CHARS - 1] + "…")
    )
    return f"Tissue phantom: {name}"


def phantom_details(state: OpticalState) -> list[str]:
    """The design's phantom and emitter in words, then its warnings (empty with none)."""
    phantom = state.tissue_phantom
    if phantom is None:
        return []
    emitter = emitter_in_use(state)

    def length(value_um: float) -> str:
        return "none" if math.isinf(value_um) else f"{value_um:g} µm"

    shape = (
        f"a disc of radius {emitter.radius_um:g} µm"
        if emitter.shape == "disc"
        else f"a box {emitter.size_x_um:g} x {emitter.size_y_um:g} µm"
    )
    default = " (the default: as wide as the object field)" if state.emitter is None else ""
    lines = [
        f"{phantom.name}: scattering length {length(phantom.scattering_length_um)}, g "
        f"{phantom.anisotropy_g:g}, n {phantom.refractive_index:g}, absorption length "
        f"{length(phantom.absorption_length_um)}, at {phantom.wavelength_nm:g} nm; "
        + ("Fresnel reflection" if phantom.fresnel else "only total internal reflection")
        + " above the tissue",
        f"Emitter: {shape}, {emitter.thickness_um:g} µm thick, {emitter.depth_um:g} µm deep"
        + default,
        "The emitter's photons, sent in every direction and scattered, are followed only by the "
        "tissue-phantom analyses (scripts and agents: get_scattered_collection)",
        unscattered_rays_text(state) + ": the spot, PSF and other plots are of these",
    ]
    return [*lines[:2], tissue_top_summary(state), *lines[2:], *phantom_warnings(state)]


def tissue_top_properties(state: OpticalState) -> dict[str, Any] | None:
    """Where the design puts the tissue's top (None with no phantom): ``z_mm`` on the bench,
    ``coverslip`` (its name, None for none) and ``medium``, what the light leaves the tissue
    into: the coverslip's glass, or with none the source gap's medium."""
    if state.tissue_phantom is None:
        return None
    index = coverslip_element(state)
    if index is None:
        return {"z_mm": state.source_z, "coverslip": None, "medium": state.medium_at_source()}
    coverslip = state.elements[index]
    material = (
        coverslip.window.material
        if isinstance(coverslip, PlacedLens) and coverslip.window is not None
        else ""
    )  # a coverslip is always a window
    return {"z_mm": coverslip.z, "coverslip": coverslip.name, "medium": material}


def tissue_top_summary(state: OpticalState) -> str:
    """``tissue_top_properties`` in words ("" with no phantom)."""
    top = tissue_top_properties(state)
    if top is None:
        return ""
    if top["coverslip"]:
        return f"Tissue top: the front of {top['coverslip']}, the coverslip on the source plane"
    above = material_label(top["medium"])
    return f"Tissue top: the source plane, no coverslip; the light leaves the tissue into {above}"


# ---------------------------------------------------------------- the emitter


def follow_emitter(state: OpticalState) -> None:
    """With a phantom, make the fields the emitter's unscattered rays (``emitter_points``): from
    its middle on the axis and at its edge, filling the objective. Called after every edit
    (``model_guards``), so they follow the objective too; nothing else sets them
    (``fields.check_no_phantom``). The points keep their own colours."""
    phantom = state.tissue_phantom
    if phantom is None:
        return
    colours = [light.colour for light in state.fields]
    points = emitter_points(state, phantom, emitter_in_use(state))
    state.fields = [
        replace(point, colour=colour)
        for point, colour in itertools.zip_longest(points, colours[: len(points)])
    ]
    state.selected_field_index = min(state.selected_field_index, len(state.fields) - 1)


def settle_opened_phantom(state: OpticalState) -> str:
    """Make a design just read from a file follow its emitter, and say what that changed ("" if
    nothing).

    A file of 0.1.8 or earlier may hold a phantom with no emitter of its own. That meant a disc
    as wide as the object field, 1 um thick, at the tissue's top, which the design keeps, so
    that its phantom gives the results it did. (A file of a newer version always holds the
    emitter's values.) Its fields are then the emitter's (``follow_emitter``), which says so if
    they were not (up to 0.1.8 object points of the user's; later, points at the tissue's top with
    an NA of 0.1), and a light guide goes.
    """
    phantom = state.tissue_phantom
    if phantom is None:
        return ""
    if state.emitter is None:
        radius_mm = max(
            (
                math.hypot(light.height_x_mm, light.height_y_mm)
                for light in state.fields
                if isinstance(light, ObjectPoint)
            ),
            default=0.0,
        )
        state.emitter = Emitter("disc", radius_um=max(1.0, radius_mm * UM_PER_MM), thickness_um=1.0)
    elif state.emitter == default_emitter():
        state.emitter = None  # it was the default when it was saved
    light_guide.clear_light_guide(state)
    before = state.fields
    follow_emitter(state)
    if _same_points(before, state.fields):
        return ""
    state.fields_before_phantom = tuple(before)
    return (
        "its unscattered rays now start inside the tissue, from the middle and the edge of the "
        "phantom's emitter, and fill the objective, in place of the fields in the file: spots and "
        "other plots differ, the phantom's own results do not"
    )


def _same_points(before: list[AnyField], after: list[AnyField]) -> bool:
    """Whether two lists of fields are the same object points: in the same places, with the same
    wavelengths and NAs. (A traced NA may differ in its last decimal on another machine.)"""

    def drawn(lights: list[AnyField]) -> list[tuple[float, ...]]:
        return [
            (
                light.height_x_mm,
                light.height_y_mm,
                light.wavelength_nm,
                light.numerical_aperture,
            )
            for light in lights
            if isinstance(light, ObjectPoint)
        ]

    first, second = drawn(before), drawn(after)
    if not len(first) == len(before) == len(second) == len(after):
        return False
    return all(
        math.isclose(one, other, abs_tol=2.0 * 10**-NA_DECIMALS)
        for ones, others in zip(first, second, strict=True)
        for one, other in zip(ones, others, strict=True)
    )


def default_emitter() -> Emitter:
    """The emitter of a design that sets none: a disc of ``DEFAULT_EMITTER_RADIUS_UM``,
    ``DEFAULT_EMITTER_THICKNESS_UM`` thick, ``DEFAULT_EMITTER_DEPTH_UM`` deep."""
    return Emitter(
        "disc",
        radius_um=DEFAULT_EMITTER_RADIUS_UM,
        thickness_um=DEFAULT_EMITTER_THICKNESS_UM,
        depth_um=DEFAULT_EMITTER_DEPTH_UM,
    )


def emitter_in_use(state: OpticalState) -> Emitter:
    """The design's emitter, or ``default_emitter`` if it sets none."""
    return default_emitter() if state.emitter is None else state.emitter


def design_phantom(state: OpticalState) -> tuple[TissuePhantom, Emitter]:
    """The design's phantom and the emitter in use, for the tissue-phantom analyses.

    Raises
    ------
    ValueError
        If the design has no phantom.
    """
    if state.tissue_phantom is None:
        raise ValueError("The design has no tissue phantom: give it one first (set_tissue_phantom)")
    return state.tissue_phantom, emitter_in_use(state)


def set_emitter(
    state: OpticalState,
    shape: str | None = None,
    *,
    size_x_um: float | None = None,
    size_y_um: float | None = None,
    radius_um: float | None = None,
    thickness_um: float | None = None,
    depth_um: float | None = None,
) -> Emitter:
    """Set the design's emitter, starting from the one in use (``emitter_in_use``); each
    value given replaces its own (None keeps it). Returns the new emitter.

    Raises
    ------
    ValueError
        If a value is out of range, or the emitter would not fit in the phantom's box.
        Nothing is changed then.
    """
    changes: dict[str, Any] = {
        key: value
        for key, value in (
            ("shape", shape),
            ("size_x_um", size_x_um),
            ("size_y_um", size_y_um),
            ("radius_um", radius_um),
            ("thickness_um", thickness_um),
            ("depth_um", depth_um),
        )
        if value is not None
    }
    emitter = replace(emitter_in_use(state), **changes)  # Emitter checks its values
    _check_emitter_fits(state.tissue_phantom, emitter)
    state.emitter = emitter
    follow_emitter(state)
    return emitter


def _check_emitter_fits(phantom: TissuePhantom | None, emitter: Emitter | None) -> None:
    """Refuse an emitter that reaches out of the phantom's box."""
    if phantom is None or emitter is None:
        return
    half_x_mm, half_y_mm = emitter.lateral_half_extent_mm()
    box_x_mm, box_y_mm, box_z_mm = phantom.box_mm
    if (
        half_x_mm > box_x_mm / 2
        or half_y_mm > box_y_mm / 2
        or emitter.lowest_depth_um() > box_z_mm * UM_PER_MM
    ):
        raise ValueError(
            f"The emitter does not fit in the phantom's box ({box_x_mm:g} x {box_y_mm:g} x "
            f"{box_z_mm:g} mm)"
        )


# ---------------------------------------------------------------- project files


def phantom_to_file(phantom: TissuePhantom | None) -> dict | None:
    """The phantom as a project file holds it (None for none; an infinite length is null)."""
    if phantom is None:
        return None
    data = {key: getattr(phantom, key) for key in PHANTOM_KEYS}
    for key in _INFINITE_KEYS:
        if math.isinf(data[key]):
            data[key] = None
    data["box_mm"] = list(phantom.box_mm)
    return data


def phantom_from_file(data: object) -> TissuePhantom | None:
    """Rebuild the phantom from ``phantom_to_file`` output.

    Raises
    ------
    ValueError
        If ``data`` is malformed or its values are out of range.
    """
    if data is None:
        return None
    values = _checked_object(data, PHANTOM_KEYS)
    if not isinstance(values["name"], str):
        raise ValueError(f"name should be text, not {values['name']!r}")
    if not isinstance(values["fresnel"], bool):
        raise ValueError(f"fresnel should be true or false, not {values['fresnel']!r}")
    for key in _INFINITE_KEYS:
        values[key] = math.inf if values[key] is None else _number(values[key], key)
    for key in ("anisotropy_g", "refractive_index", "wavelength_nm"):
        values[key] = _number(values[key], key)
    box = values["box_mm"]
    if not isinstance(box, list) or len(box) != 3:
        raise ValueError(f"box_mm should be three numbers, not {box!r}")
    values["box_mm"] = tuple(_number(size, "box_mm") for size in box)
    return TissuePhantom(**values)


def emitter_to_file(state: OpticalState) -> dict | None:
    """The emitter as a project file holds it: with a phantom always its values, the default's
    too, as None means another emitter to earlier versions (``settle_opened_phantom``)."""
    if state.tissue_phantom is None and state.emitter is None:
        return None
    emitter = emitter_in_use(state)
    return {key: getattr(emitter, key) for key in EMITTER_KEYS}


def emitter_from_file(data: object) -> Emitter | None:
    """Rebuild the emitter from ``emitter_to_file`` output.

    Raises
    ------
    ValueError
        If ``data`` is malformed or its values are out of range.
    """
    if data is None:
        return None
    values = _checked_object(data, EMITTER_KEYS)
    if not isinstance(values["shape"], str):
        raise ValueError(f"shape should be text, not {values['shape']!r}")
    for key in EMITTER_KEYS[1:]:
        values[key] = _number(values[key], key)
    return Emitter(**values)


def _checked_object(data: object, keys: list[str]) -> dict:
    """``data`` as a dictionary with exactly these keys."""
    if not isinstance(data, dict):
        raise ValueError("it is not a JSON object")
    missing = [key for key in keys if key not in data]
    unknown = [key for key in data if key not in keys]
    if missing or unknown:
        problems = []
        if missing:
            problems.append("is missing " + ", ".join(missing))
        if unknown:
            problems.append("has unknown " + ", ".join(unknown))
        raise ValueError("it " + " and ".join(problems))
    return dict(data)


def _number(value: object, key: str) -> float:
    # bool is a subclass of int in Python, but true and false are not numbers in a project.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} should be a number, not {value!r}")
    return float(value)
