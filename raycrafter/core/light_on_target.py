"""How much of a beam's light lands on the detector, or on the image plane without one (#592).

One number that puts together what other modules give apart: of the light a beam source sends in,
the share that lands. It is the product of three, each loss counted in one of them only:

- **What arrives** (``LightOnTarget.arrives``): rays spread evenly over the beam and weighed by its
  profile (``beam_profile.ray_weights``) are traced to the image plane. Those count that no rim,
  aperture, obstruction or black box stops, that clear the housing of a named detector and that land
  on its active area at an angle it accepts, or inside the image plane's clear opening. ``lost`` says
  where the others end.
- **Glass and coatings** (``glass``): what the rays that arrive still carry, each along its own way
  (``ray_losses``); a black box takes what was measured of it (``transmission``). The losses of a
  microscope objective are left out as the window's footer and the report leave them out.
- **Polarisation** (``polarisation``): what wave plates, polarisers and beam splitter cubes leave.

The first two take a trace and do not depend on the third, so they are kept (``landing``): when a
wave plate is turned, only the polarisation is worked out again, with no ray traced, and the share is
right at every step.

**What it is of.** The light of the selected field as it is launched. A Gaussian beam is launched
within its width, so that what the width cuts off is not in it. A scanned beam is launched only where
it falls on the first scan mirror, so what misses that mirror is taken off here
(``scanners.launched_power_share``) and is in ``lost``. The laser's power
(``OpticalState.source_power_mw``), if it is given, is the power of that light.

Object points and a light guide have ``collection`` for this: they send light into more than the
lens takes in. It has no Qt code.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from raycrafter.core import scanners
from raycrafter.core.analysis import transmitted
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.beam_profile import has_gaussian_profile, ray_weights
from raycrafter.core.collection import (
    BESIDE_DETECTOR,
    DETECTOR_HOUSING,
    MISSED_IMAGE,
    OUTSIDE_DETECTOR_NA,
    OUTSIDE_IMAGE_OPENING,
    surface_owners,
)
from raycrafter.core.detector import contains, pupil_points, within_acceptance
from raycrafter.core.detector_parts import clears_housing
from raycrafter.core.face_reflection import ASSUMED
from raycrafter.core.image_surface import inside_image_aperture
from raycrafter.core.media import image_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.plot_geometry import detector_fraction_text, percent_text
from raycrafter.core.polarisation import (
    RANGE_SHOWN,
    SHARE_NAME,
    PolarisationResult,
    compute_polarisation,
    is_followed,
)
from raycrafter.core.ray_launch import launch_fields
from raycrafter.core.ray_losses import RayLosses, design_losses
from raycrafter.core.source_power import power_text
from raycrafter.core.state import OpticalState, PlacedLens, state_to_dict
from raycrafter.core.transmission import (
    compute_transmission,
    objective_to_leave_out,
    objectives_not_known,
)
from raycrafter.lenscatalog.catalog import LensCatalog

FAINT_EDGE = "the beam's faint edge, not traced"  # of a scanned Gaussian beam, about 1 %
RAYS = 2000  # over the beam: a share is good to about a quarter of a percent
KEPT_LANDINGS = 16
DETECTOR, IMAGE_PLANE = "the detector", "the image plane"


@dataclass(frozen=True)
class Landing:
    """What a trace says of the light that lands: all but its polarisation.

    Attributes
    ----------
    arrives : float
        Of the light sent in, the share whose rays land on the target.
    glass : float
        Of the light that arrives, the share the glass and coatings pass; NaN if it is not known.
    glass_limits : tuple of float
        The least and the most of it, by how coatings do at an angle.
    lost : tuple of (str, float)
        Where the other rays end and how much light they carry, the most first.
    glass_reason : str
        Why ``glass`` is not known, or "".
    """

    arrives: float
    glass: float
    glass_limits: tuple[float, float]
    lost: tuple[tuple[str, float], ...]
    glass_reason: str = ""


@dataclass(frozen=True)
class LightOnTarget:
    """The light of one field that lands on the target, and what took the rest.

    Attributes
    ----------
    field_index : int
    wavelength_nm : float
    target : str
        "the detector" or "the image plane".
    share : float
        Of the light sent in, what lands: ``arrives`` x ``glass`` x ``polarisation``. Without the
        glass if that is not known.
    share_range : tuple of float
        The least and the most it can be, by coatings that are not fully known.
    arrives, glass, polarisation : float
        The three shares. ``glass`` is NaN if it is not known, ``polarisation`` 1 where nothing in the
        design has to do with it.
    lost : tuple of (str, float)
        Where the rays that do not arrive end, as shares of the light sent in.
    power_mw : float or None
        What lands, if the power of the source is given.
    source_power_mw : float or None
    follows_polarisation : bool
        True if the design has polarised light, or a part that polarises it.
    notes : tuple of str
        What the number assumes.
    unavailable_reason : str
        Why there is no number, or "".
    """

    field_index: int
    wavelength_nm: float
    target: str
    share: float = math.nan
    share_range: tuple[float, float] = (math.nan, math.nan)
    arrives: float = math.nan
    glass: float = math.nan
    polarisation: float = 1.0
    lost: tuple[tuple[str, float], ...] = ()
    power_mw: float | None = None
    source_power_mw: float | None = None
    follows_polarisation: bool = False
    notes: tuple[str, ...] = ()
    unavailable_reason: str = ""


def unavailable_reason(state: OpticalState) -> str:
    """Why a design has no light on the target to work out, or ""."""
    if not state.fields:
        return "There is no light"
    if state.has_finite_object:
        return "For object points and a light guide, see the light delivered"
    return ""


def says_something(state: OpticalState) -> bool:
    """Whether a design of beams is worth giving the number: with a detector, or with polarised light or a
    power, for which the image plane does as the target."""
    return not unavailable_reason(state) and (
        state.detector is not None or is_followed(state) or state.source_power_mw is not None
    )


# ------------------------------------------------------------------------- the trace, kept


_kept: OrderedDict[tuple, Landing] = OrderedDict()
_kept_lock = threading.Lock()


def all_but_polarisation(state: OpticalState) -> tuple:
    """All that where the light goes, and what glass and coatings take of it, depend on. The turn of a
    wave plate, how a cube shares the light and the source's polarisation and power are not in it."""
    coatings = [
        repr(element.coating) for element in state.elements if isinstance(element, PlacedLens)
    ]
    return (
        repr(state_to_dict(state.optics_alone())),
        repr(state.detector),
        tuple(coatings),
        back_aperture_index(state),
        objective_to_leave_out(state),
    )


def kept_landing(state: OpticalState, field_index: int | None = None) -> Landing | None:
    """The design's landing if it has been worked out and nothing it depends on has changed since;
    None otherwise. It traces nothing."""
    index = state.selected_field_index if field_index is None else field_index
    with _kept_lock:
        return _kept.get((index, *all_but_polarisation(state)))


def landing(
    state: OpticalState, field_index: int | None = None, catalog: LensCatalog | None = None
) -> Landing:
    """What lands of a field's light, but for its polarisation: a trace of RAYS rays, or the kept
    result of the last one."""
    index = state.selected_field_index if field_index is None else field_index
    key = (index, *all_but_polarisation(state))
    with _kept_lock:
        if key in _kept:
            _kept.move_to_end(key)
            return _kept[key]
    found = _traced_landing(state, index, catalog)
    with _kept_lock:
        _kept[key] = found
        while len(_kept) > KEPT_LANDINGS:
            _kept.popitem(last=False)
    return found


def _traced_landing(state: OpticalState, field_index: int, catalog: LensCatalog | None) -> Landing:
    """``landing``, traced."""
    light = state.fields[field_index]
    objective = objective_to_leave_out(state)
    # Its black boxes alone are taken from here. The rays' own losses are followed below, also where
    # the central ray is blocked, as by an obstruction in a ring of light
    central = compute_transmission(state, field_index, catalog, leave_out=objective)
    has_box = any(
        isinstance(element, PlacedLens) and element.is_black_box and index not in objective
        for index, element in enumerate(state.elements)
    )
    reason = central.unavailable_reason if has_box else ""
    of_boxes = float(np.prod([box.transmission for box in central.black_boxes]))

    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points(RAYS)
    weights = ray_weights(state, light, pupil_x, pupil_y)
    (rays,) = launch_fields(state, [light], optic, pupil_x, pupil_y)
    losses = RayLosses(design_losses(state, light.wavelength_nm, catalog, objective), RAYS)
    owners = surface_owners(state)
    lost_at = np.full(RAYS, "", dtype=object)
    going = transmitted(rays)
    surfaces = optic.surfaces.surfaces
    for number, surface in enumerate(surfaces):
        losses.trace(number, surface, rays)
        still = going & transmitted(rays)
        is_image = number == len(surfaces) - 1
        lost_at[going & ~still] = MISSED_IMAGE if is_image else owners.get(number, "the source")
        going = still

    x, y = np.asarray(rays.x, dtype=float), np.asarray(rays.y, dtype=float)
    direction = np.array([rays.L, rays.M, rays.N], dtype=float)
    stages = [
        (clears_housing(state, x, y, direction), DETECTOR_HOUSING),
        (inside_image_aperture(state, x, y), OUTSIDE_IMAGE_OPENING),
    ]
    if state.detector is not None:
        index = image_index(state, light.wavelength_nm)
        stages += [
            (contains(state.detector, x, y), BESIDE_DETECTOR),
            (within_acceptance(state.detector, direction[2], index), OUTSIDE_DETECTOR_NA),
        ]
    for passes, place in stages:
        lost_at[going & ~passes] = place
        going = going & passes

    # Of the light sent in, what the rays stand for: a scanned beam's do not have what misses the
    # first scan mirror.
    launched = scanners.launched_power_share(state, light)
    launched = 1.0 if launched is None else launched
    sent = float(weights.sum())
    landed = float(weights[going].sum())
    lost = {
        place: launched * float(weights[lost_at == place].sum()) / sent
        for place in dict.fromkeys(lost_at[lost_at != ""].tolist())
    }
    if launched < 1.0:
        on_mirror = scanners.face_power_share(state, light) is not None
        place = scanners.scanning_mirrors(state)[0].name if on_mirror else FAINT_EDGE
        lost[place] = lost.get(place, 0.0) + 1.0 - launched
    if reason:
        glass, limits = math.nan, (math.nan, math.nan)
    elif landed > 0.0:
        passed = of_boxes * (weights * losses.passed)[:, going].sum(axis=1) / landed
        glass, limits = float(passed[ASSUMED]), (float(passed.min()), float(passed.max()))
    else:  # no ray to follow
        glass = math.nan
        limits = (glass, glass)
    return Landing(
        arrives=launched * landed / sent,
        glass=glass,
        glass_limits=limits,
        lost=tuple(
            sorted((each for each in lost.items() if each[1] > 0.0), key=lambda each: -each[1])
        ),
        glass_reason=reason,
    )


# ------------------------------------------------------------------------- with polarisation


def compute_light_on_target(
    state: OpticalState, field_index: int | None = None, catalog: LensCatalog | None = None
) -> LightOnTarget:
    """How much of a beam's light lands on the detector, or on the image plane without one.

    Parameters
    ----------
    state : OpticalState
        The bench.
    field_index : int, optional
        The field; the selected one if left out.
    catalog : LensCatalog, optional
        Where each lens's coating is looked up; the packaged catalogue if left out.

    Raises
    ------
    IndexError
        If there is no such field.
    """
    index = state.selected_field_index if field_index is None else field_index
    target = IMAGE_PLANE if state.detector is None else DETECTOR
    reason = unavailable_reason(state)
    if reason:
        return LightOnTarget(index, math.nan, target, unavailable_reason=reason)
    return _with_polarisation(state, index, landing(state, index, catalog))


def follow_polarisation(state: OpticalState) -> LightOnTarget | None:
    """The selected field's light on the target with no ray traced: a new number if only the
    polarisation or the power has changed since the last one, else None."""
    if unavailable_reason(state):
        return None
    kept = kept_landing(state)
    return None if kept is None else _with_polarisation(state, state.selected_field_index, kept)


def _with_polarisation(state: OpticalState, index: int, landed: Landing) -> LightOnTarget:
    """The light on the target from its trace and the polarisation as it is now."""
    light = state.fields[index]
    objective = objective_to_leave_out(state)
    polarised: PolarisationResult | None = None
    if is_followed(state):
        polarised = compute_polarisation(state, light.wavelength_nm, leave_out=objective)
    left = 1.0 if polarised is None else polarised.share
    least, most = (left, left) if polarised is None else polarised.share_range
    # Nothing arrives, or it is not known what the glass takes: it takes no part
    known = math.isfinite(landed.glass)
    glass = landed.glass if known else 1.0
    low, high = landed.glass_limits if known else (1.0, 1.0)
    share = landed.arrives * glass * left
    return LightOnTarget(
        field_index=index,
        wavelength_nm=light.wavelength_nm,
        target=IMAGE_PLANE if state.detector is None else DETECTOR,
        share=share,
        share_range=(landed.arrives * low * least, landed.arrives * high * most),
        arrives=landed.arrives,
        glass=landed.glass,
        polarisation=left,
        lost=landed.lost,
        power_mw=None if state.source_power_mw is None else share * state.source_power_mw,
        source_power_mw=state.source_power_mw,
        follows_polarisation=polarised is not None,
        notes=tuple(_notes(state, index, landed, polarised)),
    )


def _notes(
    state: OpticalState, index: int, landed: Landing, polarised: PolarisationResult | None
) -> list[str]:
    """What the number assumes, for this design."""
    notes = [] if polarised is None else list(polarised.warnings)
    if landed.glass_reason:
        notes.append(f"Without the losses in glass and coatings: {landed.glass_reason}")
    left_out = [state.elements[each].name for each in sorted(objective_to_leave_out(state))]
    if names := ", ".join(dict.fromkeys(left_out + objectives_not_known(state))):
        notes.append(f"The microscope objective's own losses are not counted ({names})")
    light = state.fields[index]
    if has_gaussian_profile(state, light) and scanners.launch_window(state, light) is None:
        notes.append("Of a Gaussian beam, the light within its width")
    return notes


# ------------------------------------------------------------------------- in words


def share_text(share: float) -> str:
    """The share of the light for the footer: whole percent, with a decimal below 10%."""
    percent = 100.0 * share
    if 0.0 < percent < 0.05:
        return "<0.1%"
    if 0.0 < percent < 9.95:
        return f"{percent:.1f}%"
    return detector_fraction_text(share)


def title_text(light: LightOnTarget) -> str:
    """What the footer and the report's tile call the number."""
    return "At the image" if light.target == IMAGE_PLANE else "On the detector"


def readout_text(light: LightOnTarget) -> str:
    """The footer's line, e.g. "On the detector 77%", with the power if it is given."""
    where = title_text(light)
    if light.unavailable_reason:
        return f"{where} -"
    power = "" if light.power_mw is None else f", {power_text(light.power_mw)}"
    return f"{where} {share_text(light.share)}{power}"


def share_rows(light: LightOnTarget) -> list[tuple[str, str]]:
    """The three shares and their product, each as what it is and its percentage."""
    known = math.isfinite(light.glass)
    rows = [(f"Rays that reach {light.target}", percent_text(light.arrives))]
    if light.arrives > 0.0:
        rows.append(
            ("Passed by glass and coatings", percent_text(light.glass) if known else "unknown")
        )
    if light.follows_polarisation:
        rows.append((SHARE_NAME, percent_text(light.polarisation)))
    text = percent_text(light.share)
    low, high = light.share_range
    if high - low > RANGE_SHOWN:
        text += f" ({100.0 * low:.1f} to {100.0 * high:.1f}%)"
    rows.append(("Light that lands", text))
    if light.power_mw is not None and light.source_power_mw is not None:
        rows.append((f"Power, of {power_text(light.source_power_mw)}", power_text(light.power_mw)))
    return rows
