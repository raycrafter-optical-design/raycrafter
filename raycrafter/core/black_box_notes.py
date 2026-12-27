"""What a black box on the bench cannot answer for: light outside the beam it was fitted to (#266, #575).

A black box is known only for the rays its surrogate was fitted to (``black_box.Domain``: a
beam of a given radius on its input plane, up to a given angle). A ray outside that leaves the
box as NaN, and so is not counted as reaching the image (``field_launch.transmitted``); a box
turned round stops it and marks it (``BlackBoxInteraction.outside_fit``). That loss is not the
lens's doing, so it must never pass for vignetting: ``black_box_notes`` says, for each field
that has such light, which limit it is beyond and by how much, as a short phrase for the status
line and a full sentence for the tooltip, report and summary.

The share is of the beam's **light**, not of its rays: each field is traced with rays evenly
over the pupil's area, each weighted by the intensity it arrives with. A beam's edge is most of
its area, and a count of the rays of a hexapolar pattern, crowded at the centre, missed most of
a loss there (the TL200-2P2 on the scanner bench).

A box whose vendor file has a smaller range than the fit (``Surrogate.vendor_field_deg``: the
SL50-2P2's fit goes to 16.5 degrees, the vendor's file to 11.5) is also noted for light beyond
the vendor's range but inside the fit: that is extrapolated, said apart from "outside the fit".
The wavelength cannot be beyond a box's range here: it is refused where the beam is set
(``black_box.check_black_box_wavelengths``), so the bench never builds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from raycrafter.core.black_box import DOMAIN_SLACK, is_black_box
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.plot_geometry import field_name
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.state import AnyField, OpticalState
from raycrafter.lenscatalog.whitebox import short_name

PUPIL_RAYS_ACROSS = 31  # rays across the pupil, evenly over its area (705 of them)
LIGHT_SHARE_MIN = 0.005  # of a beam's light, below which a box's limit is not worth a note


@dataclass(frozen=True)
class BoxNote:
    """A black box used beyond what it is known for, in a short and a full form.

    ``short`` names the box and the limit with its numbers ("SL50-2P2 field 17.0° > fit 16.5°"),
    for the status line, which cuts off what does not fit; ``full`` is the sentence, for the
    tooltip, report and summary.
    """

    short: str
    full: str


@dataclass(frozen=True)
class _Excess:
    """One limit of one box that one field's light goes beyond."""

    field: int
    box: str
    kind: str  # "field" (angle, degrees), "aperture" (beam radius, mm) or "vendor" (angle)
    value: float
    limit: float
    share: float  # of the field's light at the box, 0 to 1
    fitted: float = 0.0  # for "vendor": the fit's own angle


def black_box_notes(state: OpticalState) -> list[BoxNote]:
    """A note for each field, and box, whose light goes beyond a black box's fit or vendor range.

    Empty for a bench without a black box, or one it cannot build (the build's own error
    says why elsewhere). The status line takes ``short`` once for each box and limit, the
    worst field's.
    """
    boxes = [lens for lens in state.lenses if lens.is_black_box]
    if not boxes:
        return []
    try:
        optic = build_optic(state)
    except ValueError:
        return []
    box_surfaces = [
        index for index, surface in enumerate(optic.surfaces.surfaces) if is_black_box(surface)
    ]
    pupil_x, pupil_y = pupil_points("uniform", PUPIL_RAYS_ACROSS)
    excesses: list[_Excess] = []
    for number, light in enumerate(state.fields):
        trace_rays(optic, launch_rays(state, light, optic, pupil_x, pupil_y))
        for box, index in zip(boxes, box_surfaces, strict=True):
            excesses += _excesses(optic, index, number, short_name(box.black_box or box.name))
    return _notes(excesses)


def lights_past_vendor_field(
    state: OpticalState, lights: list[AnyField]
) -> list[tuple[str, float] | None]:
    """For each of these lights (fields of the design, or swung from one): the black box whose
    vendor file does not go as far as this light arrives, and that file's largest angle
    (degrees), so that the fit is extrapolated there; None where no box is (module docstring)."""
    boxes = [lens for lens in state.lenses if lens.is_black_box]
    found: list[tuple[str, float] | None] = [None] * len(lights)
    if not boxes:
        return found
    try:
        optic = build_optic(state)
    except ValueError:
        return found
    box_surfaces = [
        index for index, surface in enumerate(optic.surfaces.surfaces) if is_black_box(surface)
    ]
    pupil_x, pupil_y = pupil_points("uniform", PUPIL_RAYS_ACROSS)
    for number, light in enumerate(lights):
        trace_rays(optic, launch_rays(state, light, optic, pupil_x, pupil_y))
        for box, index in zip(boxes, box_surfaces, strict=True):
            for each in _excesses(optic, index, number, short_name(box.black_box or box.name)):
                if each.kind == "vendor":
                    found[number] = (each.box, each.limit)
    return found


def past_vendor_field(state: OpticalState) -> tuple[str, float] | None:
    """The black box, and its vendor file's largest angle (degrees), that the design's own light
    goes beyond (``lights_past_vendor_field``); None if it stays within every file."""
    past = lights_past_vendor_field(state, list(state.fields))
    return next((each for each in past if each is not None), None)


def black_box_warnings(state: OpticalState) -> list[str]:
    """The full sentence of each of ``black_box_notes``."""
    return [note.full for note in black_box_notes(state)]


def _excesses(optic, index: int, number: int, name: str) -> list[_Excess]:
    """The limits of the box at surface ``index`` that field ``number``'s light goes beyond."""
    surface = optic.surfaces.surfaces[index]
    model = surface.interaction_model
    surrogate = model.surrogate
    light = np.asarray(optic.surfaces.intensity[index - 1], dtype=float)
    arriving = np.isfinite(np.asarray(optic.surfaces.y[index - 1], dtype=float)) & (light > 0)
    total = light[arriving].sum()
    if total <= 0:
        return []
    # The box records where rays arrive (``BlackBoxSurface``); one outside its fit leaves it as
    # NaN, so its direction there is NaN. A box turned round stops them instead, and marks them.
    lost = arriving & ~np.isfinite(np.asarray(optic.surfaces.L[index], dtype=float))
    if model.outside_fit is not None and len(model.outside_fit) == len(lost):
        lost |= arriving & model.outside_fit
    found: list[_Excess] = []
    rays = model.input_rays  # on the input plane: x, y, l, m (for a turned box, the solved ones)
    if rays is None or len(rays) != len(lost):
        rays = np.full((len(lost), 4), np.nan)
    with np.errstate(invalid="ignore"):
        sine = np.hypot(rays[:, 2], rays[:, 3])
        radius = np.hypot(rays[:, 0], rays[:, 1])
        degrees = np.degrees(np.arcsin(np.clip(sine, 0.0, 1.0)))
    domain = surrogate.domain
    slack = 1.0 + DOMAIN_SLACK
    fitted_deg = float(np.degrees(np.arcsin(domain.sine)))
    share = light[lost].sum() / total
    if share >= LIGHT_SHARE_MIN:
        # Which limit the lost rays are beyond (a box turned round gives no numbers: its solved
        # start is only an approximate one). A beam too steep also lands off the axis on the
        # plane: that is the field's doing, so the aperture is named only for the others.
        numbered = not model.reverse
        too_steep = lost & (sine > domain.sine * slack) & numbered
        too_wide = lost & ~too_steep & (radius > domain.radius_mm * slack) & numbered
        if too_steep.any():
            found.append(
                _Excess(number, name, "field", float(degrees[too_steep].max()), fitted_deg, share)
            )
        if too_wide.any():
            found.append(
                _Excess(
                    number, name, "aperture", float(radius[too_wide].max()), domain.radius_mm, share
                )
            )
        if not found:
            found.append(_Excess(number, name, "lost", 0.0, 0.0, share))
    vendor = surrogate.vendor_field_deg
    if vendor is not None:
        # (light at that very angle is within the file, whatever the last digit of its sine)
        beyond = arriving & ~lost & (sine > np.sin(np.radians(vendor)) * (1.0 + 1e-6))
        extrapolated = light[beyond].sum() / total
        if extrapolated >= LIGHT_SHARE_MIN:
            highest = float(degrees[beyond].max())
            found.append(_Excess(number, name, "vendor", highest, vendor, extrapolated, fitted_deg))
    return found


def _percent(share: float) -> str:
    """A share of light as a percentage, never rounded to nothing or to a whole beam."""
    return "<1 %" if 0 < share < 0.005 else f"{100.0 * min(share, 1.0):.0f} %"


def _notes(excesses: list[_Excess]) -> list[BoxNote]:
    """The notes of ``excesses``, the full one for each, the short one for the worst of each
    box and limit."""
    worst: dict[tuple[str, str], _Excess] = {}
    for item in excesses:
        key = (item.box, item.kind)
        if key not in worst or (item.value, item.share) > (worst[key].value, worst[key].share):
            worst[key] = item
    notes = []
    for item in excesses:
        field = field_name(item.field)
        light = _percent(item.share)
        if item.kind == "field":
            what = f"field {item.value:.1f}° beyond the fitted {item.limit:.1f}°"
            full = f"{field}: {item.box}: {what}; {light} of its light is outside the fit and not traced on"
            short = f"{item.box} field {item.value:.1f}° > fit {item.limit:.1f}°"
        elif item.kind == "aperture":
            what = f"beam radius {item.value:.1f} mm beyond the fitted {item.limit:.1f} mm"
            full = f"{field}: {item.box}: {what}; {light} of its light is outside the fit and not traced on"
            short = f"{item.box} aperture {item.value:.1f} mm > fit {item.limit:.1f} mm"
        elif item.kind == "vendor":
            full = (
                f"{field}: {item.box}: field {item.value:.1f}° beyond the vendor file's "
                f"{item.limit:g}° (extrapolated by the fit, which goes to {item.fitted:.1f}°); "
                f"{light} of its light is there"
            )
            short = f"{item.box} field {item.value:.1f}° > vendor {item.limit:g}° (extrapolated)"
        else:
            full = (
                f"{field}: {item.box}: {light} of its light is outside the beam it was fitted "
                "to (turned round: no limit to name), and is not traced on"
            )
            short = f"{item.box}: light outside the fit"
        notes.append(BoxNote(short if worst[(item.box, item.kind)] is item else "", full))
    return notes
