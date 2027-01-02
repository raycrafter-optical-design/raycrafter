"""A relay (scan lens, tube lens, objective) as an ordinary RayCrafter design, and what
RayCrafter's own analyses say of the light it brings to the objective (#593).

``build_relay`` places the lenses with the scan mirror's middle as the source plane, a beam at the
axis, at half and at full scan for every wavelength, and at the back aperture an IDEAL LENS in the
place of the objective: it adds no error of its own, so the image behind it is as good as the light
that arrives. It is a slow one (f / ``PERFECT_OBJECTIVE_F_NUMBER``) whatever the objective is, as
the wavefront error does not depend on that, and it is a little wider than the back aperture, so
that a beam that wanders is seen and not cut. The design's tolerance set says that it has no errors.
On the user's bench an objective of a real one's size takes its place (``found_on_bench``).

**The focus is the distance between scan lens and tube lens.** The tolerance analysis refocuses the
image plane in every build. Behind the ideal lens that takes a curvature out of the light, which on
the microscope is done by moving the scan lens and the tube lens apart or together, or by the
objective's own focus: ``spacing_per_focus`` says how far. (Checked: with that gap set in each
build instead, the median as built is the same: ``agent_docs/log/catalog.md``.)

``measure_relay`` adds to ``searched_design.measure`` what only a relay has (``RelayMeasures``). It
has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace

import numpy as np

from raycrafter.core.fast_trace import Light
from raycrafter.core.field_sweep import compute_back_aperture
from raycrafter.core.model import OpticalModel
from raycrafter.core.scan_lens_measures import refocus_evenly
from raycrafter.core.searched_design import (
    DesignMeasures,
    PlacedPart,
    _plain,
    _selected,
    judge_in_focus,
    measure,
    reported_fields,
    set_light,
)
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.lenscatalog.catalog import LensCatalog

PERFECT_OBJECTIVE_F_NUMBER = 10.0
WIDER_THAN_APERTURE = 1.2  # the ideal lens, over the back aperture or a beam wider than it
WANDER_POINTS = 9  # scan angles at which the beam is looked at on the back aperture
OBJECTIVE_LABEL = "Objective (ideal lens at its back aperture)"
NEXT_MIRROR_LABEL = "Ideal lens at the next mirror"


@dataclass
class RelayMeasures:
    """What a relay does to the light, apart from its wavefront.

    Attributes
    ----------
    magnification : float
        The beam at the back aperture over that at the mirror, on the axis.
    scan_focal_length_mm, tube_focal_length_mm : float
        Of its two parts.
    beam_mm : float
        The beam's diameter at the back aperture, on the axis: a Gaussian one's at 1/e^2.
    lit_mm : float
        How wide the light is there that it is judged with (``RelayRequest.lit_diameter_mm``).
    fills : float
        That over the back aperture's diameter.
    objective_angle_deg : float
        The largest angle at which the light enters the objective.
    wander_mm : float
        How far the middle of the beam moves on the back aperture over the scan, at most, from
        where it is on the axis, at the worst wavelength.
    wander_share : float
        That over the back aperture's diameter.
    edge_share : float
        The share of a full-scan beam's light that falls inside the back aperture, over that of
        the beam on the axis (1: the scan costs none).
    lateral_colour_airy : float
        How far apart the wavelengths land in the focus at full scan, in Airy radii.
    curvature_depths : float or None
        How far the focus of the full scan is from that of the axis, in depths of focus (within one
        the Strehl ratio stays above 0.8).
    f_theta_percent : float
        How far the angle behind the relay is, at most over the scan, from that on the axis's scale
        (the scan angle over the magnification), in per cent.
    relay_length_mm : float
        From the mirror to the back aperture.
    bow_per_mm : float or None
        How much the curvature of the wavefronts at the back aperture differs over the scan
        (``focal_bow.parallel_at_sample_um`` makes it the bow of the focal plane in the sample).
    """

    magnification: float
    scan_focal_length_mm: float
    tube_focal_length_mm: float
    beam_mm: float
    lit_mm: float
    fills: float
    objective_angle_deg: float
    wander_mm: float
    wander_share: float
    edge_share: float
    lateral_colour_airy: float
    curvature_depths: float | None
    f_theta_percent: float
    relay_length_mm: float
    bow_per_mm: float | None = None

    def to_plain(self) -> dict:
        """As plain data, for JSON."""
        return _plain(asdict(self))


def ideal_lens_label(next_mirror: str | None) -> str:
    """What the ideal lens that the light is judged with is called: it stands for the objective,
    but not where the light goes to a next mirror."""
    return OBJECTIVE_LABEL if next_mirror is None else NEXT_MIRROR_LABEL


def build_relay(
    catalog: LensCatalog,
    parts: Sequence[PlacedPart],
    gaps_mm: Sequence[float],
    mirror_mm: float,
    objective_mm: float,
    light: Light,
    aperture_mm: float,
    magnification: float,
    label: str = OBJECTIVE_LABEL,
) -> OpticalState:
    """A relay as a bench (module docstring).

    Parameters
    ----------
    catalog : LensCatalog
    parts : sequence of PlacedPart
        From the mirror to the objective.
    gaps_mm : sequence of float
        Between them, vertex to vertex.
    mirror_mm, objective_mm : float
        From the mirror to the first lens, and from the last lens to the back aperture.
    light : Light
        At the mirror.
    aperture_mm : float
        The back aperture's diameter.
    magnification : float
        About how much wider the beam is there than at the mirror. A beam wider than the back
        aperture needs a wider ideal lens: what the aperture cuts off is not lost in the relay.
    label : str
        What the ideal lens is called.

    Raises
    ------
    ValueError
        If a part is not in the catalogue, or the lenses cannot be placed like this.
    """
    model = OpticalModel(catalog, empty=True)
    # A black box is refused while a beam is at a wavelength it is not known at
    model.set_field_values(0, {"wavelength_nm": float(light.wavelengths_nm[light.reference])})
    for part in parts:
        lens = model.add_lens(part.part_number, part.vendor)
        # A bought tube lens is placed for light from the scan lens's image, which is what it has
        if part.reversed:
            model.flip_lens(model.state.elements.index(lens))
    for index, gap_mm in enumerate(gaps_mm):
        model.set_gap(index, float(gap_mm))
    return with_ideal_objective(
        model, mirror_mm, objective_mm, light, aperture_mm, magnification, label
    )


def with_ideal_objective(
    model: OpticalModel,
    mirror_mm: float,
    objective_mm: float,
    light: Light,
    aperture_mm: float,
    magnification: float,
    label: str = OBJECTIVE_LABEL,
) -> OpticalState:
    """The relay whose lenses alone are on ``model``, with its light and the ideal lens behind it. The
    other arguments are as those of ``build_relay``."""
    focal_mm = PERFECT_OBJECTIVE_F_NUMBER * aperture_mm
    last_z = max(element.back_z for element in model.state.elements)
    beam_mm = 2.0 * light.semi_diameter_mm * magnification
    objective = model.make_paraxial_lens(
        focal_mm,
        last_z + float(objective_mm),
        WIDER_THAN_APERTURE * max(aperture_mm, beam_mm),
    )
    model.insert_element(objective)
    number = len(model.state.elements) - 1
    model.set_label(number, label)
    model.set_back_aperture(number)
    set_light(model, light, mirror_mm)
    objective_z = model.state.elements[number].z
    model.set_image_z(objective_z + focal_mm)
    model.set_element_tolerances(
        number, decentre_mm=0.0, tilt_deg=0.0, gap_mm=0.0, focal_length_percent=0.0
    )
    model.set_tolerances(compensator_gaps=[], auto_pick_gap=False)
    return model.state


def focus_relay(state: OpticalState, light: Light) -> None:
    """Put the image behind the ideal lens where the worst angle and colour is best: the one focus
    for all. (``measure_relay`` gives the figures with the focus set as ``light`` says.)"""
    refocus_evenly(state, light)


def beam_wander(state: OpticalState, light: Light) -> tuple[float, float]:
    """The beam's diameter on the back aperture on the axis, and how far its middle moves there
    over the scan at most, at the worst wavelength, by RayCrafter's own analysis of the back
    aperture."""
    count = len(light.wavelengths_nm)
    edge = (len(reported_fields(light)) - 1) * count
    walks = []
    width = 0.0
    for number in range(count):
        seen = compute_back_aperture(
            _selected(state, edge + number), max_angle_deg=light.field_deg, points=WANDER_POINTS
        )
        if seen.unavailable_reason:
            raise ValueError(seen.unavailable_reason)
        walks.append(seen.max_walk_mm)
        if number == light.reference:
            middle = seen.scan_footprints[len(seen.scan_footprints) // 2]
            width = float(np.ptp(middle.rim_y))
    return width, float(np.max(walks))


def spacing_per_focus(state: OpticalState, tube_focal_mm: float) -> float:
    """How far (mm) the scan lens and the tube lens move apart for each mm that the image plane
    behind the ideal lens moves, for the same change of the light's curvature."""
    objective = state.elements[-1]
    assert isinstance(objective, PlacedLens) and objective.paraxial_focal_length_mm is not None
    ideal_mm = objective.paraxial_focal_length_mm
    return (tube_focal_mm / ideal_mm) ** 2


def share_inside(
    aperture_mm: float, beam_mm: float, wander_mm: float, fill: float | None = None
) -> float:
    """The share of the light of a round beam that falls inside a round aperture whose middle it
    misses by ``wander_mm``. The beam is evenly lit, or Gaussian of this fill factor
    (``search_pupil.fill_factor``) and cut at ``beam_mm``."""
    if fill is not None:
        return _gaussian_share_inside(aperture_mm, beam_mm, wander_mm, fill)
    aperture, beam, off = aperture_mm / 2.0, beam_mm / 2.0, abs(wander_mm)
    if off <= abs(aperture - beam):
        return min(1.0, (aperture / beam) ** 2)
    if off >= aperture + beam:
        return 0.0
    first = beam**2 * math.acos((off**2 + beam**2 - aperture**2) / (2.0 * off * beam))
    second = aperture**2 * math.acos((off**2 + aperture**2 - beam**2) / (2.0 * off * aperture))
    corner = math.sqrt(
        (-off + beam + aperture)
        * (off + beam - aperture)
        * (off - beam + aperture)
        * (off + beam + aperture)
    )
    return (first + second - corner / 2.0) / (math.pi * beam**2)


def _gaussian_share_inside(
    aperture_mm: float, lit_mm: float, wander_mm: float, fill: float
) -> float:
    """``share_inside`` for a Gaussian beam: a sum over rings, of each the part inside."""
    count = 2000
    radius = (np.arange(count) + 0.5) / count * lit_mm / 2.0
    light = radius * np.exp(-2.0 * (radius / (fill * lit_mm / 2.0)) ** 2)
    aperture, off = aperture_mm / 2.0, abs(wander_mm)
    if off == 0.0:
        inside = (radius <= aperture).astype(float)
    else:
        cosine = (radius**2 + off**2 - aperture**2) / (2.0 * radius * off)
        inside = np.arccos(np.clip(cosine, -1.0, 1.0)) / math.pi
    return float((light * inside).sum() / light.sum())


def without_objective(state: OpticalState) -> OpticalState:
    """The relay by itself, with the back aperture as its image plane: to measure free lengths and
    glass on. (It gives no image: the light is parallel.)"""
    return replace(state, elements=state.elements[:-1], image_z=state.elements[-1].z)


def measure_relay(
    state: OpticalState,
    light: Light,
    catalog: LensCatalog,
    aperture_mm: float,
    focal_lengths_mm: tuple[float, float],
) -> tuple[DesignMeasures, RelayMeasures]:
    """What RayCrafter's analyses say of a design from ``build_relay``. ``DesignMeasures`` has the
    lengths of the relay (its ``length_mm`` is from the mirror to the back aperture, its
    ``room_behind_mm`` from the last glass to there), and as its focal length the scan lens's."""
    from raycrafter.core.distortion import compute_distortion

    measures = measure(state, light, catalog)
    count = len(light.wavelengths_nm)
    judge_in_focus(measures, state, light)
    edge = (len(reported_fields(light)) - 1) * count
    objective = state.elements[-1]
    lenses = state.elements[:-1]
    wavelength_mm = light.wavelengths_nm[light.reference] * 1e-6
    lit_mm, wander_mm = beam_wander(state, light)
    magnification = lit_mm / (2.0 * light.semi_diameter_mm)
    beam_mm = magnification * light.beam_mm
    focal_mm = PERFECT_OBJECTIVE_F_NUMBER * aperture_mm
    depth_mm = 2.0 * wavelength_mm * (focal_mm / min(beam_mm, lit_mm)) ** 2
    curvature = [
        abs(focus) / depth_mm
        for focus in (measures.tangential_focus_mm, measures.sagittal_focus_mm)
        if focus is not None and math.isfinite(focus)
    ]
    distortion = compute_distortion(
        _selected(state, edge + light.reference), grid_points=3, mapping="f-theta"
    )
    f_theta = np.asarray(distortion.f_theta_percent, dtype=float)
    source_z = state.source_z
    airy_mm = 0.0 if not measures.airy_radius_um else measures.airy_radius_um
    relay = RelayMeasures(
        magnification=magnification,
        scan_focal_length_mm=focal_lengths_mm[0],
        tube_focal_length_mm=focal_lengths_mm[1],
        beam_mm=beam_mm,
        lit_mm=lit_mm,
        fills=beam_mm / aperture_mm,
        objective_angle_deg=math.degrees(
            math.atan(math.tan(math.radians(light.field_deg)) / magnification)
        ),
        wander_mm=wander_mm,
        wander_share=wander_mm / aperture_mm,
        edge_share=share_inside(aperture_mm, lit_mm, wander_mm, light.fill_factor)
        / share_inside(aperture_mm, lit_mm, 0.0, light.fill_factor),
        lateral_colour_airy=measures.lateral_colour_um / airy_mm if airy_mm else 0.0,
        curvature_depths=max(curvature) if curvature else None,
        f_theta_percent=float(np.nanmax(np.abs(f_theta))) if f_theta.size else 0.0,
        relay_length_mm=float(objective.z - source_z),
        bow_per_mm=None if measures.bow_mm is None else measures.bow_mm / focal_mm**2,
    )
    measures.focal_length_mm = focal_lengths_mm[0]
    measures.length_mm = relay.relay_length_mm
    measures.room_behind_mm = float(objective.z - max(lens.back_z for lens in lenses))
    return measures, relay
