"""A relay (scan lens, tube lens, objective) as an ordinary RayCrafter design, and what
RayCrafter's own analyses say of the light it brings to the objective (#593).

``build_relay`` places the lenses with the scan mirror's middle as the source plane, a beam at the
axis, at half and at full scan for every wavelength, and at the back aperture an IDEAL LENS in the
place of the objective: it adds no error of its own, so the image behind it is as good as the light
that arrives. It is a slow one (f / ``PERFECT_OBJECTIVE_F_NUMBER``) whatever the objective is, as
the wavefront error does not depend on that, and it is a little wider than the back aperture, so
that a beam that wanders is seen and not cut. The design's tolerance set says that it has no errors.

**The focus is the distance between scan lens and tube lens.** The tolerance analysis refocuses the
image plane in every build. Behind the ideal lens that takes a curvature out of the light, which on
the microscope is done by moving the scan lens and the tube lens apart or together, or by the
objective's own focus: ``spacing_per_focus`` says how far. (Checked: with that gap set in each
build instead, the median as built is the same: ``agent_docs/log/catalog.md``.)

``measure_relay`` adds to ``searched_design.measure`` what only a relay has (``RelayMeasures``). It
has no Qt code.
"""

from __future__ import annotations

import copy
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
    _set_light,
    measure,
    reported_fields,
)
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.scanners import find_scanner
from raycrafter.lenscatalog.vendors import load_catalog

PERFECT_OBJECTIVE_F_NUMBER = 10.0
WIDER_THAN_APERTURE = 1.2  # the ideal lens, over the back aperture or a beam wider than it
WANDER_POINTS = 9  # scan angles at which the beam is looked at on the back aperture
SOURCE_BEFORE_SCANNER_MM = 50.0
SCAN_ANGLES = 5  # of a scanner on the bench: full, half and none
OBJECTIVE_LABEL = "Objective (ideal lens at its back aperture)"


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
        The beam's diameter at the back aperture, on the axis.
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
    """

    magnification: float
    scan_focal_length_mm: float
    tube_focal_length_mm: float
    beam_mm: float
    fills: float
    objective_angle_deg: float
    wander_mm: float
    wander_share: float
    edge_share: float
    lateral_colour_airy: float
    curvature_depths: float | None
    f_theta_percent: float
    relay_length_mm: float

    def to_plain(self) -> dict:
        """As plain data, for JSON."""
        return _plain(asdict(self))


def build_relay(
    catalog: LensCatalog,
    parts: Sequence[PlacedPart],
    gaps_mm: Sequence[float],
    mirror_mm: float,
    objective_mm: float,
    light: Light,
    aperture_mm: float,
    magnification: float,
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
    model.set_label(number, OBJECTIVE_LABEL)
    model.set_back_aperture(number)
    _set_light(model, light, mirror_mm)
    objective_z = model.state.elements[number].z
    model.set_image_z(objective_z + focal_mm)
    model.set_element_tolerances(
        number, decentre_mm=0.0, tilt_deg=0.0, gap_mm=0.0, focal_length_percent=0.0
    )
    model.set_tolerances(compensator_gaps=[], auto_pick_gap=False)
    return model.state


def focus_relay(state: OpticalState, light: Light) -> None:
    """Put the image behind the ideal lens where the worst angle and colour is best: the one focus
    for all."""
    refocus_evenly(state, light)


def with_scanner(state: OpticalState, light: Light, scanner: str) -> OpticalState:
    """A relay from ``build_relay`` with a scanner of the catalogue in its place, the middle of its
    face where the source plane was, scanning as far as the light's field: the same relay as a
    user has it on the bench. A scanner has one wavelength at a time: the middle one. Of a pair,
    the mirror nearest the lenses stands there.

    Raises
    ------
    ValueError
        If the scanner cannot stand there or turn that far.
    """
    model = OpticalModel(load_catalog(), empty=True)
    model.state = copy.deepcopy(state)
    mirror_z = model.state.source_z
    model.remove_fields(list(range(1, len(model.state.fields))))
    model.set_field_values(
        0, {"wavelength_nm": float(light.wavelengths_nm[light.reference]), "angle_deg": 0.0}
    )
    model.set_source_z(mirror_z - SOURCE_BEFORE_SCANNER_MM)
    entry = find_scanner(scanner)
    (number,) = model.insert_scanner(
        scanner, mirror_z, mirror_index=len(entry.mirrors) - 1 if entry.is_pair else None
    )
    model.set_mirror_scan(number, max_angle_deg=light.field_deg, angle_count=SCAN_ANGLES)
    return model.state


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


def share_inside(aperture_mm: float, beam_mm: float, wander_mm: float) -> float:
    """The share of an evenly lit round beam that falls inside a round aperture whose middle it
    misses by ``wander_mm``."""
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
    edge = (len(reported_fields(light)) - 1) * count
    objective = state.elements[-1]
    lenses = state.elements[:-1]
    wavelength_mm = light.wavelengths_nm[light.reference] * 1e-6
    beam_mm, wander_mm = beam_wander(state, light)
    focal_mm = PERFECT_OBJECTIVE_F_NUMBER * aperture_mm
    depth_mm = 2.0 * wavelength_mm * (focal_mm / beam_mm) ** 2
    curvature = [
        abs(focus) / depth_mm
        for focus in (measures.tangential_focus_mm, measures.sagittal_focus_mm)
        if focus is not None and math.isfinite(focus)
    ]
    distortion = compute_distortion(
        _selected(state, edge + light.reference), grid_points=3, mapping="f-theta"
    )
    f_theta = np.asarray(distortion.f_theta_percent, dtype=float)
    magnification = beam_mm / (2.0 * light.semi_diameter_mm)
    source_z = state.source_z
    airy_mm = 0.0 if not measures.airy_radius_um else measures.airy_radius_um
    relay = RelayMeasures(
        magnification=magnification,
        scan_focal_length_mm=focal_lengths_mm[0],
        tube_focal_length_mm=focal_lengths_mm[1],
        beam_mm=beam_mm,
        fills=beam_mm / aperture_mm,
        objective_angle_deg=math.degrees(
            math.atan(math.tan(math.radians(light.field_deg)) / magnification)
        ),
        wander_mm=wander_mm,
        wander_share=wander_mm / aperture_mm,
        edge_share=share_inside(aperture_mm, beam_mm, wander_mm)
        / share_inside(aperture_mm, beam_mm, 0.0),
        lateral_colour_airy=measures.lateral_colour_um / airy_mm if airy_mm else 0.0,
        curvature_depths=max(curvature) if curvature else None,
        f_theta_percent=float(np.nanmax(np.abs(f_theta))) if f_theta.size else 0.0,
        relay_length_mm=float(objective.z - source_z),
    )
    measures.focal_length_mm = focal_lengths_mm[0]
    measures.length_mm = relay.relay_length_mm
    measures.room_behind_mm = float(objective.z - max(lens.back_z for lens in lenses))
    return measures, relay
