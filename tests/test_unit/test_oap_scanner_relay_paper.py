"""The OAP scanner relay (#367) held to the paper it follows: Holdsworth, Sharafutdinova,
Sanderson and van Helden, "Off-axis parabolic optical relays: almost perfect imaging", Proc.
SPIE 8011, 80112D (2011), doi:10.1117/12.903430 ("the paper").

- One pivot (its Section 3.2, Figs. 8a and 9): in the parabolic scan engine (PSE, the scanners
  at the OAPs' foci) every chief ray meets the second scanner's pivot, exactly; with the
  scanners on the OAPs' axes (Fig. 9) the beam walks on it. Both against an independent trace
  (plain reflections off the parent paraboloids, placed as the paper's Figs. 3a, 4a and 4b
  draw them).
- One 90 degree OAP (Section 3.1, Figs. 5 and 6). The paper's "radius of curvature" R of a 90
  degree OAP is its focal length: the RFL, twice the parent focal length (the vertex radius of
  the parent). Light from the focus (Fig. 6, the PSE's beams): diffraction limited where the
  paper's rule, RFL at least 25 beam diameters, says, in all nine panels. Light along the parent
  axis (Fig. 5): a paraboloid focuses it perfectly, so RayCrafter does not find the aberrations
  of Fig. 5 nor the paper's rule of RFL > 15 diameters. They are consistent with the paper's
  source, a point 2 m away (Section 2): with it, the spots are as Fig. 5 draws them, panel (b)'s
  wider than the Airy disc.
- The PSE's beam (Fig. 10): at f/20 every one of the 25 scan points of the paper's +/-10 degree
  (mechanical) scan is diffraction limited, as are those of the example design, which is
  written to ZMX for the Zemax check.

Diffraction limited means an RMS wavefront error under 1/14 wave (Marechal: Strehl ratio over
0.8). The beams are collimated and 790 nm, as the paper's.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from raycrafter.core import examples, fold_mirrors, instruments, off_axis_parabola
from raycrafter.core import oap_scanner_relay as relay
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    launch_rays,
    trace_rays,
)
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_import import load_zmx
from tests.test_unit.test_off_axis_parabola import reflect_off_paraboloid

WAVELENGTH_NM = 790.0
DIFFRACTION_LIMIT_WAVES = 1.0 / 14.0
SECOND_SCANNER = 3  # the element index of the second scanner in the example
WAVEFRONT_SAMPLES = 33
RFL_MM = 100.0  # the example's OAPs: the paper's R = 100 mm


def example_with(**inputs) -> OpticalState:
    """The example design (``examples.parabolic_scan_engine``) with some inputs changed."""
    state = examples.parabolic_scan_engine()
    if inputs:
        instruments.set_inputs(state, 0, inputs)
    return state


def chief_rays_at_second_scanner(state: OpticalState) -> tuple[np.ndarray, np.ndarray]:
    """For every field: where its chief ray meets the second scanner (x, y, z; n x 3) and its
    direction arriving there (L, M, N)."""
    optic = build_optic(state)
    launched, unaimable = launch_fields_reporting(
        state, state.fields, optic, np.zeros(1), np.zeros(1)
    )
    assert not unaimable
    trace_rays(optic, join_rays(launched))
    surface = state.surface_range(SECOND_SCANNER)[0]
    at = np.column_stack([np.asarray(getattr(optic.surfaces, n))[surface] for n in "xyz"])
    before = np.column_stack([np.asarray(getattr(optic.surfaces, n))[surface - 1] for n in "LMN"])
    return at, before


def misses_mm(state: OpticalState) -> np.ndarray:
    """How far each field's chief ray passes from the second scanner's pivot (mm), square to
    the ray: the walk of the paper's Fig. 9."""
    at, heading = chief_rays_at_second_scanner(state)
    pivot = at[field_at(state, 0.0, 0.0)]  # at rest the chief ray is the axis, through it
    return np.linalg.norm(np.cross(at - pivot, heading), axis=1)


def field_at(state: OpticalState, first_deg: float, second_deg: float = 0.0) -> int:
    """The index of the field with the scanners at these optical angles."""
    angles = [light.scan_angles_deg for light in state.fields]
    return angles.index((first_deg, second_deg))


# --------------------------------------------------- the independent trace (Figs. 3a, 4a, 4b)


def independent_relay(
    layout: str, arrangement: str, angle_deg: float, beam_radius_mm: float = 0.0, rings: int = 0
) -> tuple[float, float]:
    """Two 90 degree OAPs of RFL ``RFL_MM`` placed by hand in the OAPs' plane (x, y), with the
    first scanner's pivot at the origin sending the light down (-y) and scanning across that
    plane (towards z) by ``angle_deg`` (optical). Returns how far the chief ray passes from the
    second scanner's pivot (mm) and, for a beam of ``beam_radius_mm`` (a square grid of ``rings``
    points each way inside it), its RMS wavefront error (waves at 790 nm) on the plane through
    that pivot square to the chief ray, piston and tilt taken away.

    PSE (the paper's Figs. 3a and 4b): the pivot is OAP 1's focus, its parent axis +x through it
    (vertex R/2 behind); OAP 2 is 2R along, its parent axis -x and its focus the second pivot,
    R above it in the U (so the parents share one axis), R below in the Z. On the axes (Fig. 4a):
    the scanners are R from the OAPs along the light, and the parents' axes vertical through
    their shared focus half way between the OAPs: one paraboloid in the U.
    """
    rfl, focal = RFL_MM, 0.5 * RFL_MM
    x_axis, y_axis = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    oap_1, oap_2 = np.array([0.0, -rfl, 0.0]), np.array([2.0 * rfl, -rfl, 0.0])
    second_pivot = oap_2 + (rfl if arrangement == "U" else -rfl) * y_axis
    if layout == relay.AT_FOCI:
        parents = [
            (np.array([-focal, 0.0, 0.0]), x_axis),
            (second_pivot + focal * x_axis, -x_axis),
        ]
    else:
        focus = np.array([rfl, -rfl, 0.0])
        sign = 1.0 if arrangement == "U" else -1.0
        parents = [(focus - focal * y_axis, y_axis), (focus - sign * focal * y_axis, sign * y_axis)]

    angle = math.radians(angle_deg)
    heading = np.array([0.0, -math.cos(angle), math.sin(angle)])
    across = np.cross(heading, x_axis)
    across /= np.linalg.norm(across)
    grid = np.linspace(-1.0, 1.0, rings)  # empty for none: the chief ray alone
    pupil = [(0.0, 0.0)] + [(u, v) for u in grid for v in grid if u * u + v * v <= 1.0]
    starts = np.array([beam_radius_mm * (u * x_axis + v * across) for u, v in pupil])
    points, directions = starts, np.tile(heading, (len(starts), 1))
    path = np.zeros(len(starts))
    for (vertex, towards_focus), near in zip(parents, (oap_1, oap_2)):
        hits, directions_after = reflect_off_paraboloid(
            points, directions, vertex, towards_focus, focal, near
        )
        path += np.linalg.norm(hits - points, axis=1)
        points, directions = hits, directions_after

    chief_point, chief = points[0], directions[0]
    miss = float(np.linalg.norm(np.cross(second_pivot - chief_point, chief)))
    if not rings:
        return miss, float("nan")
    to_plane = ((second_pivot - points) @ chief) / (directions @ chief)
    phase = path + to_plane
    fit = np.column_stack([np.ones(len(pupil)), np.array(pupil)])
    residual = phase - fit @ np.linalg.lstsq(fit, phase, rcond=None)[0]
    return miss, float(np.sqrt(np.mean(residual**2))) / (WAVELENGTH_NM * 1e-6)


# ------------------------------------------------------------- one pivot (Figs. 8a and 9)


def test_in_the_pse_every_chief_ray_meets_the_second_pivot():
    """The example's 25 scan points: every chief ray meets the second scanner's pivot to
    1e-9 mm (5e-14 here: the rounding of numbers some 500 mm long). So it does whatever the
    plane of the scan, the arrangement or the OAPs' focal lengths: the chief rays leave OAP 1
    parallel to its axis, and OAP 2 sends all such rays to its focus."""
    assert len(misses_mm(example_with())) == 25
    assert np.max(misses_mm(example_with())) < 1e-9
    for changes in (
        {"scanner_1_axis": "y", "scanner_2_axis": "x"},
        {"arrangement": "Z"},
        {"rfl2_mm": 150.0, "mirror_diameter_mm": 11.0, "oap_diameter_mm": 76.2},
    ):
        assert np.max(misses_mm(example_with(**changes))) < 1e-9, changes


@pytest.mark.parametrize(
    "arrangement, miss_10_deg_mm, ratio_10_to_5", [("U", 3.19, 4.1), ("Z", 1.18, 8.6)]
)
def test_with_the_scanners_on_the_axes_the_beam_walks(arrangement, miss_10_deg_mm, ratio_10_to_5):
    """The paper's Fig. 9: the same OAPs with the scanners on their axes, as the relay was
    built before. At the example's 10 degree scan across the OAPs' plane the chief ray misses
    the second pivot by 3.19 mm in the U and 1.18 mm in the Z; at 5
    degrees the U's miss is 4.1 times smaller (it grows as the square of the angle) and the
    Z's 8.6 (about as the cube). The independent trace agrees to 1e-9 mm."""
    state = example_with(layout=relay.ON_AXES, arrangement=arrangement)
    misses = misses_mm(state)
    at_10, at_5 = misses[field_at(state, 10.0)], misses[field_at(state, 5.0)]
    assert at_10 == pytest.approx(miss_10_deg_mm, abs=0.005)
    assert at_10 / at_5 == pytest.approx(ratio_10_to_5, abs=0.05)
    for angle_deg, miss in ((10.0, at_10), (5.0, at_5)):
        by_hand, _rms = independent_relay(relay.ON_AXES, arrangement, angle_deg)
        assert miss == pytest.approx(by_hand, abs=1e-9)


@pytest.mark.parametrize("angle_deg", [0.0, 5.0, 10.0])
def test_the_pse_beam_matches_the_independent_trace(angle_deg):
    """The example's beam (5 mm, f/20) through the PSE's U: no miss, and 0.0074 waves RMS at
    every angle across the OAPs' plane (the relay is symmetric about the parents' shared axis,
    which such a scan turns the light about), as the trace by hand."""
    state = example_with()
    light = state.fields[field_at(state, angle_deg)]
    (wave,) = trace_wavefronts(state, [light], 65)
    by_hand_miss, by_hand_rms = independent_relay(relay.AT_FOCI, "U", angle_deg, 2.5, 61)
    assert by_hand_miss < 1e-9
    assert wave.against_plane_wave().rms_waves == pytest.approx(by_hand_rms, rel=0.01)
    assert by_hand_rms == pytest.approx(0.0074, abs=0.0001)


@pytest.mark.parametrize("layout", [relay.AT_FOCI, relay.ON_AXES])
def test_the_oap_size_needed_matches_the_independent_trace(layout):
    """``chief_ray_offset_mm``: how far from OAP 1's middle (across its parent axis) the chief
    ray of the largest angle meets it, as the trace by hand finds. PSE: 2 RFL sin(a / 2) across
    the OAPs' plane; on the axes a little under RFL tan(a) (17.37 mm, not 17.63). In the plane
    the face is tilted to the ray, so it is met farther out on one side: on the axes 20.94 mm,
    where RFL tan(a) would say 17.63."""
    inputs = {**example_with().instruments[1].inputs, "layout": layout}
    if layout == relay.AT_FOCI:  # the parent axis +x through the pivot, its focus
        vertex, towards_focus = np.array([-0.5 * RFL_MM, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    else:  # the parent axis vertical, through the focus half way to OAP 2
        vertex, towards_focus = np.array([RFL_MM, -1.5 * RFL_MM, 0.0]), np.array([0.0, 1.0, 0.0])
    offsets = {}
    for axis in ("x", "y"):
        offset_mm = relay.chief_ray_offset_mm({**inputs, "scanner_1_axis": axis})
        angle = math.radians(inputs["scanner_1_max_angle_deg"])
        if axis == "x":
            directions = [np.array([0.0, -math.cos(angle), math.sin(angle)])]
        else:
            directions = [
                np.array([sign * math.sin(angle), -math.cos(angle), 0.0]) for sign in (-1, 1)
            ]
        hits, _ = reflect_off_paraboloid(
            np.zeros((len(directions), 3)),
            np.array(directions),
            vertex,
            towards_focus,
            0.5 * RFL_MM,
            np.array([0.0, -RFL_MM, 0.0]),
        )
        across = [hit - np.array([0.0, -RFL_MM, 0.0]) for hit in hits]
        by_hand = max(
            float(np.linalg.norm(a - (a @ towards_focus) * towards_focus)) for a in across
        )
        assert offset_mm == pytest.approx(by_hand, rel=1e-12)
        offsets[axis] = offset_mm
    if layout == relay.AT_FOCI:
        assert offsets["x"] == pytest.approx(2.0 * RFL_MM * math.sin(math.radians(5.0)))
    else:
        assert offsets["x"] == pytest.approx(17.3668, abs=1e-4)
        assert offsets["y"] == pytest.approx(20.94, abs=0.01)


# ------------------------------------------------- one 90 degree OAP (Figs. 5 and 6)


def single_oap(
    rfl_mm: float, beam_radius_mm: float, from_focus: bool, source_mm: float | None = None
) -> OpticalState:
    """One 90 degree OAP lit by a beam of this radius: along the parent axis (Fig. 5) or
    from the focus (``from_focus``, Fig. 6, the OAP ``collimates``); collimated, or from a point
    ``source_mm`` in front of it. The image plane is at the paraxial focus."""
    state = OpticalModel(empty=True).state
    mirror_z = 2100.0
    settings = fold_mirrors.off_axis_settings(rfl_mm, 90.0, collimates=from_focus)
    state.elements.append(
        fold_mirrors.make_mirror(
            mirror_z, **settings, diameter_mm=4.0 * beam_radius_mm + 5.0, turn_deg=90.0
        )
    )
    if source_mm is None:
        state.source_z = mirror_z - 50.0
        state.fields = [BeamField(diameter_mm=2.0 * beam_radius_mm, wavelength_nm=WAVELENGTH_NM)]
        state.image_z = mirror_z + rfl_mm
    else:
        state.source_z = mirror_z - source_mm
        aperture = math.sin(math.atan(beam_radius_mm / source_mm))
        state.fields = [ObjectPoint(numerical_aperture=aperture, wavelength_nm=WAVELENGTH_NM)]
        state.image_z = mirror_z + rfl_mm * source_mm / (source_mm - rfl_mm)
    return state


def best_focus_rms_waves(state: OpticalState) -> float:
    """The RMS wavefront error (waves) at the best focus (``PupilWave.focus_parabola``)."""
    (wave,) = trace_wavefronts(state, state.fields, 65)
    assert not wave.some_rays_cut
    variance, cross, curvature = wave.focus_parabola()
    return math.sqrt(variance - cross**2 / curvature)


def spot_and_airy_um(state: OpticalState, beam_radius_mm: float) -> tuple[float, float]:
    """The largest distance of a ray from the spot's centroid at its smallest RMS (um) and the
    Airy radius 1.22 lambda N (um), N = RFL / beam diameter: the paper's d.l."""
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", 12)
    rays = trace_rays(optic, launch_rays(state, state.fields[0], optic, pupil_x, pupil_y))
    x, y, cos_x, cos_y, cos_z = (np.asarray(getattr(rays, n), dtype=float) for n in "xyLMN")
    points = np.column_stack([x, y]) - [x.mean(), y.mean()]
    slopes = np.column_stack([cos_x / cos_z, cos_y / cos_z])
    slopes -= slopes.mean(axis=0)
    shift = -np.sum(points * slopes) / np.sum(slopes * slopes)  # the plane of smallest RMS
    spot_um = 1e3 * float(np.max(np.linalg.norm(points + shift * slopes, axis=1)))
    f_number = state.elements[0].focal_length_mm / (2.0 * beam_radius_mm)
    airy_um = 1.22 * WAVELENGTH_NM * 1e-3 * f_number
    return spot_um, airy_um


# The panels of Fig. 6 (R, beam radius, mm) and of Fig. 5.
FIGURE_6 = [(rfl, radius) for rfl in (50.0, 100.0, 150.0) for radius in (1.0, 2.5, 5.0)]
FIGURE_5 = [(100.0, 2.5), (100.0, 5.0), (150.0, 2.5), (150.0, 5.0)]


def test_the_papers_radius_is_the_reflected_focal_length():
    """A 90 degree OAP's RFL is twice its parent focal length, the parent's vertex radius: the
    paper's R. The example's OAPs (RFL 100 mm) have a parent focal length of 50 mm."""
    assert off_axis_parabola.parent_focal_length_mm(100.0, 90.0) == pytest.approx(50.0)
    assert off_axis_parabola.reflected_focal_length_mm(50.0, 90.0) == pytest.approx(100.0)


@pytest.mark.parametrize("rfl_mm, radius_mm", FIGURE_6)
def test_light_from_the_focus_is_diffraction_limited_where_the_paper_says(rfl_mm, radius_mm):
    """Fig. 6, a collimated beam from the focus (the PSE's beams at its OAPs): diffraction
    limited exactly where RFL is at least 25 beam diameters, the paper's rule (f/25 for R = 50
    mm and 1 mm, 0.030 waves; f/30 for 150 and 2.5, 0.052; f/20 for 100 and 2.5 is not, 0.116;
    coma, as the paper says, grows as the cube of the beam's radius over the square of R)."""
    rms = best_focus_rms_waves(single_oap(rfl_mm, radius_mm, from_focus=True))
    f_number = rfl_mm / (2.0 * radius_mm)
    assert (rms < DIFFRACTION_LIMIT_WAVES) == (f_number >= 25.0)
    if (rfl_mm, radius_mm) == (100.0, 2.5):
        assert rms == pytest.approx(0.1163, abs=0.0005)


@pytest.mark.parametrize("rfl_mm, radius_mm", FIGURE_5)
def test_collimated_light_along_the_parent_axis_comes_to_a_perfect_focus(rfl_mm, radius_mm):
    """Fig. 5's light, as its caption describes it: a paraboloid brings a beam along its axis to
    a point, so all four panels are perfect, including (b) and (d), which the paper's rule (RFL
    more than 15 beam diameters) calls not diffraction limited. The next test shows the paper's
    spots are consistent with its 2 m source instead."""
    assert best_focus_rms_waves(single_oap(rfl_mm, radius_mm, from_focus=False)) < 1e-4


@pytest.mark.parametrize(
    "panel, rfl_mm, radius_mm",
    [("a", 100.0, 2.5), ("b", 100.0, 5.0), ("c", 150.0, 2.5), ("d", 150.0, 5.0)],
)
def test_figure_5_spots_are_consistent_with_the_papers_source_2_m_away(panel, rfl_mm, radius_mm):
    """With the paper's source, a point 2 m in front of the OAP (Section 2), the spots are
    consistent with Fig. 5 against the Airy disc: (a) and (c) far inside it, (b) wider (12.8 um
    against 9.6 um), (d) on its edge (13.1 against 14.5, at f/15, the rule's limit). Its rule
    is that of the spot inside the Airy disc: every panel is diffraction limited by the RMS
    wavefront (0.046 waves at most, for (b))."""
    state = single_oap(rfl_mm, radius_mm, from_focus=False, source_mm=2000.0)
    spot_um, airy_um = spot_and_airy_um(state, radius_mm)
    expected_spot_um = {"a": 3.19, "b": 12.83, "c": 3.26, "d": 13.08}[panel]
    assert spot_um == pytest.approx(expected_spot_um, rel=0.01)
    assert (spot_um > airy_um) == (panel == "b")
    assert best_focus_rms_waves(state) < DIFFRACTION_LIMIT_WAVES


# ------------------------------------------------------------------ the PSE's beam (Fig. 10)


def pse_wavefronts(state: OpticalState) -> list[float]:
    """The RMS wavefront error (waves) of every field's beam leaving the relay."""
    waves = trace_wavefronts(state, state.fields, WAVEFRONT_SAMPLES)
    assert not any(wave.some_rays_cut for wave in waves)
    return [wave.against_plane_wave() for wave in waves]


def test_the_pse_is_diffraction_limited_over_the_papers_whole_scan():
    """Fig. 10: f/20 (a 5 mm beam, R = 100 mm), the mirrors turning +/-10 degrees (+/-20
    optical) in both axes, 25 points: every one diffraction limited, 0.0073 waves and a Strehl
    ratio of 0.998, the same at every point. The OAPs are 4 in. across for this scan (79.5 mm
    needed) and the mirrors 10 mm; the back aperture is taken away (the corners of the scan miss
    it, as they would the paper's 10 mm radius)."""
    state = example_with(
        scanner_1_max_angle_deg=20.0,
        scanner_2_max_angle_deg=20.0,
        oap_diameter_mm=101.6,
        mirror_diameter_mm=10.0,
    )
    del state.elements[-1]
    assert len(state.fields) == 25
    assert not any(result.warning for result in instruments.instrument_results(state, 0))
    waves = pse_wavefronts(state)
    rms = [wave.rms_waves for wave in waves]
    assert max(rms) < DIFFRACTION_LIMIT_WAVES
    assert rms == pytest.approx([0.0073] * 25, abs=0.0001)
    assert min(wave.strehl()[0] for wave in waves) > 0.99


def test_the_example_is_diffraction_limited_and_clips_nothing():
    """The example: +/-5 degree mirrors (+/-10 optical), 25 points, each 0.0073 waves; nothing
    clipped and no warning. The OAPs need 4 x 100 sin(5 deg) + 7 = 41.9 mm of their 50.8, and
    the 7 mm scanners are the smallest whole millimetre that clips nothing (6 clips)."""
    state = example_with()
    assert [light.scan_angles_deg for light in state.fields] == [
        (first, second)
        for first in (-10.0, -5.0, 0.0, 5.0, 10.0)
        for second in (-10.0, -5.0, 0.0, 5.0, 10.0)
    ]
    results = {result.name: result for result in instruments.instrument_results(state, 0)}
    assert not any(result.warning for result in results.values())
    assert results["oap_diameter_needed_mm"].value == pytest.approx(
        4.0 * RFL_MM * math.sin(math.radians(5.0)) + 7.0
    )
    rms = [wave.rms_waves for wave in pse_wavefronts(state)]
    assert max(rms) < DIFFRACTION_LIMIT_WAVES
    assert rms == pytest.approx([0.0073] * 25, abs=0.0001)
    smaller = example_with(mirror_diameter_mm=6.0)
    assert any(result.warning for result in instruments.instrument_results(smaller, 0))


def test_a_pse_scanning_in_the_oaps_plane_is_aberrated_and_says_so():
    """The PSE's first scanner turning the beam in the OAPs' plane (axis y) loses the U's
    symmetry: 3.8 waves at 5 degrees optical, and the instrument warns of it. The layout on
    the axes, and the PSE scanning across the plane (the example), do not warn."""
    state = example_with(scanner_1_axis="y", scanner_2_axis="x")
    warnings = [r.name for r in instruments.instrument_results(state, 0) if r.warning]
    assert warnings == ["scan_in_fold_plane"]
    rms = [wave.rms_waves for wave in pse_wavefronts(state)]
    assert rms[field_at(state, 0.0)] == pytest.approx(0.0073, abs=0.0001)
    assert rms[field_at(state, 5.0)] == pytest.approx(3.8, abs=0.05)
    on_axes = example_with(scanner_1_axis="y", scanner_2_axis="x", layout=relay.ON_AXES)
    assert "scan_in_fold_plane" not in [
        r.name for r in relay.results(on_axes.instruments[1].inputs)
    ]


def test_the_example_is_written_to_zmx_with_its_scan_as_configurations(tmp_path):
    """For the Zemax check (evaluation): the PSE is written with one configuration per scan
    point, and read back it is the same relay, whose chief rays all meet the second pivot."""
    state = example_with()
    path = tmp_path / "parabolic_scan_engine.zmx"
    save_zmx(state, path)
    back = load_zmx(str(path), OpticalModel(empty=True).catalog).state
    shape = [
        (type(element), getattr(element, "collimates", None), getattr(element, "turn_deg", None))
        for element in state.elements
    ]
    assert shape == [
        (type(element), getattr(element, "collimates", None), getattr(element, "turn_deg", None))
        for element in back.elements
    ]
    assert [element.z - back.elements[0].z for element in back.elements] == pytest.approx(
        [element.z - state.elements[0].z for element in state.elements]
    )
    assert [light.scan_angles_deg for light in back.fields] == [
        light.scan_angles_deg for light in state.fields
    ]
    assert np.max(misses_mm(back)) < 1e-9
