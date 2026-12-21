"""The scanner relay instrument (#366, ``raycrafter.core.scanner_relay``).

Physics: an ideal 4f relay between two scanning mirrors images the first onto the second, so
the beam does not walk on the second at any scan angle; it scales the beam by f2/f1 and the
first mirror's slopes by f1/f2; and behind a scan lens and tube lens neither scanner walks the
beam on the back aperture, where two close-coupled mirrors d apart walk it d tan(a) (#136).
The second mirror is sized for the beam it receives, f2/f1 times the first, and an element
that clips the bench's beams is named in the results (#405). Then the rules: the layout, the
results, and a rebuild that runs the scanners' checks and makes the scan's fields again (#398).
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import fold_path, instruments, placement, scanner_relay, scanners
from raycrafter.core.field_sweep import compute_back_aperture
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_rays,
)
from raycrafter.core.state import (
    LightGuide,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    ScanPattern,
)

RELAY = scanner_relay.KIND.name
MAX_ANGLE_DEG = 8.0
SECOND_MIRROR = 3  # the element index of the second scanner on an empty bench


def model_with_relay(f1_mm: float = 50.0, f2_mm: float = 50.0, **inputs) -> OpticalModel:
    """An empty bench with a scanner relay whose scanners reach +/- MAX_ANGLE_DEG."""
    model = OpticalModel(empty=True)
    model.add_instrument(
        RELAY,
        {
            "f1_mm": f1_mm,
            "f2_mm": f2_mm,
            "scanner_1_max_angle_deg": MAX_ANGLE_DEG,
            "scanner_2_max_angle_deg": MAX_ANGLE_DEG,
            **inputs,
        },
    )
    return model


def rays_at_element(
    state: OpticalState, element_index: int, pupil_x: list[float], pupil_y: list[float]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Every field's rays (at these pupil points, field by field) where they meet the element's
    first surface, and just before it: x, y, z and the direction cosines L, M, N."""
    optic = build_optic(state)
    launched, _unaimable = launch_fields_reporting(
        state, state.fields, optic, np.asarray(pupil_x), np.asarray(pupil_y)
    )
    trace_rays(optic, join_rays(launched))
    surface = state.surface_range(element_index)[0]
    records = {
        name: np.asarray(getattr(optic.surfaces, name), dtype=float)
        for name in ("x", "y", "z", "L", "M", "N")
    }
    at = {name: values[surface] for name, values in records.items()}
    before = {name: values[surface - 1] for name, values in records.items()}
    return at, before


# ------------------------------------------------------------------ physics


@pytest.mark.parametrize("f1_mm, f2_mm", [(50.0, 50.0), (50.0, 100.0), (100.0, 40.0)])
def test_the_beam_does_not_walk_on_the_second_scanner_at_any_angle(f1_mm, f2_mm):
    """The relay images the first mirror's pivot onto the second's: every chief ray, at every
    combination of the two scanners' angles, meets the second mirror on its pivot."""
    state = model_with_relay(f1_mm, f2_mm).state
    assert len(state.fields) == 9  # 3 x 3 angles, the lines and the outline
    at_mirror, _before = rays_at_element(state, SECOND_MIRROR, [0.0], [0.0])
    np.testing.assert_allclose(np.hypot(at_mirror["x"], at_mirror["y"]), 0.0, atol=1e-9)


@pytest.mark.parametrize("f1_mm, f2_mm", [(50.0, 50.0), (50.0, 100.0), (100.0, 40.0)])
def test_the_first_scanners_slopes_reach_the_second_scaled_by_f1_over_f2(f1_mm, f2_mm):
    """An ideal 4f relay maps a slope tan(a) to -(f1/f2) tan(a); scanner 1 scans in x."""
    state = model_with_relay(f1_mm, f2_mm).state
    _at, before = rays_at_element(state, SECOND_MIRROR, [0.0], [0.0])
    first_angles = np.radians([light.scan_angles_deg[0] for light in state.fields])
    np.testing.assert_allclose(
        before["L"] / before["N"], -(f1_mm / f2_mm) * np.tan(first_angles), atol=1e-12
    )
    np.testing.assert_allclose(before["M"] / before["N"], 0.0, atol=1e-12)
    [angle_result] = [
        result
        for result in scanner_relay.results(state.instruments[1].inputs)
        if result.name == "scan_angle_at_second_mirror_deg"
    ]
    largest_slope = np.max(np.abs(before["L"] / before["N"]))
    assert angle_result.value == pytest.approx(math.degrees(math.atan(largest_slope)), rel=1e-12)


@pytest.mark.parametrize("f1_mm, f2_mm", [(50.0, 50.0), (50.0, 100.0), (100.0, 40.0)])
def test_the_beam_is_scaled_by_f2_over_f1(f1_mm, f2_mm):
    """A collimated beam of diameter d leaves the relay d f2/f1 wide, at every scan angle."""
    state = model_with_relay(f1_mm, f2_mm).state
    beam_mm = state.fields[0].diameter_mm
    rim = np.linspace(0.0, 2.0 * np.pi, 13)[:-1]
    at_mirror, before = rays_at_element(state, SECOND_MIRROR, np.cos(rim), np.sin(rim))
    radii = np.hypot(at_mirror["x"], at_mirror["y"]).reshape(len(state.fields), -1)
    at_rest = next(n for n, light in enumerate(state.fields) if light.scan_angles_deg == (0, 0))
    np.testing.assert_allclose(radii[at_rest], 0.5 * beam_mm * f2_mm / f1_mm, rtol=1e-12)
    # Scanned, the beam is still collimated and f2/f1 as wide across itself.
    directions = np.stack([before["L"], before["M"], before["N"]]).reshape(3, len(state.fields), -1)
    np.testing.assert_allclose(directions - directions[:, :, :1], 0.0, atol=1e-12)
    assert scanner_relay.results(state.instruments[1].inputs)[0].value == f2_mm / f1_mm


def _scan_and_tube_lens(state: OpticalState, scan_mm: float = 40.0, tube_mm: float = 160.0):
    """Put a scan lens f ``scan_mm`` and a tube lens f ``tube_mm`` behind the last element as
    a 4f relay, its front focal plane on the last element, and a back aperture at its back
    focal plane: the objective's back aperture of a scanning microscope. Returns the
    aperture's index."""
    last_z = state.elements[-1].z
    tube_z = last_z + 2.0 * scan_mm + tube_mm
    state.elements += [
        placement.make_paraxial_lens(scan_mm, z=last_z + scan_mm, diameter_mm=100.0),
        placement.make_paraxial_lens(tube_mm, z=tube_z, diameter_mm=100.0),
        PlacedAperture(z=tube_z + tube_mm, diameter_mm=40.0),
    ]
    state.image_z = tube_z + tube_mm + 30.0
    return len(state.elements) - 1


def _select_first_scanners_sweep(state: OpticalState) -> None:
    """Select the field (+max, 0), so that a sweep turns the first scanner alone."""
    state.selected_field_index = next(
        number
        for number, light in enumerate(state.fields)
        if light.scan_angles_deg == (MAX_ANGLE_DEG, 0.0)
    )


def test_neither_scanner_walks_the_beam_on_the_objectives_back_aperture():
    """Behind the relay, a scan lens and tube lens image the second mirror onto the back
    aperture; the relay images the first onto the second, so neither walks the beam there."""
    state = copy.deepcopy(model_with_relay(50.0, 100.0).state)
    aperture_index = _scan_and_tube_lens(state)
    _select_first_scanners_sweep(state)
    result = compute_back_aperture(state, aperture_index)
    assert not result.unavailable_reason
    assert result.max_walk_mm == pytest.approx(0.0, abs=1e-9)  # the first scanner's sweep
    for light, footprint in zip(state.fields, result.field_footprints):
        assert light.scan_angles_deg  # every field is a scan point of both scanners
        assert math.hypot(*footprint.centre) == pytest.approx(0.0, abs=1e-9)


def test_close_coupled_scanners_walk_the_beam_d_tan_a_where_the_relay_gives_none():
    """The same two scanners d apart with no relay (#136): the first walks the beam by
    d tan(a) on the second, which the scan and tube lenses carry to the back aperture with
    their magnification f_tube / f_scan."""
    relay_state = model_with_relay(50.0, 50.0).state
    first, second = (
        copy.deepcopy(element)
        for element in relay_state.elements
        if isinstance(element, PlacedMirror)
    )
    gap_mm = 12.0
    first.z, second.z = 100.0, 100.0 + gap_mm
    for mirror in (first, second):
        mirror.assembly_id, mirror.locked_to_next = None, False
    state = OpticalState(
        elements=[first, second],
        # A 2 mm beam, so that the walk does not take it off the 10 mm second mirror.
        fields=[replace(light, diameter_mm=2.0) for light in relay_state.fields],
        source_z=0.0,
        source_gap_locked=False,
    )
    scan_mm, tube_mm = 40.0, 160.0
    aperture_index = _scan_and_tube_lens(state, scan_mm, tube_mm)
    _select_first_scanners_sweep(state)
    result = compute_back_aperture(state, aperture_index)
    expected = (tube_mm / scan_mm) * gap_mm * math.tan(math.radians(MAX_ANGLE_DEG))
    assert result.max_walk_mm == pytest.approx(expected, rel=1e-6)
    for light, footprint in zip(state.fields, result.field_footprints):
        first_deg = light.scan_angles_deg[0]
        walk_mm = (tube_mm / scan_mm) * gap_mm * abs(math.tan(math.radians(first_deg)))
        assert math.hypot(*footprint.centre) == pytest.approx(walk_mm, abs=1e-6)


# ------------------------------------------------------------------ layout and results


def test_it_is_two_scanners_at_the_relays_focal_planes():
    state = model_with_relay(50.0, 100.0).state
    first, lens_1, lens_2, second = state.elements
    assert isinstance(first, PlacedMirror) and isinstance(second, PlacedMirror)
    assert isinstance(lens_1, PlacedLens) and isinstance(lens_2, PlacedLens)
    assert [lens_1.z - first.z, lens_2.z - lens_1.z, second.z - lens_2.z] == [50.0, 150.0, 100.0]
    assert (first.turn_deg, second.turn_deg) == (0.0, 90.0)  # x then y
    assert first.scan == scanners.MirrorScan(MAX_ANGLE_DEG, 3, 0.0)
    assert second.scan == scanners.MirrorScan(MAX_ANGLE_DEG, 3, 0.0)
    assert (first.diameter_mm, second.diameter_mm) == (12.0, 24.0)  # the second follows the beam
    # Wide enough for the whole scan: 2 f1 tan(8 deg) + 12 mm x 2, with 10 % to spare.
    expected_mm = 1.1 * (2.0 * 50.0 * math.tan(math.radians(8.0)) + 24.0)
    assert 2.0 * lens_1.semi_aperture == 2.0 * lens_2.semi_aperture == pytest.approx(expected_mm)
    results = {
        result.name: result.value for result in scanner_relay.results(state.instruments[1].inputs)
    }
    assert results["length_mm"] == 300.0
    assert results["mirror_2_diameter_mm"] == 24.0
    assert results["scan_angle_at_second_mirror_deg"] == pytest.approx(
        math.degrees(math.atan(0.5 * math.tan(math.radians(8.0))))
    )


def test_two_scanners_of_one_axis_fold_the_path_in_a_z():
    """The light leaves parallel to the way it came in, in the side view's plane for y."""
    state = model_with_relay(scanner_1_axis="y", scanner_2_axis="y").state
    legs = fold_path.legs(state)
    np.testing.assert_allclose(legs[-1].frame[:, 2], [0.0, 0.0, 1.0], atol=1e-12)
    assert fold_path.is_in_side_plane(state)


def test_a_fractional_number_of_angles_is_refused():
    model = model_with_relay()
    with pytest.raises(ValueError, match="whole number"):
        model.set_instrument_inputs(0, {"scanner_1_angle_count": 2.5})


# ------------------------------------------------------------------ rebuild checks (#398)


def test_a_rebuild_makes_the_scan_fields_again():
    model = model_with_relay()
    model.set_scan_pattern("lines_and_outline")
    model.set_instrument_inputs(0, {"scanner_1_angle_count": 5.0})
    # Lines and outline of 5 x 3 angles: every point of the 5 x 3 grid is on one or the other.
    assert len(model.state.fields) == len(scanners.scan_points(model.state)) == 15
    assert {light.scan_angles_deg[0] for light in model.state.fields} == {-8.0, -4.0, 0.0, 4.0, 8.0}


def test_a_rebuild_with_too_many_fields_is_refused_and_changes_nothing():
    model = model_with_relay()
    model.state.scan_pattern = ScanPattern.GRID
    before = copy.deepcopy(model.state)
    with pytest.raises(ValueError, match="fields"):
        model.set_instrument_inputs(
            0, {"scanner_1_angle_count": 11.0, "scanner_2_angle_count": 11.0}
        )
    assert model.state == before


def test_a_rebuild_is_refused_where_the_design_cannot_scan():
    """The scan mirror on the source plane cannot be on with scanners part way along the path:
    a rebuild of scanning mirrors runs the same check as placing one."""
    model = model_with_relay()
    model.state.scan_mirror.enabled = True  # as a file or an older bench might have it
    with pytest.raises(ValueError, match="scan mirror on the source plane"):
        model.set_instrument_inputs(0, {"f1_mm": 60.0})
    assert model.state.instruments[1].inputs["f1_mm"] == 50.0


def test_placing_it_is_refused_with_a_light_guide():
    model = OpticalModel(empty=True)
    model.state.light_guide = LightGuide()
    with pytest.raises(ValueError, match="laser beam"):
        model.add_instrument(RELAY)
    assert model.state.elements == []


# ------------------------------------------------------------------ mirror 2 and clipping (#405)


@pytest.mark.parametrize(
    "first_mm, magnification, expected_mm",
    [
        (10.0, 1.0, 10.0),  # a 4f relay of equal lenses: the same beam, the same mirror
        (10.0, 2.0, 20.0),  # twice the beam
        (10.0, 0.5, 10.0),  # never smaller than the first
        (10.0, 1.23, 12.5),  # 12.3 mm rounded up to the 0.5 mm step
        (10.3, 1.0, 10.3),  # the first's size kept, not rounded
    ],
)
def test_the_second_mirror_follows_the_beam(first_mm, magnification, expected_mm):
    assert scanner_relay.second_mirror_diameter_mm(first_mm, magnification) == expected_mm


def clip_warnings(state: OpticalState) -> list[str]:
    """The relay's warnings, in words."""
    return [result.text() for result in instruments.instrument_results(state, 0) if result.warning]


def test_with_f2_twice_f1_the_doubled_second_mirror_takes_the_whole_scan():
    """Physics check (#405): with f2 = 2 f1 the beam leaves the relay twice as wide. On a second
    mirror the size of the first (as before #405) the relay's own trace loses the rim of the
    beam there, and the results say so; on the auto-sized one, twice the first, nothing is
    lost and there is no warning. The 12 mm mirrors hold a 10 mm beam over the whole 8 degree
    scan, which tilts the mirror's face against the beam by up to 4 degrees more."""
    state = model_with_relay(50.0, 100.0, mirror_diameter_mm=12.0).state
    assert state.fields[0].diameter_mm == 10.0
    assert state.elements[SECOND_MIRROR].diameter_mm == 24.0
    assert clip_warnings(state) == []

    state.elements[SECOND_MIRROR].diameter_mm = 12.0  # the old sizing: one size for both
    assert clip_warnings(state) == ["mirror 2 clips the beam"]
    [clipped] = [
        result
        for result in instruments.instrument_results(state, 0)
        if result.name == "clipped_at_mirror_2"
    ]
    assert 0.0 < clipped.value <= 1.0


def test_a_beam_wider_than_the_first_mirror_is_named_first():
    """A warning, not a refusal; warnings come before the other results, in the light's order.

    The beam is launched across mirror 1's face, so what that face cuts off is counted there
    (``instrument_clipping._cut_by_first_face``): the rim rays of the 14 mm beam outside the
    12 mm face. What it passes may still be clipped by mirror 2, seen narrower at its own scan
    angle in this 1:2 relay (an 11 mm beam loses some there too)."""
    model = model_with_relay(50.0, 100.0, mirror_diameter_mm=12.0)
    model.state.fields = [replace(light, diameter_mm=14.0) for light in model.state.fields]
    results = instruments.instrument_results(model.state, 0)
    assert results[0].text() == "mirror 1 clips the beam"
    assert results[0].value == pytest.approx(0.5, abs=0.15)  # half the rim is outside the face
    assert "mirror 1 clips the beam" in instruments.describe(model.state, 1)


def test_a_relay_lens_smaller_than_the_scan_is_named():
    """The lenses are sized for the scan; one made smaller (as a file could hold) clips the
    edge of the scan, and the results name it."""
    state = model_with_relay(50.0, 100.0, mirror_diameter_mm=12.0).state
    state.elements[1].semi_aperture = 6.0  # the scan reaches 50 tan(8 deg) + 5 = 12 mm out
    assert clip_warnings(state) == ["lens 1 clips the beam"]


def test_a_kind_that_names_no_elements_is_not_traced():
    """The 4f relay and the Newtonian name no elements: a telescope's diagonal shadow is meant
    to block light."""
    model = OpticalModel(empty=True)
    model.add_instrument("relay_4f", {"diameter_mm": 2.0})
    assert not any(result.warning for result in instruments.instrument_results(model.state, 0))


@pytest.mark.parametrize("kind", ["scanner_relay", "oap_scanner_relay"])
def test_the_default_relays_clip_nothing(kind):
    """Placed with its defaults on an empty bench (a 10 mm beam), neither relay warns: the 12 mm
    first mirror holds the beam over the 5 degree scan (``DEFAULT_MIRROR_MM``)."""
    model = OpticalModel(empty=True)
    model.add_instrument(kind)
    assert model.state.fields[0].diameter_mm == 10.0
    assert model.state.elements[0].diameter_mm == scanner_relay.DEFAULT_MIRROR_MM == 12.0
    assert clip_warnings(model.state) == []
