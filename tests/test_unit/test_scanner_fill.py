"""A laser that overfills a scanner: the face cuts it as the beam sees it (#491 follow-up).

The beam's rays are launched across the face, as the old scan mirror at the source plane did
(#79), so rays at the same height in beams of different angles cross at different z before the
image, as they did in RayCrafter 0.1.0.
"""

import math

import numpy as np
import pytest

from raycrafter.core import OpticalModel, field_sweep, placement, scanners
from raycrafter.core.analysis import trace_fast
from raycrafter.core.beam_profile import ray_weights, set_fill_factor
from raycrafter.core.state import BeamField

FACE_MM = 4.0
SCAN_DEG = 5.0
MIRROR_Z = 40.0


def scanner_bench(beam_mm: float = FACE_MM, profile: str = "gaussian") -> OpticalModel:
    """A beam on a round scanner of ``FACE_MM``, turning the light to +y, with a 4f relay."""
    model = OpticalModel(empty=True)
    mirror = model.add_mirror(turn_deg=90.0)
    mirror.z = MIRROR_Z
    mirror.diameter_mm = FACE_MM
    model.set_beam_profile(profile)
    model.state.fields[0].diameter_mm = beam_mm
    model.set_mirror_scan(0, max_angle_deg=SCAN_DEG, angle_count=3, pivot_depth_mm=0.0)
    model.state.elements.extend(
        [
            placement.make_paraxial_lens(50.0, z=MIRROR_Z + 50.0, diameter_mm=60.0),
            placement.make_paraxial_lens(50.0, z=MIRROR_Z + 150.0, diameter_mm=60.0),
        ]
    )
    model.state.image_z = MIRROR_Z + 250.0
    return model


def old_scan_mirror_bench() -> OpticalModel:
    """The same, with the scan mirror of the source plane (#79) in place of the scanner."""
    model = OpticalModel(empty=True)
    model.state.fields[0].diameter_mm = FACE_MM
    model.set_scan_mirror(
        True, minor_diameter_mm=FACE_MM, max_scan_angle_deg=SCAN_DEG, angle_count=3
    )
    source_z = model.state.source_z
    model.state.elements.extend(
        [
            placement.make_paraxial_lens(50.0, z=source_z + 50.0, diameter_mm=60.0),
            placement.make_paraxial_lens(50.0, z=source_z + 150.0, diameter_mm=60.0),
        ]
    )
    model.state.image_z = source_z + 250.0
    return model


def crossing_heights_mm(model: OpticalModel, pivot_z_mm: float) -> np.ndarray:
    """The z (mm, from the pivot at ``pivot_z_mm``) where each ray of the first beam crosses the same-height ray
    of the middle beam, after the relay: one per ray."""
    paths = trace_fast(model.state).paths

    def line(path, ray):
        z0, z1 = path.z[-2, ray], path.z[-1, ray]
        slope = (path.y[-1, ray] - path.y[-2, ray]) / (z1 - z0)
        return slope, path.y[-1, ray] - slope * z1

    crossings = []
    for ray in range(paths[0].z.shape[1]):
        slope_a, offset_a = line(paths[0], ray)
        slope_b, offset_b = line(paths[1], ray)
        crossings.append((offset_b - offset_a) / (slope_a - slope_b) - pivot_z_mm)
    return np.array(crossings)


def test_rays_cross_at_different_z_as_with_the_old_scan_mirror():
    """A 4 mm Gaussian beam on a 4 mm scanner (the edge 13.5 % as bright): the beam is as wide
    as the face seen, so it is wider at -5 degrees and narrower at +5, as the old mirror's was."""
    new = crossing_heights_mm(scanner_bench(), MIRROR_Z)
    old_bench = old_scan_mirror_bench()
    old = crossing_heights_mm(old_bench, old_bench.state.source_z)
    assert np.ptp(old) > 1.5  # not one z (mm): rays at one height cross apart, as in 0.1.0
    np.testing.assert_allclose(new, old, atol=0.3)


def test_a_beam_narrower_than_the_face_is_not_cut():
    """An underfilled uniform beam keeps its width: every beam crosses at one z."""
    spread = np.ptp(crossing_heights_mm(scanner_bench(beam_mm=2.0, profile="uniform"), MIRROR_Z))
    assert spread < 0.2  # against 2.1 mm for a beam as wide as the face


def test_the_window_is_the_face_as_the_beam_sees_it():
    model = scanner_bench()
    state = model.state
    first = scanners.scanning_mirrors(state)[0]
    radius_mm = FACE_MM / 2.0
    for light in state.fields:
        across, along = scanners.face_window(state, light)
        incidence = math.radians(first.incidence_deg + 0.5 * light.scan_angles_deg[0])
        assert across == pytest.approx(1.0)
        assert along == pytest.approx(first.half_length_mm * math.cos(incidence) / radius_mm)
    narrow = next(light for light in state.fields if light.scan_angles_deg == (SCAN_DEG,))
    wide = next(light for light in state.fields if light.scan_angles_deg == (-SCAN_DEG,))
    assert scanners.face_window(state, narrow)[1] < 1.0 < scanners.face_window(state, wide)[1]


def test_the_gaussian_at_the_face_edge_is_one_over_e_squared_down_by_the_fill():
    """With the 1/e^2 diameter equal to the face, the edge is exp(-2) = 13.5 % as bright; with
    the beam 0.93 of the face, 10 %."""
    for beam_mm, edge in ((FACE_MM, math.exp(-2.0)), (0.9324 * FACE_MM, 0.1)):
        state = scanner_bench(beam_mm=beam_mm).state
        rest = next(light for light in state.fields if light.scan_angles_deg == (0.0,))
        # The pupil point at the window's edge, across the tilt (x for a mirror turning to +y).
        weights = ray_weights(state, rest, np.array([1.0]), np.array([0.0]))
        across = scanners.face_window(state, rest)[0]
        assert weights[0] == pytest.approx(math.exp(-2.0 * across**2), rel=1e-12)
        assert weights[0] == pytest.approx(edge, abs=2e-3)


@pytest.mark.parametrize(
    "change",
    [
        lambda light: setattr(light, "offset_mm", 1.0),
        lambda light: setattr(light, "vergence_dioptres", 5.0),
    ],
)
def test_an_offset_or_converging_beam_has_no_window(change):
    state = scanner_bench().state
    change(state.fields[0])
    assert scanners.face_window(state, state.fields[0]) is None


def test_a_lens_before_the_scanner_means_no_window():
    state = scanner_bench().state
    state.elements.append(placement.make_paraxial_lens(50.0, z=10.0, diameter_mm=30.0))
    state.elements.sort(key=lambda element: element.z)
    assert scanners.face_window(state, state.fields[0]) is None


def test_a_light_without_scan_angles_has_no_window():
    state = scanner_bench().state
    assert scanners.face_window(state, BeamField(diameter_mm=4.0)) is None


def test_beam_fill_is_the_beam_over_the_face_and_sets_the_width_back():
    model = scanner_bench(beam_mm=0.93 * FACE_MM)
    fill = scanners.beam_fill(model.state)
    assert fill.fraction == pytest.approx(0.93)
    assert fill.gaussian and not fill.rectangular
    assert fill.across_mm == pytest.approx(FACE_MM)
    assert fill.along_mm == pytest.approx(FACE_MM)  # a round face is seen round at 45 degrees
    # A round face and a Gaussian beam: 1 - exp(-2 / fill^2).
    assert fill.power_caught == pytest.approx(1.0 - math.exp(-2.0 / 0.93**2), abs=1e-4)
    assert scanners.beam_width_for_fill(model.state, 1.2) == pytest.approx(1.2 * FACE_MM)


@pytest.mark.parametrize(
    ("fill", "gaussian", "along_over_across", "rectangular", "expected"),
    [
        (1.0, True, 1.0, False, 1.0 - math.exp(-2.0)),  # round: 86.5 %
        (1.5, True, 1.0, False, 1.0 - math.exp(-2.0 / 1.5**2)),  # round: 58.9 %
        # A rectangle: the product of the two directions' shares, erf(sqrt(2) a / w) each.
        (1.0, True, 1.0, True, math.erf(math.sqrt(2.0)) ** 2),  # 91.1 %
        (1.0, True, math.sqrt(2.0), True, math.erf(math.sqrt(2.0)) * math.erf(2.0)),  # 95.0 %
        (1.0, False, 1.0, False, 1.0),  # a uniform beam as wide as a round face: all of it
        (2.0, False, 1.0, False, 0.25),  # twice as wide: a quarter of its area
        # A uniform beam over a square: the square's area over the disc's, 4 a^2 / (pi R^2).
        (2.0, False, 1.0, True, 1.0 / math.pi),
    ],
)
def test_the_power_on_the_face(fill, gaussian, along_over_across, rectangular, expected):
    half_across_mm = 5.0
    caught = scanners.power_on_face(
        fill * half_across_mm,
        gaussian,
        half_across_mm,
        along_over_across * half_across_mm,
        rectangular,
    )
    assert caught == pytest.approx(expected, abs=1e-3)


def test_no_fill_without_a_scanner_or_where_the_scanner_does_not_shape_the_beam():
    assert scanners.beam_fill(OpticalModel(empty=True).state) is None
    state = scanner_bench().state
    for light in state.fields:
        light.offset_mm = 1.0
    assert scanners.beam_fill(state) is None


def header_values(file_path, keyword: str) -> list[str]:
    """The numbers after ``keyword`` on its line of a ZMX file's header."""
    with open(file_path, encoding="utf-8") as file:
        for line in file:
            if line.startswith(keyword + " "):
                return line.split()[1:]
    raise AssertionError(f"no {keyword} line")


def test_the_zmx_export_gives_a_gaussian_beam_on_a_scanner_a_pupil_the_face_can_cut(tmp_path):
    """The file's pupil is 1.5 times the beam's 1/e^2 width and its apodization keeps that width
    (G = 2.25), so Zemax's rays go out as far as RayCrafter's and the scanner's face cuts them."""
    path = tmp_path / "gaussian.zmx"
    scanner_bench().save_zmx(str(path))
    assert float(header_values(path, "ENPD")[0]) == pytest.approx(1.5 * FACE_MM)
    assert float(header_values(path, "GFAC")[0]) == pytest.approx(2.25)


def test_the_zmx_export_of_a_uniform_beam_on_a_scanner_is_as_before(tmp_path):
    path = tmp_path / "uniform.zmx"
    scanner_bench(profile="uniform").save_zmx(str(path))
    assert float(header_values(path, "ENPD")[0]) == pytest.approx(FACE_MM)


def test_the_power_plot_gives_the_share_the_face_passes_at_each_angle():
    """#492: at a fill of 100 % on a round face, 1 - exp(-2) = 86.5 % at rest, less where a
    positive angle makes the face seen narrower; a uniform beam as wide as the face loses
    nothing at rest."""
    result = field_sweep.compute_back_aperture(scanner_bench().state, None, 5.0, 5)
    assert result.mirror_angles_deg == pytest.approx([-5.0, -2.5, 0.0, 2.5, 5.0])
    assert result.mirror_share[2] == pytest.approx(1.0 - math.exp(-2.0), abs=1e-4)
    assert np.all(np.diff(result.mirror_share) < 0.0)
    uniform = field_sweep.compute_back_aperture(
        scanner_bench(profile="uniform").state, None, 5.0, 5
    )
    assert uniform.mirror_share[:3] == pytest.approx([1.0, 1.0, 1.0])
    assert uniform.mirror_share[4] < 0.97


@pytest.mark.parametrize("fill", [1.0, 1.5])
def test_the_share_the_face_passes_is_what_a_clipped_beam_keeps(fill, monkeypatch):
    """#492: the old launch (rays across 1.5 of the 1/e^2 width, the face clipping them in the
    trace) keeps the same share of the beam, within its sampling: the rays it launches hold
    1 - exp(-2 x 1.5^2) of the whole beam's power."""
    new = field_sweep.compute_back_aperture(
        scanner_bench(beam_mm=fill * FACE_MM).state, None, 5.0, 5
    ).mirror_share
    model = scanner_bench(beam_mm=1.5 * fill * FACE_MM)
    set_fill_factor(model.state, 1.0 / 1.5)
    monkeypatch.setattr(scanners, "face_window", lambda state, light: None)
    old = field_sweep.compute_back_aperture(model.state, 1, 5.0, 5).share_inside
    within_launch = 1.0 - math.exp(-2.0 * 1.5**2)
    assert old * within_launch == pytest.approx(new, abs=0.01)


def galvo_pair(fill: float) -> OpticalModel:
    """A Gaussian beam on a GVS002 pair (its 2nd mirror, 8.5 mm long at 45 degrees, is seen
    6.0 mm wide: narrower than the 1st's 9.2 mm), with a wide lens behind it."""
    model = OpticalModel(empty=True)
    model.set_beam_profile("gaussian")
    model.add_scanner("GVS002")
    state = model.state
    first = scanners.scanning_mirrors(state)[0]
    behind = max(element.z for element in state.elements) + 50.0
    state.elements.append(placement.make_paraxial_lens(50.0, z=behind, diameter_mm=80.0))
    state.image_z = behind + 50.0
    for light in state.fields:
        light.diameter_mm = fill * 2.0 * first.half_width_mm
    return model


def test_the_second_scanner_of_a_pair_clips_too(monkeypatch):
    """#493: off the scanners is what the 1st face passes times the share of that left past
    the 2nd, which clips the beam in the trace; inside a back aperture that loses nothing more
    it is the same. The old launch (rays to 1.5 radii, both faces clipping) agrees within 1 %."""
    state = galvo_pair(1.0).state
    lens = len(state.elements) - 1
    result = field_sweep.compute_back_aperture(state, lens, 5.0, 5)
    assert result.mirror_name == "off the scanners"
    first_face = result.launched_share
    assert np.all(result.mirror_share < 0.9 * first_face)  # the 2nd face clips 10 % or more
    assert result.share_inside * first_face == pytest.approx(result.mirror_share, abs=1e-9)

    old_launch = galvo_pair(1.5).state
    set_fill_factor(old_launch, 1.0 / 1.5)
    monkeypatch.setattr(scanners, "face_window", lambda state, light: None)
    old = field_sweep.compute_back_aperture(old_launch, lens, 5.0, 5).share_inside
    within_launch = 1.0 - math.exp(-2.0 * 1.5**2)
    assert old * within_launch == pytest.approx(result.mirror_share, abs=0.01)
