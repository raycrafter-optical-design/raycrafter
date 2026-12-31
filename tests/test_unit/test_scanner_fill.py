"""A laser that overfills a scanner: the face cuts it as the beam sees it (#491 follow-up).

The beam's rays are launched across the face, as the old scan mirror at the source plane did
(#79, removed in #482), so rays at the same height in beams of different angles cross at different z before the
image, as they did in RayCrafter 0.1.0.
"""

import math

import numpy as np
import pytest

from raycrafter.core import (
    OpticalModel,
    beam_profile,
    field_sweep,
    placement,
    scanner_parts,
    scanners,
)
from raycrafter.core.analysis import trace_fast
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.state import BeamField, BeamProfile, MirrorShape, OpticalState
from raycrafter.lenscatalog import scanners as scanner_catalogue

FACE_MM = 4.0
SCAN_DEG = 5.0
MIRROR_Z = 40.0


def scanner_bench(beam_mm: float = FACE_MM, profile: str = "gaussian") -> OpticalModel:
    """A beam on a round scanner of ``FACE_MM``, turning the light to +y, with a 4f relay."""
    model = OpticalModel(empty=True)
    mirror = model.add_mirror(turn_deg=90.0)
    mirror.z = MIRROR_Z
    mirror.diameter_mm = FACE_MM
    model.state.fields[0].diameter_mm = beam_mm
    model.set_mirror_scan(0, max_angle_deg=SCAN_DEG, angle_count=3, pivot_depth_mm=0.0)
    model.set_beam_profile(profile)  # after the scan, which makes it Gaussian
    model.state.elements.extend(
        [
            placement.make_paraxial_lens(50.0, z=MIRROR_Z + 50.0, diameter_mm=60.0),
            placement.make_paraxial_lens(50.0, z=MIRROR_Z + 150.0, diameter_mm=60.0),
        ]
    )
    model.state.image_z = MIRROR_Z + 250.0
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


def test_rays_at_one_height_cross_at_different_z():
    """A 4 mm Gaussian beam on a 4 mm scanner (the edge 13.5 % as bright): the beam is as wide
    as the face seen, so it is wider at -5 degrees and narrower at +5, and rays at one height in
    the beams cross apart (199 to 201 mm from the scanner), as the old source-plane scan mirror's
    did (#79, since removed, #482) and RayCrafter 0.1.0's."""
    crossings = crossing_heights_mm(scanner_bench(), MIRROR_Z)
    assert np.ptp(crossings) == pytest.approx(2.13, abs=0.05)  # not one z (mm)
    assert crossings.min() == pytest.approx(198.93, abs=0.05)
    assert crossings.max() == pytest.approx(201.07, abs=0.05)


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
        lambda light: setattr(light, "angle_deg", 1.0),
        lambda light: setattr(light, "vergence_dioptres", 5.0),
    ],
)
def test_an_offset_tilted_or_converging_beam_has_no_window(change):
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
    assert fill.gaussian and not fill.corners_mm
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


def test_a_resonant_scanner_s_elliptical_face_is_seen_as_an_ellipse():
    """A free ellipse (the resonant scanners' faces) is an ellipse, not a rectangle, when the
    power on it is worked out (review before main: it was counted as a rectangle)."""
    state = OpticalState(elements=[], fields=[BeamField(diameter_mm=12.7)], image_z=310.0)
    scanner_parts.insert_scanner(state, scanner_catalogue.find_scanner("CRS 4 kHz"), 30.0)
    state.beam_profile = BeamProfile.GAUSSIAN
    scanners.sync_fields(state)
    state.selected_field_index = 1
    assert state.elements[0].shape == MirrorShape.ELLIPSE_FREE
    face = scanners.face_seen(state, state.selected_field)
    assert not face.rectangular
    beam_radius_mm = 0.5 * state.selected_field.diameter_mm
    face_args = (beam_radius_mm, True, face.half_across_mm, face.half_along_mm)
    as_ellipse = scanners.power_on_face(*face_args, rectangular=False)
    assert as_ellipse < scanners.power_on_face(*face_args, rectangular=True)
    assert scanners.face_power_share(state, state.selected_field) == pytest.approx(as_ellipse)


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
    """#492: a launch across the whole beam (out to 1.5 of its 1/e^2 radii, the face clipping
    the rays in the trace, as #494 launches a beam whose width at the face is not known) keeps
    the same share of the beam, within its sampling: its rays hold 1 - exp(-2 x 1.5^2) of the
    whole beam's power."""
    new = field_sweep.compute_back_aperture(
        scanner_bench(beam_mm=fill * FACE_MM).state, None, 5.0, 5
    ).mirror_share
    model = scanner_bench(beam_mm=fill * FACE_MM)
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
    it is the same. A launch across the whole beam (rays to 1.5 radii, both faces clipping)
    agrees within the sampling of its few rays (``test_scanner_face`` compares many)."""
    state = galvo_pair(1.0).state
    lens = len(state.elements) - 1
    result = field_sweep.compute_back_aperture(state, lens, 5.0, 5)
    assert result.mirror_name == "off the scanners"
    first_face = result.launched_share
    assert np.all(result.mirror_share < 0.93 * first_face)  # the 2nd face clips 7 % or more
    assert result.share_inside * first_face == pytest.approx(result.mirror_share, abs=1e-9)

    old_launch = galvo_pair(1.0).state
    monkeypatch.setattr(scanners, "face_window", lambda state, light: None)
    old = field_sweep.compute_back_aperture(old_launch, lens, 5.0, 5).share_inside
    within_launch = 1.0 - math.exp(-2.0 * 1.5**2)
    assert old * within_launch == pytest.approx(result.mirror_share, abs=0.015)


def test_a_beam_expanded_before_the_scanner_is_cut_by_the_face_as_it_meets_it():
    """#494: a 2x expander (f 10 then f 20) in front of the scanner doubles a beam half as wide
    as the face, so the face passes 1 - exp(-2) of it, as at a fill of 100 %. The beam is
    launched as typed (to 1.5 of its 1/e^2 radii) and the face clips it in the trace."""
    model = scanner_bench(beam_mm=0.5 * FACE_MM)
    state = model.state
    state.elements[0].z = 100.0  # the mirror, behind the expander
    state.elements[1].z, state.elements[2].z = 150.0, 250.0
    state.image_z = 350.0
    expander = [
        placement.make_paraxial_lens(10.0, z=40.0, diameter_mm=20.0),
        placement.make_paraxial_lens(20.0, z=70.0, diameter_mm=20.0),
    ]
    state.elements[:0] = expander
    scanners.sync_fields(state)
    light = state.selected_field
    assert scanners.face_window(state, light) is None
    assert scanners.launch_window(state, light) == (1.5, 1.5)
    result = field_sweep.compute_back_aperture(state, 3, SCAN_DEG, 3)
    assert result.mirror_share[1] == pytest.approx(1.0 - math.exp(-2.0), abs=0.01)
    assert result.launched_share[1] == pytest.approx(1.0 - math.exp(-2.0 * 1.5**2))


def test_a_diverging_beam_is_cut_by_the_face_as_wide_as_it_is_there():
    """#494: a beam half as wide as the face, diverging so that it is twice as wide at the
    mirror (h(z) = h (1 - V z / 1000), so V = -1000 / z), meets the face at a fill of 100 %."""
    state = scanner_bench(beam_mm=0.5 * FACE_MM).state
    for light in state.fields:
        light.vergence_dioptres = -1000.0 / (MIRROR_Z - state.source_z)
    assert scanners.face_window(state, state.selected_field) is None
    result = field_sweep.compute_back_aperture(state, 1, SCAN_DEG, 3)
    assert result.mirror_share[1] == pytest.approx(1.0 - math.exp(-2.0), abs=0.01)


def test_fields_that_fill_the_stop_are_set_by_the_stop_and_clipped_by_the_face():
    """#494: the stop sets the beam then, as without scanners; a face narrower than that beam
    clips it in the trace, which the back aperture's share counts."""
    model = scanner_bench(beam_mm=FACE_MM)
    state = model.state
    model.set_stop(1)  # the first lens of the relay, 60 mm across: a beam far wider than the face
    model.set_fields_fill_stop(True)
    assert scanners.launch_window(state, state.selected_field) is None
    result = field_sweep.compute_back_aperture(state, 2, SCAN_DEG, 3)
    assert result.mirror_share.size == 0
    assert result.share_inside[1] < 0.5


@pytest.mark.parametrize("profile", ["gaussian", "uniform"])
@pytest.mark.parametrize("part_number", ["CRS 8 kHz", "GVS002"])
def test_a_lens_search_says_the_same_of_a_beam_as_the_bench(part_number, profile):
    """The fill and the power beside the beam's width in the search's form (#635)."""
    model = OpticalModel(empty=True)
    entry = scanner_catalogue.find_scanner(part_number)
    model.add_scanner(part_number)
    model.set_field_values(0, {"diameter_mm": 4.0})
    model.set_beam_profile(profile)
    on_bench = scanners.beam_fill(model.state)
    in_search = scanner_parts.part_beam_fill(entry.part_number, 4.0, profile)
    assert in_search == on_bench
    assert in_search.beam_mm == pytest.approx(4.0)


def test_the_fill_and_power_of_a_gaussian_beam_on_a_resonant_scanner():
    """4 mm on the 5.5 mm wide face: 73 %, and nearly all the power by the closed form."""
    fill = scanner_parts.part_beam_fill("CRS 8 kHz", 4.0, "gaussian")
    round_face = 1.0 - math.exp(-2.0 * (5.5 / 4.0) ** 2)
    assert fill.fill_percent == 73
    assert fill.power_caught == pytest.approx(round_face, abs=0.005)


def test_the_rim_is_whole_on_an_elliptical_face_that_turns_about_a_point_behind_it():
    """The turn moves the face off the beam's centre: rays launched round the centre missed it on
    one side, so the footprint drew half rings for a resonant scanner."""
    model = OpticalModel(empty=True)
    model.add_scanner("CRS 8 kHz")
    model.set_field_values(0, {"diameter_mm": 4.0})
    model.set_beam_profile("gaussian")
    state = model.state

    planes, _ = field_sweep.trace_to_surface(state, None, list(state.fields))

    assert any(light.scan_angles_deg[0] != 0.0 for light in state.fields)
    for plane in planes:
        assert np.isfinite(plane.rim_x).all()


def test_the_fill_factor_does_nothing_to_a_beam_on_a_scanner():
    model = OpticalModel(empty=True)
    assert beam_profile.fill_factor_applies(model.state)
    model.add_scanner("CRS 8 kHz")
    assert not beam_profile.fill_factor_applies(model.state)
