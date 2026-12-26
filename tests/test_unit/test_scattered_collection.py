"""Light from a tissue phantom through the objective and on to each place (2p_tissue_phantom
#17, #18), on the hand-worked 4f relays of ``test_collection``."""

import math
import threading
import time
from dataclasses import replace

import numpy as np
import pytest
from scipy import integrate

from raycrafter.core import collection, examples, phantom_settings, scattered_collection
from raycrafter.core.collection import compute_collection
from raycrafter.core.materials import AIR
from raycrafter.core.media import medium_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.prescription import model_glass_name
from raycrafter.core.scattered_collection import (
    DETECTOR,
    IMAGE_PLANE,
    OBA,
    OFA,
    TissueTop,
    compute_scattered_collection,
)
from raycrafter.core.state import BeamField, Detector, DetectorShape, ObjectPoint, PlacedAperture
from raycrafter.core.tissue_scattering import (
    NON_SCATTERING,
    ZINTER_2011_LS100,
    Emitter,
    fresnel_reflectance,
)
from raycrafter.core.windows import make_window
from tests.test_unit.test_black_box_reversed_speed import collecting_bench
from tests.test_unit.test_collection import (
    BACK_APERTURE_RADIUS_MM,
    FIELD_RADIUS_MM,
    FOCAL_LENGTH_MM,
    relay,
)
from tests.test_unit.test_tissue_scattering import face_reflectances, incoherent_transmission

# The relay's objective takes in every ray within this angle of the axis (in air), wherever it
# starts on the field: its back aperture is on its back focal plane.
ACCEPTED_RAD = math.atan(BACK_APERTURE_RADIUS_MM / FOCAL_LENGTH_MM)
IN_AIR = replace(NON_SCATTERING, name="Non-scattering, n 1", refractive_index=1.0, fresnel=False)
FIELD_DISC = Emitter("disc", radius_um=1000.0 * FIELD_RADIUS_MM)
POINT = Emitter("box", size_x_um=0.001, size_y_um=0.001, thickness_um=0.001)
TUBE_LENS = "Paraxial f=+50 mm (element 2)"


def cone_share(half_angle_rad: float) -> float:
    """The share of an isotropic emitter's light in a cone about the axis."""
    return 0.5 * (1.0 - math.cos(half_angle_rad))


@pytest.fixture(autouse=True)
def nothing_kept():
    scattered_collection._kept.clear()


def test_without_scattering_the_objective_collects_its_cone_of_all_the_light():
    """(a) Of an isotropic emitter's light, (1 - cos theta) / 2 leaves the objective."""
    result = compute_scattered_collection(relay(), IN_AIR, FIELD_DISC, photons=100_000)
    oba = result.depths[0].place(OBA)
    expected = cone_share(ACCEPTED_RAD)
    assert oba.fraction_of_emitted == pytest.approx(expected, rel=0.01)
    assert abs(oba.fraction_of_emitted - expected) < 4 * oba.standard_error_of_emitted + 1e-4
    assert [each.place for each in result.depths[0].places] == [OFA, OBA, TUBE_LENS, IMAGE_PLANE]
    # A perfect relay delivers all of it.
    assert result.depths[0].place(IMAGE_PLANE).fraction_of_oba == 1.0


def test_the_front_aperture_takes_in_the_cone_of_the_front_lens():
    """The OFA of a point on the axis: the objective is a Ø40 ideal lens 50 mm away."""
    result = compute_scattered_collection(relay(), IN_AIR, POINT, photons=100_000)
    front = result.depths[0].place(OFA)
    assert front.fraction_of_emitted == pytest.approx(cone_share(math.atan(20.0 / 50.0)), rel=0.01)
    assert front.z_mm == FOCAL_LENGTH_MM


def test_the_photons_are_rounded_up_to_a_power_of_two_per_replicate():
    result = compute_scattered_collection(relay(), IN_AIR, POINT, photons=100_000)
    assert result.depths[0].photons == 4 * 32_768
    assert "131072 photons" in result.notes[0]


def test_without_scattering_a_point_delivers_the_share_compute_collection_finds():
    """(b) A point on the axis, an aperture behind the objective cutting its light: the share
    of the light leaving the objective that reaches the image is the ballistic one."""
    state = relay(PlacedAperture(z=2 * FOCAL_LENGTH_MM + 40.0, diameter_mm=18.0))
    state.fields = [ObjectPoint(numerical_aperture=0.1)]
    ballistic = compute_collection(state)
    result = compute_scattered_collection(state, IN_AIR, POINT, photons=400_000)
    image = result.depths[0].place(IMAGE_PLANE)
    assert ballistic.geometric < 0.98  # it does cut
    uncertainty = math.hypot(ballistic.standard_error, image.standard_error_of_oba)
    assert abs(image.fraction_of_oba - ballistic.geometric) < 4 * uncertainty + 2e-3


def test_an_aperture_or_a_detector_never_adds_light():
    """(c) The same photons, with more to stop them: no place gets more."""
    phantom, emitter = ZINTER_2011_LS100, Emitter("box", depth_um=200.0)
    plain = compute_scattered_collection(relay(), phantom, emitter, photons=20_000)
    cut_state = relay(PlacedAperture(z=2 * FOCAL_LENGTH_MM + 40.0, diameter_mm=18.0))
    cut_state.elements.insert(3, PlacedAperture(z=2 * FOCAL_LENGTH_MM + 45.0, diameter_mm=18.0))
    cut_state.detector = Detector(DetectorShape.ROUND, diameter_mm=0.5)
    cut = compute_scattered_collection(cut_state, phantom, emitter, photons=20_000)
    before = {each.place: each.fraction_of_emitted for each in plain.depths[0].places}
    after = {each.place: each.fraction_of_emitted for each in cut.depths[0].places}
    assert after[OFA] == before[OFA] and after[OBA] == before[OBA]
    assert after[IMAGE_PLANE] < before[IMAGE_PLANE]
    arrivals = [each.fraction_of_emitted for each in cut.depths[0].places[1:]]
    assert arrivals == sorted(arrivals, reverse=True)
    assert after[DETECTOR] <= after[IMAGE_PLANE]
    # The two apertures have the same name; places and losses tell them apart.
    assert "Aperture Ø18 mm (element 2)" in after and "Aperture Ø18 mm (element 3)" in after
    assert "Aperture Ø18 mm (element 2)" in cut.depths[0].losses
    # The losses pool the replicates; the arrivals are the mean of each replicate's share.
    total_lost = sum(cut.depths[0].losses.values())
    delivered = cut.depths[0].place(DETECTOR).fraction_of_oba
    assert total_lost == pytest.approx(1.0 - delivered, abs=2e-3)


def test_a_change_behind_the_objective_traces_only_the_rest(monkeypatch):
    """(d) Stage A runs once; the objective is traced again only when it changes, for every
    depth of a sweep."""
    stage_a_runs, objective_traces = [], []
    run_stage_a = scattered_collection.escaping_photons
    trace = scattered_collection._traced_replicate
    monkeypatch.setattr(
        scattered_collection,
        "escaping_photons",
        lambda *args, **kwargs: stage_a_runs.append(1) or run_stage_a(*args, **kwargs),
    )
    monkeypatch.setattr(
        scattered_collection,
        "_traced_replicate",
        lambda *args: objective_traces.append(1) or trace(*args),
    )
    state, emitter = relay(), Emitter("box", depth_um=100.0)
    first = compute_scattered_collection(state, ZINTER_2011_LS100, emitter, photons=8_000)
    assert (len(stage_a_runs), len(objective_traces)) == (4, 4)

    state.detector = Detector(DetectorShape.ROUND, diameter_mm=1.0)
    behind = compute_scattered_collection(state, ZINTER_2011_LS100, emitter, photons=8_000)
    assert (len(stage_a_runs), len(objective_traces)) == (4, 4)
    assert behind.depths[0].place(OBA) == first.depths[0].place(OBA)
    assert (
        behind.depths[0].place(DETECTOR).fraction_of_emitted
        < first.depths[0].place(IMAGE_PLANE).fraction_of_emitted
    )

    state.elements[1].diameter_mm = 10.0  # the objective changes: Stage A is still kept
    smaller = compute_scattered_collection(state, ZINTER_2011_LS100, emitter, photons=8_000)
    assert (len(stage_a_runs), len(objective_traces)) == (4, 8)
    assert (
        smaller.depths[0].place(OBA).fraction_of_emitted
        < first.depths[0].place(OBA).fraction_of_emitted
    )

    # A sweep of 13 depths, then a change behind the objective: all of it is kept.
    depths = [100.0 * number for number in range(13)]
    compute_scattered_collection(state, ZINTER_2011_LS100, emitter, depths, photons=8_000)
    runs, traces = len(stage_a_runs), len(objective_traces)
    assert (runs, traces) == (4 + 12 * 4, 8 + 12 * 4)  # 100 um was kept
    state.detector = Detector(DetectorShape.ROUND, diameter_mm=0.5)
    compute_scattered_collection(state, ZINTER_2011_LS100, emitter, depths, photons=8_000)
    assert (len(stage_a_runs), len(objective_traces)) == (runs, traces)
    assert 0 < scattered_collection._kept.held_bytes < scattered_collection.KEPT_BYTES


def test_the_kept_results_drop_the_oldest_beyond_their_budget():
    kept = scattered_collection._KeptByBytes(budget_bytes=2_500)
    for key in range(3):
        kept.get((key,), lambda: np.zeros(100))  # 800 bytes each
    assert len(kept) == 3
    kept.get((0,), lambda: None)  # used again: now the latest
    kept.get((3,), lambda: np.zeros(100))
    assert len(kept) == 3 and kept.held_bytes == 2_400
    assert kept.get((0,), lambda: "made again") is not None  # (0,) was kept, (1,) was dropped
    assert kept.get((1,), lambda: "made again") == "made again"


def test_threads_asking_for_the_same_key_together_work_it_out_once():
    kept = scattered_collection._KeptByBytes(budget_bytes=10_000)
    calls = []
    started = threading.Event()

    def slow_work():
        calls.append(1)
        started.set()
        time.sleep(0.2)
        return np.zeros(10)

    first = threading.Thread(target=kept.get, args=(("key",), slow_work))
    first.start()
    started.wait(5)
    others = [threading.Thread(target=kept.get, args=(("key",), slow_work)) for _ in range(2)]
    for each in others:
        each.start()
    for each in [first, *others]:
        each.join(5)
    assert len(calls) == 1


def test_a_failed_work_lets_the_next_caller_try_again():
    kept = scattered_collection._KeptByBytes(budget_bytes=10_000)

    def failing():
        raise RuntimeError("no")

    with pytest.raises(RuntimeError):
        kept.get(("key",), failing)
    assert kept.get(("key",), lambda: "made") == "made"


def coverslip_relay(tissue_index: float, gap_mm: float = 0.001, diameter_mm: float = 25.0):
    """The relay with a 0.17 mm N-BK7 coverslip ``gap_mm`` after the source plane, the source
    gap filled with a medium of the tissue's index."""
    state = relay()
    state.elements.insert(0, make_window(diameter_mm=diameter_mm, thickness_mm=0.17, z=gap_mm))
    state.source_medium = model_glass_name(tissue_index, 55.8)
    return state


def test_a_coverslip_after_the_source_refracts_the_light_and_reflects_it_against_the_air():
    """Tissue n -> glass -> air: n sin(theta) is kept through the flat layers, so the objective
    takes in sin(theta_tissue) <= sin(theta_air) / n, and light beyond n sin(theta) = 1 is
    totally reflected at the back of the coverslip (the lowest index of the stack, the air), so
    Stage A sends it back into the tissue to escape later: none is trapped, and without Fresnel
    the share that escapes on its first arrival is (1 - cos theta_c) / 2."""
    state = coverslip_relay(1.335)
    index = medium_index(state.source_medium, 520.0)
    phantom = replace(NON_SCATTERING, refractive_index=index, fresnel=False)
    result = compute_scattered_collection(state, phantom, FIELD_DISC, photons=100_000)
    depth = result.depths[0]
    top = result.tissue_top
    assert top.window == state.elements[0].name and top.z_mm == pytest.approx(0.001)
    (glass, thickness_mm), (air, gap_mm) = top.layers_above
    assert glass == pytest.approx(medium_index("N-BK7", 520.0), abs=1e-6)
    assert thickness_mm == pytest.approx(0.17)
    assert air == 1.0 and gap_mm == pytest.approx(FOCAL_LENGTH_MM - 0.171)  # to the objective
    inside = math.asin(math.sin(ACCEPTED_RAD) / index)
    assert depth.place(OBA).fraction_of_emitted == pytest.approx(cone_share(inside), rel=0.02)
    critical = math.asin(1.0 / index)
    assert depth.escape["escaped_top"] == pytest.approx(cone_share(critical), abs=0.003)
    assert depth.escape["trapped_tir_above_tissue"] == 0.0
    assert not any("totally reflected" in note for note in result.notes)
    assert depth.place(OFA).z_mm == FOCAL_LENGTH_MM  # the window is not the objective's front


def test_a_coverslip_then_an_immersion_are_the_layers_above():
    """Water dipping through a coverslip (the Zinter objective): Stage A reflects at the
    glass and at the water behind it."""
    state = coverslip_relay(1.335)
    state.elements[0].medium_after = "WATER"
    optic = build_optic(collection.objective_only(state))
    tissue_index = medium_index(state.source_medium, 520.0)
    top = scattered_collection.tissue_top(state, optic, 520.0, tissue_index)
    assert np.array(top.layers_above) == pytest.approx(
        np.array(
            (
                (medium_index("N-BK7", 520.0), 0.17),
                (medium_index("WATER", 520.0), FOCAL_LENGTH_MM - 0.171),
            )
        ),
        abs=1e-6,
    )


def test_the_coverslips_back_face_sends_light_back_into_the_tissue():
    """2p_tissue_phantom #32: with Fresnel on, the glass/water face reflects too. Without
    scattering, the share escaping on the first arrival is then below the one-face share, by
    the hemisphere average of what the second face takes."""
    state = coverslip_relay(1.335)
    state.elements[0].medium_after = "WATER"
    index = medium_index(state.source_medium, 520.0)
    phantom = replace(NON_SCATTERING, refractive_index=index, fresnel=True)
    result = compute_scattered_collection(state, phantom, FIELD_DISC, photons=200_000)
    glass, water = medium_index("N-BK7", 520.0), medium_index("WATER", 520.0)
    one_face = integrate.quad(
        lambda mu: (1 - float(fresnel_reflectance(mu, index, glass))) / 2, 0.0, 1.0, limit=200
    )[0]
    two_faces = integrate.quad(
        lambda mu: incoherent_transmission(face_reflectances(mu, index, [glass, water])) / 2,
        0.0,
        1.0,
        limit=200,
    )[0]
    escaped = result.depths[0].escape["escaped_top"]
    assert two_faces < one_face - 0.005
    assert escaped == pytest.approx(two_faces, abs=4 * math.sqrt(0.25 / 200_000))
    assert any("Fresnel reflection at each face" in note for note in result.notes)


def test_a_source_gap_of_another_medium_under_a_coverslip_is_a_layer_too():
    """Review of #317: air in the source gap under a coverslip with water behind it. Stage B
    refracts the light into the air before the coverslip, so Stage A totally reflects what the
    air cannot take: none of it is then trapped between the tissue and the objective."""
    state = coverslip_relay(1.335)
    state.source_medium = AIR
    state.elements[0].medium_after = "WATER"
    phantom = replace(NON_SCATTERING, refractive_index=1.36, fresnel=False)
    result = compute_scattered_collection(state, phantom, FIELD_DISC, photons=20_000)
    assert result.tissue_top.layers_above[0] == (1.0, 0.0)
    assert len(result.tissue_top.layers_above) == 3
    escape = result.depths[0].escape
    assert escape["trapped_tir_above_tissue"] == 0.0
    assert escape["escaped_top"] == pytest.approx(cone_share(math.asin(1.0 / 1.36)), abs=0.01)


def test_moving_the_objective_reuses_stage_a(monkeypatch):
    """Review of #317: the working distance (the last layer's thickness) is not used by Stage
    A, so moving everything behind the coverslip traces only the objective again."""
    stage_a_runs = []
    run_stage_a = scattered_collection.escaping_photons
    monkeypatch.setattr(
        scattered_collection,
        "escaping_photons",
        lambda *args, **kwargs: stage_a_runs.append(1) or run_stage_a(*args, **kwargs),
    )
    for shift_mm in (0.0, 0.5, 1.0):
        state = coverslip_relay(1.335)
        state.elements[0].medium_after = "WATER"
        for element in state.elements[1:]:
            element.z += shift_mm
        compute_scattered_collection(state, ZINTER_2011_LS100, POINT, photons=8_000)
    assert len(stage_a_runs) == 4  # one run per replicate, for the first position only


def test_the_layers_are_taken_up_to_the_objective_one_per_medium():
    """No coverslip, water in the source gap, a filter window and an open aperture in front of
    the objective: water up to the window, its glass, then air, the aperture adding no face."""
    state = relay()
    state.source_medium = "WATER"
    state.elements.insert(0, make_window(diameter_mm=40.0, thickness_mm=1.0, z=30.0))
    state.elements[0].medium_after = AIR
    state.elements.insert(1, PlacedAperture(z=40.0))  # open: no surface
    optic = build_optic(collection.objective_only(state))
    top = scattered_collection.tissue_top(state, optic, 520.0, 1.335)
    assert top.z_mm == state.source_z and top.window == ""
    assert np.array(top.layers_above) == pytest.approx(
        np.array(
            ((medium_index("WATER", 520.0), 30.0), (medium_index("N-BK7", 520.0), 1.0), (1.0, 19.0))
        ),
        abs=1e-6,
    )


def test_the_coverslip_mapping_is_the_one_of_the_flat_layers():
    """The photons' rays, after the coverslip and a gap of air, are where the layers put them:
    direction cosines n_t (L, M), position x + t p / sqrt(n_g^2 - s^2) + d p / sqrt(1 - s^2)
    with p = n_t L, s^2 = p^2 + q^2 (the Cousa's coverslip and 20.006 mm of air, #25)."""
    gap_mm, thickness_mm = 20.006, 0.17
    state = coverslip_relay(1.335, gap_mm=0.005, diameter_mm=60.0)
    objective = collection.objective_only(state)
    optic = build_optic(objective)
    phantom = replace(ZINTER_2011_LS100, refractive_index=medium_index(state.source_medium, 520.0))
    escaped = scattered_collection._stage_a(
        phantom, Emitter("disc", radius_um=500.0), 2000, 3, [(1.0, math.inf)]
    )
    top = scattered_collection.tissue_top(objective, optic, 520.0, phantom.refractive_index)
    rays = scattered_collection._launched(
        objective, optic, escaped, top, phantom.refractive_index, 0.52
    )
    for surface in optic.surfaces.surfaces[:3]:  # the object plane, the glass's two faces
        surface.trace(rays, record=False)
    n_t, n_g = phantom.refractive_index, medium_index("N-BK7", 520.0)
    p, q = n_t * escaped.L, n_t * escaped.M
    s_squared = p**2 + q**2
    assert np.all(s_squared < 1.0)
    for along, direction, expected_direction, start in (
        (rays.x, rays.L, p, escaped.x_mm),
        (rays.y, rays.M, q, escaped.y_mm),
    ):
        assert np.asarray(direction) == pytest.approx(expected_direction, abs=1e-9)
        across = np.asarray(along) + gap_mm * np.asarray(direction) / np.asarray(rays.N)
        expected = (
            start
            + thickness_mm * expected_direction / np.sqrt(n_g**2 - s_squared)
            + gap_mm * expected_direction / np.sqrt(1.0 - s_squared)
        )
        assert across == pytest.approx(expected, abs=1e-6)


def test_the_rays_are_stepped_back_to_cross_the_tissue_top_where_they_escaped():
    """A tissue top 1 mm behind the source plane: launched there, each ray meets it at the
    photon's (x, y)."""
    state = coverslip_relay(1.335, gap_mm=1.0)
    objective = collection.objective_only(state)
    optic = build_optic(objective)
    index = medium_index(state.source_medium, 520.0)
    phantom = replace(ZINTER_2011_LS100, refractive_index=index)
    escaped = scattered_collection._stage_a(
        phantom, Emitter("disc", radius_um=500.0), 2000, 3, [(1.0, math.inf)]
    )
    top = TissueTop(1.0, ((1.52, 0.17), (1.0, math.inf)), index, "coverslip")
    rays = scattered_collection._launched(objective, optic, escaped, top, index, 0.52)
    assert np.all(np.abs(np.asarray(rays.x) - escaped.x_mm) > 0.0)  # they start elsewhere
    for surface in optic.surfaces.surfaces[:2]:  # the object plane, the glass's front
        surface.trace(rays, record=False)
    assert np.asarray(rays.x) == pytest.approx(escaped.x_mm, abs=1e-9)
    assert np.asarray(rays.y) == pytest.approx(escaped.y_mm, abs=1e-9)


def test_tissue_under_air_is_refracted_by_snell_at_its_top():
    """No coverslip, tissue n 1.335 under air: the objective takes in sin(theta_tissue) <=
    sin(theta_air) / n; Stage A has already reflected what cannot leave, so none is trapped."""
    phantom = replace(NON_SCATTERING, refractive_index=1.335, fresnel=False)
    result = compute_scattered_collection(relay(), phantom, FIELD_DISC, photons=100_000)
    inside = math.asin(math.sin(ACCEPTED_RAD) / 1.335)
    depth = result.depths[0]
    assert depth.place(OBA).fraction_of_emitted == pytest.approx(cone_share(inside), rel=0.02)
    assert depth.escape["trapped_tir_above_tissue"] == 0.0


def test_a_window_away_from_the_source_is_not_a_coverslip():
    """Review of #310 (H1): a window 30 mm in front of the objective of a dry relay is not on
    the tissue. It is one of the flat layers above it (#32): light reflected between it and the
    tissue comes back displaced, a ghost that misses the small detector (under 1 %)."""
    plain = relay()
    plain.fields = [ObjectPoint(numerical_aperture=0.1)]
    plain.detector = Detector(DetectorShape.ROUND, diameter_mm=0.2)
    filtered = replace(plain, elements=list(plain.elements))
    filtered.elements.insert(0, make_window(diameter_mm=40.0, thickness_mm=1.0, z=30.0))
    phantom = replace(NON_SCATTERING, fresnel=True)
    for state, layers in ((plain, 1), (filtered, 3)):
        result = compute_scattered_collection(state, phantom, POINT, photons=40_000)
        depth = result.depths[0]
        assert result.tissue_top.z_mm == 0.0 and result.tissue_top.window == ""
        assert result.tissue_top.layers_above[0] == (1.0, 30.0 if layers == 3 else 50.0)
        assert len(result.tissue_top.layers_above) == layers
        on_detector = depth.place(DETECTOR).fraction_of_oba
        assert on_detector == 1.0 if layers == 1 else 0.99 < on_detector < 1.0
        assert depth.escape["trapped_tir_above_tissue"] == 0.0
    assert any("not taken as a coverslip" in note for note in result.notes)


def test_with_no_back_aperture_marked_the_coverslip_is_not_the_objective():
    """Review of #310 (M1): the objective is then the first element that is not a window."""
    state = coverslip_relay(1.335)
    state.elements[2].is_back_aperture = False
    index = medium_index(state.source_medium, 520.0)
    phantom = replace(NON_SCATTERING, refractive_index=index)
    result = compute_scattered_collection(state, phantom, FIELD_DISC, photons=20_000)
    assert result.objective == "Paraxial f=+50 mm"
    assert result.depths[0].place(OFA).z_mm == result.depths[0].place(OBA).z_mm == 50.0
    assert any("no back aperture is marked" in note for note in result.notes)

    only_a_window = coverslip_relay(1.335)
    only_a_window.elements = only_a_window.elements[:1]
    refused = compute_scattered_collection(only_a_window, phantom, FIELD_DISC)
    assert "every element is a window" in refused.unavailable_reason


def test_light_stopped_by_the_coverslips_rim_is_not_called_total_reflection():
    """Review of #310 (M3): a Ø2 mm coverslip over a Ø4 mm emitter."""
    state = coverslip_relay(1.335, diameter_mm=2.0)
    index = medium_index(state.source_medium, 520.0)
    phantom = replace(NON_SCATTERING, refractive_index=index, fresnel=False)
    result = compute_scattered_collection(state, phantom, FIELD_DISC, photons=20_000)
    escape = result.depths[0].escape
    # What escapes (inside the air's critical cone) from beyond r = 1 mm: 3/4 of the disc
    critical = math.asin(1.0 / index)
    assert escape["lost_at_coverslip_rim"] == pytest.approx(0.75 * cone_share(critical), abs=0.01)
    assert escape["trapped_tir_above_tissue"] == 0.0
    assert any("rim of a window" in note for note in result.notes)
    assert not any("totally reflected" in note for note in result.notes)


def test_without_a_coverslip_the_source_gap_is_above_the_tissue():
    """Water dipping: the tissue top is the source plane, the light refracted into the water."""
    state = relay()
    state.source_medium = "WATER"
    result = compute_scattered_collection(state, NON_SCATTERING, FIELD_DISC, photons=20_000)
    top = result.tissue_top
    assert top.window == "" and top.z_mm == state.source_z
    assert np.array(top.layers_above) == pytest.approx(
        np.array(((medium_index("WATER", 520.0), 50.0),))
    )
    # n 1.335 into 1.3359 water: nothing to totally reflect
    assert result.depths[0].escape["trapped_tir_above_tissue"] == 0.0


def test_a_source_gap_of_tissue_with_no_coverslip_is_refused():
    """Review of #310 (L5): nothing then says what is above the tissue (air for a dry
    objective)."""
    state = relay()
    state.source_medium = model_glass_name(1.335, 55.8)
    phantom = replace(NON_SCATTERING, refractive_index=medium_index(state.source_medium, 520.0))
    result = compute_scattered_collection(state, phantom, FIELD_DISC)
    assert "holds the tissue itself" in result.unavailable_reason and not result.depths


# ----------------------------------------------------------------------------- no coverslip
# Rob, 2026-12-08: "We may need to build phantoms without a coverslip." The tissue top is then
# the source plane, and the light leaves it straight into the source gap's medium.


def test_no_coverslip_is_a_coverslip_of_the_medium_above_with_no_thickness():
    """No coverslip under a medium M against a coverslip made of M, 1 nm thick on the source
    plane, with M behind it. What this checks: both designs reduce to the same stack above
    the tissue (one face onto M, so Stage A, run afresh for each, is the same computation),
    and Stage B, which traces the two designs' own surfaces, gives the same arrivals (the
    rays only move 1 nm along the axis). It does not check Stage A against anything else."""
    medium = model_glass_name(1.45, 55.8)  # an immersion gel, say (water's Abbe number)
    phantom = replace(ZINTER_2011_LS100, wavelength_nm=520.0)
    without = relay(source_medium=medium)
    with_coverslip = relay()
    coverslip = make_window(diameter_mm=40.0, thickness_mm=1e-6, material=medium, z=1e-6)
    coverslip.medium_after = medium
    with_coverslip.elements.insert(0, coverslip)
    with_coverslip.source_medium = phantom_settings.phantom_medium(phantom)  # the tissue
    results = []
    for state in (without, with_coverslip):
        scattered_collection._kept.clear()  # Stage A runs again for the second design
        results.append(
            compute_scattered_collection(state, phantom, FIELD_DISC, [0.0, 100.0], photons=16_000)
        )
    assert results[0].tissue_top.window == "" and results[1].tissue_top.window
    assert results[0].tissue_top.layers_above[0][0] == results[1].tissue_top.layers_above[0][0]
    assert len(results[0].tissue_top.layers_above) == len(results[1].tissue_top.layers_above) == 1
    assert not results[0].unavailable_reason  # a gel the phantom did not put there
    for alone, covered in zip(results[0].depths, results[1].depths, strict=True):
        assert alone.escape == pytest.approx(covered.escape, abs=1e-12)
        for place in (OFA, OBA, IMAGE_PLANE):
            assert alone.place(place).fraction_of_emitted == pytest.approx(
                covered.place(place).fraction_of_emitted, abs=2e-4
            )


@pytest.mark.parametrize("above", [AIR, "WATER"])
def test_no_coverslip_conserves_the_light_at_the_tissues_face(above):
    """Non-scattering tissue in a slab, Fresnel on: every photon escapes, is absorbed or is
    lost by the sides or bottom (the shares sum to 1), and the share escaping is the
    hemisphere average of the face's Fresnel transmission, tissue into air or water (what the
    face reflects goes down and out of the bottom)."""
    phantom = replace(NON_SCATTERING, fresnel=True, box_mm=(10.0, 10.0, 1.0))
    state = relay(source_medium=above)
    result = compute_scattered_collection(state, phantom, POINT, photons=100_000, replicates=1)
    escape = result.depths[0].escape
    fates = ("escaped_top", "lost_side", "lost_bottom", "absorbed", "event_cap")
    assert sum(escape[fate] for fate in fates) == pytest.approx(1.0, abs=1e-12)
    n_above = medium_index(above, phantom.wavelength_nm)
    transmitted = integrate.quad(
        lambda mu: (1 - float(fresnel_reflectance(mu, phantom.refractive_index, n_above))) / 2,
        0.0,
        1.0,
        limit=200,
    )[0]
    assert escape["escaped_top"] == pytest.approx(transmitted, abs=4 * math.sqrt(0.25 / 100_000))
    assert escape["trapped_tir_above_tissue"] == 0.0
    depth = result.depths[0]
    assert depth.place(OBA).fraction_of_emitted <= depth.place(OFA).fraction_of_emitted
    assert depth.place(OFA).fraction_of_emitted <= escape["escaped_top"]


def test_no_coverslip_under_air_totally_reflects_beyond_the_critical_angle():
    """Tissue n 1.335 straight under air: the photons that leave are those inside the
    critical angle asin(1 / 1.335) = 48.5 deg, and the rays launched into the air reach out
    to grazing (sin -> 1) with none lost on the way."""
    phantom = replace(NON_SCATTERING, fresnel=False)
    critical = math.asin(1.0 / phantom.refractive_index)
    trace = scattered_collection.objective_trace(relay(), phantom, FIELD_DISC, 65_536)
    escaped = trace.escaped
    angles = np.arccos(escaped.N)
    assert angles.max() < critical and angles.max() > critical - 0.01
    assert escaped.escaped_top / escaped.emitted == pytest.approx(cone_share(critical), abs=0.003)
    assert not trace.totally_reflected.any()
    assert trace.top.layers_above == ((1.0, FOCAL_LENGTH_MM),)


def test_an_immersion_of_the_tissues_own_index_is_not_the_tissue():
    """Water over a phantom of water's index, no coverslip: not refused (water is an immersion
    medium, so it is what is above the tissue); the face between them reflects nothing."""
    water = medium_index("WATER", 520.0)
    phantom = replace(NON_SCATTERING, refractive_index=water, fresnel=True, box_mm=(10, 10, 1.0))
    result = compute_scattered_collection(
        relay(source_medium="WATER"), phantom, POINT, photons=8192
    )
    assert not result.unavailable_reason
    assert result.depths[0].escape["escaped_top"] == pytest.approx(0.5, abs=0.01)


def test_an_index_matched_immersion_with_no_coverslip_is_not_the_tissue():
    """Review of #327 (b): a custom immersion (a model glass of Abbe 50) matched to the
    tissue's index at 520 nm, as for cleared tissue, is what is above the tissue: judged by
    where the medium came from, not by its index."""
    index_d = 1.335
    for _step in range(4):
        index_d += 1.335 - medium_index(model_glass_name(index_d, 50.0), 520.0)
    matched = model_glass_name(round(index_d, 6), 50.0)
    phantom = replace(NON_SCATTERING, refractive_index=1.335, wavelength_nm=520.0)
    assert medium_index(matched, 520.0) == pytest.approx(1.335, abs=1e-5)
    result = compute_scattered_collection(
        relay(source_medium=matched), phantom, POINT, photons=4096
    )
    assert not result.unavailable_reason and result.depths


def test_a_water_like_gel_with_no_coverslip_is_not_the_tissue():
    """Re-review of #327: a gel of nd 1.335 and water's Abbe number 55.8 (the tissue model
    glass's kind, but not matched to the phantom, and not put there by the phantom) over the
    tissue with no coverslip is what is above it."""
    gel = model_glass_name(1.335, 55.8)
    phantom = replace(NON_SCATTERING, wavelength_nm=520.0)
    assert medium_index(gel, 520.0) != pytest.approx(phantom.refractive_index, abs=1e-4)
    result = compute_scattered_collection(relay(source_medium=gel), phantom, POINT, photons=4096)
    assert not result.unavailable_reason and result.depths


def test_beams_have_no_light_to_collect():
    state = relay()
    state.fields = [BeamField()]
    result = compute_scattered_collection(state, IN_AIR, FIELD_DISC)
    assert result.unavailable_reason and not result.depths


COUSA_GAP_MM = 20.006  # from the box's sample-side face to the front of the coverslip


def cousa_behind_a_coverslip():
    """The reversed Cousa as the vendor file has it on its sample side (#25): a 0.17 mm N-BK7
    coverslip 20.006 mm in front of it, the tissue (water's index) under it, the source plane a
    hair in front, the Cousa marked as the objective's back."""
    state = collecting_bench(555.0)._tools.model.state
    box = state.elements[0]
    box.is_back_aperture = True
    window_z = box.z - COUSA_GAP_MM
    state.elements.insert(0, make_window(diameter_mm=25.0, thickness_mm=0.17, z=window_z))
    state.source_medium = "WATER"
    state.source_z = window_z - 0.001
    return state


def test_the_cousa_cannot_say_where_the_photons_are_beyond_its_fitted_field():
    """The Cousa surrogate was fitted to fields of 8.5 degrees (a point 3 mm off the axis). Light
    from a point on the axis, within the NA 0.5 the box takes, is all inside the fit; scattered
    light that leaves the tissue farther out is marked ``outside_fit``, neither passed nor
    blocked (#25)."""
    state = cousa_behind_a_coverslip()
    phantom = replace(ZINTER_2011_LS100, wavelength_nm=555.0, refractive_index=1.3345)
    on_axis = replace(NON_SCATTERING, refractive_index=1.3345, wavelength_nm=555.0)
    ballistic = scattered_collection.objective_trace(state, on_axis, POINT, 4_000)
    sine_in_air = 1.3345 * np.hypot(ballistic.escaped.L, ballistic.escaped.M)
    inside_the_na = sine_in_air < 0.5  # the box's stop: 10 mm = 20 mm * 0.5
    assert inside_the_na.sum() > 100
    assert not np.any(ballistic.outside_fit & inside_the_na)
    assert ballistic.collected[inside_the_na].mean() > 0.95

    deep = Emitter("disc", radius_um=2000.0, depth_um=1000.0)
    traced = scattered_collection.objective_trace(state, phantom, deep, 20_000)
    radius = np.hypot(traced.escaped.x_mm, traced.escaped.y_mm)
    outside, collected = traced.outside_fit, traced.collected
    assert outside.mean() > 0.05  # a good share, although the fit goes to 8.5 degrees
    assert np.mean(radius[outside] > 2.5) > 0.8  # beyond about 20 mm * tan 8.5 degrees
    assert not np.any(outside & collected)
    assert np.mean(radius[collected] < 3.25) > 0.99  # almost nothing is passed from beyond it


def test_the_oba_place_is_at_the_back_of_the_objective():
    """Review of #315: with a box or thick lens as the objective, the OBA is after its last
    surface, as the rays are, not at its front."""
    state = cousa_behind_a_coverslip()
    box = state.elements[1]
    assert box.back_z > box.z
    phantom = replace(NON_SCATTERING, refractive_index=1.3345, wavelength_nm=555.0)
    result = compute_scattered_collection(state, phantom, POINT, photons=4_000)
    assert result.depths[0].place(OBA).z_mm == box.back_z


# ---------------------------------------------------------------- focus about the ideal image


def real_lens_phantom_state():
    """The phantom under water, imaged by an Edmund 67243 asphere (f 9 mm, NA 0.6), an Edmund
    85878 achromat (f 100 mm) and a Thorlabs AC508-075-A, autofocused (a real-lens design: the
    best focus depends on the aperture)."""
    from raycrafter.core import focusing, phantom_settings
    from raycrafter.core.placement import make_lens
    from raycrafter.core.state import ColourRule, OpticalState
    from raycrafter.lenscatalog import edmund_optics, thorlabs

    edmund, thor = edmund_optics.load_lenses(), thorlabs.load_lenses()
    state = OpticalState(
        elements=[
            make_lens(edmund["67243"], 8.0),
            make_lens(edmund["85878"], 60.0),
            make_lens(thor["AC508-075-A"], 260.0),
        ],
        fields=[ObjectPoint(numerical_aperture=0.1)],
        source_z=0.0,
        image_z=400.0,
        source_medium="WATER",
        colour_rule=ColourRule.ANGLE,
    )
    phantom_settings.set_tissue_phantom(state, "ZINTER_2011_LS100")
    phantom_settings.set_emitter(state, depth_um=300.0)
    focusing.autofocus(state)
    return state


def sequential_best_focus_mm(state, depth_um: float, numerical_aperture: float) -> float:
    """The design's own through-focus best focus (behind the image plane positive) for an on-axis
    point ``depth_um`` below the source plane, in water, with a fan of this NA."""
    import copy

    from raycrafter.core import analysis, focus_curves

    deeper = copy.deepcopy(state)
    deeper.source_z -= depth_um / 1000.0
    deeper.fields = [replace(each, numerical_aperture=numerical_aperture) for each in deeper.fields]
    return focus_curves.compute_through_focus(deeper, analysis.trace_fast(deeper)).best_offset


def best_focus_by_kind(state, emitter: Emitter) -> dict[str, float]:
    result = compute_scattered_collection(state, *phantom_of(state, emitter))
    return {name: kind.best_focus_mm for name, kind in result.depths[0].by_kind.items()}


def phantom_of(state, emitter: Emitter):
    from raycrafter.core.phantom_settings import design_phantom

    phantom, _ = design_phantom(state)
    return phantom, emitter


POINT_DISC = Emitter("disc", radius_um=0.5, depth_um=300.0)
WIDE_DISC = Emitter("disc", radius_um=2000.0, depth_um=300.0)  # the default 2 mm one


def test_the_focus_does_not_depend_on_the_emitters_size():
    """#339: the blur is measured about the ideal image of each photon's own emission point, so a
    point and a 2 mm disc give the same best focus (the old RMS about the centroid moved it by
    several mm for the real lens). Tolerances: the relay's scattered light has a flat minimum, a
    real lens's best focus moves with its aperture."""
    relay_state = examples.phantom_relay()
    small, large = (best_focus_by_kind(relay_state, each) for each in (POINT_DISC, WIDE_DISC))
    assert large["ballistic"] == pytest.approx(small["ballistic"], abs=0.1)
    assert large["scattered"] == pytest.approx(small["scattered"], abs=0.5)
    real = real_lens_phantom_state()
    small, large = (best_focus_by_kind(real, each) for each in (POINT_DISC, WIDE_DISC))
    assert large["ballistic"] == pytest.approx(small["ballistic"], abs=1.0)
    assert large["scattered"] == pytest.approx(small["scattered"], abs=1.5)


def test_the_ballistic_best_focus_is_the_sequential_one_of_a_point_at_the_emitters_depth():
    """The ballistic photons come from the emitter's depth, so they focus where a point that deep
    does: 5.6 mm from the focus of the tissue top for a 5x relay (longitudinal magnification
    ~ M^2 x depth). The phantom's ballistic rays fill the objective's whole aperture, so the
    sequential fan is given that NA (n sin of ``compute_scattered_paths``'s acceptance angle),
    not the field's 0.1. Relay: the lenses are ideal, so they agree to 0.1 mm. Real lens: the
    best focus moves 0.6 mm between 0.9 and 1.0 of that NA (the ballistic photons weigh the
    pupil by solid angle, a fan by its height), so 1.2 mm."""
    from raycrafter.core.phantom_settings import design_phantom
    from raycrafter.core.scattered_paths import compute_scattered_paths

    for state, tolerance_mm in (
        (examples.phantom_relay(), 0.1),
        (real_lens_phantom_state(), 1.2),
    ):
        phantom, emitter = design_phantom(state)
        acceptance = compute_scattered_paths(state, phantom, emitter).acceptance_deg
        na = phantom.refractive_index * math.sin(math.radians(acceptance))
        ballistic = best_focus_by_kind(state, POINT_DISC)["ballistic"]
        sequential = sequential_best_focus_mm(state, emitter.depth_um, na)
        assert ballistic == pytest.approx(sequential, abs=tolerance_mm)
        assert abs(sequential) > 0.1  # a deeper point does not focus at the image plane


def test_too_few_ballistic_photons_the_map_is_fitted_on_the_kind_itself_and_a_note_says_so():
    state = examples.phantom_relay()
    deep = Emitter("disc", radius_um=1000.0, depth_um=1200.0)  # nothing ballistic gets out
    kinds = compute_scattered_collection(state, *phantom_of(state, deep)).depths[0].by_kind
    assert kinds["ballistic"].rms_um.size == 0
    assert kinds["scattered"].fit_on == "scattered"
    assert "fewer than" in kinds["scattered"].focus_note
    usual = compute_scattered_collection(state, *phantom_of(state, WIDE_DISC)).depths[0].by_kind
    assert usual["scattered"].fit_on == "ballistic" and usual["scattered"].focus_note == ""


def test_the_best_focus_is_the_rms_one_unless_the_wings_dominate_the_scattered_light():
    kinds = (
        compute_scattered_collection(
            examples.phantom_relay(), *phantom_of(examples.phantom_relay(), WIDE_DISC)
        )
        .depths[0]
        .by_kind
    )
    assert kinds["ballistic"].best_basis == "RMS"
    assert kinds["ballistic"].best_focus_mm == kinds["ballistic"].best_defocus_mm
    scattered = kinds["scattered"]  # a few mm wide blur with a sharp core: RMS 3x the EE50
    assert scattered.rms_um.min() > 1.5 * scattered.ee50_um.min()
    assert scattered.best_basis == "EE50"
    assert scattered.best_focus_mm == scattered.best_ee50_defocus_mm


# ------------------------------------------- the light with glass and coating losses (#540)


def test_each_place_behind_the_objective_has_its_light_less_the_glass_and_coating_losses():
    from raycrafter.core.collection import objective_element_index
    from raycrafter.core.scattered_collection import _with_objective
    from raycrafter.core.scattered_flux import central_shares

    state = real_lens_phantom_state()
    phantom, emitter = phantom_of(state, Emitter("disc", radius_um=50.0, depth_um=300.0))
    result = compute_scattered_collection(state, phantom, emitter, photons=32_768)
    depth = result.depths[0]
    assert depth.losses_reason == ""
    places = {place.place: place for place in depth.places}

    # In front of the objective's back there is none; at it, the objective's own are not counted
    assert math.isnan(places[OFA].with_losses.of_emitted)
    assert places[OBA].with_losses.of_oba == pytest.approx(1.0)
    assert places[OBA].with_losses.of_emitted == pytest.approx(places[OBA].fraction_of_emitted)

    # Behind each lens the light is less than the photons counted, and never grows
    behind = depth.places[depth.places.index(places[OBA]) + 1 :]
    assert all(place.with_losses.of_oba < place.fraction_of_oba for place in behind)
    shares = [place.with_losses.of_oba for place in depth.places[1:]]
    assert shares == sorted(shares, reverse=True)

    # Behind an objective the light is nearly parallel: at the image plane it is, to a third of
    # a point, the photons counted times what the central ray's transmission gives. It is less:
    # the flints of the achromats are thicker, and absorb more, away from the axis.
    marked = _with_objective(state)
    central, _ = central_shares(
        marked, phantom.wavelength_nm, range(objective_element_index(marked) + 1)
    )
    last = depth.places[-1]
    assert last.with_losses.of_oba == pytest.approx(
        last.fraction_of_oba * central.result.total, abs=3e-3
    )
    assert last.with_losses.of_oba <= last.fraction_of_oba * central.result.total + 1e-12
    low, high = last.with_losses.range_of_oba
    assert low <= last.with_losses.of_oba <= high
    assert depth.last_share == last.with_losses.of_oba
    assert last.with_losses.of_emitted / last.with_losses.of_oba == pytest.approx(
        places[OBA].fraction_of_emitted
    )
    assert any("own angle" in note for note in result.notes)
    assert depth.has_unknown_coating


def test_ideal_lenses_lose_nothing_so_the_light_with_losses_is_the_photons_counted():
    state = relay()
    result = compute_scattered_collection(state, IN_AIR, POINT, photons=4096, replicates=2)
    for place in result.depths[0].places[1:]:
        assert place.with_losses.of_oba == pytest.approx(place.fraction_of_oba)
        assert place.with_losses.of_emitted == pytest.approx(place.fraction_of_emitted)
        assert place.with_losses.standard_error_of_emitted == pytest.approx(
            place.standard_error_of_emitted, nan_ok=True
        )


def test_losses_that_are_not_known_leave_the_photons_counted_and_say_why(monkeypatch):
    from raycrafter.core import scattered_collection

    # As for a black box behind the objective that has no measured transmission
    monkeypatch.setattr(
        scattered_collection, "central_shares", lambda *_arguments: (None, "no data for the box")
    )
    result = compute_scattered_collection(relay(), IN_AIR, POINT, photons=2048, replicates=1)
    depth = result.depths[0]
    assert depth.losses_reason == "no data for the box"
    assert all(math.isnan(place.with_losses.of_oba) for place in depth.places)
    assert depth.last_share == depth.places[-1].fraction_of_oba
    assert any("not known (no data for the box)" in note for note in result.notes)


def test_where_a_photon_stopped_is_numbered_in_the_order_of_the_places():
    from raycrafter.core.collection import (
        BESIDE_DETECTOR,
        DETECTOR_HOUSING,
        MISSED_IMAGE,
        OUTSIDE_DETECTOR_NA,
        OUTSIDE_FIT,
        OUTSIDE_IMAGE_OPENING,
    )
    from raycrafter.core.scattered_collection import _LABEL_PREFIX, _stopped_at

    state = relay()  # three elements
    lost_at = np.array(
        [
            "",
            f"{_LABEL_PREFIX}2",
            f"{_LABEL_PREFIX}1 ({OUTSIDE_FIT})",
            MISSED_IMAGE,
            OUTSIDE_IMAGE_OPENING,
            DETECTOR_HOUSING,
            BESIDE_DETECTOR,
            OUTSIDE_DETECTOR_NA,
        ],
        dtype=object,
    )
    assert _stopped_at(state, lost_at).tolist() == [5, 2, 1, 3, 3, 3, 4, 4]


def test_what_a_detectors_housing_stops_is_gone_at_the_image_plane_with_losses_too():
    # The image plane's light is what is past the housing, photons counted or with losses
    state = relay()
    state.detector = Detector(part_number="PMT5101/M", diameter_mm=5.0)
    state.image_z += 30.0  # out of focus: wider than the openings
    result = compute_scattered_collection(state, IN_AIR, POINT, photons=4096, replicates=2)
    depth = result.depths[0]
    assert depth.losses["the detector's housing"] > 0.05
    for place in depth.places[1:]:  # ideal lenses lose nothing
        assert place.with_losses.of_oba == pytest.approx(place.fraction_of_oba)
