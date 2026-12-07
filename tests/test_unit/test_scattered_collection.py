"""Light from a tissue phantom through the objective and on to each place (2p_tissue_phantom
#17, #18), on the hand-worked 4f relays of ``test_collection``."""

import math
from dataclasses import replace

import pytest

from raycrafter.core import collection, scattered_collection
from raycrafter.core.collection import compute_collection
from raycrafter.core.media import medium_index
from raycrafter.core.prescription import model_glass_name
from raycrafter.core.scattered_collection import (
    DETECTOR,
    IMAGE_PLANE,
    OBA,
    OFA,
    compute_scattered_collection,
)
from raycrafter.core.state import BeamField, Detector, DetectorShape, ObjectPoint, PlacedAperture
from raycrafter.core.tissue_scattering import NON_SCATTERING, ZINTER_2011_LS100, Emitter
from raycrafter.core.windows import make_window
from tests.test_unit.test_collection import (
    BACK_APERTURE_RADIUS_MM,
    FIELD_RADIUS_MM,
    FOCAL_LENGTH_MM,
    relay,
)

# The relay's objective takes in every ray within this angle of the axis (in air), wherever it
# starts on the field: its back aperture is on its back focal plane.
ACCEPTED_RAD = math.atan(BACK_APERTURE_RADIUS_MM / FOCAL_LENGTH_MM)
IN_AIR = replace(NON_SCATTERING, name="Non-scattering, n 1", refractive_index=1.0, fresnel=False)
FIELD_DISC = Emitter("disc", radius_um=1000.0 * FIELD_RADIUS_MM)


@pytest.fixture(autouse=True)
def nothing_kept():
    collection._kept.clear()
    scattered_collection._stage_a_kept.clear()


def test_without_scattering_the_objective_collects_its_cone_of_all_the_light():
    """(a) Of an isotropic emitter's light, (1 - cos theta) / 2 leaves the objective."""
    result = compute_scattered_collection(relay(), IN_AIR, FIELD_DISC, photons=100_000)
    oba = result.depths[0].place(OBA)
    expected = 0.5 * (1.0 - math.cos(ACCEPTED_RAD))
    assert oba.fraction_of_emitted == pytest.approx(expected, rel=0.01)
    assert abs(oba.fraction_of_emitted - expected) < 4 * oba.standard_error_of_emitted + 1e-4
    assert [each.place for each in result.depths[0].places] == [
        OFA,
        OBA,
        "Paraxial f=+50 mm",
        IMAGE_PLANE,
    ]
    # A perfect relay delivers all of it; the front lens takes in more than the back aperture.
    assert result.depths[0].place(IMAGE_PLANE).fraction_of_oba == 1.0
    assert result.depths[0].place(OFA).fraction_of_emitted > oba.fraction_of_emitted


def test_without_scattering_a_point_delivers_the_share_compute_collection_finds():
    """(b) A point on the axis, an aperture behind the objective cutting its light: the share
    of the light leaving the objective that reaches the image is the ballistic one."""
    state = relay(PlacedAperture(z=2 * FOCAL_LENGTH_MM + 40.0, diameter_mm=18.0))
    state.fields = [ObjectPoint(numerical_aperture=0.1)]
    ballistic = compute_collection(state)
    point = Emitter("box", size_x_um=0.001, size_y_um=0.001, thickness_um=0.001)
    result = compute_scattered_collection(state, IN_AIR, point, photons=400_000)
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
    # The two apertures have the same name, and their losses are told apart.
    assert "Aperture Ø18 mm (element 2)" in cut.depths[0].losses
    # The losses pool the replicates; the arrivals are the mean of each replicate's share.
    total_lost = sum(cut.depths[0].losses.values())
    delivered = cut.depths[0].place(DETECTOR).fraction_of_oba
    assert total_lost == pytest.approx(1.0 - delivered, abs=2e-3)


def test_a_change_behind_the_objective_traces_only_the_rest(monkeypatch):
    """(d) Stage A runs once; the objective is traced again only when it changes."""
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

    compute_scattered_collection(
        state, ZINTER_2011_LS100, replace(emitter, depth_um=300.0), photons=8_000
    )
    assert (len(stage_a_runs), len(objective_traces)) == (8, 12)  # a new depth is a new run


def coverslip_relay(tissue_index: float):
    """The relay with a 0.17 mm N-BK7 coverslip 1 um after the source plane, the source gap
    filled with a medium of the tissue's index."""
    state = relay()
    state.elements.insert(0, make_window(diameter_mm=25.0, thickness_mm=0.17, z=0.001))
    state.source_medium = model_glass_name(tissue_index, 55.8)
    return state


def test_a_coverslip_after_the_source_refracts_the_light_and_traps_what_it_reflects():
    """Tissue n -> glass -> air: n sin(theta) is kept through the flat layers, so the objective
    takes in sin(theta_tissue) <= sin(theta_air) / n, and light beyond n sin(theta) = 1 is
    totally reflected at the back of the coverslip: (cos theta_c) / 2 of all the light."""
    state = coverslip_relay(1.335)
    index = medium_index(state.source_medium, 520.0)
    phantom = replace(NON_SCATTERING, refractive_index=index, fresnel=False)
    result = compute_scattered_collection(state, phantom, FIELD_DISC, photons=100_000)
    depth = result.depths[0]
    assert result.tissue_top.window == state.elements[0].name
    assert result.tissue_top.z_mm == pytest.approx(0.001)
    assert result.tissue_top.medium_above_index == pytest.approx(
        medium_index("N-BK7", 520.0), abs=1e-6
    )
    inside = math.asin(math.sin(ACCEPTED_RAD) / index)
    assert depth.place(OBA).fraction_of_emitted == pytest.approx(
        0.5 * (1.0 - math.cos(inside)), rel=0.02
    )
    critical = math.asin(1.0 / index)
    assert depth.escape["trapped_above_tissue"] == pytest.approx(
        0.5 * math.cos(critical), abs=0.003
    )
    assert any("totally reflected" in note for note in result.notes)
    assert result.depths[0].place(OFA).place == OFA  # the window is not the objective's front


def test_without_a_coverslip_the_source_gap_is_above_the_tissue():
    """Water dipping: the tissue top is the source plane, the light refracted into the water."""
    state = relay()
    state.source_medium = "WATER"
    result = compute_scattered_collection(state, NON_SCATTERING, FIELD_DISC, photons=20_000)
    top = result.tissue_top
    assert top.window == "" and top.z_mm == state.source_z
    assert top.medium_above_index == pytest.approx(medium_index("WATER", 520.0))
    # n 1.335 into 1.3355 water: nothing to totally reflect
    assert result.depths[0].escape["trapped_above_tissue"] == 0.0


def test_beams_have_no_light_to_collect():
    state = relay()
    state.fields = [BeamField()]
    result = compute_scattered_collection(state, IN_AIR, FIELD_DISC)
    assert result.unavailable_reason and not result.depths
