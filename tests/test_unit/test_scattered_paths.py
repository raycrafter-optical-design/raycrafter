"""Where a tissue phantom's light goes through the design (``core.scattered_paths``), on the
hand-worked 4f relay of ``test_collection``."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import fold_mirrors, scattered_collection
from raycrafter.core.model import OpticalModel
from raycrafter.core.phantom_settings import design_phantom
from raycrafter.core.placement import set_paraxial_lens
from raycrafter.core.scattered_collection import compute_scattered_collection
from raycrafter.core.scattered_paths import MIN_RAYS_PER_FATE, compute_scattered_paths
from raycrafter.core.scattered_rays_at import scattered_rays_at
from raycrafter.core.tissue_scattering import ZINTER_2011_LS100
from tests.test_unit.test_collection import BACK_APERTURE_RADIUS_MM, FOCAL_LENGTH_MM, relay
from tests.test_unit.test_scattered_collection import IN_AIR, POINT

OBA_Z_MM = 2 * FOCAL_LENGTH_MM


@pytest.fixture(autouse=True)
def nothing_kept():
    scattered_collection._kept.clear()


def radius_at(paths, z_mm: float) -> float:
    return float(np.interp(z_mm, paths.z_mm, paths.radius_mm))


def water_relay_model(depth_um: float = 300.0, radius_um: float = 25.0) -> OpticalModel:
    """The relay in water with the Zinter phantom, a small emitter 300 um deep."""
    model = OpticalModel(empty=True)
    model.state = relay(source_medium="WATER")
    model.set_tissue_phantom("ZINTER_2011_LS100")
    model.set_emitter(depth_um=depth_um, radius_um=radius_um)
    return model


def test_a_point_without_scattering_fills_the_cone_its_objective_takes():
    """An isotropic point on the front focal plane, in air: the objective takes the cone tan
    theta <= 10 / 50 and makes it parallel, a ray of angle theta at the height f tan(theta).
    The share inside R is (1 - cos atan(R/f)) / (1 - cos theta_max), so the radius holding 90 %
    is f tan(acos(1 - 0.9 (1 - cos theta_max))), the same up to the tube lens; half of it
    halfway to the objective."""
    paths = compute_scattered_paths(relay(), IN_AIR, POINT)
    theta_max = math.atan(BACK_APERTURE_RADIUS_MM / FOCAL_LENGTH_MM)
    expected = FOCAL_LENGTH_MM * math.tan(math.acos(1.0 - 0.9 * (1.0 - math.cos(theta_max))))
    assert radius_at(paths, FOCAL_LENGTH_MM) == pytest.approx(expected, rel=5e-3)
    assert radius_at(paths, OBA_Z_MM) == pytest.approx(expected, rel=5e-3)
    assert radius_at(paths, 0.5 * FOCAL_LENGTH_MM) == pytest.approx(0.5 * expected, rel=5e-3)
    assert radius_at(paths, 0.0) == pytest.approx(0.0, abs=1e-6)
    assert paths.acceptance_deg == pytest.approx(math.degrees(theta_max), abs=0.1)
    # parallel behind the objective: every collected photon in the first bin
    assert paths.leaving_objective.share[0] == pytest.approx(1.0)
    assert paths.collected == pytest.approx(
        0.5 * (1.0 - math.cos(theta_max)) * paths.photons, rel=0.02
    )
    assert paths.z_mm[0] == pytest.approx(0.0) and paths.z_mm[-1] == pytest.approx(
        4 * FOCAL_LENGTH_MM
    )
    # the sample rays start on the tissue top and come from the collected photons
    assert paths.ray_y_mm.shape[1] == 100
    assert paths.ray_z_mm[0] == pytest.approx(np.zeros(100), abs=1e-9)


def test_more_scattering_widens_the_envelope_and_the_angles():
    """The light leaving the tissue top spreads with scattering, so does the envelope there,
    and the collected light leaves the objective at larger angles."""
    model = water_relay_model()
    phantom, emitter = design_phantom(model.state)
    emitter = replace(emitter, radius_um=1.0, depth_um=300.0)  # a source small beside the spread
    clear = compute_scattered_paths(
        model.state, replace(phantom, scattering_length_um=1000.0), emitter
    )
    turbid = compute_scattered_paths(
        model.state, replace(phantom, scattering_length_um=30.0), emitter
    )
    assert radius_at(turbid, 0.0) > 2.0 * radius_at(clear, 0.0)
    assert radius_at(turbid, model.state.image_z) > radius_at(clear, model.state.image_z)
    assert turbid.leaving_objective.angle_holding(0.9) > clear.leaving_objective.angle_holding(0.9)
    # the shares add up, and the acceptance is the design's, whatever the scattering
    for paths in (clear, turbid):
        assert paths.leaving_tissue.share.sum() == pytest.approx(1.0)
        assert paths.leaving_objective.share.sum() == pytest.approx(1.0)
    assert turbid.acceptance_deg == clear.acceptance_deg


def test_the_envelope_holds_the_ballistic_rays():
    """The rays of the emitter's middle in the inner half of the objective's acceptance lie
    within the envelope at every surface behind the tissue top."""
    model = water_relay_model(radius_um=1.0)
    phantom, emitter = design_phantom(model.state)
    paths = compute_scattered_paths(model.state, phantom, emitter)
    model.state.fields[0].numerical_aperture *= 0.5
    rays = model.trace_fast().paths[0]
    for z_row, y_row in zip(rays.z, rays.y):
        inside = np.isfinite(z_row) & (z_row > 0.0)
        for z_mm, y_mm in zip(z_row[inside], y_row[inside]):
            assert abs(y_mm) <= radius_at(paths, z_mm) + 0.05


def test_the_angles_out_of_the_objective_are_fig_5bs():
    """The same rays and angle as ``scattered_rays_at``'s histogram (Fig. 5b's angle): the
    shares in its 1 degree bins agree, four of ours to one of its."""
    model = water_relay_model()
    phantom, emitter = design_phantom(model.state)
    paths = compute_scattered_paths(model.state, phantom, emitter)
    fig_5b = scattered_rays_at(
        model.state, phantom, emitter, emitter.depth_um, z_mm=OBA_Z_MM
    ).angle_histogram
    ours = paths.leaving_objective.share.reshape(-1, 4).sum(axis=1)
    assert ours == pytest.approx(fig_5b.fraction_of_oba, abs=0.01)


def test_it_shares_the_monte_carlo_with_the_light_delivered(monkeypatch):
    """The default sampling's Stage A runs are kept: the light delivered then runs none."""
    runs = []
    run_stage_a = scattered_collection.escaping_photons
    monkeypatch.setattr(
        scattered_collection,
        "escaping_photons",
        lambda *args, **kwargs: runs.append(1) or run_stage_a(*args, **kwargs),
    )
    model = water_relay_model()
    phantom, emitter = design_phantom(model.state)
    compute_scattered_paths(model.state, phantom, emitter)
    assert len(runs) == 4
    compute_scattered_collection(model.state, phantom, emitter)
    assert len(runs) == 4


def test_a_design_the_phantom_cannot_go_under_gives_why():
    state = relay(source_medium="WATER")
    state.source_medium = scattered_collection.phantom_medium(ZINTER_2011_LS100)
    paths = compute_scattered_paths(state, ZINTER_2011_LS100, POINT)
    assert paths.unavailable_reason and paths.z_mm.size == 0


def test_the_sample_rays_show_where_photons_are_lost():
    """#333: a tube lens only just too small, so about 2 % of the collected photons stop at it: a
    plain random sample of 100 would draw 2 of them, give or take; the stratified sample draws
    at least MIN_RAYS_PER_FATE, whatever the share."""
    model = water_relay_model(radius_um=1000.0)
    set_paraxial_lens(model.state, 2, FOCAL_LENGTH_MM, 28.0)
    tube_lens = model.state.elements[-1]
    phantom, emitter = design_phantom(model.state)
    lost = compute_scattered_collection(model.state, phantom, emitter).depths[0].losses
    assert 0.005 < lost["Paraxial f=+50 mm (element 2)"] < 0.05
    paths = compute_scattered_paths(model.state, phantom, emitter)
    reaches = np.nanmax(paths.ray_z_mm, axis=0)
    lost_at_tube_lens = np.flatnonzero(reaches < model.state.image_z - 1.0)
    assert lost_at_tube_lens.size >= MIN_RAYS_PER_FATE
    assert np.all(reaches[lost_at_tube_lens] <= tube_lens.z + 1e-6)
    assert paths.ray_y_mm.shape[1] == 100


def test_stratified_sample_gives_each_fate_a_few_and_the_rest_in_proportion():
    from raycrafter.core.scattered_paths import _stratified_sample

    fates = np.repeat([0, 1, 2], [9000, 990, 10])
    chosen = _stratified_sample(fates, 100)
    assert chosen.size == 100 and np.all(np.diff(chosen) > 0)
    taken = np.bincount(fates[chosen], minlength=3)
    assert taken[2] >= 3 and taken[1] >= 3
    assert taken[0] > taken[1]
    assert np.array_equal(chosen, _stratified_sample(fates, 100))  # stable
    assert _stratified_sample(fates[:50], 100).size == 50


@pytest.mark.parametrize("turn_deg", [0.0, 90.0])
def test_a_fold_mirror_leaves_the_envelope_as_it_is(turn_deg):
    """A point's light behind the tube lens is a cone that closes on the image plane, so the
    envelope falls in a straight line there. A 45 degree mirror halfway only turns it: the
    photons meet its face up to 5 mm in front of and behind its middle, and the radius is still
    that of the cone at each z."""
    plain = compute_scattered_paths(relay(), IN_AIR, POINT)
    state = relay()
    mirror_z = 3.5 * FOCAL_LENGTH_MM
    state.elements.append(fold_mirrors.make_mirror(mirror_z, diameter_mm=100.0, turn_deg=turn_deg))
    folded = compute_scattered_paths(state, IN_AIR, POINT)
    assert folded.unavailable_reason == "" and folded.collected == plain.collected
    assert np.all(np.diff(folded.z_mm) >= 0.0)
    at_lens = radius_at(plain, 3 * FOCAL_LENGTH_MM)
    behind_lens = folded.z_mm >= 3 * FOCAL_LENGTH_MM
    cone = at_lens * (4 * FOCAL_LENGTH_MM - folded.z_mm[behind_lens]) / FOCAL_LENGTH_MM
    assert np.any(np.isclose(folded.z_mm, mirror_z))
    assert folded.radius_mm[behind_lens] == pytest.approx(cone, abs=1e-6)


def test_photons_that_miss_a_fold_mirror_end_there():
    """A mirror smaller than the beam: the envelope behind it is narrower, and holds as many
    photons as the light delivered counts there."""
    model = water_relay_model()
    mirror_z = 2.5 * FOCAL_LENGTH_MM
    model.state.elements.insert(2, fold_mirrors.make_mirror(mirror_z, diameter_mm=10.0))
    phantom, emitter = design_phantom(model.state)
    paths = compute_scattered_paths(model.state, phantom, emitter)
    assert radius_at(paths, mirror_z + 1.0) < 0.8 * radius_at(paths, mirror_z - 5.0)
    depth = compute_scattered_collection(model.state, phantom, emitter).depths[0]
    behind = next(place for place in depth.places if place.place.startswith("Fold mirror"))
    first_behind = int(np.flatnonzero(paths.z_mm > mirror_z + 1e-6)[0])
    assert paths.going[first_behind] / paths.photons == pytest.approx(
        behind.fraction_of_emitted, abs=1e-3
    )
