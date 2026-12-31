"""The tolerance reports of designs with no image: light on a detector, and beam expanders (#611)."""

from __future__ import annotations

from dataclasses import replace
from unittest import mock

import pytest

from raycrafter import Bench
from raycrafter.control.tolerance_report_view import (
    OpenToleranceReport,
    ReportSnapshot,
    describe_open_report,
)
from raycrafter.core import (
    assembly_errors,
    bench_tolerances,
    collection_builds,
    collection_phantom,
    examples,
    tolerances,
)
from raycrafter.core.assemblies import make_assembly
from raycrafter.core.bench_tolerances import IMAGE, LIGHT, PARALLEL, judged_by, scene_of_bench
from raycrafter.core.collection_build_errors import ACROSS, ALL_WAYS, ALONG, FIXED, BuildErrors
from raycrafter.core.collection_builds import BuildablePath, simulated
from raycrafter.core.expander_measures import _powered, adjusted_gap
from raycrafter.core.state import Detector, state_to_dict
from raycrafter.core.tolerance_set import INCLUDED_NAMES, ElementTolerances
from raycrafter.report.bench_tolerance import light_report, parallel_report
from raycrafter.report.tolerance_data import data_script, read_data

NOTHING = lambda _share, _text: None  # noqa: E731


@pytest.fixture(scope="module")
def tissue():
    patch = pytest.MonkeyPatch()
    patch.setattr(collection_phantom, "HALF_THE_PHOTONS", 2**14)
    patch.setattr(collection_phantom, "FEWEST_PHOTONS", 2**11)
    patch.setattr(collection_phantom, "PHOTONS_A_RUN", 2**16)
    patch.setattr(collection_phantom, "CHECK_PHOTONS", 2**16)
    patch.setattr(collection_builds, "BUILDS", 24)
    made = Bench(empty=True)
    made.set_finite_object(True)
    made.set_field_wavelengths([520.0])
    made.set_source_medium("WATER")
    made.add_objective(12.5, 0.8, 1.333, working_distance_mm=3.0)
    made.set_tissue_phantom("ZINTER_2011_LS100")
    made.set_emitter(depth_um=300.0, radius_um=400.0)
    back_mm = collection_phantom.start_z_mm(made._state())
    made.add_lens("AC508-075-A", front_z_mm=back_mm + 60.0)
    made.add_lens("ACL25416U-A", front_z_mm=back_mm + 130.0)
    made.set_image_z(back_mm + 155.0)
    made.set_detector(shape="round", diameter_mm=5.0)
    yield made._state()
    patch.undo()


def expander(angle_deg: float = 0.0):
    made = Bench(empty=True)
    made.add_lens("AC254-050-A")
    made.add_lens("AC254-150-A")
    state = made._state()
    state.fields = [replace(state.fields[0], diameter_mm=5.0, angle_deg=angle_deg)]
    made.optimise_gap(0, "collimate")
    return made._state()


def test_what_each_design_is_judged_by(tissue):
    assert judged_by(tissue) == LIGHT
    assert judged_by(expander()) == PARALLEL
    single = Bench(empty=True)
    single.add_lens("AC254-050-A")
    single.autofocus()
    assert judged_by(single._state()) == IMAGE


@pytest.mark.parametrize("behind", ["iris", "mirror"])
def test_one_lens_is_no_beam_expander_whatever_stands_behind_it(behind):
    """An iris or a fold mirror sets nothing parallel."""
    made = Bench(empty=True)
    made.add_lens("AC254-050-A")
    state = made._state()
    z_mm = state.elements[0].back_z + 40.0
    state.fields = [replace(state.fields[0], diameter_mm=5.0)]
    state.image_z = z_mm + 100.0
    lone = expander()  # its light does leave parallel: only the parts are looked at
    if behind == "iris":
        made.add_aperture(z_mm, 12.0)
    else:
        made.add_mirror(z_mm)
    state = made._state()
    assert len(state.elements) == 2 and _powered(state) == [0] and _powered(lone) == [0, 1]
    with pytest.raises(ValueError, match="two lenses"):
        adjusted_gap(state, state.fields)


def test_an_assembly_with_an_objective_says_where_its_limit_is_from():
    state = expander()
    make_assembly(state, 0, 1, "Whole")
    body = next(iter(assembly_errors.bodies(state)))
    with mock.patch.object(tolerances, "is_objective", lambda lens: True):
        assumed = tolerances.body_tolerances(state, body)
        state.tolerances = replace(state.tolerances, objective_decentre_mm=0.3)
        given = tolerances.body_tolerances(state, body)
    assert assumed.basis["decentre_mm"] == tolerances.OBJECTIVE_BASIS
    assert given.decentre_mm == 0.3 and given.basis["decentre_mm"] == tolerances.MOUNTING_BASIS


def test_a_relay_of_tilted_or_scanned_beams_is_no_beam_expander():
    """On the axis alone it would look perfect."""
    assert judged_by(expander(1.0)) == IMAGE
    assert judged_by(examples.relay_4f_galvos_catalogue()) == IMAGE


def test_the_scene_is_the_benchs_own(tissue):
    scene = scene_of_bench(tissue, BuildErrors(), ALONG)
    assert scene.source.field_width_mm == pytest.approx(0.8)
    assert scene.detector.own is not None and scene.wavelengths_nm == (520.0,)
    assert scene.detector_moves == ALONG
    with pytest.raises(ValueError, match="no detector"):
        scene_of_bench(replace(tissue, detector=None), BuildErrors())


def test_the_design_gives_its_own_limits_to_start_with(tissue):
    changed = replace(tissue, tolerances=replace(tissue.tolerances, decentre_mm=0.05))
    assert bench_tolerances.starting_errors(changed).lens_mm == 0.05
    assert bench_tolerances.starting_errors(changed).objective_mm == 1.0


def test_every_way_to_move_the_detector_gains(tissue):
    path = BuildablePath(tissue, scene_of_bench(tissue, BuildErrors()))
    builds = simulated(path, BuildErrors(), moves=ACROSS)
    fixed, along, across, both = map(builds.reaches, (FIXED, ALONG, ACROSS, ALL_WAYS))
    assert fixed <= min(along, across) and max(along, across) <= both
    assert across > fixed  # an objective off its axis moves the light sideways
    assert builds.own_way == builds.across


def test_the_light_report(tissue):
    page, numbers = light_report(tissue, "Mine", BuildErrors(), FIXED, NOTHING)
    assert "Tolerance report: Mine" in page and "Which one to build" not in page
    assert "The detector's mount" in page.replace("&#x27;", "'")
    assert "Strehl" not in page
    reach = numbers["nine_builds_in_ten_reach"]
    assert reach[FIXED] < numbers["perfect_alignment"]
    assert reach[FIXED] <= min(reach[ALONG], reach[ACROSS]) <= reach[ALL_WAYS]


@pytest.mark.parametrize("as_one", [False, True])
def test_the_beam_expander_report(as_one):
    state = expander()
    make_assembly(state, 0, 1, "Whole expander")
    state.tolerances = replace(
        state.tolerances, monte_carlo_builds=12, assemblies_as_one=as_one, source_tilt_deg=0.5
    )
    page, numbers = parallel_report(state, "Wider", NOTHING)
    assert "Tolerance report: Wider" in page and "How sharp a real one is" in page
    assert "Over the colours" not in page  # there is one
    assert "Spacing to be adjustable by" in page
    assert numbers["builds"] == 12 and "\u00b1 30\u2032" in page
    assert numbers["nine_builds_in_ten_reach"] <= numbers["design_strehl"] + 0.05


def test_too_few_builds_are_refused_for_a_beam_expander():
    state = expander()
    state.tolerances = replace(state.tolerances, monte_carlo_builds=0)
    with pytest.raises(ValueError, match="10 or more"):
        parallel_report(state, "", NOTHING)


def test_a_detectors_angles_count_with_its_housing_too(tissue):
    """The NA and the housing of the bench's detector are both kept."""

    def reached(detector) -> float:
        scene = scene_of_bench(replace(tissue, detector=detector), BuildErrors())
        return collection_builds.BuildablePath(tissue, scene).designed

    whole = Detector(part_number="PDA45")
    assert reached(replace(whole, acceptance_na=0.1)) < 0.8 * reached(whole)
    assert reached(replace(whole, acceptance_half_angle_deg=6.0)) < 0.8 * reached(whole)


def test_an_open_light_report_is_stale_once_the_detector_changes(tissue):
    then = state_to_dict(tissue)
    report = OpenToleranceReport({"judged_by": "light on the detector"}, then, "", "window", "", "")
    now = state_to_dict(replace(tissue, detector=replace(tissue.detector, diameter_mm=1.0)))
    assert describe_open_report(ReportSnapshot(report), then)["stale"] is False
    said = describe_open_report(ReportSnapshot(report), now)
    assert said["changed"] == ["detector"] and "the detector" in said["stale_reason"]


def test_the_page_can_be_read_again(tissue):
    data = read_data(data_script({"judged_by": "light on the detector"}, tissue, "Mine"))
    assert data.title == "Mine" and data.result["judged_by"] == "light on the detector"


def test_from_a_fibre_into_a_guide_each_end_has_its_own_name(monkeypatch):
    monkeypatch.setattr(collection_builds, "BUILDS", 12)
    made = Bench(empty=True)
    made.add_lens("ACL2520U-A")
    made.flip_lens(0)
    made.add_lens("ACL2520U-A")
    made.set_light_guide(diameter_mm=1.0, numerical_aperture=0.3)
    back_mm = made._state().elements[-1].back_z
    made.set_image_z(back_mm + 16.0)
    made.set_detector(shape="round", diameter_mm=3.0, acceptance_na=0.5)
    page, _numbers = light_report(made._state(), "", BuildErrors(), FIXED, NOTHING)
    assert "Receiving guide off centre" in page and "Guide off centre" in page
    assert (
        "guide to receiving guide" in page
        and "etector" not in page.split("<body")[1].split("<script")[0]
    )


def test_the_beam_expander_report_says_which_limits_differ_or_are_left_out():
    state = expander()
    first = state.elements[0]
    own = ElementTolerances(decentre_mm=0.01)
    included = [name for name in INCLUDED_NAMES if name != "tilt_deg"]
    state.tolerances = replace(
        state.tolerances,
        monte_carlo_builds=10,
        element_tolerances={first.element_id: own},
        included_tolerances=included,
    )
    said = bench_tolerances.left_out_of_expander(state)
    assert said[0].startswith(f"{first.name}: limits of its own")
    assert said[1].endswith(": tilt")
    page, numbers = parallel_report(state, "", NOTHING)
    assert numbers["notes"] == said and "limits of its own" in page
