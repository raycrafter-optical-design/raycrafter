"""The parabolic scan engine as an instrument (``core.parabolic_scan_engine``), and what an
instrument with scanners and light of its own may do: placed, rebuilt, moved, saved, undone. The
optics are held to the paper in ``test_parabolic_scan_engine_paper``."""

import copy

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import examples, fold_mirrors, instruments, placement, scanner_parts, scanners
from raycrafter.core import parabolic_scan_engine as pse
from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind, InstrumentLight
from raycrafter.core.model import OpticalModel
from raycrafter.core.polarisation import PolarisationKind
from raycrafter.core.state import BeamProfile, ScanPattern
from raycrafter.lenscatalog.scanners import find_scanner
from tests.test_unit.test_hand_built_oap_relays import wavefronts


def placed(kind: str = "parabolic_scan_engine", **inputs) -> OpticalModel:
    """An instrument alone on the bench."""
    model = OpticalModel(empty=True)
    model.add_instrument(kind, inputs)
    return model


def test_it_has_the_mirrors_and_light_of_the_example():
    """The mirrors, beam and 25 scan points of ``examples.parabolic_scan_engine``, which evaluation
    compares with Zemax. The last mirror sends the light the other way, and the beam is a laser's:
    Gaussian, so that the scanners are wider for its faint edge."""
    state, example = placed().state, examples.parabolic_scan_engine()
    shift_mm = state.elements[0].z - example.elements[0].z
    for mine, theirs in zip(state.elements[:4], example.elements[:4], strict=True):
        assert mine.z == pytest.approx(theirs.z + shift_mm)
        assert mine.scan == theirs.scan
        is_scanner = mine.scan is not None
        assert mine.diameter_mm == (10.0 if is_scanner else theirs.diameter_mm)
    assert [mirror.turn_deg for mirror in state.elements[:4]] == [0.0, 90.0, 270.0, 270.0]
    assert [mirror.turn_deg for mirror in example.elements[:4]] == [0.0, 90.0, 270.0, 90.0]
    assert state.fields == example.fields
    assert state.selected_field.scan_angles_deg == (0.0, 0.0)
    assert state.beam_profile == BeamProfile.GAUSSIAN and state.scan_pattern == ScanPattern.GRID
    assert state.source_z == pytest.approx(example.source_z + shift_mm)


def test_an_ideal_scan_lens_stands_one_focal_length_from_the_second_scanner_and_the_image():
    state = placed().state
    scanner, lens = state.elements[3:]
    assert lens.paraxial_focal_length_mm == 100.0 and not any(
        e.is_back_aperture for e in state.elements
    )
    assert lens.z - scanner.z == pytest.approx(100.0)
    assert state.image_z - lens.back_z == pytest.approx(100.0)


def test_a_changed_scan_makes_the_fields_again_and_keeps_the_users_beam():
    model = placed()
    before = copy.deepcopy(model.state)
    for light in model.state.fields:
        light.diameter_mm = 4.0
    model.set_instrument_inputs(1, {"scan_deg": 3.0})
    state = model.state
    assert [e.z for e in state.elements] == pytest.approx([e.z for e in before.elements])
    assert (state.image_z, state.source_z) == pytest.approx((before.image_z, before.source_z))
    assert sorted({light.scan_angles_deg[1] for light in state.fields}) == pytest.approx(
        [-3.0, -1.5, 0.0, 1.5, 3.0]
    )
    assert {light.diameter_mm for light in state.fields} == {4.0}


def test_no_light_is_lost_at_the_widest_scan():
    """The scan lens is wide enough for the corners too."""
    model = placed(scan_deg=pse.MAX_SCAN_DEG)
    assert not any(wavefronts(model.state)[1])
    footprints = model.compute_footprint_diagram(4).footprints
    assert [each.fraction_inside for each in footprints] == pytest.approx([1.0] * 25)


def test_the_scan_points_land_in_a_grid_on_the_image():
    """f tan(angle) from the axis for the middle row and column, each a sharp point."""
    footprints = placed().compute_footprint_diagram("image").footprints
    chief_mm = np.array([each.chief_ray_point for each in footprints])
    assert np.abs(chief_mm).max(axis=0) == pytest.approx(
        [100.0 * np.tan(np.radians(10.0))] * 2, rel=0.03
    )
    assert max(np.ptp(each.x) for each in footprints) < 0.05


def test_behind_something_else_it_leaves_the_light_alone():
    model = OpticalModel()  # with its first lens
    model.add_instrument("parabolic_scan_engine")
    assert {light.wavelength_nm for light in model.state.fields} == {488.0}


def test_its_scanners_change_through_its_input_only_until_detached():
    model = placed()
    with pytest.raises(ValueError, match="change only through its inputs"):
        model.set_mirror_scan(0, True, max_angle_deg=5.0)
    model.detach_instrument(0)
    model.set_mirror_scan(0, True, max_angle_deg=5.0)
    assert max(light.scan_angles_deg[0] for light in model.state.fields) == 5.0


def test_undo_and_a_saved_file_bring_it_back(tmp_path):
    model = placed(scan_deg=8.0)
    model.record_undo_step()
    before = copy.deepcopy(model.state)
    model.set_instrument_inputs(0, {"scan_deg": 2.0})
    model.record_undo_step()
    model.undo()
    assert (model.state.instruments, model.state.fields) == (before.instruments, before.fields)

    model.save_project(tmp_path / "engine.raycrafter")
    opened = OpticalModel()
    opened.load_project(tmp_path / "engine.raycrafter")
    assert opened.state.elements == model.state.elements
    opened.set_instrument_inputs(0, {"scan_deg": 5.0})  # still live


def test_scripts_place_it_and_learn_of_its_paper():
    bench = Bench(empty=True)
    kind = next(k for k in bench.instrument_kinds() if k["kind"] == "parabolic_scan_engine")
    assert kind["publication"]["url"] == "https://doi.org/10.1117/12.903430"
    assert "D. F. van Helden" in kind["publication"]["citation"]
    assert kind["publication"]["licence"] == ""
    instrument = bench.add_instrument("parabolic_scan_engine", scan_deg=6.0)
    assert instrument.inputs == {"scan_deg": 6.0}
    assert instrument.results["mirror_turn_deg"] == 3.0
    assert instrument.warnings == []


# ------------------------------------------------- what other kinds may bring (a made-up one)


def _galvo_in_front_of_a_lens(inputs):
    (galvo,) = scanner_parts.make_scanner(find_scanner("QS7X-AG"), 0.0)
    galvo.scan = scanners.make_scan({"max_angle_deg": inputs["scan_deg"]}, galvo.scan)
    return [galvo, placement.make_paraxial_lens(50.0, z=50.0)]


@pytest.fixture
def galvo_and_lens(monkeypatch) -> str:
    """The name of a kind with a catalogue galvo, polarised light, and its focus under water."""
    kind = InstrumentKind(
        name="galvo_and_lens",
        title="Galvo and lens",
        description="",
        inputs=(InputSpec("scan_deg", "Scan ±", 4.0),),
        build=_galvo_in_front_of_a_lens,
        results=lambda _inputs: [],
        focus_behind_mm=lambda _inputs: 0.5,
        image_medium="WATER",
        light=InstrumentLight(6.0, 910.0, polarised=True),
    )
    monkeypatch.setitem(instruments.KINDS, kind.name, kind)
    return kind.name


def test_a_kind_brings_its_light_and_the_medium_of_its_image(galvo_and_lens):
    state = placed(galvo_and_lens).state
    assert {(f.diameter_mm, f.wavelength_nm) for f in state.fields} == {(6.0, 910.0)}
    assert state.source_polarisation.kind == PolarisationKind.LINEAR
    assert state.elements[-1].medium_after == "WATER"


def test_an_image_in_a_medium_stays_half_a_millimetre_behind_it(galvo_and_lens):
    """In air a rebuild keeps the image plane at least 1 mm off; in a medium it may be nearer."""
    model = placed(galvo_and_lens)
    model.set_instrument_inputs(0, {"scan_deg": 2.0})
    state = model.state
    assert state.image_z - state.elements[-1].back_z == pytest.approx(0.5)
    assert np.max([light.scan_angles_deg for light in state.fields]) == 2.0


def test_a_fold_mirror_may_stand_in_front_of_a_catalogue_galvo(galvo_and_lens):
    """The galvo's outline follows the number of mirrors in front; the instrument is the same."""
    model = placed(galvo_and_lens)
    outline = model.state.elements[0].outline_mm
    model.insert_element(fold_mirrors.make_mirror(40.0, incidence_deg=45.0))
    assert model.state.elements[1].outline_mm != outline
    model.set_instrument_inputs(1, {"scan_deg": 1.0})
