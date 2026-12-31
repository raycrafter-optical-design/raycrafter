"""The Python scripting API (raycrafter.api.Bench), headless and connected to a window."""

import doctest
import importlib
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

import raycrafter
from raycrafter import api, design_files
from raycrafter.api import Bench
from raycrafter.control.link import LinkServer
from raycrafter.control.tool_names import LINK_ONLY_TOOL_NAMES, TOOL_NAMES
from raycrafter.control.tools import DesignTools
from raycrafter.core.examples import scan_relay
from raycrafter.core.state import state_from_dict, state_to_dict
from raycrafter.lenscatalog import selection
from raycrafter.report.html_report import build_report_from_data
from tests.act508 import act508_bench, act508_model


def test_the_examples_in_the_docstrings_are_right():
    """The docstring examples are the API's documentation, so they must actually work."""
    package = Path(raycrafter.__file__).parent
    mixins = sorted(path.stem for path in package.glob("*_methods.py"))
    modules = [importlib.import_module(f"raycrafter.{name}") for name in mixins]
    for module in (api, design_files, selection, *modules):
        # The mixin modules (field_methods, ...) use Bench in their examples without importing it.
        result = doctest.testmod(module, optionflags=doctest.ELLIPSIS, extraglobs={"Bench": Bench})
        assert result.failed == 0


# ----------------------------------------------------------------------------- physics


def test_summary_gives_the_known_act508_200_a_focal_lengths():
    bench = act508_bench()
    bench.autofocus()
    summary = bench.summary()
    assert summary.effective_focal_length_mm == pytest.approx(200.0, abs=0.1)
    assert summary.back_focal_length_mm == pytest.approx(190.6, abs=0.2)
    assert summary.f_number == pytest.approx(20.0, abs=0.1)
    assert bench.image_z_mm == pytest.approx(bench.elements[0].back_z_mm + 190.6, abs=0.2)


def test_analyses_are_full_resolution_numpy_arrays():
    bench = act508_bench()
    bench.autofocus()
    mtf = bench.mtf()
    assert isinstance(mtf.frequency, np.ndarray)
    assert len(mtf.frequency) > 25  # the agent tools thin curves to about 25 points
    assert len(bench.spots()[0].x) > 25


def test_field_index_picks_the_field_analysed_without_changing_the_selection():
    bench = act508_bench()
    bench.add_field(angle_deg=3.0)
    bench.select_field(0)
    on_axis, off_axis = bench.ray_fan(), bench.ray_fan(field_index=1)
    assert not np.allclose(on_axis.tangential_error, off_axis.tangential_error, equal_nan=True)
    assert bench.selected_field_index == 0
    with pytest.raises(ValueError, match="no field 5"):
        bench.mtf(field_index=5)


# ----------------------------------------------------------------------------- editing


def test_moving_a_lens_past_its_neighbour_returns_its_new_index():
    bench = Bench(empty=True)
    bench.add_lens("LA1509-A")
    bench.add_lens("LA1509-A", front_z_mm=200)
    moved = bench.move_element(0, front_z_mm=260)
    assert moved.index == 1
    assert [lens.index for lens in bench.elements] == [0, 1]


def test_adding_a_lens_where_there_is_no_room_puts_it_in_the_nearest_gap():
    bench = act508_bench()  # ACT508-200-A from z = 100 mm
    bench.add_lens("LA1509-A", front_z_mm=105)
    first, second = bench.elements
    assert first.back_z_mm <= second.front_z_mm  # no overlap


def test_bad_requests_raise_value_error_with_a_reason():
    bench = act508_bench()
    with pytest.raises(ValueError, match="Unknown part number"):
        bench.add_lens("NOT-A-LENS")
    with pytest.raises(ValueError, match="no element 3"):
        bench.move_element(3, 50)
    with pytest.raises(ValueError, match="colour"):
        bench.set_field(0, colour="orange")


def test_a_bad_change_in_add_field_leaves_no_half_made_field():
    bench = act508_bench()
    with pytest.raises(ValueError):
        bench.add_field(diameter_mm=-1)
    with pytest.raises(TypeError):
        bench.add_field(no_such_property=1)
    assert len(bench.fields) == 1
    assert bench.selected_field_index == 0


def test_a_field_colour_can_be_set_and_reset_to_the_wavelengths():
    bench = act508_bench()
    assert bench.set_field(0, colour="#ff8800").colour_follows_wavelength is False
    reset = bench.set_field(0, colour="wavelength")
    assert reset.colour_follows_wavelength is True
    assert reset.colour != "#ff8800"


def test_snapshots_do_not_change_when_the_design_does():
    bench = act508_bench()
    before = bench.elements[0]
    bench.move_element(0, 150)
    assert before.front_z_mm == 100.0
    assert bench.elements[0].front_z_mm == 150.0


def test_state_returns_a_copy():
    bench = act508_bench()
    bench.state().elements.clear()
    assert len(bench.elements) == 1


# ----------------------------------------------------------------------------- output


@pytest.mark.parametrize("kind", api.PLOT_KINDS)
def test_every_plot_kind_gives_a_figure(kind):
    bench = act508_bench()
    bench.set_detector()  # for the detector plot, which needs one
    assert isinstance(bench.plot(kind), Figure)


def test_save_and_load_zmx_round_trip(tmp_path):
    bench = act508_bench()
    bench.add_lens("AC254-050-A")
    saved_path = bench.save_zmx(tmp_path / "design.zmx")
    assert saved_path.is_absolute()

    loaded = Bench.from_zmx(saved_path)
    assert [lens.part_number for lens in loaded.elements] == ["ACT508-200-A", "AC254-050-A"]
    assert loaded.has_unsaved_changes is False


def test_save_step_writes_a_file_for_cad(tmp_path):
    export = act508_bench().save_step(tmp_path / "design")
    assert export.file_path == tmp_path / "design.step"
    assert export.solid_count == 2 and export.left_out == []  # the doublet's two glasses
    assert export.file_path.read_text().startswith("ISO-10303-21;")


def test_save_and_open_project_round_trip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bench = act508_bench()
    bench.add_field()
    saved_path = bench.save_project("design")
    assert saved_path == tmp_path / "design.raycrafter" and bench.project_path == saved_path

    loaded = Bench.from_project(saved_path)
    assert len(loaded.fields) == 2
    assert loaded.has_unsaved_changes is False and loaded.project_path == saved_path


def test_an_imported_design_reports_its_source_until_forgotten(tmp_path):
    zmx_path = act508_bench().save_zmx(tmp_path / "design.zmx")
    bench = Bench.from_zmx(zmx_path)
    assert (bench.imported_from, bench.modified_since_import) == ("design.zmx", False)
    bench.add_field()
    assert bench.modified_since_import is True

    bench.save_project(tmp_path / "design.raycrafter", forget_import=True)
    assert (bench.imported_from, bench.modified_since_import) == (None, None)


def test_reimport_original_zmx_rebuilds_the_design_unless_it_was_changed(tmp_path):
    bench = Bench.from_zmx(act508_bench().save_zmx(tmp_path / "design.zmx"))
    assert bench.reimport_original_zmx() == []

    bench.add_field()
    with pytest.raises(ValueError, match="discard_changes"):
        bench.reimport_original_zmx()
    bench.reimport_original_zmx(discard_changes=True)
    assert len(bench.fields) == 1 and bench.modified_since_import is False

    with pytest.raises(ValueError, match="not imported"):
        act508_bench().reimport_original_zmx()


def test_unsaved_work_is_kept_unless_discarding_is_asked_for():
    bench = act508_bench()
    bench.add_lens("AC254-050-A")
    with pytest.raises(ValueError, match="unsaved changes"):
        bench.new_design()
    bench.new_design(discard_unsaved=True)
    assert bench.elements == []


# ----------------------------------------------------------------------------- state copying


def test_state_survives_a_trip_through_json():
    model = act508_model()
    model.add_lens("LA1509-A")  # plano-convex: one flat surface, radius infinite
    model.flip_lens(1)
    model.add_field().colour = "#123456"
    text = json.dumps(state_to_dict(model.state))
    assert state_from_dict(json.loads(text)) == model.state


# ----------------------------------------------------------------------------- connected


@pytest.fixture
def window(tmp_path):
    """A stand-in for a RayCrafter window: a link serving DesignTools on its own model."""
    tools = DesignTools(act508_model())

    def handler(tool_name, arguments):
        assert tool_name in TOOL_NAMES + LINK_ONLY_TOOL_NAMES
        return getattr(tools, tool_name)(**arguments)

    endpoint_path = tmp_path / "agent_link.json"
    server = LinkServer(handler, endpoint_path)
    server.start()
    yield tools.model, endpoint_path
    server.stop()


def test_a_connected_bench_edits_the_windows_design(window):
    window_model, endpoint_path = window
    bench = Bench.connect(endpoint_path)
    assert bench.is_connected

    placed = bench.add_lens("AC254-050-A")
    bench.set_field(0, wavelength_nm=np.float64(633))  # NumPy numbers must cross the link
    assert window_model.state.elements[placed.index].part_number == "AC254-050-A"
    assert window_model.state.fields[0].wavelength_nm == 633


def test_a_connected_bench_sees_changes_made_in_the_window(window):
    window_model, endpoint_path = window
    bench = Bench.connect(endpoint_path)
    window_model.state.elements[0].z = 120.0  # as if dragged by hand
    assert bench.elements[0].front_z_mm == 120.0


def test_a_connected_bench_puts_the_source_plane_on_the_front_focal_point(window):
    window_model, endpoint_path = window
    bench = Bench.connect(endpoint_path)
    bench.move_element(0, 400.0)
    bench.lock_source_gap(False)
    bench.set_source_z(0.0)

    source_z = bench.put_source_on_focus()

    assert source_z == pytest.approx(window_model.state.source_z, abs=0.01)
    assert source_z > 0.0


def test_connected_analyses_match_headless_ones(window):
    _, endpoint_path = window
    connected, headless = Bench.connect(endpoint_path), act508_bench()
    connected.autofocus()
    headless.autofocus()
    assert connected.image_z_mm == pytest.approx(headless.image_z_mm)
    assert connected.summary().rms_spot_radius_um == pytest.approx(
        headless.summary().rms_spot_radius_um
    )


def test_connected_file_paths_are_made_absolute(window, tmp_path, monkeypatch):
    window_model, endpoint_path = window
    monkeypatch.chdir(tmp_path)
    saved_path = Bench.connect(endpoint_path).save_zmx("relative.zmx")
    assert saved_path == tmp_path.resolve() / "relative.zmx"
    assert saved_path.exists()


def test_connecting_with_no_window_raises_connection_error(tmp_path):
    with pytest.raises(ConnectionError, match="No RayCrafter window"):
        Bench.connect(tmp_path / "no_window.json")


def test_errors_in_the_window_reach_the_script_as_value_errors(window):
    _, endpoint_path = window
    with pytest.raises(ValueError, match="Unknown part number"):
        Bench.connect(endpoint_path).add_lens("NOT-A-LENS")


def test_summary_values_are_plain_python_numbers():
    summary = act508_bench().summary()
    for value in (summary.effective_focal_length_mm, summary.image_z_mm):
        assert type(value) is float
    assert not math.isnan(summary.rms_spot_radius_um[0])


def test_the_reports_from_a_script_and_from_the_window_agree_about_coatings():
    bench = act508_bench()  # a coated achromat

    from_window = build_report_from_data(state_to_dict(bench.state()))

    assert "not in the catalogue" not in from_window
    transmission = f"{100.0 * bench.transmission().total:.1f}%"
    assert transmission in from_window


def test_the_report_of_an_empty_bench_says_there_is_no_lens(tmp_path):
    path = Bench(empty=True).write_report(tmp_path / "report.html")

    assert "There is no lens on the bench" in path.read_text(encoding="utf-8")


def test_the_report_from_a_script_names_the_design_where_there_are_several(tmp_path):
    bench = act508_bench()
    bench.save_design("First")
    bench.set_image_z(bench.image_z_mm + 1.0)
    bench.save_design("Second")
    path = bench.write_report(tmp_path / "report.html")
    assert "<h1>Lens system report: Second</h1>" in path.read_text(encoding="utf-8")


def test_a_collimated_output_is_given_no_f_number_in_the_report():
    page = build_report_from_data(state_to_dict(scan_relay()))

    assert "f-number" not in page.split("<main>")[1].split("</header>")[0]


def test_a_missing_element_is_a_value_error_for_the_back_aperture():
    with pytest.raises(ValueError, match="no element"):
        act508_bench().back_aperture_footprint(9)


def test_set_field_wavelengths_returns_every_combination():

    bench = act508_bench()
    bench.add_field(angle_deg=2.0)
    fields = bench.set_field_wavelengths([486, 656])
    assert [(f.angle_deg, f.wavelength_nm) for f in fields] == [
        (0.0, 486.0),
        (0.0, 656.0),
        (2.0, 486.0),
        (2.0, 656.0),
    ]


# ----------------------------------------------------------------------------- tissue phantom


def phantom_bench() -> Bench:
    """A paraxial water-dipping objective at 520 nm over the tissue, back aperture marked."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(20.0, front_z_mm=20.0, diameter_mm=20.0)
    bench.set_finite_object()
    bench.set_source_medium("water")
    bench.set_field_wavelengths([520.0])
    bench.set_back_aperture(0)
    return bench


def test_bench_sets_a_phantom_and_follows_its_light(tmp_path):
    bench = phantom_bench()
    phantom = bench.set_tissue_phantom("ZINTER_2011_LS100")
    assert phantom.anisotropy_g == 0.9254 and bench.tissue_phantom == phantom
    assert bench.set_emitter(depth_um=100.0).depth_um == 100.0
    with pytest.raises(TypeError):
        bench.set_emitter(depth=100.0)  # a misspelt name is refused, not ignored
    result = bench.scattered_collection(depths_um=[0.0, 100.0], photons=4000)
    assert [each.depth_um for each in result.depths] == [0.0, 100.0]
    at = bench.scattered_rays_at(z_mm=60.0, apertures_mm=[5.0, 50.0], photons=4000)
    assert at.apertures[1].fraction_of_oba >= at.apertures[0].fraction_of_oba
    path = bench.export_scattered_rays(tmp_path / "rays.csv", format="csv", photons=1000)
    assert path.exists()


def test_the_phantom_gives_the_fields_its_wavelength_without_warning():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(20.0, front_z_mm=20.0)
    bench.set_finite_object()
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        bench.set_tissue_phantom("ZINTER_2011_LS50")
    messages = [str(each.message) for each in warned]
    assert not any("coverslip" in each for each in messages)  # none is needed: air above
    assert not any("555 nm" in each for each in messages)  # the fields take its wavelength
    phantom_nm = bench.tissue_phantom.wavelength_nm
    assert all(field.wavelength_nm == pytest.approx(phantom_nm) for field in bench.fields)


def test_a_connected_bench_sets_the_windows_phantom(window):
    window_model, endpoint_path = window
    bench = Bench.connect(endpoint_path)
    bench.set_tissue_phantom("NON_SCATTERING")  # the beams become the emitter's points
    assert window_model.state.has_finite_object
    assert window_model.state.tissue_phantom.name == "Non-scattering"
    assert math.isinf(bench.tissue_phantom.scattering_length_um)  # crosses the link
    bench.clear_tissue_phantom()
    assert window_model.state.tissue_phantom is None
