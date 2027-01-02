"""The agent tool layer (raycrafter.control.tools) acting on a headless model."""

import json
from pathlib import Path

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel
from raycrafter.report.figures import PLOT_KINDS
from tests.act508 import act508_model


@pytest.fixture
def tools() -> DesignTools:
    return DesignTools(act508_model())


def test_summary_matches_the_known_act508_200_a_focal_lengths(tools):
    summary = tools.get_summary()
    assert summary["effective_focal_length_mm"] == pytest.approx(200.0, abs=0.1)
    assert summary["back_focal_length_mm"] == pytest.approx(190.6, abs=0.2)
    assert summary["f_number"] == pytest.approx(20.0, abs=0.1)


def test_lenses_report_their_part_metadata(tools):
    lens = tools.get_design()["elements"][0]
    assert lens["vendor"] == "Thorlabs" and lens["mount_type"] is None
    assert lens["surface_range"] == [1, 3]
    assert tools.get_lens("TRH254-040-A")["mount_type"] == "Unmounted"
    assert "numerical_aperture" not in tools.get_lens("TRH254-040-A")


def test_a_patent_objective_reports_what_its_patent_states(tools):
    lens = tools.get_lens("OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4")

    assert (lens["numerical_aperture"], lens["working_distance_mm"]) == (0.94, 2.05)
    assert lens["immersion"] == "water (n_d 1.333, V_d 55.79)"
    assert lens["apertures_derived"] and "Source/licence: US 6,501,603 B2" in lens["notes"]


def test_a_search_gives_only_the_first_sentence_of_a_design_s_notes(tools):
    found = next(
        lens
        for lens in tools.search_lenses("XLUMPLFLN20XW")["lenses"]
        if lens["part_number"] == "OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4"
    )

    assert found["immersion"] == "water (n_d 1.333, V_d 55.79)"
    assert found["notes"].endswith("(get_lens has the rest)")
    assert len(found["notes"]) < len(tools.get_lens(found["part_number"])["notes"])


def test_every_result_is_valid_json(tools):
    tools.add_field()
    results = [
        tools.get_design(),
        tools.get_summary(),
        tools.get_mtf(),
        tools.get_ray_fan(),
        tools.get_through_focus(),
        tools.get_field_curvature(),
        tools.get_distortion(),
        tools.search_lenses("AC254", limit=3),
    ]
    for result in results:
        json.dumps(result, allow_nan=False)  # raises on NaN or infinity


def test_curves_are_thinned(tools):
    assert len(tools.get_mtf()["frequency_cycles_per_mm"]) <= 25


def test_search_filters_and_orders_by_focal_length(tools):
    found = tools.search_lenses(min_focal_length_mm=40, max_focal_length_mm=60, limit=5)
    focal_lengths = [lens["focal_length_mm"] for lens in found["lenses"]]
    assert 0 < len(focal_lengths) <= 5 and found["total_matches"] >= len(focal_lengths)
    assert all(40 <= focal_length <= 60 for focal_length in focal_lengths)
    assert tools.search_lenses("no such lens")["lenses"] == []


def test_adding_moving_flipping_and_deleting_lenses(tools):
    design = tools.add_lens("AC254-050-A")
    assert [lens["part_number"] for lens in design["elements"]] == ["ACT508-200-A", "AC254-050-A"]

    design = tools.flip_lens(1)
    assert design["elements"][1]["flipped"]

    design = tools.insert_lens("AC254-100-A", front_z_mm=0.0)
    assert design["elements"][0]["part_number"] == "AC254-100-A"  # nearest free gap is the first

    design = tools.delete_element(0)
    assert len(design["elements"]) == 2


def test_paraxial_lens_focuses_at_its_focal_length():
    tools = DesignTools(OpticalModel(empty=True))
    tools.add_paraxial_lens(focal_length_mm=100.0, front_z_mm=100.0)
    summary = tools.get_summary()
    assert summary["effective_focal_length_mm"] == pytest.approx(100.0)
    design = tools.autofocus()
    assert design["image_z_mm"] == pytest.approx(200.0, abs=0.5)


def test_set_field_changes_only_what_is_given(tools):
    design = tools.set_field(0, angle_deg=2.0, wavelength_nm=532.0)
    field = design["fields"][0]
    assert field["angle_deg"] == 2.0 and field["wavelength_nm"] == 532.0
    assert field["diameter_mm"] == 10.0


def test_a_refused_set_field_changes_nothing(tools):
    # The diameter was once set before the angle was refused.
    with pytest.raises(ValueError):
        tools.set_field(0, diameter_mm=4.0, angle_deg=95.0)
    field = tools.get_design()["fields"][0]
    assert field["diameter_mm"] == 10.0 and field["angle_deg"] == 0.0


def test_a_wavelength_out_of_range_is_refused(tools):
    with pytest.raises(ValueError, match="150 to 25000 nm"):
        tools.set_field(0, wavelength_nm=5.0)


def test_a_refused_beam_profile_changes_nothing(tools):
    # The profile was once made Gaussian before the fill factor was refused.
    with pytest.raises(ValueError):
        tools.set_beam_profile("gaussian", fill_factor=100.0)
    assert tools.model.state.beam_profile == "uniform"


@pytest.mark.parametrize(
    "call",
    [
        lambda tools: tools.add_lens("NOT-A-LENS"),
        lambda tools: tools.move_element(5, 100.0),
        lambda tools: tools.set_field(3, angle_deg=1.0),
        lambda tools: tools.set_field(0, diameter_mm=-1.0),
        lambda tools: tools.set_image_z(0.0),
        lambda tools: tools.make_plossl(5),
        lambda tools: tools.add_paraxial_lens(0.0, 100.0),
    ],
)
def test_bad_requests_raise_value_error_with_a_message(tools, call):
    with pytest.raises(ValueError, match=r"\w"):
        call(tools)


def test_destructive_file_tools_protect_unsaved_work(tools, tmp_path):
    zmx_path = str(tmp_path / "design.zmx")
    tools.save_zmx(zmx_path)
    tools.add_lens("AC254-050-A")
    assert tools.get_design()["has_unsaved_changes"]

    with pytest.raises(ValueError, match="unsaved"):
        tools.new_design()
    with pytest.raises(ValueError, match="unsaved"):
        tools.load_zmx(zmx_path)

    loaded = tools.load_zmx(zmx_path, discard_unsaved=True)
    assert len(loaded["elements"]) == 1 and not loaded["has_unsaved_changes"]
    assert tools.new_design()["elements"] == []


def test_reimport_original_zmx_needs_an_import_and_protects_edits(tools, tmp_path):
    with pytest.raises(ValueError, match="not imported from a Zemax file"):
        tools.reimport_original_zmx()

    tools.save_zmx(str(tmp_path / "design.zmx"))
    tools.load_zmx(str(tmp_path / "design.zmx"), discard_unsaved=True)
    assert tools.reimport_original_zmx()["has_unsaved_changes"] is False

    tools.add_lens("AC254-050-A")
    with pytest.raises(ValueError, match="discard_changes"):
        tools.reimport_original_zmx()
    result = tools.reimport_original_zmx(discard_changes=True)
    assert len(result["elements"]) == 1 and result["notes"] == []


def test_step_export_says_what_it_wrote_and_leaves_the_design_unsaved(tools, tmp_path):
    tools.add_lens("AC254-050-A")

    result = tools.save_step(str(tmp_path / "design.step"))

    assert result["solid_count"] == 4 and result["left_out"] == []
    assert (tmp_path / "design.step").exists()
    assert tools.get_design()["has_unsaved_changes"]
    with pytest.raises(ValueError, match="Could not write"):
        tools.save_step(str(tmp_path / "no such folder" / "design.step"))


def test_project_tools_save_and_open_the_whole_design(tools, tmp_path):
    tools.add_field()
    with pytest.raises(ValueError, match="no project file"):
        tools.save_project()
    saved_to = tools.save_project(str(tmp_path / "design.raycrafter"))["saved_to"]
    assert tools.get_design()["project_file"] == saved_to
    assert not tools.get_design()["has_unsaved_changes"]

    tools.new_design()
    loaded = tools.load_project(saved_to)
    assert len(loaded["fields"]) == 2 and loaded["imported_from"] is None
    with pytest.raises(ValueError, match="Could not open"):
        tools.load_project(str(tmp_path / "missing.raycrafter"))


def test_loading_a_missing_file_is_a_value_error(tools, tmp_path):
    with pytest.raises(ValueError, match="Could not load"):
        tools.load_zmx(str(tmp_path / "missing.zmx"))


@pytest.mark.parametrize("kind", PLOT_KINDS)
def test_every_plot_is_a_png(tools, kind):
    tools.add_field()
    tools.set_detector()  # for the detector plot, which needs one
    assert tools.get_plot(kind).startswith(b"\x89PNG")


def test_unknown_plot_names_the_choices(tools):
    with pytest.raises(ValueError, match="ray_diagram"):
        tools.get_plot("pie_chart")


def test_placing_and_moving_say_which_index_the_lens_has(tools):
    assert tools.add_lens("LA1509-A")["new_element_index"] == 1
    assert tools.insert_lens("LA1509-A", front_z_mm=30.0)["new_element_index"] == 0
    assert tools.move_element(0, front_z_mm=1000.0)["moved_element_index"] == 1  # swapped


def test_a_paraxial_lens_with_no_position_goes_after_the_last_lens(tools):
    design = tools.add_paraxial_lens(focal_length_mm=50.0)
    first, paraxial = design["elements"]
    assert design["new_element_index"] == 1
    assert paraxial["front_z_mm"] > first["back_z_mm"]


@pytest.mark.parametrize(
    "add",
    [
        lambda tools: tools.add_lens("AC254-050-A"),
        lambda tools: tools.add_paraxial_lens(focal_length_mm=50.0),
        lambda tools: tools.add_window(),
        lambda tools: tools.add_aberrated_lens(focal_length_mm=50.0, w040_waves=1.0),
        # These three went in front of the last lens instead (#521)
        lambda tools: tools.add_objective(focal_length_mm=9.0, numerical_aperture=0.5),
        lambda tools: tools.add_scanner("GVS002"),
        lambda tools: tools.add_instrument("relay_4f"),
    ],
)
def test_adding_with_no_position_is_refused_while_the_image_gap_is_locked(tools, add):
    # All but add_lens once went behind the last element anyway, splitting the locked gap.
    tools.lock_gap(0)
    before = tools.get_design()
    with pytest.raises(ValueError, match="locked"):
        add(tools)
    assert tools.get_design() == before


def test_set_ignore_field_curvature(tools):
    design = tools.get_design()
    assert not design["ignores_field_curvature"] and design["ignores_field_curvature_automatic"]
    design = tools.set_ignore_field_curvature(True)
    assert design["ignores_field_curvature"] and not design["ignores_field_curvature_automatic"]
    assert not tools.set_ignore_field_curvature(None)["ignores_field_curvature"]


def test_set_colour_rule(tools):
    assert tools.get_design()["colour_rule"] == "wavelength"
    tools.add_field()
    assert tools.set_colour_rule("angle")["colour_rule"] == "angle"
    assert tools.set_field(0, colour="#ff8800")["colour_rule"] == "custom"
    with pytest.raises(ValueError, match="colour rule"):
        tools.set_colour_rule("rainbow")


def test_set_rays_per_field(tools):
    assert tools.get_design()["rays_per_field"] == 5
    assert tools.set_rays_per_field(9)["rays_per_field"] == 9
    with pytest.raises(ValueError, match="odd number"):
        tools.set_rays_per_field(8)


def test_set_field_colour(tools):
    tools.set_field(0, colour="#ff8800")
    assert tools.model.state.fields[0].colour == "#ff8800"
    tools.set_field(0, colour="wavelength")
    assert tools.model.state.fields[0].colour is None
    with pytest.raises(ValueError, match="hex colour"):
        tools.set_field(0, colour="red")


@pytest.mark.parametrize(
    "call",
    [
        lambda tools: tools.set_field(0, offset_mm=float("nan")),
        lambda tools: tools.set_field(0, angle_deg=float("inf")),
        lambda tools: tools.set_image_z(float("nan")),
    ],
)
def test_numbers_that_are_not_finite_are_refused(tools, call):
    with pytest.raises(ValueError, match="finite"):
        call(tools)


def test_add_and_set_an_aperture(tools):
    design = tools.add_aperture(front_z_mm=60.0)
    assert design["new_element_index"] == 0
    iris = design["elements"][0]
    assert iris["type"] == "aperture" and iris["diameter_mm"] is None
    assert iris["surface_range"] is None
    assert design["elements"][1]["type"] == "lens"
    assert design["source"]["z_mm"] == 100.0  # still at the first lens

    design = tools.set_aperture(0, diameter_mm=4.0)
    assert design["elements"][0]["surface_range"] == [1, 1]
    assert tools.get_summary()["beam_is_clipped"]
    assert tools.set_aperture(0)["elements"][0]["diameter_mm"] is None
    assert len(tools.add_aperture(diameter_mm=2.0)["elements"]) == 3  # behind the lens


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda tools: tools.set_aperture(1, 4.0), "not an aperture"),
        (lambda tools: tools.set_aperture(0, -4.0), "diameter"),
        (lambda tools: tools.flip_lens(0), "no sides"),
        (lambda tools: tools.replace_lens(0, part_number="LA1509-A"), "Only a lens"),
        (lambda tools: tools.make_plossl(0), "Only a lens"),
    ],
)
def test_bad_aperture_requests_are_refused(tools, call, message):
    tools.add_aperture(front_z_mm=60.0)
    with pytest.raises(ValueError, match=message):
        call(tools)


def test_an_agent_names_an_element_and_an_assembly(tools):
    """#109: the name is in get_design and in the names of focal points."""
    design = tools.set_label(0, "Scan lens")
    lens = design["elements"][0]
    assert (lens["name"], lens["label"], lens["part_number"]) == (
        "Scan lens",
        "Scan lens",
        "ACT508-200-A",
    )
    planes = tools.get_key_planes()["planes"]
    assert {plane["owner"] for plane in planes if plane["kind"] != "focus"} == {"Scan lens"}
    tools.make_plossl(0)
    design = tools.rename_assembly(1, "Eyepiece")
    assert {element["assembly_name"] for element in design["elements"]} == {"Eyepiece"}
    tools.split_assembly(0)
    with pytest.raises(ValueError, match="no assembly"):
        tools.rename_assembly(0, "Nothing")


def test_an_agent_puts_the_scanner_on_the_scan_lens_front_focal_point(tools):
    """#279: the tool moves only the source plane; refused while its gap is locked."""
    tools.move_element(0, 400.0)
    lens_z = tools.get_design()["elements"][0]["front_z_mm"]
    focal_distance = next(
        plane["distance_mm"]
        for plane in tools.get_key_planes()["planes"]
        if plane["kind"] == "front focal point"
    )
    with pytest.raises(ValueError, match="locked"):
        tools.put_source_on_focus()

    tools.lock_source_gap(False)
    tools.set_source_z(0.0)
    design = tools.put_source_on_focus()

    assert design["source"]["z_mm"] == pytest.approx(lens_z - focal_distance, abs=1e-3)
    assert design["elements"][0]["front_z_mm"] == lens_z


def test_set_field_wavelengths_crosses_every_angle_with_every_wavelength(tools):
    tools.add_field()
    tools.set_field(1, angle_deg=2.0)
    design = tools.set_field_wavelengths([486.0, 656.0])
    assert [(f["angle_deg"], f["wavelength_nm"]) for f in design["fields"]] == [
        (0.0, 486.0),
        (0.0, 656.0),
        (2.0, 486.0),
        (2.0, 656.0),
    ]
    assert design["colour_rule"] == "wavelength"
    with pytest.raises(ValueError, match="at least one"):
        tools.set_field_wavelengths([])
    assert len(tools.get_design()["fields"]) == 4


# ----------------------------------------------------------------------------- tissue phantom


def phantom_tools() -> DesignTools:
    """The hand-worked relay of ``test_collection`` (object points, the objective's back
    aperture marked), in air under a non-scattering phantom of index 1: the objective takes in
    a known cone of all the light."""
    from tests.test_unit.test_collection import relay

    model = OpticalModel(empty=True)
    model.state = relay()
    tools = DesignTools(model)
    tools.set_tissue_phantom("NON_SCATTERING", refractive_index=1.0, fresnel=False)
    return tools


def test_the_phantom_tools_are_listed_where_they_belong():
    from raycrafter.control.tool_names import (
        BACKGROUND_TOOL_NAMES,
        EDITING_TOOL_NAMES,
        READ_ONLY_TOOL_NAMES,
    )

    assert {"set_tissue_phantom", "clear_tissue_phantom", "set_emitter"} <= set(EDITING_TOOL_NAMES)
    analyses = {"get_scattered_collection", "get_scattered_rays_at", "export_scattered_rays"}
    assert analyses <= set(READ_ONLY_TOOL_NAMES) & set(BACKGROUND_TOOL_NAMES)


def test_setting_a_phantom_and_an_emitter_shows_in_the_design(tools):
    design = tools.get_design()
    assert design["tissue_phantom"] is None and design["emitter"]["is_default"]
    result = tools.set_tissue_phantom("ZINTER_2011_LS100", absorption_length_um=2000.0)
    assert result["tissue_phantom"]["scattering_length_um"] == 97.9
    assert result["tissue_phantom"]["name"] == "Custom phantom"
    # The emitter is the light now: object points on the axis and at its edge
    assert [field["height_y_mm"] for field in result["fields"]] == [0.0, 0.5]
    result = tools.set_emitter(shape="box", size_x_um=100.0, size_y_um=100.0, depth_um=500.0)
    assert result["emitter"]["depth_um"] == 500.0 and not result["emitter"]["is_default"]
    assert result["tissue_top"] == {
        "z_mm": tools.model.state.source_z,
        "coverslip": None,
        "medium": tools.model.state.medium_at_source(),
    }
    json.dumps(result, allow_nan=False)
    cleared = tools.clear_tissue_phantom()
    assert cleared["tissue_phantom"] is None and cleared["tissue_top"] is None


def test_the_phantom_analyses_refuse_a_design_with_no_phantom(tools):
    with pytest.raises(ValueError, match="no tissue phantom"):
        tools.get_scattered_collection()


def test_scattered_collection_takes_in_the_objectives_cone_without_scattering():
    """(a) of 2p_tissue_phantom #18 through the tool: (1 - cos theta) / 2 of all the light."""
    import math

    from tests.test_unit.test_collection import BACK_APERTURE_RADIUS_MM, FOCAL_LENGTH_MM

    result = phantom_tools().get_scattered_collection(photons=40_000)
    json.dumps(result, allow_nan=False)
    (depth,) = result["depths"]
    places = {each["place"]: each for each in depth["places"]}
    oba = places["objective back aperture (OBA)"]
    expected = 0.5 * (1 - math.cos(math.atan(BACK_APERTURE_RADIUS_MM / FOCAL_LENGTH_MM)))
    assert abs(oba["fraction_of_emitted"] - expected) < 4 * oba["standard_error_of_emitted"] + 2e-4
    assert places["image plane (inside its clear opening)"]["fraction_of_oba"] == 1.0
    assert result["objective"] == "Aperture Ø20 mm" and result["coverslip"] is None


def test_scattered_rays_at_a_plane_by_z_or_by_element():
    tools = phantom_tools()
    by_z = tools.get_scattered_rays_at(z_mm=150.0, apertures_mm=[200.0], photons=20_000)
    json.dumps(by_z, allow_nan=False)
    assert by_z["apertures"][0]["fraction_of_oba"] == 1.0  # a wide circle takes in all of it
    by_element = tools.get_scattered_rays_at(element=2, apertures_mm=[10.0], photons=20_000)
    assert by_element["plane_z_mm"] == 150.0
    with pytest.raises(ValueError, match="in front of the objective"):
        tools.get_scattered_rays_at(z_mm=10.0, photons=20_000)


@pytest.mark.parametrize(
    ("format", "where", "name"),
    [("npz", "tissue_top", "rays.npz"), ("csv", "oba", "rays.csv"), ("zemax_dat", "oba", "r.sdf")],
)
def test_exported_rays_read_back(tmp_path, format, where, name):
    from raycrafter.core.ray_export import read_escaped_photons

    result = phantom_tools().export_scattered_rays(
        str(tmp_path / name), depth_um=10.0, format=format, where=where, photons=4000, seed=3
    )
    json.dumps(result, allow_nan=False)
    read = read_escaped_photons(result["path"])
    assert len(read.x_mm) == result["rays"] > 0 and result["emitted"] == 4096
    if format != "zemax_dat":
        assert read.metadata["seed"] == 3 and read.metadata["where"] == where
        assert read.metadata["emitter"]["depth_um"] == 10.0
    if where == "tissue_top":  # what the photons left the tissue into: no coverslip here
        assert read.metadata["coverslip"] is None and len(read.metadata["layers_above"]) >= 1
    if where == "oba":  # on the back aperture's plane, z measured from it
        assert np.abs(read.z_mm).max() < 1e-5


@pytest.mark.parametrize(
    ("name", "format", "message"),
    [
        ("rays.dat", "npz", "must end in .npz"),
        ("rays", "npz", "must end in .npz"),
        ("rays.npz", "zemax_dat", "must end in .sdf or .dat"),
        ("missing/rays.csv", "csv", "There is no folder"),
        ("rays.npz", "hdf5", "unknown format"),
    ],
)
def test_a_bad_export_path_is_refused_before_the_monte_carlo(tmp_path, name, format, message):
    from raycrafter.core import scattered_collection

    tools = phantom_tools()
    scattered_collection._kept.clear()
    with pytest.raises(ValueError, match=message):
        tools.export_scattered_rays(str(tmp_path / name), format=format, photons=4000)
    assert not scattered_collection._kept._entries  # nothing was run
    assert list(tmp_path.iterdir()) == []


def test_an_export_path_may_start_at_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what Windows reads instead of HOME
    assert Path("~").expanduser() == tmp_path  # or the export would go into the real home folder
    result = phantom_tools().export_scattered_rays("~/rays.npz", photons=1000)
    assert result["path"] == str(tmp_path / "rays.npz") and (tmp_path / "rays.npz").exists()


def test_rays_at_the_oba_are_stepped_back_even_in_float32(tmp_path):
    """Review of #326: in bench z (~100 mm here) float32 lost the 1e-6 mm step back. The OBA
    rays are written from the OBA plane, so every one of them is moved back along itself."""
    from raycrafter.core.ray_export import read_escaped_photons

    tools = phantom_tools()
    plain = tools.export_scattered_rays(str(tmp_path / "r.npz"), where="oba", photons=4000)
    tools.export_scattered_rays(
        str(tmp_path / "r.sdf"), format="zemax_dat", where="oba", photons=4000
    )
    exact, dat = read_escaped_photons(plain["path"]), read_escaped_photons(tmp_path / "r.sdf")
    assert plain["metadata"]["oba_z_mm"] == 100.0  # the relay's back aperture
    assert abs(exact.z_mm).max() < 1e-9  # on the aperture's plane
    step = exact.z_mm - dat.z_mm
    assert np.all(step > 0) and np.allclose(step, 1e-6 * exact.N, rtol=0.05)
    assert "at OBA" in dat.metadata["description"]


# ------------------------------------------------------------------ instruments (#377)


def test_agents_build_rebuild_detach_and_remove_an_instrument(tools):
    kinds = tools.list_instrument_kinds()["kinds"]
    relay = next(kind for kind in kinds if kind["kind"] == "relay_4f")
    assert [spec["name"] for spec in relay["inputs"]] == ["f1_mm", "f2_mm", "diameter_mm"]
    assert relay["inputs"][0]["minimum"] == 1.0 and relay["inputs"][0]["unit"] == "mm"
    json.dumps(kinds)  # plain values, ready to send

    design = tools.add_instrument("relay_4f", {"f1_mm": 40.0, "f2_mm": 80.0})
    [instrument] = design["instruments"]
    assert instrument["id"] == design["instrument"]
    assert instrument["element_indices"] == [1, 2]
    assert instrument["results"]["magnification"] == -2.0
    json.dumps(design)

    design = tools.set_instrument_inputs(1, {"f2_mm": 120.0})
    lenses = design["elements"][1:3]
    assert lenses[1]["front_z_mm"] - lenses[0]["front_z_mm"] == pytest.approx(160.0)
    assert design["instruments"][0]["inputs"]["f2_mm"] == 120.0

    with pytest.raises(ValueError, match="change only through its inputs"):
        tools.delete_element(2)

    assert tools.detach_instrument(design["elements"][1]["id"])["instruments"] == []
    tools.add_instrument("relay_4f")
    assert len(tools.remove_instrument(3)["elements"]) == 3
