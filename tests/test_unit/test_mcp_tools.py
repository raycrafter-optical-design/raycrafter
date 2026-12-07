"""The agent tool layer (raycrafter.control.tools) acting on a headless model."""

import json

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
