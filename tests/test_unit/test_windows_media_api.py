"""Glass windows (#185) and immersion media (#186) from Python and for agents (#189):
``Bench``, ``DesignTools``, the MCP tools, and the link to the open window.

Headless and connected benches are tested alike. The physics (a plate's focus shift, a lens
focusing into a medium) is checked in test_windows and test_media.
"""

import json

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter.api import Bench
from raycrafter.control.link import LinkServer
from raycrafter.control.tool_names import (
    EDITING_TOOL_NAMES,
    LINK_ONLY_TOOL_NAMES,
    READ_ONLY_TOOL_NAMES,
    TOOL_NAMES,
)
from raycrafter.control.tools import DesignTools
from raycrafter.core.media import medium_index
from raycrafter.core.model import OpticalModel
from raycrafter.mcp_server.server import build_server

WINDOW_TOOLS = ["add_window", "set_window"]
MEDIUM_TOOLS = ["set_gap_medium", "set_source_medium"]
OPTION_TOOLS = ["list_media", "list_window_options"]


@pytest.fixture(params=["headless", "connected"])
def bench(request, tmp_path):
    """A Bench on its own, or one driving a stand-in window (a link serving DesignTools)."""
    if request.param == "headless":
        yield Bench(empty=True)
        return
    tools = DesignTools(OpticalModel(empty=True))

    def handler(tool_name, arguments):
        assert tool_name in TOOL_NAMES + LINK_ONLY_TOOL_NAMES
        return getattr(tools, tool_name)(**arguments)

    server = LinkServer(handler, tmp_path / "agent_link.json")
    server.start()
    yield Bench.connect(tmp_path / "agent_link.json")
    server.stop()


@pytest.fixture
def tools():
    return DesignTools(OpticalModel(empty=True))


# --------------------------------------------------------------------------- windows


def test_a_window_has_the_documented_defaults(bench):
    window = bench.add_window()
    assert (window.kind, window.is_window, window.index) == ("lens", True, 0)
    assert (window.clear_diameter_mm, window.thickness_mm) == (25.4, 2.0)
    assert (window.window_material, window.window_coating) == ("N-BK7", "Uncoated")
    assert window.focal_length_mm is None and not window.is_paraxial


def test_a_window_is_made_to_order_and_changed_in_part(bench):
    window = bench.add_window(
        front_z_mm=50.0,
        diameter_mm=10.0,
        thickness_mm=3.0,
        material="Diamond",
        coating="thorlabs a",
    )
    assert window.front_z_mm == 50.0 and window.back_z_mm == 53.0
    assert (window.clear_diameter_mm, window.window_material) == (10.0, "DIAMOND")
    assert window.window_coating == "Thorlabs A"
    changed = bench.set_window(window.id, thickness_mm=1.0)
    assert (changed.thickness_mm, changed.window_material, changed.clear_diameter_mm) == (
        1.0,
        "DIAMOND",
        10.0,
    )
    assert changed.window_coating == "Thorlabs A"


def test_a_changed_window_keeps_its_name_and_the_medium_behind_it(bench):
    index = bench.add_window(thickness_mm=3.0).index
    bench.set_label(index, "chamber wall")
    bench.set_gap_medium(index, "water")
    changed = bench.set_window(index, thickness_mm=5.0)
    assert changed.label == "chamber wall"
    assert changed.medium_after == "WATER"


def test_a_custom_window_material_is_given_by_index_and_abbe_number(bench):
    window = bench.add_window(refractive_index=1.45, abbe_number=60.0)
    assert window.window_material == "MODEL nd=1.45 Vd=60"
    changed = bench.set_window(0, refractive_index=1.6, abbe_number=40.0, line="e")
    assert changed.window_material == "MODEL ne=1.6 Ve=40"


def test_windows_materials_and_coatings_are_listed(bench):
    materials = bench.window_materials()
    assert [material.name for material in materials][:2] == ["N-BK7", "SILICA"]
    assert "DIAMOND" in {material.name for material in materials}
    coatings = bench.window_coatings()
    assert coatings[0].name == "Uncoated"
    assert "Thorlabs A" in {coating.name for coating in coatings}
    bench.add_window(coating=coatings[1].name)  # every name listed is one that is accepted


def test_a_window_shows_in_the_design_as_a_lens_with_a_spec(tools):
    tools.add_window(thickness_mm=4.0, material="silica")
    tools.add_paraxial_lens(100.0)
    window, lens = tools.get_design()["elements"]
    assert window["type"] == "lens" and window["is_window"] is True
    assert window["window"] == {
        "diameter_mm": 25.4,
        "thickness_mm": 4.0,
        "material": "SILICA",
        "material_label": "UV fused silica",
        "coating": "Uncoated",
    }
    assert lens["is_window"] is False and lens["window"] is None
    assert window["name"].startswith("Window UV fused silica")


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda tools: tools.add_window(diameter_mm=0.0), "diameter"),
        (lambda tools: tools.add_window(thickness_mm=-1.0), "thickness"),
        (lambda tools: tools.add_window(material="unobtainium"), "not a window material"),
        (lambda tools: tools.add_window(coating="rainbow"), "not a window coating"),
        (
            lambda tools: tools.add_window(
                material="N-BK7", refractive_index=1.5, abbe_number=50.0
            ),
            "not both",
        ),
        (lambda tools: tools.add_window(refractive_index=1.5), "both a refractive index"),
        (lambda tools: tools.add_window(line="e"), "goes with a refractive index"),
        (lambda tools: tools.add_window(refractive_index=0.9, abbe_number=50.0), "above 1"),
        (lambda tools: tools.set_window(1, thickness_mm=3.0), "is not a window"),
        (lambda tools: tools.set_window(5, thickness_mm=3.0), "5"),
    ],
)
def test_bad_window_requests_are_refused_with_a_reason(tools, call, message):
    tools.add_window(front_z_mm=0.0)
    tools.add_paraxial_lens(100.0, front_z_mm=40.0)
    with pytest.raises(ValueError, match=message):
        call(tools)


def test_a_refused_window_edit_changes_nothing(tools):
    tools.add_window(front_z_mm=0.0)
    tools.add_paraxial_lens(100.0, front_z_mm=40.0)
    before = tools.get_design()
    with pytest.raises(ValueError):
        tools.set_window(1, thickness_mm=60.0)  # a lens, not a window
    assert tools.get_design() == before


def test_a_thicker_window_pushes_back_the_lens_behind_it(tools):
    tools.add_window(front_z_mm=0.0)
    tools.add_paraxial_lens(100.0, front_z_mm=40.0)
    tools.set_window(0, thickness_mm=60.0)
    window, lens = tools.get_design()["elements"][:2]
    assert lens["front_z_mm"] >= window["back_z_mm"]


# ----------------------------------------------------------------------------- media


def test_a_new_bench_is_in_air_everywhere(bench):
    bench.add_paraxial_lens(100.0)
    assert (bench.source_medium, bench.image_medium) == ("air", "air")
    lens = bench.elements[0]
    assert (lens.medium_after, lens.medium_after_label) == ("air", "Air")


def test_the_image_gap_can_be_filled_by_name_label_or_numbers_and_emptied(bench):
    bench.add_paraxial_lens(100.0)
    assert bench.set_gap_medium(0, "water").medium_after == "WATER"
    assert bench.image_medium == "WATER"
    assert bench.set_gap_medium(0, "Immersion oil (ISO 8036)").medium_after_label == (
        "Immersion oil (ISO 8036)"
    )
    custom = bench.set_gap_medium(0, refractive_index=1.38, abbe_number=45.0, line="e")
    assert custom.medium_after == "MODEL ne=1.38 Ve=45"
    assert custom.medium_after_label == "Custom (ne 1.38, Ve 45)"
    assert bench.medium_label(custom.medium_after) == custom.medium_after_label
    assert bench.set_gap_medium(0, "air").medium_after == "air"
    assert bench.image_medium == "air"


def test_a_gap_between_two_elements_and_the_source_gap_are_filled_separately(bench):
    bench.add_paraxial_lens(100.0, front_z_mm=10.0)
    bench.add_paraxial_lens(100.0, front_z_mm=210.0)
    bench.set_gap_medium(0, "glycerol")
    bench.set_source_medium("water")
    assert [element.medium_after for element in bench.elements] == ["GLYCEROL", "air"]
    assert (bench.source_medium, bench.image_medium) == ("WATER", "air")


def test_media_are_listed_and_every_one_listed_is_accepted(bench):
    bench.add_paraxial_lens(100.0)
    media = bench.available_media()
    assert media[0].name == "air"
    assert {"WATER", "GLYCEROL", "CARGILLE-LDF"} <= {medium.name for medium in media}
    for medium in media:
        assert bench.set_gap_medium(0, medium.name).medium_after == medium.name


def test_the_design_reports_every_gap_s_medium(tools):
    tools.add_paraxial_lens(100.0, front_z_mm=10.0)
    tools.set_gap_medium(0, "water")
    tools.set_source_medium(refractive_index=1.4, abbe_number=50.0)
    design = tools.get_design()
    assert design["elements"][0]["medium_after"] == {"name": "WATER", "label": "Water"}
    assert design["image_medium"] == {"name": "WATER", "label": "Water"}
    assert design["source"]["medium"] == {
        "name": "MODEL nd=1.4 Vd=50",
        "label": "Custom (nd 1.4, Vd 50)",
    }
    json.dumps(design, allow_nan=False)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda tools: tools.set_gap_medium(0, "mercury"), "not a medium RayCrafter offers"),
        (lambda tools: tools.set_gap_medium(0), "Give a medium"),
        (lambda tools: tools.set_gap_medium(0, "water", refractive_index=1.4), "not both"),
        (lambda tools: tools.set_gap_medium(0, refractive_index=1.4), "both a refractive index"),
        (lambda tools: tools.set_gap_medium(0, refractive_index=1.0, abbe_number=50.0), "above 1"),
        (
            lambda tools: tools.set_gap_medium(0, refractive_index=1.4, abbe_number=50.0, line="x"),
            "d or e line",
        ),
        (lambda tools: tools.set_gap_medium(4, "water"), "4"),
        (lambda tools: tools.set_source_medium(), "Give a medium"),
    ],
)
def test_bad_medium_requests_are_refused_with_a_reason(tools, call, message):
    tools.add_paraxial_lens(100.0)
    with pytest.raises(ValueError, match=message):
        call(tools)


def test_an_object_point_s_na_must_stay_below_the_index_of_its_medium(bench):
    bench.add_paraxial_lens(100.0, front_z_mm=50.0)
    bench.set_finite_object()
    bench.set_source_medium("water")
    bench.set_field(0, numerical_aperture=1.2)  # below water's 1.33
    for emptying in (
        lambda: bench.set_source_medium("air"),
        lambda: bench.set_source_medium(refractive_index=1.1, abbe_number=50.0),
    ):
        with pytest.raises(ValueError, match="NA 1.2"):
            emptying()
    assert bench.source_medium == "WATER"


def test_a_filled_gap_survives_a_project_file(bench, tmp_path):
    bench.add_window(thickness_mm=3.0, material="sapphire")
    bench.add_paraxial_lens(100.0)
    bench.set_gap_medium(1, "water")
    bench.set_source_medium(refractive_index=1.4, abbe_number=50.0)
    bench.save_project(tmp_path / "wet.raycrafter")
    again = Bench.from_project(tmp_path / "wet.raycrafter")
    assert [element.medium_after for element in again.elements] == ["air", "WATER"]
    assert again.source_medium == "MODEL nd=1.4 Vd=50"
    assert again.elements[0].is_window and again.elements[0].window_material == "SAPPHIRE"


def test_a_gap_holds_any_catalogue_glass_by_name(bench, tools, tmp_path):
    """#200: for a script and an agent, in a project file, and as one medium however it is
    typed; the light is refracted by its index."""
    bench.add_paraxial_lens(100.0)
    assert bench.set_gap_medium(0, "n-bk7").medium_after == "N-BK7"
    bench.set_source_medium("SF6")
    bench.save_project(tmp_path / "glass.raycrafter")
    again = Bench.from_project(tmp_path / "glass.raycrafter")
    assert (again.source_medium, again.image_medium) == ("SF6", "N-BK7")

    tools.add_paraxial_lens(100.0, front_z_mm=10.0)
    design = tools.set_gap_medium(0, "N-BK7")
    assert design["image_medium"] == {"name": "N-BK7", "label": "N-BK7"}
    # Schott's datasheet: n_d 1.51680. An ideal lens focuses n f behind it.
    assert medium_index("N-BK7", 587.5618) == pytest.approx(1.51680, abs=1e-5)


# ------------------------------------------------------------------- tool lists and MCP


def test_the_tools_are_listed_and_the_editing_ones_redraw_the_window():
    for name in WINDOW_TOOLS + MEDIUM_TOOLS:
        assert name in EDITING_TOOL_NAMES
    for name in OPTION_TOOLS:
        assert name in READ_ONLY_TOOL_NAMES


def test_the_mcp_server_publishes_the_window_and_medium_tools():
    listed = {tool.name: tool for tool in anyio.run(build_server().list_tools)}
    for name in WINDOW_TOOLS + MEDIUM_TOOLS + OPTION_TOOLS:
        assert name in listed and name in TOOL_NAMES
        assert len(listed[name].description) > 100  # an agent can use it without the code
    window_settings = {
        "diameter_mm",
        "thickness_mm",
        "material",
        "coating",
        "refractive_index",
        "abbe_number",
        "line",
    }
    for name in WINDOW_TOOLS:
        assert window_settings <= set(listed[name].input_schema["properties"])
    for name in MEDIUM_TOOLS:
        assert {"medium", "refractive_index", "abbe_number", "line"} <= set(
            listed[name].input_schema["properties"]
        )
    assert "element" in listed["set_gap_medium"].input_schema["required"]
    assert "element" in listed["set_window"].input_schema["required"]


def _call(server, name, arguments):
    result = anyio.run(server.call_tool, name, arguments)
    return json.loads(result.content[0].text)


def test_an_agent_adds_a_window_and_fills_the_image_gap_over_mcp():
    server = build_server()
    _call(server, "add_window", {"thickness_mm": 5.0, "material": "diamond"})
    design = _call(server, "set_gap_medium", {"element": 1, "medium": "water"})
    window = design["elements"][1]
    assert window["window"]["material"] == "DIAMOND" and window["window"]["thickness_mm"] == 5.0
    assert design["image_medium"]["name"] == "WATER"
    options = _call(server, "list_window_options", {})
    assert "DIAMOND" in {material["name"] for material in options["materials"]}
    assert _call(server, "list_media", {})["media"][0]["name"] == "air"


def test_a_refused_request_comes_back_over_mcp_with_its_reason():
    server = build_server()
    with pytest.raises(ToolError, match="not a medium RayCrafter offers"):
        anyio.run(server.call_tool, "set_gap_medium", {"element": 0, "medium": "mercury"})
    with pytest.raises(ToolError, match="not a window material"):
        anyio.run(server.call_tool, "add_window", {"material": "unobtainium"})


# --------------------------------------------------------------- rectangles (#23)


def test_a_rectangular_window_by_script(bench):
    plate = bench.add_window(width_mm=20.0, height_mm=10.0)
    assert (plate.shape, plate.width_mm, plate.height_mm) == ("rectangle", 20.0, 10.0)
    assert plate.is_window and plate.thickness_mm == 2.0
    assert bench.set_window(plate.id, width_mm=15.0).width_mm == 15.0
    round_one = bench.set_window(plate.id, diameter_mm=12.0)
    assert (round_one.shape, round_one.width_mm, round_one.clear_diameter_mm) == (None, None, 12.0)
    with pytest.raises(ValueError, match="not both"):
        bench.set_window(plate.id, diameter_mm=12.0, width_mm=5.0, height_mm=5.0)


def test_a_rectangular_aperture_by_script(bench):
    slit = bench.add_aperture(front_z_mm=30.0, width_mm=6.0, height_mm=2.0)
    assert (slit.kind, slit.shape, slit.width_mm, slit.height_mm) == (
        "aperture",
        "rectangle",
        6.0,
        2.0,
    )
    assert slit.clear_diameter_mm is None and slit.surface_range is not None
    assert bench.set_aperture(slit.id, height_mm=3.0).height_mm == 3.0
    with pytest.raises(ValueError, match="cannot be the aperture stop"):
        bench.set_stop(slit.id)
    round_one = bench.set_aperture(slit.id, diameter_mm=4.0)
    assert (round_one.shape, round_one.clear_diameter_mm, round_one.width_mm) == (
        "round",
        4.0,
        None,
    )
    opened = bench.set_aperture(slit.id)
    assert (opened.shape, opened.clear_diameter_mm, opened.surface_range) == (None, None, None)
    for wrong in ({"width_mm": 5.0}, {"diameter_mm": 4.0, "width_mm": 5.0, "height_mm": 5.0}):
        with pytest.raises(ValueError):
            bench.add_aperture(**wrong)


def test_an_agent_is_told_the_shape_of_apertures_and_windows(tools):
    tools.add_aperture(width_mm=6.0, height_mm=2.0)
    tools.add_aperture()
    plate = tools.add_window(width_mm=20.0, height_mm=10.0)["elements"][2]
    slit, iris = tools.get_design()["elements"][:2]
    assert (slit["rectangle_mm"], slit["diameter_mm"], slit["is_open"]) == ([6.0, 2.0], None, False)
    assert (iris["rectangle_mm"], iris["diameter_mm"], iris["is_open"]) == (None, None, True)
    assert plate["rectangle_mm"] == [20.0, 10.0]
    assert plate["window"]["diameter_mm"] is None
