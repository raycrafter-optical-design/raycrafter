"""Fold mirrors from Python and for agents (#158): ``Bench``, ``DesignTools`` and the MCP tools.

The expected positions in space are worked out by hand in the comments, from the rule of
``PlacedMirror``: light meets the mirror along +z, its normal is sin(i) t - cos(i) z with t the
direction it turns towards, and the axes after it are the mirror images of those in front.
"""

import json

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter.api import Bench
from raycrafter.control.link import LinkServer
from raycrafter.control.tools import (
    EDITING_TOOL_NAMES,
    LINK_ONLY_TOOL_NAMES,
    READ_ONLY_TOOL_NAMES,
    TOOL_NAMES,
    DesignTools,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import PlacedMirror
from raycrafter.mcp_server.server import build_server

MIRROR_SETTING_NAMES = {
    "incidence_deg",
    "turn_deg",
    "shape",
    "diameter_mm",
    "width_mm",
    "length_mm",
    "label",
}


@pytest.fixture(params=["headless", "connected"])
def bench_and_model(request, tmp_path):
    """A Bench on its own, or one driving a stand-in window (a link serving DesignTools).

    Returns the bench and the model its edits end up in.
    """
    if request.param == "headless":
        bench = Bench(empty=True)
        yield bench, bench._tools.model
        return
    tools = DesignTools(OpticalModel(add_default_lens=False))

    def handler(tool_name, arguments):
        assert tool_name in TOOL_NAMES + LINK_ONLY_TOOL_NAMES
        return getattr(tools, tool_name)(**arguments)

    endpoint_path = tmp_path / "agent_link.json"
    server = LinkServer(handler, endpoint_path)
    server.start()
    yield Bench.connect(endpoint_path), tools.model
    server.stop()


@pytest.fixture
def bench(bench_and_model):
    return bench_and_model[0]


@pytest.fixture
def tools():
    return DesignTools(OpticalModel(add_default_lens=False))


# ------------------------------------------------------------------------------ the Bench


def test_a_mirror_added_to_the_bench_has_the_documented_defaults(bench):
    mirror = bench.add_mirror()
    assert mirror.kind == "fold_mirror" and mirror.index == 0
    assert (mirror.incidence_deg, mirror.turn_deg, mirror.shape) == (45.0, 90.0, "ellipse")
    assert (mirror.diameter_mm, mirror.width_mm, mirror.length_mm) == (25.4, 25.4, 36.0)
    assert mirror.label == ""
    # Nothing a lens has:
    assert mirror.part_number is None and mirror.focal_length_mm is None
    assert mirror.clear_diameter_mm is None and mirror.thickness_mm == 0.0
    assert not mirror.is_stop and not mirror.is_back_aperture


def test_the_documented_defaults_are_those_of_a_mirror():
    mirror = PlacedMirror(z=0.0)
    assert (mirror.incidence_deg, mirror.turn_deg, mirror.shape.value) == (45.0, 90.0, "ellipse")
    assert (mirror.diameter_mm, mirror.width_mm, mirror.length_mm) == (25.4, 25.4, 36.0)


def test_add_mirror_puts_it_behind_the_last_element_or_where_asked(bench):
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    behind = bench.add_mirror(label="behind")
    assert behind.index == 1 and behind.front_z_mm > 100.0 and behind.label == "behind"
    placed = bench.add_mirror(z_mm=60.0, incidence_deg=30.0, turn_deg=270.0)
    assert (placed.index, placed.front_z_mm) == (0, 60.0)
    assert (placed.incidence_deg, placed.turn_deg) == (30.0, 270.0)


def test_insert_mirror_goes_in_front_of_between_and_behind_lenses(bench):
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.add_paraxial_lens(100.0, front_z_mm=200.0)
    middle = bench.insert_mirror(150.0)
    assert (middle.index, middle.front_z_mm) == (1, 150.0)
    front = bench.insert_mirror(40.0, shape="round", diameter_mm=20.0)
    assert (front.index, front.front_z_mm, front.shape, front.diameter_mm) == (
        0,
        40.0,
        "round",
        20.0,
    )
    back = bench.insert_mirror(260.0)
    assert [element.kind for element in bench.elements] == [
        "fold_mirror",
        "lens",
        "fold_mirror",
        "lens",
        "fold_mirror",
    ]
    assert back.index == 4 and back.front_z_mm == 260.0


def test_set_mirror_changes_what_is_given_and_leaves_the_rest(bench):
    mirror = bench.add_mirror(z_mm=100.0, label="first")
    changed = bench.set_mirror(mirror.index, incidence_deg=30.0, shape="rectangle", width_mm=20.0)
    assert (changed.incidence_deg, changed.turn_deg, changed.shape) == (30.0, 90.0, "rectangle")
    assert (changed.width_mm, changed.length_mm, changed.diameter_mm) == (20.0, 36.0, 25.4)
    assert changed.label == "first" and changed.front_z_mm == 100.0 and changed.id == mirror.id
    # Changing the shape back restores the size it had.
    assert bench.set_mirror(mirror.index, shape="ellipse").diameter_mm == 25.4
    assert bench.set_mirror(mirror.index, label="").label == ""
    assert bench.set_mirror(mirror.index, turn_deg=450.0).turn_deg == 90.0  # kept below 360


def test_a_mirror_is_found_by_its_id_even_after_it_moves(bench):
    mirror = bench.add_mirror(z_mm=150.0)
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)  # now the mirror is element 1
    assert bench.element(mirror.id).index == 1
    assert bench.set_mirror(mirror.id, turn_deg=180.0).turn_deg == 180.0
    assert bench.element(1).turn_deg == 180.0


def test_the_bench_refuses_what_the_core_refuses(bench):
    mirror = bench.add_mirror(z_mm=100.0)
    lens = bench.add_paraxial_lens(100.0, front_z_mm=200.0)
    with pytest.raises(ValueError, match="angle of incidence"):
        bench.add_mirror(incidence_deg=3.0)
    with pytest.raises(ValueError, match="angle of incidence"):
        bench.insert_mirror(50.0, incidence_deg=90.0)
    with pytest.raises(ValueError, match="shape is one of"):
        bench.set_mirror(mirror.index, shape="square")
    with pytest.raises(ValueError, match="diameter_mm"):
        bench.set_mirror(mirror.index, diameter_mm=0.0)
    with pytest.raises(ValueError, match="length_mm"):
        bench.add_mirror(length_mm=2000.0)
    with pytest.raises(ValueError, match="finite"):
        bench.insert_mirror(float("nan"))
    with pytest.raises(ValueError, match="not a fold mirror"):
        bench.set_mirror(lens.index, turn_deg=0.0)
    with pytest.raises(ValueError):
        bench.set_mirror("no-such-id", turn_deg=0.0)
    with pytest.raises(TypeError):  # a name that is not a setting
        bench.set_mirror(mirror.index, colour="red")
    assert len(bench.elements) == 2


def test_a_refused_set_mirror_changes_nothing(bench):
    mirror = bench.add_mirror(z_mm=100.0)
    with pytest.raises(ValueError, match="diameter_mm"):
        bench.set_mirror(mirror.index, incidence_deg=30.0, diameter_mm=0.0)
    assert bench.element(mirror.index).incidence_deg == 45.0


def test_a_mirror_cannot_be_the_stop_or_the_back_aperture(bench):
    bench.add_mirror(z_mm=100.0)
    with pytest.raises(ValueError, match="cannot be the aperture stop"):
        bench.set_stop(0)
    with pytest.raises(ValueError, match="cannot be the back aperture"):
        bench.set_back_aperture(0)


def test_flipping_or_replacing_a_mirror_says_it_is_not_a_lens(bench):
    bench.add_mirror(z_mm=100.0)
    with pytest.raises(ValueError, match="not a lens"):
        bench.flip_lens(0)
    with pytest.raises(ValueError, match="Only a lens"):
        bench.replace_lens(0, "AC254-100-A")


def test_a_mirror_can_be_moved_and_deleted_like_an_aperture(bench):
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    mirror = bench.add_mirror(z_mm=150.0)
    assert bench.move_element(mirror.id, 170.0).front_z_mm == 170.0
    bench.delete_element(mirror.id)
    assert [element.kind for element in bench.elements] == ["lens"]


def test_the_representation_counts_mirrors_and_apertures_apart(bench):
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.add_mirror(z_mm=150.0)
    bench.add_mirror(z_mm=200.0)
    bench.add_aperture(diameter_mm=5.0)
    assert "1 lens, 1 aperture, 2 mirrors," in repr(bench)


def test_other_elements_have_no_mirror_properties(bench):
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.add_aperture(diameter_mm=5.0)
    for element in bench.elements:
        assert (element.incidence_deg, element.turn_deg, element.shape, element.label) == (
            None,
            None,
            None,
            None,
        )
        assert (element.diameter_mm, element.width_mm, element.length_mm) == (None, None, None)


def test_a_mirror_can_be_undone_as_an_aperture_can(bench_and_model):
    bench, model = bench_and_model
    model.clear_undo_history()
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    model.record_undo_step()
    mirror = bench.add_mirror(z_mm=150.0)
    model.record_undo_step()
    bench.set_mirror(mirror.id, turn_deg=0.0)
    model.record_undo_step()
    assert model.undo() and bench.element(mirror.id).turn_deg == 90.0
    assert model.undo() and [element.kind for element in bench.elements] == ["lens"]
    assert model.redo() and bench.elements[1].id == mirror.id


# ------------------------------------------------------------------------ where it is in space


def _two_lenses_and_the_mirrors(bench, *mirrors):
    """Mirrors of (z_mm, incidence_deg, turn_deg) on an empty bench."""
    for z_mm, incidence_deg, turn_deg in mirrors:
        placed = bench.add_mirror(z_mm=z_mm, incidence_deg=incidence_deg, turn_deg=turn_deg)
        assert placed.front_z_mm == z_mm


def test_with_no_mirror_a_position_is_the_one_given(bench):
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    assert bench.position_in_space(300.0, 1.5, -2.0) == (1.5, -2.0, 300.0)
    assert bench.position_in_space(-5.0) == (0.0, 0.0, -5.0)


def test_one_fold_up(bench):
    # A 45 degree mirror at z = 100 turning the light towards +y (up). Its normal is
    # (0, sin 45, -cos 45); the mirror image of z is +y, and that of y is +z, x is unchanged.
    _two_lenses_and_the_mirrors(bench, (100.0, 45.0, 90.0))
    assert bench.position_in_space(60.0, 1.0, 2.0) == pytest.approx((1.0, 2.0, 60.0))  # in front
    assert bench.position_in_space(150.0) == pytest.approx((0.0, 50.0, 100.0))
    # Off the axis by x = 3 and y = 2 (y runs along +z after the mirror):
    assert bench.position_in_space(150.0, 3.0, 2.0) == pytest.approx((3.0, 50.0, 102.0))


def test_a_point_exactly_at_a_mirror_is_behind_it(bench):
    _two_lenses_and_the_mirrors(bench, (100.0, 45.0, 90.0))
    # On the axis it is the same either side; off it the leg behind the mirror is used.
    assert bench.position_in_space(100.0) == pytest.approx((0.0, 0.0, 100.0))
    assert bench.position_in_space(100.0, 3.0, 2.0) == pytest.approx((3.0, 0.0, 102.0))
    assert bench.position_in_space(99.999, 3.0, 2.0) == pytest.approx((3.0, 2.0, 99.999))


def test_one_fold_to_minus_x(bench):
    # Turning towards 180 degrees (-x): normal (-sin 45, 0, -cos 45), so z maps to -x.
    _two_lenses_and_the_mirrors(bench, (100.0, 45.0, 180.0))
    assert bench.position_in_space(140.0) == pytest.approx((-40.0, 0.0, 100.0))


def test_a_steeper_fold_goes_at_the_angle_the_path_turns(bench):
    # Incidence 30 degrees: the path turns by 180 - 60 = 120 degrees. Towards +y that is a
    # direction (0, sin 120, cos 120) = (0, 0.866025, -0.5): 40 mm on is 34.641 up, 20 back.
    _two_lenses_and_the_mirrors(bench, (100.0, 30.0, 90.0))
    assert bench.position_in_space(140.0) == pytest.approx((0.0, 34.641016, 80.0), abs=1e-3)


def test_two_folds_out_of_the_plane_of_the_side_view(bench):
    # Mirror 1 at z = 100 turns the light to +x. Mirror 2, 100 mm along that, at space
    # (100, 0, 100), turns it towards the leg's own +y, which is space +y: the light then goes
    # up from there. 50 mm beyond mirror 2 is (100, 50, 100).
    _two_lenses_and_the_mirrors(bench, (100.0, 45.0, 0.0), (200.0, 45.0, 90.0))
    assert bench.position_in_space(150.0) == pytest.approx((50.0, 0.0, 100.0))
    assert bench.position_in_space(250.0) == pytest.approx((100.0, 50.0, 100.0))
    # Behind mirror 2 the x axis is space +z and the y axis is space +x:
    assert bench.position_in_space(250.0, 3.0, 2.0) == pytest.approx((102.0, 50.0, 103.0))


def test_two_folds_that_zigzag_sideways(bench):
    # Both turn towards +x of the leg in front. After mirror 1 the light goes along +x; the
    # leg's x is space +z, so mirror 2 turns it back to +z, 100 mm to the side: the path
    # leaves mirror 2 at (100, 0, 100) heading along +z.
    _two_lenses_and_the_mirrors(bench, (100.0, 45.0, 0.0), (200.0, 45.0, 0.0))
    assert bench.position_in_space(250.0) == pytest.approx((100.0, 0.0, 150.0))


def test_bad_positions_are_refused(bench):
    with pytest.raises(ValueError, match="finite"):
        bench.position_in_space(float("inf"))
    with pytest.raises(ValueError, match="x_mm"):
        bench.position_in_space(10.0, x_mm=float("nan"))


def test_the_position_tool_says_which_leg_the_point_is_on(tools):
    tools.add_mirror(turn_deg=0.0)
    tools.insert_mirror(200.0, turn_deg=90.0)
    legs = [tools.get_position_in_space(z_mm=z)["leg"] for z in (50.0, 150.0, 250.0, 250.0)]
    assert legs[:3] == [0, 1, 2]
    exactly = tools.get_position_in_space(z_mm=tools.model.state.elements[0].z)
    assert exactly["leg"] == 1


# --------------------------------------------------------------- a folded design, end to end


def test_a_script_builds_a_folded_design_with_the_same_focal_length(bench):
    """Lens, mirror, lens: two f = 100 mm lenses 60 mm apart, the mirror between them.

    By hand: 1/f = 1/100 + 1/100 - 60/(100 x 100) = 0.014, so f = 71.4286 mm and the image of
    a collimated beam is f (1 - 60/100) = 28.5714 mm behind the second lens.
    """

    def build(with_mirror: bool) -> Bench:
        if bench.is_connected:  # reuse the stand-in window for the folded one
            design = bench if with_mirror else Bench(empty=True)
        else:
            design = Bench(empty=True)
        design.add_paraxial_lens(100.0, front_z_mm=100.0)
        if with_mirror:
            design.add_mirror(z_mm=130.0, incidence_deg=45.0, turn_deg=90.0, label="periscope")
        design.add_paraxial_lens(100.0, front_z_mm=160.0)
        return design

    plain, folded = build(False), build(True)
    assert [element.kind for element in folded.elements] == ["lens", "fold_mirror", "lens"]
    for design in (plain, folded):
        design.autofocus()
        summary = design.summary()
        assert summary.effective_focal_length_mm == pytest.approx(500.0 / 7.0, abs=1e-3)
        assert design.image_z_mm == pytest.approx(160.0 + 200.0 / 7.0, abs=0.05)
    assert folded.image_z_mm == pytest.approx(plain.image_z_mm, abs=1e-6)
    assert folded.summary().rms_spot_radius_um == pytest.approx(
        plain.summary().rms_spot_radius_um, abs=1e-6
    )

    # The image is 58.5714 mm from the mirror, up in space.
    image = folded.position_in_space(folded.image_z_mm)
    assert image == pytest.approx((0.0, 160.0 + 200.0 / 7.0 - 130.0, 130.0), abs=0.05)


# ------------------------------------------------------------------------------ the tools


def test_the_mirror_tools_return_the_design_with_the_mirror_in_it(tools):
    design = tools.add_mirror(incidence_deg=30.0, label="m")
    assert design["new_element_index"] == 0 and design["folded"] is True
    mirror = design["elements"][0]
    assert mirror["type"] == "fold_mirror" and mirror["label"] == "m"
    assert mirror["incidence_deg"] == 30.0 and mirror["turn_deg"] == 90.0
    assert mirror["shape"] == "ellipse"
    assert (mirror["diameter_mm"], mirror["width_mm"], mirror["length_mm"]) == (25.4, 25.4, 36.0)
    assert mirror["surface_range"] == [1, 1]
    json.dumps(design, allow_nan=False)

    design = tools.insert_mirror(z_mm=50.0, turn_deg=180.0)
    assert design["new_element_index"] == 0 and design["elements"][0]["front_z_mm"] == 50.0
    design = tools.set_mirror(design["elements"][0]["id"], shape="rectangle", width_mm=10.0)
    assert (
        design["elements"][0]["shape"] == "rectangle" and design["elements"][0]["width_mm"] == 10.0
    )
    assert tools.set_mirror(1, label=None)["elements"][1]["label"] == "m"  # null leaves it


def test_a_design_without_mirrors_is_not_folded(tools):
    tools.add_lens("AC254-100-A")
    design = tools.get_design()
    assert design["folded"] is False
    assert "incidence_deg" not in design["elements"][0]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda tools: tools.add_mirror(incidence_deg=2.0), "angle of incidence"),
        (lambda tools: tools.insert_mirror(30.0, shape="square"), "shape is one of"),
        (lambda tools: tools.insert_mirror(float("nan")), "finite"),
        (lambda tools: tools.set_mirror(0, diameter_mm=-1.0), "diameter_mm"),
        (lambda tools: tools.set_mirror(1, turn_deg=0.0), "not a fold mirror"),
        (lambda tools: tools.set_mirror(5, turn_deg=0.0), "5"),
        (lambda tools: tools.get_position_in_space(float("nan")), "finite"),
    ],
)
def test_bad_mirror_requests_are_refused_by_the_tools(tools, call, message):
    tools.add_mirror()
    tools.add_paraxial_lens(100.0, front_z_mm=300.0)
    with pytest.raises(ValueError, match=message):
        call(tools)


def test_the_new_tools_are_listed_and_editing_ones_redraw_the_window():
    for name in ("add_mirror", "insert_mirror", "set_mirror"):
        assert name in EDITING_TOOL_NAMES
    assert "get_position_in_space" in READ_ONLY_TOOL_NAMES


def test_step_export_reports_mirrors_as_well_as_solids_and_rays(tools, tmp_path):
    pytest.importorskip("OCP")
    tools.add_lens("AC254-100-A")
    tools.add_mirror()
    result = tools.save_step(str(tmp_path / "folded.step"), ray_rings=1)
    assert (result["solid_count"], result["mirror_count"], result["ray_count"]) == (2, 1, 7)


def test_a_connected_bench_reports_mirrors_in_a_step_export(bench, tmp_path):
    pytest.importorskip("OCP")
    bench.add_lens("AC254-100-A")
    bench.add_mirror()
    export = bench.save_step(tmp_path / "folded.step")
    assert (export.solid_count, export.mirror_count, export.ray_count) == (2, 1, 0)


# --------------------------------------------------------------------------- the MCP server


def _call(server, name, arguments):
    result = anyio.run(server.call_tool, name, arguments)
    return json.loads(result.content[0].text)


def test_the_mcp_server_publishes_the_mirror_tools_with_their_settings():
    server = build_server()
    listed = {tool.name: tool for tool in anyio.run(server.list_tools)}
    for name in ("add_mirror", "insert_mirror", "set_mirror", "get_position_in_space"):
        assert name in listed and name in TOOL_NAMES
        assert len(listed[name].description) > 200  # an agent can use it without the code
    for name in ("add_mirror", "insert_mirror", "set_mirror"):
        assert MIRROR_SETTING_NAMES <= set(listed[name].input_schema["properties"])
    assert {"z_mm", "x_mm", "y_mm"} == set(
        listed["get_position_in_space"].input_schema["properties"]
    )
    assert "z_mm" in listed["insert_mirror"].input_schema["required"]
    assert "element" in listed["set_mirror"].input_schema["required"]
    words = listed["add_mirror"].description
    for phrase in ("straight", "0 is +x", "90 is up", "not the aperture stop", "along the"):
        assert phrase in words


def test_an_agent_adds_sets_and_locates_a_mirror_through_mcp():
    server = build_server()
    # The server's bench starts with one lens (the ACT508-200-A at z = 100 mm).
    design = _call(server, "insert_mirror", {"z_mm": 400.0, "turn_deg": 180.0})
    mirror = design["elements"][1]
    assert mirror["front_z_mm"] == 400.0
    assert design["new_element_index"] == 1 and mirror["type"] == "fold_mirror"

    by_id = _call(server, "set_mirror", {"element": mirror["id"], "incidence_deg": 45.0})
    by_index = _call(server, "set_mirror", {"element": 1, "shape": "round", "diameter_mm": 20.0})
    assert by_id["elements"][1]["incidence_deg"] == 45.0
    assert by_index["elements"][1]["shape"] == "round"

    where = _call(server, "get_position_in_space", {"z_mm": 440.0})
    assert (where["x_mm"], where["y_mm"], where["z_mm"], where["leg"]) == (-40.0, 0.0, 400.0, 1)


def test_the_mcp_server_refuses_bad_mirror_requests_with_the_reason():
    server = build_server()
    _call(server, "add_mirror", {})  # element 1, behind the starting lens
    with pytest.raises(ToolError, match="angle of incidence"):
        anyio.run(server.call_tool, "set_mirror", {"element": 1, "incidence_deg": 100.0})
    with pytest.raises(ToolError, match="shape is one of"):
        anyio.run(server.call_tool, "add_mirror", {"shape": "triangle"})
    with pytest.raises(ToolError, match="not a fold mirror"):
        anyio.run(server.call_tool, "set_mirror", {"element": 0, "label": "x"})
