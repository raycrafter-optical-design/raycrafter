"""Obstructions with spider vanes (#374): their geometry, their place on the bench and files.

The analyses of an obstructed pupil are checked in ``test_obstruction_analyses``.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from raycrafter.core import OpticalModel, obstructions, zmx_export
from raycrafter.core.analysis import trace_fast
from raycrafter.core.materials import WATER
from raycrafter.core.optic_apertures import RIM_TOLERANCE_MM, ObstructionAperture
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.state import (
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedObstruction,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.user_parts import load_part, part_from_elements, save_part
from raycrafter.core.zmx_import import load_zmx
from raycrafter.core.zmx_left_out import left_out_of_zmx
from raycrafter.core.zmx_obstructions import ZmxObscuration, obstruction_of, read_obscuration
from raycrafter.core.zmx_unfold import ZmxImportError
from tests.act508 import act508_model


def model_with(**settings) -> OpticalModel:
    """The ACT508-200-A at z = 100 mm with an obstruction at z = 50 mm."""
    model = act508_model()
    model.insert_element(model.make_obstruction(50.0, **settings))
    return model


# ----------------------------------------------------------------------------- geometry


def test_a_round_body_blocks_inside_its_circle_only():
    disc = obstructions.make_obstruction(0.0, diameter_mm=4.0, vane_count=0)
    x = np.array([0.0, 1.99, 2.01, 0.0, 1.5])
    y = np.array([0.0, 0.0, 0.0, -1.99, 1.5])
    assert obstructions.blocked(disc, x, y).tolist() == [True, True, False, True, False]


def test_an_ellipse_and_a_rectangle_off_the_axis():
    ellipse = obstructions.make_obstruction(
        0.0, shape="ellipse", width_mm=6.0, height_mm=2.0, centre_y_mm=5.0, vane_count=0
    )
    x, y = np.array([2.9, 0.0, 0.0]), np.array([5.0, 5.9, 3.9])
    assert obstructions.blocked(ellipse, x, y).tolist() == [True, True, False]
    rectangle = obstructions.make_obstruction(
        0.0, shape="rectangle", width_mm=6.0, height_mm=2.0, centre_x_mm=-1.0, vane_count=0
    )
    x, y = np.array([-3.9, 1.9, 2.1]), np.array([0.9, -0.9, 0.0])
    assert obstructions.blocked(rectangle, x, y).tolist() == [True, True, False]


def test_vanes_run_outwards_from_the_centre_at_their_angles():
    spider = obstructions.make_obstruction(
        0.0, diameter_mm=0.0, vane_count=3, vane_width_mm=0.2, vane_angle_deg=90.0
    )
    assert obstructions.vane_angles_deg(spider).tolist() == pytest.approx([90.0, 210.0, 330.0])
    # Up the first vane, but not down: a vane starts at the centre.
    x, y = np.array([0.05, 0.05]), np.array([20.0, -20.0])
    assert obstructions.blocked(spider, x, y).tolist() == [True, False]
    angle = math.radians(210.0)
    on_second = (10.0 * math.cos(angle), 10.0 * math.sin(angle))
    assert obstructions.blocked(spider, np.array([on_second[0]]), np.array([on_second[1]]))[0]


def test_the_default_is_a_small_disc_with_four_vanes_of_one_mm_in_an_x():
    obstruction = obstructions.make_obstruction(0.0)
    assert obstruction.vane_count == 4 and obstruction.vane_width_mm == 1.0
    assert obstruction.vane_angle_deg == 45.0
    assert obstruction.shape == "round" and obstruction.diameter_mm > 0.0


def test_one_that_blocks_nothing_has_no_surface():
    assert obstructions.make_obstruction(0.0, diameter_mm=0.0, vane_count=0).surface_count == 0
    nothing = obstructions.make_obstruction(0.0, diameter_mm=0.0, vane_width_mm=0.0)
    assert nothing.surface_count == 0
    assert obstructions.make_obstruction(0.0, diameter_mm=0.0).surface_count == 1  # vanes alone


def test_its_surface_blocks_what_its_geometry_says():
    model = model_with(diameter_mm=6.0, vane_count=4, vane_width_mm=1.0)
    optic = build_optic(model.state)
    aperture = optic.surfaces.surfaces[1].aperture
    assert isinstance(aperture, ObstructionAperture)
    x = np.linspace(-10.0, 10.0, 41)
    x, y = np.meshgrid(x, x)
    obstruction = model.state.elements[0]
    # Its edges are pulled in by the rim tolerance, so a ray on an edge passes (#390).
    shrunk = obstructions.blocked(obstruction, x, y, shrink_mm=RIM_TOLERANCE_MM)
    assert np.array_equal(aperture.contains(x, y), ~shrunk)


def test_outlines_for_drawing():
    obstruction = obstructions.make_obstruction(0.0, diameter_mm=4.0, centre_x_mm=1.0)
    x, y = obstructions.body_outline_mm(obstruction)
    assert np.hypot(x - 1.0, y) == pytest.approx(2.0)
    vanes = obstructions.vane_outlines_mm(obstruction, reach_mm=10.0)
    assert len(vanes) == 4
    for vane_x, vane_y in vanes:  # each reaches the circle it is drawn to, and no further
        assert np.hypot(vane_x, vane_y).max() == pytest.approx(10.0, abs=0.6)


# -------------------------------------------------------------------------------- rules


@pytest.mark.parametrize(
    "settings",
    [
        {"diameter_mm": -1.0},
        {"width_mm": float("nan")},
        {"vane_count": 13},
        {"vane_count": 2.5},
        {"vane_width_mm": -0.1},
        {"centre_x_mm": 1e4},
        {"vane_angle_deg": float("inf")},
        {"shape": "star"},
        {"radius_mm": 3.0},
    ],
)
def test_bad_settings_are_refused_and_change_nothing(settings):
    model = model_with()
    before = model.state.elements[0]
    kept = PlacedObstruction(**{**before.__dict__})
    with pytest.raises(ValueError):
        model.set_obstruction(0, **settings)
    assert model.state.elements[0] == kept


def test_set_obstruction_changes_it_and_needs_an_obstruction():
    model = model_with()
    model.set_obstruction(0, shape="rectangle", width_mm=8.0, height_mm=5.0, vane_angle_deg=-90.0)
    obstruction = model.state.elements[0]
    assert obstruction.shape == "rectangle" and obstruction.vane_angle_deg == 270.0
    assert obstruction.usual_name == "Obstruction 8 × 5 mm"
    with pytest.raises(ValueError, match="not an obstruction"):
        model.set_obstruction(1, diameter_mm=3.0)


def test_an_obstruction_takes_neither_role():
    model = model_with()
    with pytest.raises(ValueError, match="stop"):
        model.set_stop(0)
    with pytest.raises(ValueError, match="back aperture"):
        model.set_back_aperture(0)


def test_it_goes_into_a_locked_gap_and_out_again():
    model = act508_model()
    model.add_lens("ACT508-200-A")
    state = model.state
    state.elements[1].z = state.elements[0].back_z + 80.0
    state.image_z = state.elements[1].back_z + 200.0
    model.make_assembly(0, 1, "pair")
    middle = state.elements[0].back_z + 40.0
    lens_z = [lens.z for lens in state.lenses]
    model.insert_elements([model.make_obstruction(middle)])
    assert [type(element) for element in state.elements] == [
        PlacedLens,
        PlacedObstruction,
        PlacedLens,
    ]
    assert state.elements[0].locked_to_next and state.elements[1].locked_to_next
    model.move_element(1, middle + 10.0)
    assert state.elements[1].z == pytest.approx(middle + 10.0)
    # The locked gaps are honoured: the lenses came with it.
    assert [lens.z for lens in state.lenses] == pytest.approx([z + 10.0 for z in lens_z])
    model.delete_element(1)
    assert [lens.z for lens in state.lenses] == pytest.approx([z + 10.0 for z in lens_z])


def test_turning_an_assembly_round_mirrors_it_in_x():
    model = act508_model()
    state = model.state
    z = state.elements[0].back_z + 20.0
    shadow = model.make_obstruction(z, centre_x_mm=2.0, centre_y_mm=1.0, vane_angle_deg=30.0)
    model.insert_elements([shadow])
    model.add_lens("ACT508-200-A")
    model.make_assembly(0, 2, "turned")
    model.flip_assembly(0)
    obstruction = next(e for e in state.elements if isinstance(e, PlacedObstruction))
    assert (obstruction.centre_x_mm, obstruction.centre_y_mm) == (-2.0, 1.0)
    assert obstruction.vane_angle_deg == pytest.approx(150.0)


def test_the_gaps_either_side_hold_one_medium():
    model = model_with()
    model.set_gap_medium(0, WATER)  # behind the obstruction
    assert model.state.source_medium == WATER and model.state.elements[0].medium_after == WATER


# -------------------------------------------------------------------------------- files


def test_state_and_project_round_trip():
    state = model_with(
        shape="ellipse",
        width_mm=7.0,
        height_mm=5.0,
        centre_y_mm=-1.5,
        vane_count=3,
        vane_width_mm=0.5,
        vane_angle_deg=12.0,
        label="Secondary",
    ).state
    assert state_from_dict(json.loads(json.dumps(state_to_dict(state)))) == state
    assert project_from_dict(json.loads(json.dumps(project_to_dict(state)))) == state


def test_a_bad_obstruction_in_a_project_file_is_refused():
    data = project_to_dict(model_with().state)
    data["elements"][0]["vane_count"] = -1
    with pytest.raises(ProjectFileError, match="vanes"):
        project_from_dict(data)
    data = project_to_dict(model_with().state)
    data["elements"][0]["is_stop"] = True
    with pytest.raises(ProjectFileError, match="obstruction"):
        project_from_dict(data)


def test_a_user_part_keeps_its_obstruction(tmp_path):
    part = part_from_elements("shadow", model_with(centre_x_mm=1.0, label="O").state.elements)
    loaded = load_part(save_part(part, tmp_path))
    assert loaded.elements == part.elements


# ----------------------------------------------------------------------------------- ZMX


@pytest.mark.parametrize(
    "settings, keyword",
    [
        ({"diameter_mm": 3.0}, "OBSC 0.0000000000000000E+00 1.5000000000000000E+00"),
        ({"shape": "ellipse", "width_mm": 4.0, "height_mm": 2.0, "centre_x_mm": 1.0}, "ELOB"),
        ({"shape": "rectangle", "width_mm": 5.0, "height_mm": 3.0, "centre_y_mm": -0.5}, "SQOB"),
    ],
)
def test_a_zmx_file_keeps_the_body_and_reads_it_back(tmp_path, settings, keyword):
    model = act508_model()
    model.insert_element(model.make_obstruction(50.0, vane_count=0, **settings))
    path = tmp_path / "obstructed.zmx"
    model.save_zmx(str(path))
    assert keyword in path.read_text()
    assert left_out_of_zmx(model.state) == []  # no vanes: the file holds it all
    loaded = load_zmx(str(path), model.catalog)
    (obstruction,) = [e for e in loaded.state.elements if isinstance(e, PlacedObstruction)]
    original = model.state.elements[0]
    lens = loaded.state.lenses[0]
    assert lens.z - obstruction.z == pytest.approx(50.0)
    for name in ("shape", "centre_x_mm", "centre_y_mm", "vane_count"):
        assert getattr(obstruction, name) == getattr(original, name)
    for name in ("diameter_mm",) if original.shape == "round" else ("width_mm", "height_mm"):
        assert getattr(obstruction, name) == pytest.approx(getattr(original, name))
    # The light through is the same (the obstruction is in front of the source plane: the
    # beams are traced back through it).
    assert loaded.state.elements[0] is obstruction
    assert (
        trace_fast(loaded.state).spots[0].pattern_rays_through
        == model.trace_fast().spots[0].pattern_rays_through
    )


@pytest.mark.parametrize(
    "settings, turn_deg",
    [
        ({}, 45.0),  # the default: 4 vanes at 45 degrees, with a body
        ({"vane_count": 3, "vane_angle_deg": 10.0, "centre_x_mm": 1.0, "centre_y_mm": -0.5}, 10.0),
        ({"vane_count": 2, "vane_angle_deg": 210.0, "diameter_mm": 0.0, "centre_y_mm": 1.5}, 30.0),
        ({"vane_count": 4, "vane_angle_deg": 80.0}, -10.0),  # the nearer of Zemax's arms
    ],
)
def test_vanes_off_zemaxs_arms_are_its_spider_turned_by_breaks_and_come_back(
    tmp_path, settings, turn_deg
):
    """Zemax's spider has its first arm along local +x (#418): vanes at any other angle are
    written between coordinate breaks that turn it about z and back, and read back turned."""
    model = model_with(**settings)
    original = model.state.elements[0]
    assert left_out_of_zmx(model.state) == []
    path = tmp_path / "turned.zmx"
    model.save_zmx(str(path))
    blocks = path.read_text().split("SURF ")
    (spider,) = [block for block in blocks if "SPID" in block]
    first, second = blocks[blocks.index(spider) - 1], blocks[blocks.index(spider) + 1]
    assert "TYPE COORDBRK" in first and f"PARM 5 {turn_deg!r}" in first
    assert "TYPE COORDBRK" in second and f"PARM 5 {-turn_deg!r}" in second
    assert "DISZ 0\n" in first and "DISZ 0\n" in spider  # the distance on is the second's
    if original.centre_x_mm or original.centre_y_mm:
        # The decentre is given in the turned axes.
        words = next(line for line in spider.split("\n") if "OBDC" in line).split()
        turn = math.radians(turn_deg)
        x_mm, y_mm = original.centre_x_mm, original.centre_y_mm
        expected = (
            math.cos(turn) * x_mm + math.sin(turn) * y_mm,
            -math.sin(turn) * x_mm + math.cos(turn) * y_mm,
        )
        assert [float(words[1]), float(words[2])] == pytest.approx(expected)

    loaded = load_zmx(str(path), model.catalog)
    (obstruction,) = [e for e in loaded.state.elements if isinstance(e, PlacedObstruction)]
    for name in ("shape", "vane_count", "vane_width_mm", "diameter_mm"):
        assert getattr(obstruction, name) == pytest.approx(getattr(original, name))
    assert obstruction.centre_x_mm == pytest.approx(original.centre_x_mm, abs=1e-12)
    assert obstruction.centre_y_mm == pytest.approx(original.centre_y_mm, abs=1e-12)
    assert obstruction.vane_angle_deg == pytest.approx(turn_deg % 360.0)  # the same vanes
    assert lens_z(loaded) - obstruction.z == pytest.approx(50.0)
    assert not any("left out" in note for note in loaded.notes)
    assert any(f"the first at {turn_deg % 360.0:g} degrees" in note for note in loaded.notes)
    assert (
        trace_fast(loaded.state).spots[0].pattern_rays_through
        == model.trace_fast().spots[0].pattern_rays_through
    )


def lens_z(loaded) -> float:
    return loaded.state.lenses[0].z


@pytest.mark.parametrize(
    "old, new",
    [
        ("  PARM 5 -10.0", "  PARM 5 -12.0"),  # does not turn back
        ("  PARM 4 0\n  PARM 5 -10.0", "  PARM 4 0.5\n  PARM 5 -10.0"),  # tilts about y too
        ("  SPID", "  CLAP 0 9 0\n  SPID"),  # something else is turned
    ],
)
def test_breaks_about_z_that_are_not_a_turned_spider_are_refused(tmp_path, old, new):
    model = model_with(vane_count=3, vane_angle_deg=10.0, diameter_mm=0.0)
    path = tmp_path / "turned.zmx"
    model.save_zmx(str(path))
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))
    with pytest.raises(ZmxImportError, match="about z"):
        load_zmx(str(path), model.catalog)


@pytest.mark.parametrize(
    "turns", [(), (90.0,), (0.0,), (180.0,), (270.0,), (90.0, 0.0), (0.0, 270.0)]
)
def test_optiland_puts_a_turned_spiders_first_arm_where_the_bench_has_it(tmp_path, turns):
    """Independent of our reader: Optiland, which follows Zemax's coordinate breaks, gives the
    spider's surface a local +x (Zemax's first arm) along the first vane in space (``fold_path``),
    in front of a fold mirror and behind one or two (whose local z points back, #418)."""
    from optiland.rays import RealRays

    from raycrafter.core import fold_path
    from tests.test_unit.test_zmx_fold_export import bench, lens, mirror, read_in_optiland

    first = lens("AC254-100-A", 100.0)
    elements: list = [first]
    z = first.back_z + 30.0
    for turn in turns:
        elements.append(mirror(z, incidence_deg=45.0, turn_deg=turn))
        z += 40.0
    vane_deg = 10.0
    elements.append(
        obstructions.make_obstruction(
            z, diameter_mm=0.0, vane_count=3, vane_angle_deg=vane_deg, vane_width_mm=1.0
        )
    )
    elements.append(lens("AC254-150-A", z + 30.0))
    state = bench(elements, image_after_mm=140.0)
    path = tmp_path / "folded_spider.zmx"
    zmx_export.save_zmx(state, str(path))
    optic = read_in_optiland(path)

    legs = fold_path.legs(state)
    origin = np.array(fold_path.to_space(legs, 0.0, 0.0, first.z), float).ravel()
    centre = np.array(fold_path.to_space(legs, 0.0, 0.0, z), float).ravel()
    along = (math.cos(math.radians(vane_deg)), math.sin(math.radians(vane_deg)))
    vane = np.array(fold_path.to_space(legs, *along, z), float).ravel() - centre
    # Optiland's surface 1 is the first lens's front (the stop), at its global origin.
    (spider,) = [
        surface
        for surface in optic.surfaces.surfaces[1:]
        if np.allclose(
            np.asarray(surface.geometry.cs.position_in_gcs, float).ravel(), centre - origin
        )
    ]
    ones, zeros = np.ones(2), np.zeros(2)
    probe = RealRays(np.array([0.0, 1.0]), zeros, zeros, zeros, zeros, ones, ones, 0.55 * ones)
    spider.geometry.cs.globalize(probe)
    local_x = [
        float(np.ravel(values)[1] - np.ravel(values)[0]) for values in (probe.x, probe.y, probe.z)
    ]
    np.testing.assert_allclose(local_x, vane, atol=1e-12)


def test_a_turned_spider_in_a_medium_comes_back(tmp_path):
    """Found in review: in water the turned spider was refused as a break about z on import."""
    model = act508_model()
    model.set_gap_medium(0, WATER)
    z_mm = model.state.elements[0].back_z + 20.0
    model.insert_element(model.make_obstruction(z_mm, diameter_mm=0.0, vane_angle_deg=30.0))
    path = tmp_path / "water_spider.zmx"
    model.save_zmx(str(path))
    assert "PARM 5 30.0" in path.read_text()
    loaded = load_zmx(str(path), model.catalog)
    (obstruction,) = [e for e in loaded.state.elements if isinstance(e, PlacedObstruction)]
    assert (obstruction.vane_count, obstruction.vane_angle_deg) == (4, pytest.approx(30.0))
    assert obstruction.medium_after == WATER
    assert (
        trace_fast(loaded.state).spots[0].pattern_rays_through
        == model.trace_fast().spots[0].pattern_rays_through
    )


def test_a_turned_spider_behind_a_fold_comes_back(tmp_path):
    """Read back turned by our reader too, behind one mirror (its breaks' distances reversed)."""
    from tests.test_unit.test_zmx_fold_export import bench, lens, mirror

    first = lens("AC254-100-A", 100.0)
    fold = mirror(first.back_z + 30.0, incidence_deg=45.0, turn_deg=90.0)
    spider = obstructions.make_obstruction(
        fold.z + 40.0, diameter_mm=6.0, vane_count=3, vane_angle_deg=10.0, centre_x_mm=0.5
    )
    second = lens("AC254-150-A", spider.z + 30.0)
    state = bench([first, fold, spider, second], image_after_mm=140.0)
    path = tmp_path / "folded_spider.zmx"
    zmx_export.save_zmx(state, str(path))
    loaded = load_zmx(str(path), OpticalModel(empty=True).catalog)
    (obstruction,) = [e for e in loaded.state.elements if isinstance(e, PlacedObstruction)]
    assert obstruction.vane_angle_deg == pytest.approx(10.0)
    assert obstruction.centre_x_mm == pytest.approx(0.5) and obstruction.has_body
    assert obstruction.z - loaded.state.lenses[0].back_z == pytest.approx(70.0)


@pytest.mark.parametrize(
    "settings",
    [
        {"vane_count": 4, "vane_angle_deg": 0.0},
        {"vane_count": 4, "vane_angle_deg": 90.0, "centre_x_mm": 1.0, "vane_width_mm": 0.5},
        {"vane_count": 3, "vane_angle_deg": 240.0, "shape": "ellipse", "width_mm": 6.0},
        {"vane_count": 2, "vane_angle_deg": 180.0, "diameter_mm": 0.0, "centre_y_mm": -1.5},
    ],
)
def test_vanes_along_zemax_arms_are_its_spider_and_come_back(tmp_path, settings):
    """``SPID width arms 0``: on a second surface behind the body's (Zemax gives a surface one
    aperture), at its decentre; read back as the same obstruction, the vanes joined to it."""
    model = act508_model()
    model.insert_element(model.make_obstruction(50.0, **{"vane_width_mm": 2.0, **settings}))
    original = model.state.elements[0]
    assert left_out_of_zmx(model.state) == []
    path = tmp_path / "spider.zmx"
    model.save_zmx(str(path))
    text = path.read_text()
    blocks = text.split("SURF ")
    (spider,) = [block for block in blocks if "SPID" in block]
    assert f"SPID {original.vane_width_mm:.16E} {original.vane_count:.1f} 0" in spider
    assert "OBSC" not in spider and "ELOB" not in spider
    if original.has_body:
        (body,) = [block for block in blocks if "OBSC" in block or "ELOB" in block]
        assert "DISZ 0\n" in body  # the spider's surface is at the same place
        assert spider.startswith(str(int(body.split()[0]) + 1))
    if original.centre_x_mm or original.centre_y_mm:
        assert "OBDC" in spider

    loaded = load_zmx(str(path), model.catalog)
    (obstruction,) = [e for e in loaded.state.elements if isinstance(e, PlacedObstruction)]
    for name in ("shape", "centre_x_mm", "centre_y_mm", "vane_count", "vane_width_mm"):
        assert getattr(obstruction, name) == pytest.approx(getattr(original, name))
    assert obstruction.vane_angle_deg == 0.0  # the same vanes, counted from +x
    assert "COORDBRK" not in text  # along Zemax's arms: no breaks
    assert not any("left out" in note for note in loaded.notes)
    assert any("spider" in note for note in loaded.notes)
    assert (
        trace_fast(loaded.state).spots[0].pattern_rays_through
        == model.trace_fast().spots[0].pattern_rays_through
    )


def test_a_spider_is_written_with_folds_and_read_back():
    """The spider's surface is put in after the folds (they need one surface per element)."""
    from tests.test_unit.test_star_pictures import newtonian

    model = newtonian(offset="off")
    index = next(n for n, e in enumerate(model.state.elements) if isinstance(e, PlacedObstruction))
    obstructions.set_obstruction(model.state, index, vane_angle_deg=0.0)  # no such input
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "newtonian.zmx"
        model.save_zmx(str(path))
        loaded = load_zmx(str(path), model.catalog)
    (obstruction,) = [e for e in loaded.state.elements if isinstance(e, PlacedObstruction)]
    assert obstruction.vane_count == 4 and obstruction.has_body
    assert (
        trace_fast(loaded.state).spots[0].pattern_rays_through
        == model.trace_fast().spots[0].pattern_rays_through
    )


def test_a_spider_that_cannot_be_vanes_is_said_so():
    assert obstruction_of(ZmxObscuration("SPID", 1.0, 13.0), 10.0) == (
        "has a spider of 13 arms (RayCrafter holds 1 to 12)"
    )
    vanes = obstruction_of(ZmxObscuration("SPID", 1.5, 3.0, 0.0, 2.0), 10.0)
    assert isinstance(vanes, PlacedObstruction)
    assert (vanes.has_body, vanes.vane_count, vanes.vane_width_mm) == (False, 3, 1.5)
    assert vanes.centre_y_mm == 2.0
    assert read_obscuration(["SPID", "2", "4.0", "0"], None) == ZmxObscuration("SPID", 2.0, 4.0)


@pytest.mark.parametrize("face", ["front", "back"])
def test_an_obscuration_on_a_lens_face_becomes_an_obstruction_beside_it(tmp_path, face):
    """#396: on the stop (the lens's front face) or its back face, at the face's vertex."""
    model = act508_model()
    path = tmp_path / "lens.zmx"
    model.save_zmx(str(path))
    blocks = path.read_text().split("\nSURF ")
    number = 2 if face == "front" else 4  # the doublet's front and back faces (after SURF 0)
    lines = [line for line in blocks[number].split("\n") if line and not line.startswith("  CLAP")]
    blocks[number] = "\n".join([*lines, "  OBSC 0 3 0"])
    path.write_text("\nSURF ".join(blocks))
    loaded = load_zmx(str(path), model.catalog)
    elements = loaded.state.elements
    (obstruction,) = [e for e in elements if isinstance(e, PlacedObstruction)]
    (lens,) = loaded.state.lenses
    assert obstruction.diameter_mm == pytest.approx(6.0)
    if face == "front":
        assert elements.index(obstruction) < elements.index(lens)
        assert obstruction.z == pytest.approx(lens.z)
    else:
        assert elements.index(obstruction) > elements.index(lens)
        assert obstruction.z == pytest.approx(lens.back_z)
    assert not any("left out" in note or "cannot" in note for note in loaded.notes)
    assert any("vertex" in note for note in loaded.notes)
    # The middle of the beam is blocked.
    assert trace_fast(loaded.state).spots[0].pattern_rays_through < (
        model.trace_fast().spots[0].pattern_rays_through
    )


def test_a_ring_obscuration_cannot_be_an_obstruction():
    ring = obstruction_of(ZmxObscuration("OBSC", 1.0, 3.0), 10.0)
    assert isinstance(ring, str) and "ring" in ring
    disc = obstruction_of(ZmxObscuration("OBSC", 0.0, 3.0, 0.5, 0.0), 10.0)
    assert isinstance(disc, PlacedObstruction) and disc.centre_x_mm == 0.5


def test_an_obstruction_in_a_medium_comes_back_from_a_zmx_file(tmp_path):
    """Its surface is a medium face: it was imported as a plain aperture, its body lost."""
    model = act508_model()
    model.set_gap_medium(0, WATER)
    z = model.state.elements[0].back_z + 20.0
    model.insert_element(model.make_obstruction(z, diameter_mm=3.0, vane_count=0))
    path = tmp_path / "in_water.zmx"
    model.save_zmx(str(path))
    loaded = load_zmx(str(path), model.catalog)
    (obstruction,) = [e for e in loaded.state.elements if isinstance(e, PlacedObstruction)]
    assert obstruction.diameter_mm == pytest.approx(3.0)
    assert obstruction.medium_after == WATER
    assert not any(isinstance(e, PlacedAperture) for e in loaded.state.elements)
    assert (
        trace_fast(loaded.state).spots[0].pattern_rays_through
        == model.trace_fast().spots[0].pattern_rays_through
    )


@pytest.mark.parametrize("vane_angle_deg", [0.0, 45.0])
def test_a_body_and_spider_in_a_medium_come_back_as_one_obstruction(tmp_path, vane_angle_deg):
    """#436: the two surfaces they are written on were imported as two obstructions."""
    model = act508_model()
    model.set_gap_medium(0, WATER)
    z = model.state.elements[0].back_z + 20.0
    model.insert_element(
        model.make_obstruction(z, diameter_mm=3.0, vane_count=4, vane_angle_deg=vane_angle_deg)
    )
    path = tmp_path / "water_body_spider.zmx"
    model.save_zmx(str(path))
    loaded = load_zmx(str(path), model.catalog)
    (obstruction,) = [e for e in loaded.state.elements if isinstance(e, PlacedObstruction)]
    assert obstruction.diameter_mm == pytest.approx(3.0)
    assert (obstruction.vane_count, obstruction.vane_angle_deg) == (4, vane_angle_deg)
    assert obstruction.medium_after == WATER
    assert (
        trace_fast(loaded.state).spots[0].pattern_rays_through
        == model.trace_fast().spots[0].pattern_rays_through
    )


def test_an_obscuration_on_a_lens_face_in_water_keeps_the_water_in_front(tmp_path):
    """The obstruction in front of a lens stands in the gap's medium: in air it would make the
    lens's front face refract from air, not water (f2 354 -> 170 mm before the fix, #396)."""
    model = act508_model()
    lens = model.state.elements[0]
    model.insert_element(model.make_paraxial_lens(1000.0, lens.z - 30.0, 50.8))
    model.set_gap_medium(0, WATER)
    path = tmp_path / "water.zmx"
    model.save_zmx(str(path))
    blocks = path.read_text().split("\nSURF ")
    number = 3  # the doublet's front face (after SURF 0, the paraxial lens and its back)
    assert "N-BK7" in blocks[number]
    lines = [line for line in blocks[number].split("\n") if line and not line.startswith("  CLAP")]

    def focal_length_mm(obscuration: str) -> tuple[float, OpticalState]:
        changed = list(blocks)
        changed[number] = "\n".join([*lines, obscuration] if obscuration else lines)
        path.write_text("\nSURF ".join(changed))
        loaded = load_zmx(str(path), model.catalog)
        return float(build_optic(loaded.state).paraxial.f2()), loaded.state

    plain_mm, _ = focal_length_mm("")
    obscured_mm, state = focal_length_mm("  OBSC 0 0.001 0")
    (obstruction,) = [e for e in state.elements if isinstance(e, PlacedObstruction)]
    assert obstruction.medium_after == WATER
    assert obscured_mm == pytest.approx(plain_mm, rel=1e-9)
