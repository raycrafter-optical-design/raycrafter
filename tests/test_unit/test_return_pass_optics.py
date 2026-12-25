"""The light through a return pass (#588): against Zemax, and against what a mirror does.

- A user's double-pass relay at 1.3 um (evaluation#5), built with ``send_light_back``, against Zemax's
  331 rays in each of its two configurations; and one configuration made from the other by
  editing the first pass alone. Zemax's rays are one beam on the axis, compared by their distance from
  the axis, so they prove distances and curvatures, not signs.
- The signs (tilts, turns, folds) are proved without Zemax: both passes are at one place in space
  (``fold_path``), and a ray sent back along the way it came out goes back to where it began.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from optiland.rays import RealRays

from raycrafter.control.tools import DesignTools
from raycrafter.core import fold_mirrors, fold_path, return_pass
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.plate_tilt import rotation_xy
from raycrafter.core.state import OpticalState, PlacedLens, PlacedMirror
from raycrafter.core.zmx_import import load_zmx
from raycrafter.lenscatalog import vendors
from tests.return_pass_benches import check_exact, tools_for_empty_bench
from tests.test_unit.test_black_box_part import PART as BLACK_BOX_PART

ZEMAX_DATA = Path(__file__).parent.parent / "data" / "zemax"
RELAY_FILE = ZEMAX_DATA / "double_pass_relay_1300nm.zmx"
RAYS_FILE = ZEMAX_DATA / "double_pass_relay_1300nm_rays.csv"

# In the user's file: the pair of achromats and the iris behind them, met twice, the mirror, then
# the mirror's own rim and the same three met again as elements of their own.
FIRST_MET_TWICE, MIRROR, FIRST_BEHIND = 6, 9, 14
BEAM_RADIUS_MM = 1.5
MATCHES_ZEMAX_MM = 1e-10  # rounding: 1e-11 found


def imported_relay(configuration: int) -> OpticalState:
    """The user's file as RayCrafter reads it: two lenses for each of the relay's."""
    return load_zmx(RELAY_FILE, vendors.load_catalog(), configuration=configuration).state


def with_return_pass(configuration: int) -> DesignTools:
    """The user's design with the elements of the way back made by ``send_light_back``."""
    tools = tools_for_empty_bench()
    state = imported_relay(configuration)
    mirror_z, behind_z = state.elements[MIRROR].z, state.elements[FIRST_BEHIND].z
    last_return_z = 2.0 * mirror_z - state.elements[FIRST_MET_TWICE].z
    # Take the file's own way back out, and leave what is behind at its distance from the mirror.
    del state.elements[MIRROR + 1 : FIRST_BEHIND]
    shift_mm = last_return_z - mirror_z
    for element in state.elements[MIRROR + 1 :]:
        element.z -= shift_mm
    state.image_z -= shift_mm
    tools.model.state = state
    tools.send_light_back(MIRROR, FIRST_MET_TWICE)
    assert tools.model.state.elements[FIRST_BEHIND - 1].z == pytest.approx(behind_z, abs=1e-9)
    return tools


def farthest_from_zemax_mm(state: OpticalState, configuration: int) -> float:
    """The largest difference between a ray's distance from the axis on the image here and in
    Zemax."""
    with RAYS_FILE.open(encoding="utf-8") as rays_file:
        rows = [
            {name: float(value) for name, value in row.items()}
            for row in csv.DictReader(rays_file)
            if int(row["configuration"]) == configuration
        ]
    assert len(rows) == 331
    pupil_x, pupil_y, zemax_x, zemax_y = (
        np.array([row[name] for row in rows]) for name in ("px", "py", "X", "Y")
    )
    start_z = state.elements[0].z - 1.0
    x, y, _l, _m = traced(
        state, BEAM_RADIUS_MM * pupil_x, BEAM_RADIUS_MM * pupil_y, start_z=start_z, um=1.3
    )
    assert np.all(np.isfinite(x))
    return float(np.max(np.abs(np.hypot(x, y) - np.hypot(zemax_x, zemax_y))))


def traced(state: OpticalState, x, y, l=0.0, m=0.0, start_z=0.0, um=0.85):  # noqa: E741
    """Rays from a plane at ``start_z`` to the image plane: x, y, L and M there."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    cosine_x, cosine_y = np.broadcast_to(l, x.shape), np.broadcast_to(m, x.shape)
    cosine_z = np.sqrt(1.0 - cosine_x**2 - cosine_y**2)
    ones = np.ones_like(x)
    optic = build_optic(state)
    # Optiland's z is from the first surface; the image plane says how far that is from the bench's
    z = start_z - state.image_z + float(list(optic.surfaces)[-1].geometry.cs.z)
    rays = RealRays(x, y, z * ones, cosine_x.copy(), cosine_y.copy(), cosine_z, ones, um * ones)
    optic.surfaces.trace(rays)
    return tuple(np.asarray(getattr(rays, name), dtype=float) for name in ("x", "y", "L", "M"))


@pytest.mark.parametrize("configuration", [1, 2])
def test_the_command_builds_zemaxs_double_pass(configuration):
    state = with_return_pass(configuration).model.state
    check_exact(state)
    assert farthest_from_zemax_mm(state, configuration) < MATCHES_ZEMAX_MM


@pytest.mark.parametrize(("configuration", "other"), [(1, 2), (2, 1)])
def test_editing_the_first_pass_alone_gives_zemaxs_other_configuration(configuration, other):
    """The user's two configurations differ in the relay's lenses and gaps, on both passes: here only
    the first is edited."""
    tools = with_return_pass(configuration)
    model, wanted = tools.model, imported_relay(other)
    assert farthest_from_zemax_mm(model.state, other) > 0.03  # the edits matter
    for index in (FIRST_MET_TWICE, FIRST_MET_TWICE + 1):
        model.replace_lens(index, wanted.elements[index])
        if model.state.elements[index].flipped != wanted.elements[index].flipped:
            model.flip_lens(index)
    for index in range(FIRST_MET_TWICE - 1, MIRROR):
        gap_mm = wanted.elements[index + 1].z - wanted.elements[index].back_z
        model.set_gap(index, gap_mm)
    check_exact(model.state)
    # What is behind follows by the rule of the file's own pickups
    behind, expected = model.state.elements[13:], wanted.elements[FIRST_BEHIND:]
    assert [each.z for each in behind] == pytest.approx([each.z for each in expected], abs=1e-9)
    assert farthest_from_zemax_mm(model.state, other) < MATCHES_ZEMAX_MM


def test_the_same_edits_after_a_release_are_wrong():
    """Why the return pass must follow: as plain elements its lenses stay behind."""
    tools = with_return_pass(1)
    tools.release_return_pass()
    wanted = imported_relay(2)
    tools.set_gap(MIRROR - 1, wanted.elements[MIRROR].z - wanted.elements[MIRROR - 1].back_z)
    assert farthest_from_zemax_mm(tools.model.state, 2) > 1e-3


# ------------------------------------------------------------------------------ the signs


def bench_of(*add) -> OpticalState:
    """A return pass through what the functions ``add`` put on an empty bench."""
    tools = tools_for_empty_bench()
    tools.model.set_field_value(0, "wavelength_nm", 850.0)
    for each in add:
        each(tools)
        tools.set_gap(len(tools.model.state.elements) - 1, 40.0)
    tools.add_mirror(incidence_deg=0.0, diameter_mm=100.0)
    tools.send_light_back(len(add), 0)
    state = tools.model.state
    tools.set_image_z(2.0 * state.elements[len(add)].z)  # the rays start at z = 0
    check_exact(state)
    return state


def _lens(part):
    return lambda tools: tools.add_lens(part)


def _tilted_window(axis):
    def add(tools):
        tools.add_window(diameter_mm=50.0, thickness_mm=8.0)
        tools.set_plate_tilt(len(tools.model.state.elements) - 1, 25.0, axis)

    return add


def _cylinder(rotation_deg):
    def add(tools):
        tools.add_lens("LJ1075L1-A")
        tools.set_lens_rotation(len(tools.model.state.elements) - 1, rotation_deg)

    return add


def _fold(turn_deg, incidence_deg=45.0):
    return lambda tools: tools.add_mirror(
        turn_deg=turn_deg, incidence_deg=incidence_deg, diameter_mm=60.0
    )


def _water_behind(tools):
    tools.add_window(diameter_mm=50.0, thickness_mm=3.0)
    tools.set_gap_medium(len(tools.model.state.elements) - 1, "WATER")


def _ideal_lens(tools):
    tools.add_paraxial_lens(focal_length_mm=120.0, diameter_mm=50.0)


BENCHES = {
    "an achromat": [_lens("AC254-100-A")],
    "a plate tilted about x and a meniscus": [_tilted_window("x"), _lens("AC254-150-A")],
    "a plate tilted about y": [_lens("AC254-150-A"), _tilted_window("y")],
    "cylinders, crossed": [_cylinder(0.0), _cylinder(90.0)],
    "two folds": [_fold(90.0), _lens("AC254-150-A"), _fold(20.0, 30.0)],
    "an ideal lens and a lens": [_ideal_lens, _lens("LA1509-A")],
    "water": [_lens("AC254-200-A"), _water_behind],
}


@pytest.mark.parametrize("name", list(BENCHES))
def test_a_ray_sent_back_along_its_way_out_returns_to_where_it_began(name):
    """The whole path is its own mirror image, so light goes through it the other way alike. A tilt
    or a lens the wrong way round on one pass breaks this."""
    state = bench_of(*BENCHES[name])
    x, y = np.array([0.5, -1.0, 1.5, 0.0]), np.array([1.0, 0.7, -1.2, 0.0])
    slope_x, slope_y = np.array([0.0, 0.002, -0.003, 0.004]), np.array([0.001, 0.0, 0.003, -0.002])
    x_out, y_out, l_out, m_out = traced(state, x, y, slope_x, slope_y)
    assert np.all(np.isfinite(x_out))
    x_back, y_back, l_back, m_back = traced(state, x_out, y_out, -l_out, -m_out)
    np.testing.assert_allclose(x_back, x, atol=1e-10)
    np.testing.assert_allclose(y_back, y, atol=1e-10)
    np.testing.assert_allclose(l_back, -slope_x, atol=1e-12)
    np.testing.assert_allclose(m_back, -slope_y, atol=1e-12)


def test_a_wrong_sign_would_be_seen():
    """The check above fails for a plate whose tilt is not reversed on the way back."""
    state = bench_of(*BENCHES["a plate tilted about y"])
    state.elements[-2].tilt_y_deg *= -1.0
    x_out, y_out, l_out, m_out = traced(state, np.array([0.5]), np.array([1.0]), 0.002, 0.0)
    x_back, _y, _l, _m = traced(state, x_out, y_out, -l_out, -m_out)
    assert abs(x_back[0] - 0.5) > 1e-3


def test_a_black_box_is_met_from_behind():
    """Its surrogate is traced backwards on the way back: rays go in and come out alike."""
    state = bench_of(_lens(BLACK_BOX_PART))
    box, _mirror, again = state.elements
    assert box.is_black_box and not box.flipped and again.flipped
    x, y = np.array([0.2, -0.3]), np.array([0.1, 0.25])
    x_out, y_out, l_out, m_out = traced(state, x, y)
    assert np.all(np.isfinite(x_out))
    x_back, y_back, l_back, m_back = traced(state, x_out, y_out, -l_out, -m_out)
    np.testing.assert_allclose(x_back, x, atol=1e-9)
    np.testing.assert_allclose(y_back, y, atol=1e-9)
    np.testing.assert_allclose(l_back, 0.0, atol=1e-11)
    np.testing.assert_allclose(m_back, 0.0, atol=1e-11)


CORNERS_MM = ((-8.0, -10.0), (9.0, -10.0), (9.0, 7.0), (2.0, 12.0), (-8.0, 7.0))  # no symmetry


def test_both_passes_are_at_one_place_in_space():
    """Two folds with their faces off centre, a lens and a leaning plate, met again after both, and a
    fold whose face has corners of its own."""
    model = OpticalModel(empty=True)
    state = model.state
    plate = model.make_window(z=300.0, diameter_mm=40.0, thickness_mm=6.0)
    state.elements = [
        model.make_lens("ACT508-200-A", 50.0),
        fold_mirrors.make_mirror(120.0, turn_deg=90.0, incidence_deg=45.0, offset_mm=3.0),
        model.make_lens("ACT508-300-A", 180.0),
        fold_mirrors.make_mirror(240.0, turn_deg=20.0, incidence_deg=30.0, offset_mm=-2.0),
        plate,
        fold_mirrors.make_mirror(330.0, turn_deg=50.0, shape="polygon", outline_mm=CORNERS_MM),
        fold_mirrors.make_mirror(420.0, incidence_deg=0.0, shape="round"),
    ]
    state.image_z = 900.0
    model.set_plate_tilt(4, 0.0, 12.0)
    return_pass.send_light_back(state, 6, 0)
    legs = fold_path.legs(state)

    def points(index: int) -> np.ndarray:
        """Four marks fixed to a part, in space: the first is on the axis, none is symmetric."""
        element = state.elements[index]
        leg = sum(isinstance(each, PlacedMirror) for each in state.elements[:index])
        direction = 1.0 if index < 6 else -1.0  # its own z axis, along the light or against it
        marks = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 1.0], [0.0, 7.0, -1.0], [3.0, 4.0, 2.0]])
        if isinstance(element, PlacedLens):
            turned = rotation_xy(element.tilt_x_deg, element.tilt_y_deg)
            local = (turned @ (marks * [1.0, 1.0, direction]).T).T
            centre_z = 0.5 * (element.z + element.back_z)
        else:
            # The centre of its face, off the axis along the tilt, and the corners it may have
            axes = fold_mirrors.face_axes(element)
            corners = np.array(element.outline_mm or np.zeros((0, 2)))
            local = np.vstack(
                [np.zeros(3), axes[:, 1] * element.offset_mm, corners @ axes[:, :2].T]
            )
            centre_z = element.z
        return np.stack(
            fold_path.to_space(legs, local[:, 0], local[:, 1], centre_z + local[:, 2], leg=leg),
            axis=-1,
        )

    for index in range(6):
        np.testing.assert_allclose(points(index), points(12 - index), atol=1e-9)
