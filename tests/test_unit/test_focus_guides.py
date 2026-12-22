"""The focus guides (#495): faint rays from each element's true focus, parallel on its other side."""

import math

import numpy as np
import pytest

from raycrafter.core import fold_path, key_planes
from raycrafter.core.focus_guides import (
    PARALLEL_SHARE,
    focus_guides,
    folded_polylines,
    straight_polylines,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.prescription import LensSurface
from raycrafter.core.section_view import x_section_view
from raycrafter.core.state import PlacedLens
from tests.act508 import act508_model

OAP_PART = "MPD249-P01"  # Thorlabs, 90 degrees, RFL 101.6 mm, 2 in. across
OAP_RFL_MM = 101.6


def bench(*elements) -> OpticalModel:
    """An empty bench with these elements put on it, in order."""
    model = OpticalModel(empty=True)
    for element in elements:
        model.insert_element(element)
    return model


def test_a_lens_has_rays_from_its_front_focal_point_and_parallel_for_a_third_of_f_behind():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0, 200.0, 20.0))  # f 100, 20 mm across
    (guide,) = focus_guides(model.state)
    assert guide.focus_z_mm == 100.0
    assert guide.in_front == ((100.0, 0.0, 200.0, 10.0), (100.0, 0.0, 200.0, -10.0))
    np.testing.assert_allclose(
        guide.behind,
        ((200.0, 10.0, 200.0 + 100.0 / 3.0, 10.0), (200.0, -10.0, 200.0 + 100.0 / 3.0, -10.0)),
    )
    assert len(straight_polylines([guide])) == 4


def test_a_diverging_lens_takes_parallel_light_and_spreads_it_as_if_from_its_rear_focus():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(-60.0, 300.0, 20.0))
    (guide,) = focus_guides(model.state)
    assert guide.focus_z_mm == 240.0  # F′, virtual, in front of the lens
    reach_mm = PARALLEL_SHARE * 60.0
    np.testing.assert_allclose(
        guide.in_front,
        ((300.0 - reach_mm, 10.0, 300.0, 10.0), (300.0 - reach_mm, -10.0, 300.0, -10.0)),
    )
    for start_z, start_y, end_z, end_y in guide.behind:
        # On the line from F′ through the rim, out to a third of |f| behind the lens.
        assert end_z == pytest.approx(300.0 + reach_mm)
        assert end_y / (end_z - 240.0) == pytest.approx(start_y / (start_z - 240.0))


def test_a_catalogue_lens_starts_its_rays_at_its_paraxial_front_focus_and_ends_them_on_its_faces():
    state = act508_model().state  # ACT508-200-A, f 200 mm
    (guide,) = focus_guides(state)
    front, _rear = key_planes.focal_planes(state, (0,))
    lens = state.elements[0]
    assert guide.focus_z_mm == pytest.approx(front.z_mm)
    (_, _, top_z, top_y), (_, _, bottom_z, bottom_y) = guide.in_front
    assert (top_y, bottom_y) == (lens.semi_aperture, -lens.semi_aperture)
    # A convex front face: its rim is behind its vertex.
    assert lens.z < top_z == bottom_z < lens.back_z
    for start_z, start_y, end_z, end_y in guide.behind:
        assert start_y == end_y
        assert end_z - start_z == pytest.approx(200.0 / 3.0, rel=0.02)  # about f/3


def test_an_assembly_has_one_guide_as_one_optic():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_lens("AC254-100-A", 100.0))
    model.make_plossl(0)
    (guide,) = focus_guides(model.state)
    assert guide.element_indices == (0, 1)
    (front, _rear) = key_planes.focal_planes(model.state, (0, 1))
    assert guide.focus_z_mm == pytest.approx(front.z_mm)


def test_an_off_axis_parabola_s_rays_meet_on_its_true_focus_and_swap_when_flipped():
    """Its bench marks F and F′ one RFL either side; only its parent focus is real."""
    focusing = bench(OpticalModel(empty=True).make_mirror(200.0, OAP_PART))
    (guide,) = focus_guides(focusing.state)
    assert guide.focus_z_mm == pytest.approx(200.0 + OAP_RFL_MM)
    assert all(start_y == end_y for _sz, start_y, _ez, end_y in guide.in_front)  # parallel in
    assert all(end == (pytest.approx(200.0 + OAP_RFL_MM), 0.0) for *_, end in _ends(guide.behind))

    focusing.state.elements[0].collimates = True  # Flip orientation
    (flipped,) = focus_guides(focusing.state)
    assert flipped.focus_z_mm == pytest.approx(200.0 - OAP_RFL_MM)
    assert all(
        start == (pytest.approx(200.0 - OAP_RFL_MM), 0.0) for start, _ in _ends(flipped.in_front)
    )
    assert all(start_y == end_y for _sz, start_y, _ez, end_y in flipped.behind)  # parallel out
    reach_mm = PARALLEL_SHARE * OAP_RFL_MM
    assert all(
        end_z - start_z == pytest.approx(reach_mm) for start_z, _, end_z, _ in flipped.behind
    )


def _ends(segments):
    """Each segment as its (z, y) start and end."""
    return [((start_z, start_y), (end_z, end_y)) for start_z, start_y, end_z, end_y in segments]


def test_a_concave_mirror_is_drawn_as_a_lens_and_a_convex_one_as_a_diverging_lens():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_mirror(300.0, radius_mm=200.0, incidence_deg=0.0))
    (concave,) = focus_guides(model.state)
    assert concave.focus_z_mm == pytest.approx(200.0)  # F, one focal length in front
    model.state.elements[0].radius_mm = -200.0
    (convex,) = focus_guides(model.state)
    assert convex.focus_z_mm == pytest.approx(200.0)  # F′, virtual, in front too
    assert all(start_y == end_y for _sz, start_y, _ez, end_y in convex.in_front)


def test_elements_with_no_power_have_no_guides():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_aperture(100.0, 5.0))
    model.insert_element(model.make_mirror(200.0))  # a flat fold mirror
    assert focus_guides(model.state) == []


def test_a_cylinder_has_guides_only_in_the_section_where_it_has_power():
    surfaces = [
        LensSurface(25.84, 5.0, "N-BK7", is_cylinder=True),
        LensSurface(math.inf, 0.0, "air"),
    ]
    model = OpticalModel(empty=True)
    model.insert_element(PlacedLens("PCX", surfaces, 12.7, 100.0, rotation_deg=90.0))  # power in x
    assert focus_guides(model.state) == []
    (guide,) = focus_guides(x_section_view(model.state))
    assert guide.focus_z_mm < 100.0


# ------------------------------------------------------------------ the folded view


def test_an_oap_s_rays_meet_its_focus_where_it_is_in_space_in_the_folded_view():
    """A 90 degree OAP turning the light up: parallel in along z, the focus one RFL above it."""
    model = bench(OpticalModel(empty=True).make_mirror(200.0, OAP_PART, turn_deg=90.0))
    polylines = folded_polylines(model.state, focus_guides(model.state))
    in_front, behind = polylines[:2], polylines[2:]
    for horizontal, vertical in in_front:
        assert vertical[0] == pytest.approx(vertical[-1])  # level: parallel to the first leg
        assert horizontal[0] < horizontal[-1]
    assert sorted(abs(vertical[0]) for _h, vertical in in_front) == pytest.approx([25.4, 25.4])
    for horizontal, vertical in behind:
        assert (horizontal[-1], vertical[-1]) == pytest.approx((200.0, OAP_RFL_MM))

    model.state.elements[0].collimates = True
    polylines = folded_polylines(model.state, focus_guides(model.state))
    for horizontal, vertical in polylines[:2]:
        assert (horizontal[0], vertical[0]) == pytest.approx((200.0 - OAP_RFL_MM, 0.0))
    for horizontal, _vertical in polylines[2:]:
        assert horizontal[0] == pytest.approx(horizontal[-1])  # straight up: parallel out


def test_a_guide_bends_where_it_crosses_a_fold_mirror_as_the_light_does():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_mirror(150.0, incidence_deg=45.0, turn_deg=90.0))
    model.insert_element(model.make_paraxial_lens(100.0, 200.0, 20.0))  # F at z = 100
    guides = focus_guides(model.state)
    top_ray = folded_polylines(model.state, guides)[0]
    horizontal, vertical = top_ray
    assert len(horizontal) == 3  # F, the point on the mirror's face, the lens's rim
    assert (horizontal[0], vertical[0]) == (100.0, 0.0)
    legs_list = fold_path.legs(model.state)
    _x, rim_y, rim_z = fold_path.to_space(legs_list, 0.0, 10.0, 200.0, leg=1)
    assert (horizontal[-1], vertical[-1]) == pytest.approx((float(rim_z), float(rim_y)))
    before = np.array([horizontal[1] - horizontal[0], vertical[1] - vertical[0]])
    after = np.array([horizontal[2] - horizontal[1], vertical[2] - vertical[1]])
    # A 45 degree mirror turning the light up swaps the ray's two components.
    assert after / np.linalg.norm(after) == pytest.approx(before[::-1] / np.linalg.norm(before))


def test_nothing_is_drawn_folded_when_a_fold_leaves_the_plane_of_the_view():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_mirror(150.0, incidence_deg=45.0, turn_deg=0.0))  # to +x
    model.insert_element(model.make_paraxial_lens(100.0, 200.0, 20.0))
    assert focus_guides(model.state)
    assert folded_polylines(model.state, focus_guides(model.state)) == []
