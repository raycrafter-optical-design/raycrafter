"""The focus guides (#495): faint rays from an off-axis parabola's true focus, parallel on its
other side."""

import numpy as np
import pytest

from raycrafter.core.focus_guides import (
    PARALLEL_SHARE,
    focus_guides,
    folded_polylines,
)
from raycrafter.core.model import OpticalModel

OAP_PART = "MPD249-P01"  # Thorlabs, 90 degrees, RFL 101.6 mm, 2 in. across
OAP_RFL_MM = 101.6


def bench(*elements) -> OpticalModel:
    """An empty bench with these elements put on it, in order."""
    model = OpticalModel(empty=True)
    for element in elements:
        model.insert_element(element)
    return model


def test_only_off_axis_parabolas_have_guides():
    """A lens's or an on-axis mirror's two focal points are equally real: no guide (Rob)."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0, 100.0, 20.0))
    model.insert_element(model.make_lens("AC254-100-A", 200.0))
    model.insert_element(model.make_mirror(300.0, radius_mm=200.0, incidence_deg=0.0))
    model.insert_element(model.make_aperture(350.0, 5.0))
    model.insert_element(model.make_mirror(400.0))  # a flat fold mirror
    assert focus_guides(model.state) == []
    model.insert_element(model.make_mirror(500.0, OAP_PART))
    assert [guide.element_indices for guide in focus_guides(model.state)] == [(5,)]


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
    """An OAP whose focus (one RFL in front, at z = 98.4) is before a fold mirror at 150."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_mirror(150.0, incidence_deg=45.0, turn_deg=90.0))
    model.insert_element(model.make_mirror(200.0, OAP_PART, turn_deg=270.0, collimates=True))
    guides = focus_guides(model.state)
    top_ray = folded_polylines(model.state, guides)[0]
    horizontal, vertical = top_ray
    assert len(horizontal) == 3  # F, the point on the fold mirror's face, the OAP's rim
    assert (horizontal[0], vertical[0]) == pytest.approx((200.0 - OAP_RFL_MM, 0.0))
    before = np.array([horizontal[1] - horizontal[0], vertical[1] - vertical[0]])
    after = np.array([horizontal[2] - horizontal[1], vertical[2] - vertical[1]])
    # A 45 degree mirror turning the light up swaps the ray's two components.
    assert after / np.linalg.norm(after) == pytest.approx(before[::-1] / np.linalg.norm(before))


def test_nothing_is_drawn_folded_when_a_fold_leaves_the_plane_of_the_view():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_mirror(150.0, incidence_deg=45.0, turn_deg=0.0))  # to +x
    model.insert_element(model.make_mirror(200.0, OAP_PART))
    assert focus_guides(model.state)
    assert folded_polylines(model.state, focus_guides(model.state)) == []
