"""What lies between a tissue phantom and the objective, for the window's sketch
(``raycrafter.core.phantom_layout``, 2p_tissue_phantom #71)."""

import pytest

from raycrafter.core.phantom_layout import phantom_layout
from raycrafter.core.scattered_collection import objective_front_element
from raycrafter.core.state import OpticalState
from raycrafter.core.windows import make_window
from tests.test_unit.test_collection import FOCAL_LENGTH_MM, relay
from tests.test_unit.test_phantom_settings import coverslip_relay


def test_a_window_on_the_source_plane_is_the_coverslip():
    state = coverslip_relay()
    layout = phantom_layout(state)
    coverslip = state.elements[0]
    assert layout.coverslip == coverslip.name and layout.coverslip_material == "N-BK7"
    assert layout.coverslip_thickness_mm == pytest.approx(0.17)
    assert layout.above_medium == "air" and layout.above == "Air"
    assert layout.gap_mm == pytest.approx(FOCAL_LENGTH_MM - coverslip.back_z)
    assert layout.objective == state.elements[1].name


def test_without_one_the_source_gap_is_above_the_tissue():
    layout = phantom_layout(relay(source_medium="WATER"))
    assert layout.coverslip == "" and layout.coverslip_thickness_mm == 0.0
    assert layout.above == "Water" and layout.gap_mm == pytest.approx(FOCAL_LENGTH_MM)


def test_an_empty_bench_has_no_objective():
    layout = phantom_layout(OpticalState(elements=[]))
    assert layout.objective == "" and layout.gap_mm == 0.0


def test_another_window_above_the_coverslip_is_a_layer_of_its_own():
    state = coverslip_relay()
    state.elements.insert(1, make_window(diameter_mm=25.0, thickness_mm=2.0, z=10.0))
    layout = phantom_layout(state)
    assert layout.objective == state.elements[objective_front_element(state)].name
    assert layout.gap_mm == pytest.approx(FOCAL_LENGTH_MM - 12.0)
    window, gap = layout.between  # from the top down
    assert window.is_window and window.thickness_mm == pytest.approx(2.0)
    assert state.elements[1].name in window.label
    assert gap.label == "Air" and gap.thickness_mm == pytest.approx(10.0 - 0.171)


def test_every_element_a_window_is_no_objective():
    state = coverslip_relay()
    state.elements = state.elements[:1]
    assert phantom_layout(state).objective == ""
