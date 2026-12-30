"""The window that a detector has of its own, in the searches for light on it."""

import copy

import numpy as np
import pytest

from raycrafter.core import detector_parts
from raycrafter.core.collection_scene import DetectorChoice, detector_array, detector_samples
from raycrafter.core.collection_trace import PASSES_AT, _on_detector, _through_window
from raycrafter.core.detector import set_detector
from raycrafter.core.detector_window import add_window, without_window
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.parts_list import parts_list
from raycrafter.core.state import OpticalState
from raycrafter.core.windows import make_window
from raycrafter.lenscatalog.vendors import load_catalog

PDA = DetectorChoice(part_number="PDA45")


def test_the_pda45_has_its_window_in_its_seat():
    part = PDA.part
    assert (part.window.material, part.window.coating) == ("N-BK7", "Thorlabs A")
    assert part.window.from_mm == part.openings[0].to_mm
    assert part.window.from_mm + part.window.thickness_mm == pytest.approx(part.openings[2].from_mm)
    assert DetectorChoice(part_number="PMT5101/M").part.window is None


@pytest.mark.parametrize("slope", [0.0, 0.3, 1.0])
def test_a_ray_lands_where_snell_says(slope):
    detector, _depth = detector_array(PDA, (520.0,))
    sine = slope / np.hypot(1.0, slope)
    inside = np.tan(np.arcsin(sine / 1.5203))  # N-BK7 at 520 nm
    lands, _y = _through_window(detector, 0.5, 0.0, slope, 0.0)
    assert lands == pytest.approx(0.5 - 0.8 * (slope - inside), abs=1e-4)


def test_it_takes_little_head_on_and_more_at_an_angle():
    detector, _depth = detector_array(PDA, (520.0,))
    head_on = _on_detector(detector, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
    slanted = _on_detector(detector, 0, 0.0, 0.0, 0.0, 1.5, 0.0)
    assert 0.98 < head_on < 1.0 and slanted < head_on - 0.02
    assert _on_detector(detector, -1, 0.0, 0.0, 0.0, 0.0, 0.0) == 1.0
    assert np.all(detector_array(DetectorChoice(size_mm=3.0), (520.0,))[0][PASSES_AT:] == 1.0)


def test_rays_sent_backwards_come_back():
    detector, _depth = detector_array(PDA, (520.0,))
    start, _etendue = detector_samples(detector, 256)
    x, y, L, M, N = start  # noqa: N806  the housing mirrored: x + s d there is x - (-s) d here
    for ray in range(start.shape[1]):
        counts = _on_detector(
            detector, -1, 1e-9, x[ray], y[ray], -L[ray] / N[ray], -M[ray] / N[ray]
        )
        assert counts == 1.0


def test_on_the_bench_it_is_a_window_that_belongs_to_the_detector():
    state = OpticalState(elements=[make_window(25.0, 2.0, z=10.0)], image_z=100.0)
    set_detector(state, part_number="PDA45")
    before = copy.deepcopy(state.elements)
    add_window(state, PDA.part)
    build_optic(state)
    assert state.elements[-1].back_z == pytest.approx(100.0 - 2.2)
    assert not detector_parts.housing_warnings(state)
    assert "comes with the detector" in str(parts_list(state, load_catalog()))
    bare, window = without_window(state, PDA.part)
    assert window is not None and bare.elements == before
    assert without_window(bare, PDA.part) == (
        bare,
        None,
    )  # another window is none of the detector's


def test_a_plate_of_its_size_far_from_it_is_none_of_the_detectors():
    state = OpticalState(elements=[make_window(10.0, 0.8, z=60.0)], image_z=100.0)
    set_detector(state, part_number="PDA45")
    assert without_window(state, PDA.part)[1] is None
    assert "comes with the detector" not in str(parts_list(state, load_catalog()))
    seat_z = 100.0 - PDA.part.active_depth_mm + PDA.part.window.from_mm
    state.elements[0].z = seat_z - 2.0
    assert without_window(state, PDA.part)[1] is not None
    state.elements.clear()
    add_window(state, PDA.part)
    state.image_z += 20.0  # the image plane was moved since: its label tells it
    assert without_window(state, PDA.part)[1] is not None
