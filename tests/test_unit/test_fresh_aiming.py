"""Fields aimed at a filled stop afresh, or from the last trace: which is which, how aiming is
given up, and whether two traces agree (``trace_agreement``)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import aiming
from raycrafter.core.aim_memory import AimMemory
from raycrafter.core.analysis import trace_fast
from raycrafter.core.model import OpticalModel
from raycrafter.core.trace_agreement import rays_agree, spots_agree


def reversed_objective() -> OpticalModel:
    """A lens used backwards, much of whose beam cannot reach the stop behind it: two rays can cross
    the stop at one place."""
    bench = Bench(empty=True)
    bench.add_lens("WO2017-138250_Example02P", front_z_mm=60.0)
    bench.flip_lens(0)
    bench.set_field(0, diameter_mm=25.185, wavelength_nm=550.0)
    bench.add_field(angle_deg=2.0)
    bench.add_aperture(front_z_mm=166.191, diameter_mm=21.6053)
    bench.set_stop(1)
    bench.set_fields_fill_stop(True)
    model = bench._tools.model
    model.state.image_z = 184.4069
    return model


def edits(model: OpticalModel):
    """Three edits, one after another: the aperture opened, a field moved, the aperture closed."""
    model.set_aperture_diameter(1, 25.9263)
    yield
    model.state.fields[1].angle_deg = 3.0
    yield
    model.set_aperture_diameter(1, 12.9632)
    yield


def relay() -> OpticalModel:
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=60.0)
    bench.add_aperture(110.0, diameter_mm=6.0)
    bench.set_field(0, diameter_mm=6.0)
    bench.set_stop(1)
    bench.set_fields_fill_stop(True)
    return bench._tools.model


def test_a_design_aimed_afresh_is_not_measured_with_rays_of_another_part_of_the_beam():
    """Traced with nothing remembered, the RMS radius read 211 um: a ring of the measuring rays
    crossed the stop from elsewhere in the beam and landed far outside the drawn ones."""
    model = reversed_objective()
    for _ in edits(model):
        pass
    many_rays = trace_fast(model.state, spot_rings=48).spots[0]
    drawn_mm = np.sqrt(np.var(many_rays.x) + np.var(many_rays.y))
    for memory in (None, AimMemory()):
        spot = trace_fast(model.state, 0, memory).spots[0]
        assert spot.rms_radius == pytest.approx(drawn_mm, rel=0.02)


def test_scripts_and_agents_always_get_the_design_as_opened_afresh():
    model = reversed_objective()
    model.trace_fast()
    for _ in edits(model):
        edited = model.trace_fast()
        assert not edited.aimed_from_memory
        assert not model.trace_at_evaluation_plane().aimed_from_memory
        for spot, afresh in zip(edited.spots, trace_fast(model.state).spots, strict=True):
            assert spot.rms_radius == afresh.rms_radius


def test_a_trace_says_whether_it_was_aimed_from_an_earlier_one():
    model = relay()
    assert not trace_fast(model.state, 0, model.aim_memory).aimed_from_memory
    assert model.trace_fast(from_memory=True).aimed_from_memory
    model.set_fields_fill_stop(False)  # nothing is aimed, whatever is remembered
    assert not model.trace_fast(from_memory=True).aimed_from_memory


def test_aiming_is_given_up_once_it_is_no_longer_wanted():
    model = relay()
    asked = []

    def after_three() -> bool:
        asked.append(1)
        return len(asked) > 3

    with aiming.given_up_when(after_three), pytest.raises(aiming.AimingGivenUp):
        trace_fast(model.state)
    assert len(asked) == 4  # at the very next step
    assert trace_fast(model.state).spots[0].has_light  # and only within the block


def test_traces_agree_unless_something_shown_differs():
    model = relay()
    trace, again = model.trace_fast(), model.trace_fast(from_memory=True)
    assert rays_agree(trace, again) and spots_agree(trace.spots, again.spots)

    wider = dataclasses.replace(trace.spots[0], rms_radius=1.001 * trace.spots[0].rms_radius)
    assert not spots_agree(trace.spots, [wider])
    moved = dataclasses.replace(trace.paths[0], y=trace.paths[0].y + 0.01)
    assert not rays_agree(trace, dataclasses.replace(trace, paths=[moved]))
    no_light = dataclasses.replace(trace.spots[0], rms_radius=float("nan"))
    assert not spots_agree(trace.spots, [no_light])
