"""Rays traced in compiled code (``compiled_trace``): the same rays as Optiland's, far fewer
traces of a surface, and nothing of an earlier design left in them."""

from __future__ import annotations

import copy
from collections import Counter

import numpy as np
import pytest
from optiland.surfaces.standard_surface import Surface

from raycrafter.core import OpticalModel
from raycrafter.core.aim_memory import AimMemory
from raycrafter.core.analysis import FastTrace, trace_fast
from raycrafter.core.compiled_trace import CompiledTrace, trace_to_image
from raycrafter.core.field_launch import transmitted
from raycrafter.core.light_cut_policy import quick_light_cuts
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, trace_rays

# The objective with which the window took 1.5 to 2 s for each edit, its front to the source: 27
# surfaces, all in front of its stop, which much of the beam cannot reach.
SLOW_OBJECTIVE = "NIKON-CFI75-LWD16XW-JP2005189732-EX1"


def catalogue_bench(part_number: str) -> OpticalModel:
    """A bench with one complete design, its front to the source, as the window adds it."""
    model = OpticalModel()
    model.new_design()
    model.add_lens(part_number, "Other")
    return model


def an_asphere() -> str:
    """The first complete design of the catalogue with an even asphere."""
    model = OpticalModel()
    entries = [each for each in model.catalog.values() if each.vendor == "Other"]
    return next(each.part_number for each in entries if "EVENASPH" in each.zmx_text)


def wild_rays(model: OpticalModel, optic, count: int = 4000):
    """Rays over more than the whole of the first lens and at steep angles: many miss."""
    random = np.random.default_rng(32)
    light = model.state.fields[0]
    rays = launch_rays(model.state, light, optic, np.zeros(count), np.zeros(count))
    reach_mm = 1.2 * model.state.elements[0].semi_aperture
    slope_x, slope_y = random.normal(0.0, 0.3, (2, count))
    length = np.sqrt(1.0 + slope_x**2 + slope_y**2)
    rays.x, rays.y = random.uniform(-reach_mm, reach_mm, (2, count))
    rays.L, rays.M, rays.N = slope_x / length, slope_y / length, 1.0 / length
    rays.i = np.ones(count)
    return rays


@pytest.mark.parametrize("part_number", [SLOW_OBJECTIVE, "Note60-Fig1", an_asphere()])
@pytest.mark.parametrize("flipped", [False, True])
def test_the_rays_are_those_of_optilands_trace_to_the_last_bit(part_number, flipped):
    model = catalogue_bench(part_number)
    if flipped:
        model.flip_lens(0)
    optic = build_optic(model.state)
    rays = wild_rays(model, optic)
    expected = trace_rays(optic, copy.deepcopy(rays))
    traced = trace_to_image(optic, rays, model.state.fields[0].wavelength_um)

    arrived = transmitted(expected)
    assert 0 < arrived.sum() < arrived.size
    assert np.array_equal(transmitted(traced), arrived)
    for name in "xyzLMN":
        assert np.array_equal(getattr(traced, name), getattr(expected, name), equal_nan=True)
    assert np.asarray(traced.i) == pytest.approx(np.asarray(expected.i), rel=1e-14)


def test_each_ray_has_its_own_fields_wavelength():
    model = catalogue_bench("Note60-Fig1")
    optic = build_optic(model.state)
    rays = wild_rays(model, optic)
    wavelengths_um = np.array([0.45, 0.7])
    rows = np.arange(np.size(rays.x)) % 2
    rays.w = wavelengths_um[rows]
    expected = trace_rays(optic, copy.deepcopy(rays))
    CompiledTrace(optic.surfaces.surfaces, wavelengths_um, keeps_light=True).trace(rays, rows)
    for name in "xyzLMN":
        assert np.array_equal(getattr(rays, name), getattr(expected, name), equal_nan=True)


def test_an_earlier_traces_records_are_not_left_on_the_surfaces():
    model = catalogue_bench("Note60-Fig1")
    optic = build_optic(model.state)
    trace_rays(optic, wild_rays(model, optic))
    trace_to_image(optic, wild_rays(model, optic), model.state.fields[0].wavelength_um)
    assert all(np.size(surface.x) == 0 for surface in optic.surfaces.surfaces)


@pytest.fixture
def surface_traces(monkeypatch) -> Counter:
    """Counts Optiland's traces of one surface, each some 0.1 ms of Python however few the rays."""
    counts: Counter = Counter()
    original = Surface.trace

    def counted(self, rays, record=True):
        counts["surfaces"] += 1
        return original(self, rays, record)

    monkeypatch.setattr(Surface, "trace", counted)
    return counts


def redraw(model: OpticalModel, dragging: bool) -> FastTrace:
    """What the window traces for an edit."""
    with quick_light_cuts():
        return model.trace_fast(exact_lit_pupil=not dragging)


@pytest.mark.parametrize(("dragging", "at_most"), [(False, 4), (True, 1)])
def test_a_cut_beam_costs_few_traces_of_the_surfaces(surface_traces, dragging, at_most):
    """It took 8600 traces of a surface at rest and 2100 while dragged: the aiming of the beam at
    the stop, some hundreds of times to the stop and back to the start."""
    model = catalogue_bench(SLOW_OBJECTIVE)
    redraw(model, dragging)
    model.state.elements[0].z += 0.02
    surface_traces.clear()
    trace = redraw(model, dragging)
    assert trace.spot.pattern_rays_through < 91  # the beam is cut: its light is searched for
    whole_system = len(build_optic(model.state).surfaces.surfaces)
    assert surface_traces["surfaces"] <= at_most * whole_system


def test_an_edit_after_another_is_traced_as_if_it_were_the_first():
    """What the aiming remembers of the last redraw is where it starts, never its answer."""
    model = catalogue_bench(SLOW_OBJECTIVE)
    redraw(model, dragging=False)
    lens = model.state.elements[0]
    for edit in ("turned round", "turned back", "narrower stop", "another colour"):
        if edit.startswith("turned"):
            model.flip_lens(0)
        elif edit == "narrower stop":
            model.set_stop_fill_fraction(0.6)
        else:
            model.state.fields[0].wavelength_nm = 700.0
        assert lens is model.state.elements[0]
        warm = redraw(model, dragging=False)
        with quick_light_cuts():
            fresh = trace_fast(model.state, 0, AimMemory())
        for mine, afresh in zip(warm.spots, fresh.spots, strict=True):
            assert mine.measured_by == afresh.measured_by, edit
            assert mine.pattern_rays_through == afresh.pattern_rays_through, edit
            assert mine.rms_radius == pytest.approx(afresh.rms_radius, rel=1e-4), edit


def test_the_spots_wait_only_where_the_rays_took_too_long():
    model = catalogue_bench(SLOW_OBJECTIVE)
    in_full = redraw(model, dragging=False)
    assert not in_full.spots_held_back
    held = model.trace_fast(spots_within_s=0.0)
    assert held.spots_held_back
    assert held.spot.measured_by == "pattern"
    assert held.stop_values == in_full.stop_values
    # Nothing to wait for where the whole beam gets through.
    model.flip_lens(0)
    assert not model.trace_fast(spots_within_s=0.0).spots_held_back
