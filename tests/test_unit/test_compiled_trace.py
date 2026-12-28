"""Rays traced in compiled code (``compiled_trace``): the same rays as Optiland's, far fewer
traces of a surface, and nothing of an earlier design left in them."""

from __future__ import annotations

import copy
from collections import Counter

import numpy as np
import pytest
from numba import njit
from optiland.coatings import SimpleCoating
from optiland.materials import IdealMaterial, Material
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture, RectangularAperture
from optiland.rays import RealRays
from optiland.surfaces.standard_surface import Surface
from optiland.surfaces.surface_group import SurfaceGroup

from raycrafter.core import OpticalModel, compiled_trace
from raycrafter.core.aim_memory import AimMemory
from raycrafter.core.analysis import FastTrace, trace_fast
from raycrafter.core.compiled_trace import (
    RECORDED,
    CompiledTrace,
    trace_in_turn,
    trace_through,
    trace_to_image,
)
from raycrafter.core.field_launch import transmitted
from raycrafter.core.grid_trace import apertures_seen_through
from raycrafter.core.light_cut_policy import quick_light_cuts
from raycrafter.core.light_on_target import landing
from raycrafter.core.optic_apertures import _InclusiveRadial
from raycrafter.core.optic_builder import build_optic, use_raycrafter_geometry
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


# What a made-up system's surfaces may be, beyond the spheres of most lenses: the settings of
# ``surfaces.add``, and what is done to the surface then.
KINDS = {
    "sphere": ({}, None),
    "plane": ({"radius": np.inf}, None),
    "paraboloid": ({"conic": -1.0}, None),
    "ellipsoid": ({"conic": -0.6}, None),
    "oblate": ({"conic": 0.7}, None),
    "hyperboloid": ({"conic": -2.5}, None),
    "asphere": ({"surface_type": "even_asphere", "coefficients": [0.0, 1e-6]}, None),
    "tilted": ({"rx": 0.1}, None),
    "decentred": ({"dx": 1.0, "dy": -0.5}, None),
    "mirror": ({"material": "mirror"}, None),
    "coated": ({}, lambda s: setattr(s.interaction_model, "coating", SimpleCoating(0.7, 0.1))),
    "annulus": ({}, lambda s: setattr(s, "aperture", RadialAperture(r_max=7.0, r_min=2.0))),
    "slit": ({}, lambda s: setattr(s, "aperture", RectangularAperture(-6.0, 6.0, -2.0, 2.0))),
    "absorbing": ({"material": IdealMaterial(n=1.5, k=1e-6)}, None),
}


def made_up_system(random: np.random.Generator, kind: str) -> Optic:
    """Six surfaces close together, so that some reach past the next one's vertex, of which two
    are of this kind."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    for number in range(1, 7):
        settings, change = KINDS[kind] if number in (2, 5) else ({}, None)
        glass = Material("N-BK7") if number % 2 else "air"
        radius = random.choice([-1.0, 1.0]) * random.uniform(9.0, 60.0)
        basic = {"thickness": random.uniform(0.0, 3.0), "radius": radius, "material": glass}
        optic.surfaces.add(index=number, is_stop=number == 1, **(basic | settings))
        surface = optic.surfaces.surfaces[number]
        use_raycrafter_geometry(optic, number)
        if random.random() < 0.7:
            surface.aperture = _InclusiveRadial(random.uniform(4.0, 9.0))
        if change is not None:
            change(surface)
    optic.surfaces.add(index=7)
    return optic


def made_up_rays(random: np.random.Generator, wavelengths_um: np.ndarray, count: int = 1000):
    """Rays at a made-up system, each of one of these wavelengths, with the number of its own."""
    rows = random.integers(0, wavelengths_um.size, count)
    slope_x, slope_y = random.normal(0.0, 0.3, (2, count))
    length = np.sqrt(1.0 + slope_x**2 + slope_y**2)
    x, y = random.uniform(-10.0, 10.0, (2, count))
    x[:5] = np.nan
    along_z = 1.0 / length
    along_z[5:15] *= -1.0
    rays = RealRays(
        x,
        y,
        np.full(count, random.choice([-2.0, 0.0, 0.2])),
        slope_x / length,
        slope_y / length,
        along_z,
        np.where(random.random(count) < 0.05, 0.0, 1.0),
        wavelengths_um[rows],
    )
    return rays, rows


@pytest.mark.parametrize("kind", [*KINDS, "asphere, compiled"])
def test_made_up_systems_of_every_kind_of_surface_are_traced_to_the_last_bit(kind, monkeypatch):
    """Those that the compiled code takes and those it must leave to Optiland; with rays that
    miss, are totally reflected, start beyond the surface, go backwards or are lost already."""
    monkeypatch.setattr(compiled_trace, "_asphere_trace_is_ready", False)
    if kind == "asphere, compiled":
        compiled_trace.compile_asphere_trace()  # half a minute, the first time
        kind = "asphere"
    random = np.random.default_rng(32)
    wavelengths_um = np.array([0.45, 0.55, 0.9])
    arrived = 0
    for _ in range(12):
        optic = made_up_system(random, kind)
        rays, rows = made_up_rays(random, wavelengths_um)
        expected = copy.deepcopy(rays)
        for surface in optic.surfaces.surfaces:
            surface.trace(expected, record=False)
        CompiledTrace(optic.surfaces.surfaces, wavelengths_um, keeps_light=True).trace(rays, rows)
        for name in "xyzLMN":
            assert np.array_equal(getattr(rays, name), getattr(expected, name), equal_nan=True)
        assert np.asarray(rays.i) == pytest.approx(np.asarray(expected.i), rel=1e-12, nan_ok=True)
        arrived += int(transmitted(expected).sum())
    assert arrived > 100


def test_a_rim_that_is_seen_through_stops_no_ray():
    """Its ``clip`` is replaced for a while, which only the surface's own trace knows of."""
    optic = made_up_system(np.random.default_rng(1), "sphere")
    surface = next(each for each in optic.surfaces.surfaces if each.aperture is not None)
    assert compiled_trace._is_plain(surface)
    with apertures_seen_through(optic):
        assert not compiled_trace._is_plain(surface)
    assert compiled_trace._is_plain(surface)


def assert_same(name: str, mine: np.ndarray, theirs: np.ndarray) -> None:
    """The same to the last bit, but for the light that glass absorbs: the same to rounding."""
    if name in ("i", "intensity"):
        assert np.asarray(mine) == pytest.approx(np.asarray(theirs), rel=1e-14, nan_ok=True)
    else:
        assert np.array_equal(mine, theirs, equal_nan=True), name


def assert_same_rays(rays: RealRays, expected: RealRays) -> None:
    for name in [*"xyzLMN", "i", "opd"]:
        assert_same(name, getattr(rays, name), getattr(expected, name))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("in_threads", [False, True])
def test_every_surface_records_what_it_does_in_optilands_trace(kind, in_threads, monkeypatch):
    """To the last bit, the optical path too; also with the rays shared out between threads."""
    if in_threads:
        monkeypatch.setattr(compiled_trace, "RAY_SURFACES_PER_THREAD", 200)
        monkeypatch.setattr(compiled_trace.os, "cpu_count", lambda: 4)
        assert len(compiled_trace._parts(1000, 1)) == 4
    random = np.random.default_rng(5)
    for _ in range(4):
        optic = made_up_system(random, kind)
        rays, _rows = made_up_rays(random, np.array([0.45, 0.55, 0.9]))
        expected, step_by_step = copy.deepcopy(rays), copy.deepcopy(rays)
        optic.surfaces.trace(expected)
        surfaces = optic.surfaces.surfaces
        records = [[np.array(getattr(each, name)) for name in RECORDED] for each in surfaces]
        trace_through(optic, rays)
        assert_same_rays(rays, expected)
        for surface, theirs in zip(surfaces, records, strict=True):
            for name, values in zip(RECORDED, theirs, strict=True):
                assert_same(name, getattr(surface, name), values)

        by_hand = copy.deepcopy(step_by_step)
        for surface, _step in zip(surfaces, trace_in_turn(surfaces, step_by_step), strict=True):
            surface.trace(by_hand, record=False)
            assert_same_rays(step_by_step, by_hand)


def test_a_rim_that_is_seen_through_keeps_the_crossings_of_optilands_trace():
    random = np.random.default_rng(1)
    optic = made_up_system(random, "sphere")
    rays, _rows = made_up_rays(random, np.array([0.55]))
    expected = copy.deepcopy(rays)
    with apertures_seen_through(optic) as theirs:
        optic.surfaces.trace(expected)
    with apertures_seen_through(optic) as mine:
        trace_through(optic, rays)
    assert_same_rays(rays, expected)
    assert len(mine) == len(theirs) > 1
    for crossing, other in zip(mine, theirs, strict=True):
        assert crossing.aperture is other.aperture
        assert np.array_equal(crossing.x, other.x, equal_nan=True)
        assert np.array_equal(crossing.y, other.y, equal_nan=True)


def test_an_asphere_does_not_wait_for_its_compiled_trace(monkeypatch):
    """It takes half a minute to compile, which the window's first start after an install
    waited for: until it is on the disk, an asphere is traced by its own ``trace``."""
    model = catalogue_bench(an_asphere())
    optic = build_optic(model.state)
    wavelengths_um = np.array([model.state.fields[0].wavelength_um])

    def through_optilands_compiled_trace() -> bool:
        tracer = CompiledTrace(optic.surfaces.surfaces, wavelengths_um, keeps_light=True)
        return any(isinstance(stage, SurfaceGroup) for stage in tracer.stages)

    monkeypatch.setattr(compiled_trace, "_asphere_trace_is_ready", False)
    assert not through_optilands_compiled_trace()

    @njit
    def not_on_the_disk(value):
        return value

    monkeypatch.setattr(compiled_trace, "_trace_one_ray", lambda asphere: not_on_the_disk(1.0))
    assert not compiled_trace.load_asphere_trace()
    assert not through_optilands_compiled_trace()
    not_on_the_disk(1.0)  # now it is compiled
    assert compiled_trace.load_asphere_trace()
    assert through_optilands_compiled_trace()


def test_the_process_that_compiles_for_the_next_start(monkeypatch):
    commands, compiled = [], []
    monkeypatch.setattr(
        compiled_trace.subprocess, "Popen", lambda command, **_kwargs: commands.append(command)
    )
    compiled_trace.start_compiling_aspheres()
    monkeypatch.setattr(compiled_trace, "compile_asphere_trace", lambda: compiled.append(1))
    exec(commands[0][-1], {})  # what that process runs
    assert compiled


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
        return model.trace_fast(exact_lit_pupil=not dragging, from_memory=True)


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


@pytest.mark.parametrize(
    "analysis",
    ["trace_fast", "compute_f_number", "compute_collimation", "build_scene", "compute_light"],
)
def test_no_plain_lens_is_traced_surface_by_surface(surface_traces, analysis):
    """What the window works out for each change: on a bench of 120 surfaces, Optiland's trace
    of one surface after another was most of its time."""
    model = catalogue_bench("Note60-Fig1")
    if analysis == "compute_light":
        landing(model.state, catalog=model.catalog)
    else:
        getattr(model, analysis)()
    assert surface_traces["surfaces"] == 0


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


def test_a_design_is_built_with_each_surface_linked_once(monkeypatch):
    """Optiland links every surface anew for each one added: the time a build takes then grows
    with the square of their number."""
    links = Counter()
    original = Surface.previous_surface

    def counted(surface, value):
        links[id(surface)] += 1
        original.fset(surface, value)

    monkeypatch.setattr(Surface, "previous_surface", property(original.fget, counted))
    model = catalogue_bench(SLOW_OBJECTIVE)
    links.clear()
    surfaces = build_optic(model.state).surfaces.surfaces
    in_front = dict(zip(surfaces[1:], surfaces))
    assert all(surface.previous_surface is in_front[surface] for surface in surfaces[1:])
    # Once as it is added, and once more for those that are given another kind of surface then
    assert max(links[id(surface)] for surface in surfaces) <= 2
