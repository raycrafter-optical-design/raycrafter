"""A black box's stop on its input plane (#294): the Cousa's vendor file has a 10 mm stop there,
which its surrogate was fitted without, so RayCrafter clips at it as an aperture does."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.element_drawing import lens_outline
from raycrafter.core.field_launch import (
    pupil_points,
    transmitted,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_lens
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.gui.bench_viewer import part_details
from raycrafter.lenscatalog import vendors, whitebox

COUSA = "Pacific Optica Cousa"
OTHER_BOXES = (
    "Thorlabs FTH100-1064",
    "Thorlabs LSM04-BB",
    "Thorlabs LSM54-850",
    "Thorlabs SL50-2P2",
    "Thorlabs TL200-2P2",
)
SCAN_ENGINE_DESIGN = (
    Path(__file__).parent.parent / "data" / "cousa_with_achromat_scan_engine.raycrafter"
)


def cousa_with_beam(beam_diameter_mm: float) -> tuple[OpticalState, BeamField]:
    """The Cousa with its input plane at z = 0 and a collimated beam of this diameter."""
    surrogate = whitebox.surrogate(COUSA)
    box = make_lens(vendors.load_catalog()[COUSA], surrogate.lens_front_z_mm)
    beam = BeamField(diameter_mm=beam_diameter_mm, angle_deg=0.0, wavelength_nm=920.0)
    return OpticalState(elements=[box], image_z=surrogate.image_z_mm, fields=[beam]), beam


def edge_ray_passes(radius_mm: float) -> bool:
    """Whether one ray, ``radius_mm`` from the axis on the Cousa's input plane, gets through."""
    state, beam = cousa_with_beam(2.0 * radius_mm)
    optic = build_optic(state)
    rays = trace_rays(optic, launch_rays(state, beam, optic, np.array([1.0]), np.array([0.0])))
    return bool(transmitted(rays)[0])


def test_the_stop_radii_of_the_packaged_boxes():
    """Only the Cousa's vendor file has a stop on its input plane (10 mm, 1 mm behind the front
    of the box's body); the Thorlabs boxes' stop is the entrance pupil of the file's own beam."""
    stop = whitebox.input_stop(COUSA)
    assert (stop.radius_mm, stop.behind_front_mm) == (10.0, pytest.approx(1.0))
    assert whitebox.surrogate(COUSA).input_stop_radius_mm == 10.0
    assert whitebox.input_stop_diameter_mm(COUSA) == 20.0
    assert whitebox.input_stop(None) is None  # looked up by a lens's ``black_box``: None if not one
    for part in OTHER_BOXES:
        assert whitebox.input_stop(part) is None
        assert whitebox.surrogate(part).input_stop_radius_mm is None
        assert whitebox.input_stop_diameter_mm(part) is None


def test_a_ray_at_10_05_mm_is_stopped_and_one_at_9_95_mm_passes():
    assert not edge_ray_passes(10.05)
    assert edge_ray_passes(9.95)


def test_a_ray_beyond_the_fitted_beam_is_stopped_not_lost():
    """Rays at 13.5 mm are outside the 13 mm the surrogate was fitted to: with the stop they are
    stopped (intensity 0, a position), not NaN (which the warnings call 'outside the fit')."""
    state, beam = cousa_with_beam(27.0)
    optic = build_optic(state)
    rays = trace_rays(optic, launch_rays(state, beam, optic, np.array([1.0, 0.5]), np.zeros(2)))
    assert list(transmitted(rays)) == [False, True]
    assert np.all(np.isfinite(np.asarray(rays.y)[:1]))
    assert np.asarray(rays.i)[0] == 0.0


def test_a_box_without_a_vendor_stop_clips_only_at_its_own_limit():
    surrogate = whitebox.surrogate(COUSA)
    unstopped = type(surrogate)(**{**surrogate.__dict__, "input_stop_radius_mm": None})
    entry = unstopped.at(0.92)
    rays = np.array([[10.05, 0.0, 0.0, 0.0]])
    assert not entry.clipping.blocked(rays)[0]  # the surrogate itself blocks from about 10.4 mm


def test_the_stop_is_drawn_on_the_input_plane_and_stated_in_the_part_details():
    state, _ = cousa_with_beam(10.0)
    box = state.elements[0]
    blades = [
        (z, y)
        for z, y in lens_outline(box).lines
        if z.size == 2 and z[0] == z[1] and abs(z[0] - 0.0) < 1e-9
    ]
    assert len(blades) == 2
    assert sorted(float(np.min(np.abs(y))) for _, y in blades) == [10.0, 10.0]
    assert max(float(np.max(np.abs(y))) for _, y in blades) == pytest.approx(box.semi_aperture)
    assert "input stop Ø20 mm" in part_details(box, None)

    other = make_lens(vendors.load_catalog()[OTHER_BOXES[1]], 0.0)
    # the same box shape, with no blades unless there is a stop
    assert len(lens_outline(other).lines) == len(lens_outline(box).lines) - 2
    assert not any("stop" in detail for detail in part_details(other, None))


def test_the_bench_and_agents_are_told_the_stop():
    bench = Bench.from_project(SCAN_ENGINE_DESIGN)
    cousa = bench.elements[-1]
    assert cousa.is_black_box and cousa.input_stop_diameter_mm == 20.0
    # the drawn size: the widest the fitted beam is, now to 7 degrees (it was 40.68 mm to 5.5)
    assert cousa.clear_diameter_mm == pytest.approx(43.27, abs=0.01)
    assert all(element.input_stop_diameter_mm is None for element in bench.elements[:-1])


def test_the_achromat_scan_engine_bench_stops_5_7_percent_of_the_oblique_beam():
    """Zemax stops 19 of 331 pupil rays (5.74 %) of the 7.5 degree beam at the Cousa's stop, and
    none on axis (evaluation design cousa_with_achromat_scan_engine; the beam reaches 10.109 mm)."""
    bench = Bench.from_project(SCAN_ENGINE_DESIGN)
    state = bench.state()
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", 10)
    assert len(pupil_x) == 331
    stopped = {}
    for light in state.fields:
        rays = trace_rays(optic, launch_rays(state, light, optic, pupil_x, pupil_y))
        stopped[light.angle_deg] = int((~transmitted(rays)).sum())
        input_rays = next(
            surface.interaction_model.input_rays
            for surface in optic.surfaces.surfaces
            if hasattr(surface.interaction_model, "input_rays")
        )
        farthest_mm = float(np.hypot(input_rays[:, 0], input_rays[:, 1]).max())
        assert farthest_mm == pytest.approx(9.877 if light.angle_deg == 0.0 else 10.109, abs=2e-3)
    assert stopped == {-7.5: 19, 0.0: 0, 7.5: 19}
    assert 100.0 * 19 / 331 == pytest.approx(5.74, abs=0.01)
