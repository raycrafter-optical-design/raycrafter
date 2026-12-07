"""Results of the analyses that follow the evaluation plane, on a few designs, as plain arrays.

``test_evaluation_plane_coupled`` checks that, while the evaluation plane is the image plane,
they are what they were before the evaluation plane existed (#245): the results saved in
``tests/data/evaluation_plane_coupled.npz`` were written by this module run on the code before
it (dev at 0190880):

    PYTHONPATH=<a copy of that code> python tests/test_unit/coupled_baseline.py <npz file>

Only ``OpticalModel`` methods that existed then are used here, apart from ``act508_model``, which
stands for the one-lens bench ``OpticalModel()`` started with then (a copy of that code needs
``OpticalModel()`` in its place).

One array was written again afterwards: ``scan_relay.wavefront_vs_field.rms_waves`` (collimated
output) moved by up to 0.08 % when the wavefront's plane was put across the chief ray and its tilt
taken out in pupil coordinates (#219, #243). The ``keplerian`` ones (the wavefront's MTF, PSF and
RMS against field angle: its lenses are ideal) were written again for #233: the ideal lens's slopes
are fitted to RayCrafter's own rays, which moved them by up to 2.5e-8. The RMS wavefronts
(``single_lens`` and ``keplerian``'s ``psf`` and ``wavefront_vs_field``, ``scan_relay``'s sweep) were
written again for #271, when the RMS of an uncut pupil came from polar quadrature points and not the
grid: they moved by 0.1 to 1.8 % (the grid was short of converged); nothing else changed.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable

import numpy as np

from raycrafter.core import examples
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import BeamField
from tests.act508 import act508_model


def _model(state) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.state = state
    return model


def single_lens() -> OpticalModel:
    """One ACT508-200-A (the bench ``OpticalModel()`` once started with) in focus, with beams on
    and off the axis."""
    model = act508_model()
    model.state.fields = [BeamField(diameter_mm=10.0, angle_deg=angle) for angle in (0.0, 2.0)]
    model.autofocus()
    return model


def filled_stop() -> OpticalModel:
    """Two paraxial lenses with an iris between them that the fields fill."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0, 50.0, 12.7))
    model.insert_element(model.make_aperture(120.0, 6.0))
    model.insert_element(model.make_paraxial_lens(80.0, 300.0, 25.4))
    model.state.fields = [BeamField(diameter_mm=8.0, angle_deg=angle) for angle in (0.0, 1.5)]
    model.set_stop(1)
    model.set_fields_fill_stop(True)
    model.state.image_z = 450.0
    model.autofocus()
    return model


DESIGNS: dict[str, Callable[[], OpticalModel]] = {
    "single_lens": single_lens,
    "scan_relay": lambda: _model(examples.scan_relay()),
    "microscope": lambda: _model(examples.basic_microscope()),
    "keplerian": lambda: _model(examples.keplerian_telescope()),
    "filled_stop": filled_stop,
}

POINTS = 5  # of the sweeps against field angle, few to keep the test quick

ANALYSES: dict[str, Callable[[OpticalModel], object]] = {
    "spots": lambda model: model.trace_fast().spots,
    "chief_ray_image_points": lambda model: model.trace_fast().chief_ray_image_points,
    "through_focus": lambda model: model.compute_through_focus(model.trace_fast()),
    "ray_fan": lambda model: model.compute_ray_fan(),
    "mtf": lambda model: model.compute_mtf(),
    "field_curvature": lambda model: model.compute_field_curvature(),
    "distortion": lambda model: model.compute_distortion(),
    "focal_rays": lambda model: model.compute_focal_rays(),
    "psf": lambda model: model.compute_psf(),
    "wavefront_vs_field": lambda model: model.compute_wavefront_vs_field(points=POINTS),
    "rms_vs_field": lambda model: model.compute_rms_vs_field(points=POINTS),
    "vignetting": lambda model: model.compute_vignetting(points=POINTS),
    "footprint": lambda model: model.compute_footprint(points=POINTS),
    "colour_spot": lambda model: model.compute_polychromatic_spot(),
    "unavailable": lambda model: model.unavailable_analyses(),
}


def flatten(value: object, name: str, into: dict[str, np.ndarray]) -> None:
    """Put every number in ``value`` (a result, with nested results, lists and dicts) in
    ``into``, as arrays named by their path; text as arrays of text."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for each in dataclasses.fields(value):
            flatten(getattr(value, each.name), f"{name}.{each.name}", into)
    elif isinstance(value, dict):
        for key, item in value.items():
            flatten(item, f"{name}[{key}]", into)
    elif isinstance(value, list | tuple) and any(
        dataclasses.is_dataclass(item) or isinstance(item, list | tuple | dict | np.ndarray)
        for item in value
    ):
        for number, item in enumerate(value):
            flatten(item, f"{name}[{number}]", into)
    elif value is None:
        into[name] = np.array("None")
    elif isinstance(value, str):
        into[name] = np.array(value)
    else:
        try:
            into[name] = np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            into[name] = np.array(repr(value))


def results(model_of: Callable[[], OpticalModel] | None = None) -> dict[str, np.ndarray]:
    """Every analysis of every design, flattened (``model_of`` replaces how each design's model
    is made from its maker, e.g. to change it first)."""
    found: dict[str, np.ndarray] = {}
    for design, make in DESIGNS.items():
        model = make() if model_of is None else model_of(make)
        for analysis, run in ANALYSES.items():
            flatten(run(model), f"{design}.{analysis}", found)
    return found


if __name__ == "__main__":
    np.savez_compressed(sys.argv[1], **results())
