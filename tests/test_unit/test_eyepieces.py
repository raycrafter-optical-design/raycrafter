"""Eyepieces on the telescope instruments (#419): ``raycrafter.core.eyepieces``.

Checked by RayCrafter's own trace (Optiland): the magnification against the traced angle of a
chief ray, the exit pupil against the traced beam behind the eyepiece, a focused spot on the
retina, scaling that keeps the form's ratios, the warnings, a project file and undo.
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from raycrafter.core import (
    eyepieces,
    hubble,
    instruments,
    newtonian,
    project_file,
    refractor,
    sct,
)
from raycrafter.core.eyepieces import D_LINE_NM, EYE_VIEW, EYEPIECE_VIEW
from raycrafter.core.instrument_kinds import InstrumentResult, TelescopeOptics
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_reference_rays,
)
from raycrafter.core.state import BeamField, OpticalState, PlacedLens
from raycrafter.lenscatalog.other import generic_eyepieces

SMALL_ANGLE_DEG = 0.05
TELESCOPES = {
    "newtonian": newtonian.KIND.name,
    "refractor": refractor.KIND.name,
    "sct": sct.KIND.name,
    "hubble": hubble.KIND.name,
}


# What a telescope needs for these checks to see the eyepiece alone: the Hubble's as-flown mirror
# has spherical aberration, and its 3800x makes a field of 0.05 degrees far too wide (#422).
EXTRA_INPUTS = {hubble.KIND.name: {"mirror": "corrected"}}
FIELD_DEG = {hubble.KIND.name: 0.0005}


def model_with(kind: str, **inputs) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.add_instrument(kind, {**EXTRA_INPUTS.get(kind, {}), **inputs})
    return model


def trace(state: OpticalState, field: BeamField, pupil_y: float = 0.0):
    """One ray of the field, traced to the image plane: the rays and the traced optic."""
    optic = build_optic(state)
    launched, _unaimable = launch_fields_reporting(
        state, [field], optic, np.zeros(1), np.array([pupil_y])
    )
    return trace_reference_rays(optic, join_rays(launched)), optic


# ------------------------------------------------------------------ the forms, scaled


@pytest.mark.parametrize("form_key", list(eyepieces.FORMS))
def test_a_scaled_eyepiece_keeps_its_forms_ratios(form_key):
    form = generic_eyepieces()[eyepieces.FORMS[form_key].part_number]
    form_focal_length_mm = eyepieces.paraxial_properties(
        eyepieces.make_eyepiece(form_key, 25.0).lens.surfaces
    )[0]
    assert form_focal_length_mm == pytest.approx(25.0, rel=1e-9)
    reference = eyepieces.make_eyepiece(form_key, 25.0)
    for focal_length_mm in eyepieces.STANDARD_FOCAL_LENGTHS_MM:
        eyepiece = eyepieces.make_eyepiece(form_key, focal_length_mm)
        traced_mm, _back = eyepieces.paraxial_properties(eyepiece.lens.surfaces)
        assert traced_mm == pytest.approx(focal_length_mm, rel=1e-9)
        assert eyepiece.eye_relief_mm / focal_length_mm == pytest.approx(
            reference.eye_relief_mm / 25.0, rel=1e-9
        )
        assert eyepiece.apparent_field_deg == 2.0 * form.half_field_deg
        assert eyepiece.length_mm / focal_length_mm == pytest.approx(
            reference.length_mm / 25.0, rel=1e-9
        )
        assert eyepiece.field_stop_mm / focal_length_mm == pytest.approx(
            2.0 * math.tan(math.radians(form.half_field_deg)), rel=1e-9
        )


def test_the_eyepiece_faces_the_telescope_and_is_not_the_catalogue_part():
    eyepiece = eyepieces.make_eyepiece("plossl", 25.0)
    assert isinstance(eyepiece.lens, PlacedLens)
    assert eyepiece.lens.vendor is None
    assert len(eyepiece.lens.surfaces) == 6  # the eye's pupil is dropped
    # The generic form has the eye side first; this lens is the other way round, so its last
    # surface is the eye lens of the form.
    form = generic_eyepieces()["Plossl-1in"]
    assert form.eye_relief_mm / 25.4 == pytest.approx(eyepiece.eye_relief_mm / 25.0, rel=1e-3)


def test_entries_say_the_magnification():
    assert eyepieces.entry_text("plossl", 25.0, 2000.0) == "25 mm Plössl, 80×"
    assert eyepieces.entry_text(eyepieces.NO_EYEPIECE, 25.0, 2000.0) == "none"
    listed = eyepieces.entries(1000.0)
    assert len(listed) == 3 * len(eyepieces.STANDARD_FOCAL_LENGTHS_MM)
    assert listed[0] == ("plossl", 40.0, "40 mm Plössl, 25×")


# ---------------------------------------------------------------- the physics, traced


@pytest.mark.parametrize("kind", list(TELESCOPES.values()))
@pytest.mark.parametrize("form_key", ["plossl", "erfle"])
def test_the_magnification_is_the_telescopes_f_over_the_eyepieces(kind, form_key):
    model = model_with(
        kind, eyepiece=form_key, eyepiece_focal_length_mm=15.0, eyepiece_view=EYEPIECE_VIEW
    )
    scope = instruments.kind_of(kind).telescope_optics(model.state.instruments[1].inputs)
    state = model.state
    angle_deg = FIELD_DEG.get(kind, SMALL_ANGLE_DEG)
    chief, _optic = trace(
        state,
        BeamField(diameter_mm=scope.aperture_mm, angle_deg=angle_deg, wavelength_nm=D_LINE_NM),
    )
    out_deg = math.degrees(math.atan2(float(chief.M[0]), float(chief.N[0])))
    assert abs(out_deg) / angle_deg == pytest.approx(scope.focal_length_mm / 15.0, rel=5e-3)

    results = {result.name: result for result in instruments.instrument_results(state, 0)}
    assert results["magnification"].value == pytest.approx(scope.focal_length_mm / 15.0)
    assert results["exit_pupil_mm"].value == pytest.approx(
        scope.aperture_mm / results["magnification"].value
    )


@pytest.mark.parametrize("kind", list(TELESCOPES.values()))
def test_the_exit_pupil_is_the_aperture_over_the_magnification(kind):
    """The beam behind the eyepiece, collimated, is the aperture over M wide; the image plane
    of the eyepiece view is at the exit pupil, where the traced rim ray is that far out."""
    model = model_with(kind, eyepiece="plossl", eyepiece_focal_length_mm=25.0)
    state = model.state
    scope = instruments.kind_of(kind).telescope_optics(model.state.instruments[1].inputs)
    rim, _optic = trace(state, BeamField(diameter_mm=scope.aperture_mm), pupil_y=1.0)
    expected_mm = scope.aperture_mm * 25.0 / scope.focal_length_mm / 2.0
    # Collimated on the axis: the ray's slope is zero and its height is the exit pupil's radius.
    assert abs(float(rim.M[0])) < 1e-3
    assert abs(float(rim.y[0])) == pytest.approx(expected_mm, rel=0.02)


@pytest.mark.parametrize("kind", [refractor.KIND.name, newtonian.KIND.name])
def test_the_d_line_leaves_the_eyepiece_collimated_on_the_axis(kind):
    """The focusing rule: the d line, near the axis, is collimated behind the eyepiece. The
    refractor's d focus is not its best focus (the review of 2026-12-19: a vergence of 0.1 D,
    light converging at about 10 m)."""
    model = model_with(kind, eyepiece="plossl", eyepiece_focal_length_mm=25.0)
    state = model.state
    scope = instruments.kind_of(kind).telescope_optics(state.instruments[1].inputs)
    near_axis, _optic = trace(
        state, BeamField(diameter_mm=scope.aperture_mm, wavelength_nm=D_LINE_NM), pupil_y=0.02
    )
    height_mm = float(near_axis.y[0])
    vergence_per_m = 1000.0 * float(near_axis.M[0]) / height_mm  # dioptres, from slope / height
    assert abs(vergence_per_m) < 0.01


def test_the_eye_view_focuses_the_axis_on_the_retina():
    model = model_with(
        newtonian.KIND.name,
        eyepiece="plossl",
        eyepiece_focal_length_mm=25.0,
        eyepiece_view=EYE_VIEW,
    )
    state = model.state
    optic = build_optic(state)
    pupil_y = np.linspace(-0.9, 0.9, 9)
    launched, _unaimable = launch_fields_reporting(
        state, [BeamField(diameter_mm=200.0)], optic, np.zeros(9), pupil_y
    )
    rays = trace_reference_rays(optic, join_rays(launched))
    spread_um = 1000.0 * float(np.std(np.asarray(rays.y)))
    assert spread_um < 5.0  # the Airy disc at f/3.4 of the eye's 5 mm pupil is 2.4 um
    eye = state.elements[-1]
    assert eye.paraxial_focal_length_mm == eyepieces.EYE_FOCAL_LENGTH_MM
    assert state.image_z == pytest.approx(eye.z + eyepieces.EYE_FOCAL_LENGTH_MM)


def test_the_eye_is_at_the_exit_pupil_and_takes_at_most_7_mm():
    model = model_with(
        newtonian.KIND.name,
        primary_diameter_mm=300.0,
        eyepiece="plossl",
        eyepiece_focal_length_mm=15.0,
        eyepiece_view=EYE_VIEW,
    )  # a 300 mm f/5 and 15 mm: M = 100, exit pupil 3 mm
    eye = model.state.elements[-1]
    assert eye.surface_semi_apertures_mm() == [] or eye.semi_aperture < 3.0
    model = model_with(
        newtonian.KIND.name,
        primary_diameter_mm=300.0,
        eyepiece="plossl",
        eyepiece_focal_length_mm=40.0,
        eyepiece_view=EYE_VIEW,
    )  # M = 37.5: an exit pupil of 8 mm
    assert model.state.elements[-1].semi_aperture == pytest.approx(3.5)


# ----------------------------------------------------------------------- the warnings


def warnings_of(model: OpticalModel) -> list[str]:
    return [
        result.name for result in instruments.instrument_results(model.state, 0) if result.warning
    ]


def test_an_exit_pupil_over_7_mm_is_a_warning_not_a_refusal():
    model = model_with(
        newtonian.KIND.name,
        primary_diameter_mm=300.0,
        eyepiece="plossl",
        eyepiece_focal_length_mm=40.0,
    )
    assert "exit_pupil_too_large" in warnings_of(model)
    model.set_instrument_inputs(0, {"eyepiece_focal_length_mm": 15.0})
    assert "exit_pupil_too_large" not in warnings_of(model)


def test_a_field_stop_wider_than_the_barrel_is_a_warning():
    model = model_with(newtonian.KIND.name, eyepiece="erfle", eyepiece_focal_length_mm=25.0)
    assert "field_stop_exceeds_barrel" in warnings_of(model)  # 28.9 mm against 27 mm
    model.set_instrument_inputs(0, {"barrel": "2 inch"})
    assert "field_stop_exceeds_barrel" not in warnings_of(model)
    model = model_with(refractor.KIND.name, eyepiece="erfle", eyepiece_focal_length_mm=25.0)
    assert "field_stop_exceeds_barrel" in warnings_of(model)
    model.set_instrument_inputs(0, {"eyepiece_barrel": "2 inch"})
    assert "field_stop_exceeds_barrel" not in warnings_of(model)


def test_an_eyepiece_that_cannot_reach_the_focus_is_refused_with_the_reason():
    with pytest.raises(ValueError, match="No eyepiece can reach the focus"):
        model_with(
            sct.KIND.name,
            secondary="flat_same_primary",  # its focus is inside the tube
            eyepiece="erfle",
            eyepiece_focal_length_mm=40.0,
        )


# ------------------------------------------------------- rebuilding, files and undo


def test_switching_the_eyepiece_rebuilds_and_refocuses_and_is_one_undo_step():
    model = model_with(refractor.KIND.name)
    model.record_undo_step()
    plain = copy.deepcopy(model.state)
    assert len(plain.elements) == 2

    model.set_instrument_inputs(0, {"eyepiece": "kellner", "eyepiece_view": EYE_VIEW})
    model.record_undo_step()
    assert len(model.state.elements) == 4  # the objective, the eyepiece and the eye
    assert model.state.elements[-1].paraxial_focal_length_mm == eyepieces.EYE_FOCAL_LENGTH_MM
    with_eye = copy.deepcopy(model.state)

    model.set_instrument_inputs(0, {"eyepiece": "none"})
    model.record_undo_step()
    assert len(model.state.elements) == 2
    assert model.state.image_z == pytest.approx(plain.image_z)

    assert model.undo()
    assert model.state == with_eye
    assert model.undo()
    assert model.state == plain


def test_the_eyepiece_is_part_of_the_instrument_and_survives_a_project_file(tmp_path):
    model = model_with(
        newtonian.KIND.name,
        eyepiece="plossl",
        eyepiece_focal_length_mm=10.0,
        eyepiece_view=EYE_VIEW,
    )
    path = tmp_path / "newtonian.raycrafter"
    model.save_project(path)
    data = json.loads(path.read_text())
    inputs = data["instruments"][0]["inputs"]
    assert inputs["eyepiece"] == "plossl"
    assert inputs["eyepiece_focal_length_mm"] == 10.0
    assert inputs["eyepiece_view"] == EYE_VIEW

    reopened = OpticalModel(empty=True)
    reopened.load_project(path)
    assert reopened.state.instruments == model.state.instruments
    assert reopened.state.elements == model.state.elements
    reopened.set_instrument_inputs(0, {"eyepiece_view": EYEPIECE_VIEW})  # still live
    assert len(reopened.state.elements) == len(model.state.elements) - 1


def test_a_file_saved_before_eyepieces_opens_at_the_focal_plane():
    model = model_with(refractor.KIND.name)
    data = project_file.project_to_dict(model.state)
    for name in ("eyepiece", "eyepiece_focal_length_mm", "eyepiece_view", "eyepiece_barrel"):
        data["instruments"][0]["inputs"].pop(name, None)
    (instrument,) = project_file.project_from_dict(data).instruments.values()
    assert instrument.inputs["eyepiece"] == eyepieces.NO_EYEPIECE
    assert eyepieces.view_of(instrument.inputs) == eyepieces.FOCAL_PLANE


# ------------------------------------------------- the telescope's lit field, wide glass (#458)


def readout_warnings(scope: TelescopeOptics, **inputs) -> dict[str, InstrumentResult]:
    """The warnings for a Plössl (or as ``inputs`` say) on this telescope, by name."""
    chosen = {"eyepiece": "plossl", "eyepiece_focal_length_mm": 25.0, **inputs}
    return {result.name: result for result in eyepieces.readout(scope, chosen) if result.warning}


def test_a_true_field_beyond_the_telescopes_lit_field_is_a_warning():
    """2000 mm focal length: the 25 mm Plössl's 23.3 mm field stop is 0.67 degrees, of which an
    18 mm lit field is 0.52."""
    warned = readout_warnings(TelescopeOptics(2000.0, 200.0, 18.0))["lit_field_deg"]
    assert warned.value == pytest.approx(math.degrees(2 * math.atan(9.0 / 2000.0)))
    assert "only 0.52° of 0.67°" in warned.text()
    assert "lit_field_deg" not in readout_warnings(TelescopeOptics(2000.0, 200.0, 30.0))
    assert "lit_field_deg" not in readout_warnings(TelescopeOptics(2000.0, 200.0))
    # The reported true field stays the eyepiece's.
    inputs = {"eyepiece": "plossl", "eyepiece_focal_length_mm": 25.0}
    shown = eyepieces.readout(TelescopeOptics(2000.0, 200.0, 18.0), inputs)
    [true_field] = [each.value for each in shown if each.name == "true_field_deg"]
    assert true_field > warned.value


def test_glass_wider_than_the_barrel_is_a_warning():
    scope = TelescopeOptics(2000.0, 200.0)
    long_erfle = {"eyepiece": "erfle", "eyepiece_focal_length_mm": 32.0}
    assert "glass_exceeds_barrel" in readout_warnings(scope, **long_erfle)
    assert "glass_exceeds_barrel" not in readout_warnings(scope)  # 28.3 mm in a 31.75 mm barrel
    two_inch = {**long_erfle, "eyepiece_focal_length_mm": 25.0, "eyepiece_barrel": "2 inch"}
    assert "glass_exceeds_barrel" not in readout_warnings(scope, **two_inch)


@pytest.mark.parametrize("kind", ["newtonian", "sct"])
def test_the_telescopes_lit_field_reaches_the_eyepiece(kind):
    """The Newtonian's illuminated field and the SCT's are what the warning uses."""
    spec = instruments.KINDS[kind]
    inputs = spec.default_inputs()
    scope = spec.telescope_optics(inputs)
    name = "illuminated_field_mm" if kind == "newtonian" else "field_mm"
    assert scope.lit_field_mm == pytest.approx(inputs[name])
