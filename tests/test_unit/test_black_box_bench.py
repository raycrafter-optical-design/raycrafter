"""A black box among the bench's other tools: what the review of #267 found (#266).

Each test would have caught one of the review's findings: the box's focal length, replacing a
lens with a box, where rays are recorded on the box's front, the analyses that need glass,
tolerances a box cannot have, saving it as a user part and wavelengths it cannot interpolate.
"""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from raycrafter.core import black_box, user_parts
from raycrafter.core.dispersion import compute_dispersion
from raycrafter.core.glass_path import central_ray_path
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_lens
from raycrafter.core.ray_launch import launch_rays, trace_rays
from raycrafter.core.replacement import focal_length_mm, replace_lens
from raycrafter.core.state import BeamField
from raycrafter.core.tolerance_set import ElementTolerances
from raycrafter.core.tolerances import (
    BLACK_BOX_BASIS,
    BLACK_BOX_FIXED,
    lens_tolerances,
    set_element_tolerances,
)
from raycrafter.core.transmission import compute_transmission
from raycrafter.lenscatalog import vendors, whitebox
from tests.act508 import act508_model
from tests.test_unit.test_black_box_part import PART, bench


def test_a_box_has_the_focal_length_of_its_surrogate():
    box = bench(0.0).elements[0]
    expected_mm = whitebox.surrogate(PART).paraxial(0.85)["effective_focal_length_mm"]
    assert focal_length_mm(box, 850.0) == pytest.approx(expected_mm, rel=1e-12)
    assert np.isfinite(focal_length_mm(box, 850.0))


def test_a_lens_replaced_by_a_box_is_checked_and_not_turned_round():
    model = act508_model()  # with one glass lens
    model.set_field_value(0, "wavelength_nm", 850.0)
    state = model.state
    state.elements[0].flipped = True
    glass = copy.deepcopy(state.elements[0])
    box = make_lens(vendors.load_catalog()[PART])

    replace_lens(state, 0, box)
    assert state.elements[0].is_black_box
    assert not state.elements[0].flipped  # a box's own flip has no meaning for a glass lens

    # A beam the box has no data for, though it is not the selected one
    state.elements = [glass]
    state.fields.append(BeamField(wavelength_nm=1300.0))
    with pytest.raises(ValueError, match="a beam is at 1300 nm"):
        replace_lens(state, 0, box)
    assert state.elements == [glass]  # nothing changed


def test_the_box_front_records_where_rays_arrive():
    state = bench(0.0, 8.0)
    optic = build_optic(state)
    pupil = np.array([0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 1.0])
    trace_rays(optic, launch_rays(state, state.fields[1], optic, *pupil))
    surfaces = optic.surfaces
    # The incoming straight line, from where the rays were launched to the box's plane
    plane_z = float(optic.surfaces[1].geometry.cs.z)
    launched_z = np.asarray(surfaces.z[0], dtype=float)
    slope_y = np.asarray(surfaces.M[0], dtype=float) / np.asarray(surfaces.N[0], dtype=float)
    expected_y = np.asarray(surfaces.y[0], dtype=float) + slope_y * (plane_z - launched_z)
    recorded_y = np.asarray(surfaces.y[1], dtype=float)
    assert recorded_y == pytest.approx(expected_y, abs=1e-9)
    # The rays still leave the box where the surrogate puts them: the output plane is right
    leaving = np.asarray(surfaces.y[2], dtype=float)
    assert np.isfinite(leaving).all()
    assert not leaving == pytest.approx(recorded_y, abs=1e-3)


def test_a_box_gives_a_gdd_from_its_surrogate_and_no_transmission():
    """(#289: before, the glass path refused any design with a box, so every number went. The
    GDD is tested in ``test_black_box_gdd``.)"""
    state = bench(0.0)
    assert not central_ray_path(state).unavailable_reason
    assert np.isfinite(compute_dispersion(state).gdd_fs2)
    assert "no transmission data" in compute_transmission(state).unavailable_reason


def test_a_box_cannot_be_given_tolerances_its_surrogate_cannot_have():
    state = bench(0.0)
    for name in BLACK_BOX_FIXED:
        with pytest.raises(ValueError, match="black box"):
            set_element_tolerances(state, 0, **{name: 1.0})
    set_element_tolerances(state, 0, decentre_mm=0.05, focal_length_percent=0.0)
    assert lens_tolerances(state, 0).decentre_mm == 0.05

    # Own values for one, from a file written before they were refused, are not shown
    box_id = state.elements[0].element_id
    own = {box_id: ElementTolerances(focal_length_percent=2.0)}
    state.tolerances = dataclasses.replace(state.tolerances, element_tolerances=own)
    tolerances = lens_tolerances(state, 0)
    assert tolerances.focal_length_percent == 0.0
    assert tolerances.basis["focal_length_percent"] == BLACK_BOX_BASIS


def test_a_box_saved_as_a_user_part_keeps_its_name(tmp_path):
    model = act508_model()
    model.set_field_value(0, "wavelength_nm", 850.0)
    model.add_lens(PART)
    index = next(number for number, lens in enumerate(model.state.lenses) if lens.is_black_box)
    with pytest.raises(user_parts.UserPartError, match="black box"):
        model.save_user_part(index, "MyScan", part_number="SCAN-1")
    part = user_parts.part_from_bench(model.state, index, "MyScan", model.catalog)
    path = user_parts.save_part(part, tmp_path)
    loaded = user_parts.load_part(path)
    assert loaded.elements[0].black_box == PART


def test_a_box_with_too_few_wavelengths_to_interpolate_refuses_others(monkeypatch):
    surrogate = whitebox.surrogate(PART)
    few = surrogate.wavelengths[:: len(surrogate.wavelengths) // 3][:3]
    sparse = dataclasses.replace(surrogate, wavelengths=few, _interpolated={})
    assert len(few) < black_box.INTERPOLATION_FEWEST
    monkeypatch.setattr(whitebox, "surrogate", lambda part_number: sparse)
    box = bench(0.0).elements[0]

    held_nm = few[0].um * 1000.0
    black_box.check_black_box_wavelengths([box], [held_nm])  # one of its own: accepted
    between_nm = (few[0].um + few[1].um) * 500.0
    with pytest.raises(ValueError, match="known only at"):
        black_box.check_black_box_wavelengths([box], [between_nm])


def test_element_info_says_whether_a_part_is_a_black_box():
    from raycrafter.api import Bench
    from raycrafter.control.tools import DesignTools
    from raycrafter.gui.bench_viewer import part_details

    model = act508_model()
    model.state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=850.0)]
    model.state.elements.clear()
    model.insert_elements([model.make_lens(PART, front_z=30.0)])
    model.insert_elements([model.make_lens("AC254-050-A", front_z=200.0)])
    box, lens = model.state.elements
    assert "black box" in part_details(box, None)
    assert "black box" not in part_details(lens, None)
    design = DesignTools(model).get_design()["elements"]
    assert [element["is_black_box"] for element in design] == [True, False]
    script_bench = Bench(empty=True)
    script_bench.set_field(0, wavelength_nm=850.0, diameter_mm=4.0)
    assert script_bench.add_lens(PART).is_black_box is True
    assert script_bench.add_lens("AC254-050-A").is_black_box is False
    assert [element.is_black_box for element in script_bench.elements] == [True, False]


def test_a_box_as_first_lens_allows_object_points_when_the_beams_are_in_range():
    """#273: the temporary state that finds the object's place used the default 555 nm beam."""
    model = act508_model()
    model.set_field_value(0, "wavelength_nm", 850.0)
    model.insert_elements([model.make_lens(PART, front_z=200.0)])
    model.state.elements = model.state.elements[-1:]
    model.state.source_z = model.state.elements[0].z  # the default: the source on the first lens

    model.set_finite_object(True)

    assert model.state.has_finite_object
    assert model.state.source_z < model.state.elements[0].z


def test_object_points_are_still_refused_for_a_beam_the_box_has_no_data_for():
    model = act508_model()
    model.set_field_value(0, "wavelength_nm", 850.0)
    model.insert_elements([model.make_lens(PART, front_z=200.0)])
    model.state.elements = model.state.elements[-1:]
    model.state.source_z = model.state.elements[0].z  # the default: the source on the first lens
    model.state.fields[0].wavelength_nm = 1300.0  # as a design from before the check

    with pytest.raises(ValueError, match="a beam is at 1300 nm"):
        model.set_finite_object(True)
    assert not model.state.has_finite_object
