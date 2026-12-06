"""Fields that fill a fraction of the stop (#204): ``OpticalState.stop_fill_fraction``."""

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import analysis
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.plot_geometry import beam_profile_text
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.state import ObjectPoint, state_from_dict, state_to_dict
from raycrafter.core.stop import filled_stop, with_stop_filled
from raycrafter.core.zmx_left_out import left_out_of_zmx
from tests.act508 import act508_bench
from tests.test_unit.test_stop import at_source, at_stop, bench, fill


def lens_and_iris(angle_deg: float = 0.0, fraction: float = 1.0):
    """f = 100 mm at the source plane and a 5 mm stop 50 mm behind it, filled to ``fraction``."""
    model = bench(("lens", 100.0, 100.0, 40.0), ("iris", 150.0, 5.0))
    model.state.fields[0].angle_deg = angle_deg
    fill(model, 1)
    model.set_stop_fill_fraction(fraction)
    return model


@pytest.mark.parametrize("angle_deg", [0.0, 3.0])
@pytest.mark.parametrize("fraction", [0.25, 0.6, 1.0])
def test_rim_rays_cross_the_stop_at_the_fraction_of_its_radius(angle_deg, fraction):
    model = lens_and_iris(angle_deg, fraction)
    radius_mm = filled_stop(model.state).radius_mm
    assert radius_mm == 2.5
    x, y, _launched, (pupil_x, pupil_y) = at_stop(model)
    chief = np.flatnonzero((pupil_x == 0) & (pupil_y == 0))[0]
    assert np.hypot(x[chief], y[chief]) < 1e-5  # the chief ray is still through the middle
    np.testing.assert_allclose(x, fraction * radius_mm * pupil_x, atol=3e-5 * radius_mm)
    np.testing.assert_allclose(y, fraction * radius_mm * pupil_y, atol=3e-5 * radius_mm)
    assert np.hypot(x, y).max() == pytest.approx(fraction * radius_mm, rel=1e-4)


def test_the_beam_at_the_source_plane_is_that_fraction_as_wide():
    # With f = 100 mm 50 mm in front of a 5 mm stop, the beam is 10 mm wide when it fills it.
    for fraction in (0.5, 1.0):
        model = lens_and_iris(3.0, fraction)
        _x, _y, launched, _pupil = at_stop(model)
        source_x, source_y = at_source(model, launched)
        assert np.ptp(source_x) == pytest.approx(10.0 * fraction, rel=1e-4)
        assert np.ptp(source_y) == pytest.approx(10.0 * fraction, rel=1e-4)
    values = analysis.trace_fast(model.state).stop_values  # what the stop sets, from the rays
    assert values[0].diameter_mm == pytest.approx(10.0, rel=1e-3)
    model = lens_and_iris(0.0, 0.5)
    assert analysis.trace_fast(model.state).stop_values[0].diameter_mm == pytest.approx(
        5.0, rel=1e-3
    )


def test_an_object_points_cone_shrinks_with_the_fraction():
    def na(fraction: float) -> float:
        model = bench(("lens", 100.0, 100.0, 40.0), ("iris", 150.0, 5.0))
        model.set_finite_object(True)
        model.state.source_z = 0.0
        fill(model, 1)
        model.set_stop_fill_fraction(fraction)
        assert isinstance(model.state.fields[0], ObjectPoint)
        return analysis.trace_fast(model.state).stop_values[0].numerical_aperture

    # The lens is f = 100 mm 100 mm from the point, so the rays leave it parallel, at the height
    # they cross the stop: the sine of the half angle is that height over the distance to the lens.
    assert na(1.0) == pytest.approx(2.5 / np.hypot(100.0, 2.5), rel=1e-3)
    assert na(0.5) == pytest.approx(1.25 / np.hypot(100.0, 1.25), rel=1e-3)


def test_the_f_number_follows_the_beam_that_gets_through():
    full = analysis.compute_f_number(lens_and_iris().state)
    half = analysis.compute_f_number(lens_and_iris(fraction=0.5).state)
    assert half.transmitted_beam_diameter == pytest.approx(0.5 * full.transmitted_beam_diameter)
    assert half.f_number == pytest.approx(2.0 * full.f_number, rel=1e-3)


def test_a_gaussian_beams_edge_is_the_part_of_the_stop_that_is_filled():
    model = lens_and_iris(fraction=0.5)
    model.set_beam_profile("gaussian")
    weights = ray_weights(model.state, model.state.fields[0], np.array([0.0, 1.0]), np.zeros(2))
    assert weights == pytest.approx([1.0, np.exp(-2.0)])  # at the edge of the rays
    assert "50% of the stop" in beam_profile_text(model.state)
    model.set_stop_fill_fraction(1.0)
    assert beam_profile_text(model.state).endswith("the stop")


def test_the_analyses_that_light_the_whole_stop_ignore_the_fraction():
    model = lens_and_iris(fraction=0.3)
    lit = with_stop_filled(model.state)
    assert lit.stop_fill_fraction == 1.0 and model.state.stop_fill_fraction == 0.3


def test_the_fraction_must_be_from_one_twentieth_to_one_and_a_refusal_changes_nothing():
    model = lens_and_iris()
    for bad in (0.0, 0.04, 1.01, -1.0):
        with pytest.raises(ValueError, match="fraction of the stop"):
            model.set_stop_fill_fraction(bad)
    assert model.state.stop_fill_fraction == 1.0
    model.set_stop_fill_fraction(0.05)
    assert model.state.stop_fill_fraction == 0.05


def test_the_fraction_is_saved_and_older_files_fill_the_whole_stop():
    model = lens_and_iris(fraction=0.4)
    assert state_from_dict(state_to_dict(model.state)) == model.state
    assert project_from_dict(project_to_dict(model.state)).stop_fill_fraction == 0.4

    data = project_to_dict(model.state)
    data["format_version"] = 22
    del data["stop_fill_fraction"]
    assert project_from_dict(data).stop_fill_fraction == 1.0

    data = project_to_dict(model.state)
    data["stop_fill_fraction"] = 2.0
    with pytest.raises(ProjectFileError, match="stop_fill_fraction"):
        project_from_dict(data)


def test_a_partly_filled_stop_is_listed_as_left_out_of_a_zmx_file():
    model = lens_and_iris()
    assert left_out_of_zmx(model.state) == []
    model.set_stop_fill_fraction(0.5)
    (item,) = left_out_of_zmx(model.state)
    assert "part of the stop" in item
    model.set_fields_fill_stop(False)  # nothing is filled: nothing is lost
    assert left_out_of_zmx(model.state) == []


def test_the_scripting_interface_and_the_agent_tools_set_and_report_it():
    script = act508_bench()
    script.set_stop(0)
    script.set_fields_fill_stop(True)
    script.set_stop_fill_fraction(0.5)
    assert script.stop_info().stop_fill_fraction == 0.5
    with pytest.raises(ValueError, match="fraction of the stop"):
        script.set_stop_fill_fraction(0.0)

    tools = DesignTools(bench(("lens", 100.0, 100.0, 40.0)))
    design = tools.set_stop_fill_fraction(0.25)
    assert design["stop"]["stop_fill_fraction"] == 0.25
