"""A clear opening in the image surface (#225): ``OpticalState.image_semi_aperture_mm``."""

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.analysis import trace_spot
from raycrafter.core.image_surface import (
    checked_image_semi_aperture,
    image_aperture_marks,
    inside_image_aperture,
)
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.state import BeamField, state_from_dict, state_to_dict
from raycrafter.core.vignetting import compute_vignetting
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_import import load_zmx
from tests.act508 import act508_bench, act508_model


def focused_bench() -> OpticalModel:
    """A lens that focuses a 10 mm beam; the image plane at its focus, off-axis fields blurred."""
    model = act508_model()
    model.add_lens("AC254-100-A")
    model.state.fields = [BeamField(diameter_mm=10.0), BeamField(diameter_mm=10.0, angle_deg=5.0)]
    model.autofocus()
    return model


def test_no_opening_is_the_default_and_a_zero_removes_it():
    model = act508_model()
    assert model.state.image_semi_aperture_mm is None
    model.set_image_semi_aperture(2.5)
    assert model.state.image_semi_aperture_mm == 2.5
    model.set_image_semi_aperture(0.0)
    assert model.state.image_semi_aperture_mm is None
    model.set_image_semi_aperture(1.0)
    model.set_image_semi_aperture(None)
    assert model.state.image_semi_aperture_mm is None


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_a_bad_radius_is_refused_and_changes_nothing(bad):
    model = act508_model()
    model.set_image_semi_aperture(2.0)
    with pytest.raises(ValueError, match="semi-aperture"):
        model.set_image_semi_aperture(bad)
    assert model.state.image_semi_aperture_mm == 2.0
    with pytest.raises(ValueError):
        checked_image_semi_aperture(bad)


def test_the_opening_is_a_round_cut_about_the_axis():
    state = act508_model().state
    state.image_semi_aperture_mm = 2.0
    x, y = np.array([0.0, 1.9, 0.0, 2.1, np.nan]), np.array([0.0, 0.0, -2.0, 0.0, 0.0])
    assert inside_image_aperture(state, x, y).tolist() == [True, True, True, False, False]
    state.image_semi_aperture_mm = None
    assert inside_image_aperture(state, x[:4], y[:4]).all()


def test_the_opening_cuts_the_share_of_light_that_gets_through_and_says_what_cut_it():
    model = focused_bench()
    free = compute_vignetting(model.state, max_angle_deg=6.0, points=3)
    assert free.transmitted == pytest.approx(1.0)
    # A pinhole smaller than the off-axis spot's distance from the axis: the share falls with the
    # angle, while on the axis the focus gets through.
    model.set_image_semi_aperture(1.0)
    cut = compute_vignetting(model.state, max_angle_deg=6.0, points=3)
    assert cut.transmitted[0] > 0.9 and cut.transmitted[-1] < 0.1
    assert any(blocker.name == "the image surface's aperture" for blocker in cut.blockers)


def test_the_spot_shows_where_every_ray_lands_whatever_the_opening():
    model = focused_bench()
    model.state.selected_field_index = 1
    before = trace_spot(model.state)
    model.set_image_semi_aperture(0.01)  # smaller than the off-axis field's distance
    after = trace_spot(model.state)
    assert after.rms_radius == pytest.approx(before.rms_radius)
    assert len(after.x) == len(before.x)


def test_the_opening_is_saved_in_a_project_and_in_the_state_dict():
    state = act508_model().state
    state.image_semi_aperture_mm = 3.5
    assert project_from_dict(project_to_dict(state)).image_semi_aperture_mm == 3.5
    assert state_from_dict(state_to_dict(state)).image_semi_aperture_mm == 3.5
    state.image_semi_aperture_mm = None
    assert project_from_dict(project_to_dict(state)).image_semi_aperture_mm is None


def test_a_file_with_a_bad_opening_is_refused():
    data = project_to_dict(act508_model().state)
    data["image_semi_aperture_mm"] = -2.0
    with pytest.raises(ValueError, match="image_semi_aperture_mm"):
        project_from_dict(data)


def test_an_opening_is_written_to_zmx_as_the_image_surfaces_clear_aperture(tmp_path):
    model = focused_bench()
    path = tmp_path / "image.zmx"
    save_zmx(model.state, str(path))
    plain = path.read_text(encoding="utf-8")
    model.set_image_semi_aperture(2.5)
    save_zmx(model.state, str(path))
    text = path.read_text(encoding="utf-8")
    assert text != plain and "CLAP 0.0000000000000000E+00 2.5000000000000000E+00" in text
    assert text.rstrip().splitlines()[-1].strip().startswith("CLAP")  # on the last surface
    # Nothing else is written when there is none.
    assert plain.count("CLAP") == plain.count("SURF") - 2  # not the object, not the image
    loaded = load_zmx(str(path), model.catalog)
    assert loaded.state.image_semi_aperture_mm == 2.5
    assert any("image surface" in note and "clear aperture" in note for note in loaded.notes)


def test_an_opening_is_imported_with_the_image_still_where_the_file_puts_it(tmp_path):
    model = focused_bench()
    model.set_image_semi_aperture(2.5)
    path = str(tmp_path / "image.zmx")
    save_zmx(model.state, path)
    loaded = load_zmx(path, model.catalog)
    assert loaded.state.image_z == pytest.approx(model.state.image_z)
    assert len(loaded.state.elements) == len(model.state.elements)  # no aperture element made


def test_the_marks_stand_at_the_edge_of_the_opening_and_move_with_the_image():
    state = act508_model().state
    z, y = image_aperture_marks(state)
    assert z.size == 0 and y.size == 0
    state.image_semi_aperture_mm = 2.0
    z, y = image_aperture_marks(state)
    assert y[[0, 2]].tolist() == [2.0, -2.0] and np.all(np.abs(y[[1, 3]]) > 2.0)
    assert np.all(z == state.image_z)
    state.image_z += 5.0
    assert np.all(image_aperture_marks(state)[0] == state.image_z)


def test_the_bench_sets_and_reports_the_opening():
    bench = act508_bench()
    assert bench.image_semi_aperture_mm is None
    bench.set_image_semi_aperture(2.5)
    assert bench.image_semi_aperture_mm == 2.5
    assert bench._call("get_design")["image_semi_aperture_mm"] == 2.5
    with pytest.raises(ValueError):
        bench.set_image_semi_aperture(-1.0)
    bench.set_image_semi_aperture(None)
    assert bench.image_semi_aperture_mm is None
