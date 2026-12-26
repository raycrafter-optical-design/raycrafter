"""Save ZMX says what a Zemax file cannot hold of the design (#173)."""

import pytest

from raycrafter.core.examples import basic_microscope
from raycrafter.core.fold_mirrors import make_mirror
from raycrafter.core.state import PlacedAperture
from raycrafter.core.zmx_left_out import left_out_message, left_out_of_zmx
from tests.act508 import act508_bench, act508_model


def test_a_plain_design_loses_nothing():
    model = act508_model()
    model.add_lens("AC254-050-A")
    assert left_out_of_zmx(model.state) == []
    assert left_out_message([]) == ""


def test_more_fields_of_the_same_width_lose_nothing():
    model = act508_model()
    model.add_lens("AC254-050-A")
    model.add_field()
    model.set_field_value(1, "angle_deg", 3.0)
    assert left_out_of_zmx(model.state) == []


def test_fields_that_differ_in_width_vergence_offset_and_wavelength_are_listed():
    model = act508_model()
    model.add_lens("AC254-050-A")
    model.add_field()
    model.set_field_value(1, "diameter_mm", 4.0)
    model.set_field_value(1, "vergence_dioptres", 2.0)
    model.set_field_value(1, "offset_mm", 1.0)
    model.set_field_value(1, "wavelength_nm", 450.0)
    text = " ".join(left_out_of_zmx(model.state))
    for word in ("widths", "vergences", "offsets", "wavelength"):
        assert word in text


@pytest.mark.parametrize("offset", ["offset_mm", "offset_x_mm"])
def test_the_offset_of_a_single_beam_is_listed(offset):
    model = act508_model()
    assert len(model.state.fields) == 1
    assert left_out_of_zmx(model.state) == []
    model.set_field_value(0, offset, 4.0)
    (left_out,) = left_out_of_zmx(model.state)
    assert "the beam's offset" in left_out


def test_an_offset_not_in_use_is_not_listed():
    """Beams that fill the stop are centred by it, whatever offset they had."""
    model = act508_model()
    model.set_field_value(0, "offset_mm", 4.0)
    model.set_stop(0)
    model.set_fields_fill_stop(True)
    assert left_out_of_zmx(model.state) == []


def test_each_unstorable_feature_is_listed_only_when_used():
    model = act508_model()
    model.add_lens("AC254-050-A")
    model.set_detector(shape="round", diameter_mm=8.0)
    model.set_back_aperture(0)
    model.add_named_design("Other")
    text = " ".join(left_out_of_zmx(model.state, model.named_designs))
    for word in ("detector", "back aperture", "1 named design"):
        assert word in text
    assert "named designs" not in text  # one design is singular


def test_a_plossl_pair_is_listed():
    model = act508_model()
    model.add_lens("AC254-050-A")
    model.make_plossl(0)
    assert any("assembly" in item for item in left_out_of_zmx(model.state))


def test_the_model_returns_the_list_when_it_saves(tmp_path):
    model = act508_model()
    model.add_lens("AC254-050-A")
    model.set_detector(shape="round", diameter_mm=8.0)
    left_out = model.save_zmx(str(tmp_path / "design.zmx"))
    assert left_out == ["the detector"]
    assert "A RayCrafter project file (.raycrafter) keeps all of these" in left_out_message(
        left_out
    )


def test_the_bench_warns_and_the_tool_returns_the_list(tmp_path):
    bench = act508_bench()
    bench.add_lens("AC254-050-A")
    bench.set_detector(shape="round", diameter_mm=8.0)
    with pytest.warns(UserWarning, match="detector"):
        bench.save_zmx(tmp_path / "design.zmx")


def test_a_gaussian_profile_is_written_so_not_left_out():
    model = act508_model()
    model.add_lens("AC254-050-A")
    model.set_beam_profile("gaussian")
    assert not any("Gaussian" in item for item in left_out_of_zmx(model.state))


def test_a_gaussian_profile_of_object_points_is_not_left_out():
    model = act508_model()
    model.state = basic_microscope()
    model.set_beam_profile("gaussian")
    assert not any("Gaussian" in item for item in left_out_of_zmx(model.state))


def test_an_instruments_recipe_is_listed_only_while_it_is_live():
    """#398: Save ZMX writes an instrument as plain elements, and says its recipe is lost."""
    model = act508_model()
    model.add_instrument("relay_4f")
    assert any("instrument's recipe" in item for item in left_out_of_zmx(model.state))
    model.add_instrument("relay_4f")
    assert any("instruments' recipes" in item for item in left_out_of_zmx(model.state))
    for last_index in (len(model.state.elements) - 1, len(model.state.elements) - 3):
        model.detach_instrument(last_index)  # each relay is two lenses
    assert not any("recipe" in item for item in left_out_of_zmx(model.state))


def test_a_pivot_in_the_imported_files_pupil_is_kept_and_its_offsets_are_not_listed():
    """US08964096-2 (aiming off) is imported with its beams pivoting in its paraxial entrance
    pupil, inside the lens (#224); a file written from it keeps the pivot with a virtual stop
    there (#433). The beams' offsets are the pivot's, so they are not listed either."""
    from pathlib import Path

    from raycrafter.core.model import OpticalModel
    from raycrafter.core.zmx_import import load_zmx

    path = Path(__file__).parents[1] / "data" / "zemax" / "US08964096-2_patent_lens.zmx"
    state = load_zmx(str(path), OpticalModel(empty=True).catalog).state
    assert state.fields[1].pivot_z_mm is not None and state.fields[1].offset_mm != 0.0
    left_out = left_out_of_zmx(state)
    assert not any("where the beams pivot" in part for part in left_out)
    assert not any("offsets" in part for part in left_out)
    state.fields[1].offset_mm += 0.5  # offset by hand as well
    assert any("offsets" in part for part in left_out_of_zmx(state))


def _reloaded(model, tmp_path):
    from raycrafter.core.zmx_import import load_zmx

    model.save_zmx(tmp_path / "design.zmx")
    return load_zmx(tmp_path / "design.zmx", model.catalog).state


def _name_a_lens(state):
    state.elements[0].label = "Objective"


def _add_an_open_aperture(state):
    state.elements.append(PlacedAperture(z=state.elements[-1].back_z + 5.0))


def _lock_the_image(state):
    state.image_gap_locked = True


def _free_the_source(state):
    state.source_gap_locked = False


def _tighten_a_tolerance(state):
    state.tolerances.decentre_mm /= 2.0


def _draw_more_rays(state):
    state.rays_per_field = 11


@pytest.mark.parametrize(
    "change, words, kept",
    [
        (_name_a_lens, "names given", lambda state: [each.label for each in state.elements]),
        (_add_an_open_aperture, "open apertures", lambda state: len(state.elements)),
        (_lock_the_image, "gaps are locked", lambda state: state.image_gap_locked),
        (_free_the_source, "gaps are locked", lambda state: state.source_gap_locked),
        (_tighten_a_tolerance, "tolerances", lambda state: state.tolerances),
        (_draw_more_rays, "number of rays", lambda state: state.rays_per_field),
    ],
)
def test_a_bench_setting_is_listed_when_it_is_set_and_really_is_lost(change, words, kept, tmp_path):
    """#518: an empty list says that the file holds the whole design."""
    model = act508_model()
    model.add_lens("AC254-050-A")
    assert left_out_of_zmx(model.state) == []
    assert kept(_reloaded(model, tmp_path)) == kept(model.state)
    change(model.state)
    (item,) = left_out_of_zmx(model.state)
    assert words in item
    assert kept(_reloaded(model, tmp_path)) != kept(model.state)


def test_a_mirrors_name_is_kept_and_so_not_listed(tmp_path):
    model = act508_model()
    model.add_lens("AC254-050-A")
    model.state.elements.append(make_mirror(model.state.elements[0].back_z + 5.0, label="Fold"))
    assert left_out_of_zmx(model.state) == []
    assert _reloaded(model, tmp_path).elements[1].label == "Fold"
    model.state.elements[1].label = "Mirror \u2192"  # not ASCII
    assert any("names given" in item for item in left_out_of_zmx(model.state))


def test_the_source_lock_a_finite_object_comes_back_with_is_not_listed(tmp_path):
    model = act508_model()
    model.state = basic_microscope()
    model.state.source_gap_locked = False
    assert not any("locked" in item for item in left_out_of_zmx(model.state))
    assert _reloaded(model, tmp_path).source_gap_locked is False
    model.state.source_gap_locked = True
    assert any("locked" in item for item in left_out_of_zmx(model.state))
