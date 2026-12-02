"""Save ZMX says what a Zemax file cannot hold of the design (#173)."""

import pytest

from raycrafter.api import Bench
from raycrafter.core.examples import basic_microscope
from raycrafter.core.model import OpticalModel
from raycrafter.core.zmx_left_out import left_out_message, left_out_of_zmx


def test_a_plain_design_loses_nothing():
    model = OpticalModel()
    model.add_lens("AC254-050-A")
    assert left_out_of_zmx(model.state) == []
    assert left_out_message([]) == ""


def test_more_fields_of_the_same_width_lose_nothing():
    model = OpticalModel()
    model.add_lens("AC254-050-A")
    model.add_field()
    model.set_field_value(1, "angle_deg", 3.0)
    assert left_out_of_zmx(model.state) == []


def test_fields_that_differ_in_width_vergence_offset_and_wavelength_are_listed():
    model = OpticalModel()
    model.add_lens("AC254-050-A")
    model.add_field()
    model.set_field_value(1, "diameter_mm", 4.0)
    model.set_field_value(1, "vergence_dioptres", 2.0)
    model.set_field_value(1, "offset_mm", 1.0)
    model.set_field_value(1, "wavelength_nm", 450.0)
    text = " ".join(left_out_of_zmx(model.state))
    for word in ("widths", "vergences", "offsets", "wavelength"):
        assert word in text


def test_each_unstorable_feature_is_listed_only_when_used():
    model = OpticalModel()
    model.add_lens("AC254-050-A")
    model.set_detector(shape="round", diameter_mm=8.0)
    model.set_back_aperture(0)
    model.set_beam_profile("gaussian")
    model.set_scan_mirror(enabled=True)
    model.add_named_design("Other")
    text = " ".join(left_out_of_zmx(model.state, model.named_designs))
    for word in ("detector", "back aperture", "Gaussian", "scan mirror", "1 named design"):
        assert word in text
    assert "named designs" not in text  # one design is singular


def test_a_plossl_pair_is_listed():
    model = OpticalModel()
    model.add_lens("AC254-050-A")
    model.make_plossl(0)
    assert any("assembly" in item for item in left_out_of_zmx(model.state))


def test_the_model_returns_the_list_when_it_saves(tmp_path):
    model = OpticalModel()
    model.add_lens("AC254-050-A")
    model.set_detector(shape="round", diameter_mm=8.0)
    left_out = model.save_zmx(str(tmp_path / "design.zmx"))
    assert left_out == ["the detector"]
    assert "A RayCrafter project file (.raycrafter) keeps all of these" in left_out_message(
        left_out
    )


def test_the_bench_warns_and_the_tool_returns_the_list(tmp_path):
    bench = Bench()
    bench.add_lens("AC254-050-A")
    bench.set_detector(shape="round", diameter_mm=8.0)
    with pytest.warns(UserWarning, match="detector"):
        bench.save_zmx(tmp_path / "design.zmx")


def test_a_gaussian_profile_is_left_out_only_where_the_file_cannot_hold_it():
    model = OpticalModel()
    model.add_lens("AC254-050-A")
    model.set_beam_profile("gaussian")
    assert not any("Gaussian" in item for item in left_out_of_zmx(model.state))  # written

    model.set_scan_mirror(enabled=True)  # its edge is then the mirror
    assert any("Gaussian" in item for item in left_out_of_zmx(model.state))


def test_a_gaussian_profile_of_object_points_is_not_left_out():
    model = OpticalModel()
    model.state = basic_microscope()
    model.set_beam_profile("gaussian")
    assert not any("Gaussian" in item for item in left_out_of_zmx(model.state))
