"""The name stamped across a black box in the 2D drawings: its short name, and where and
how big (``plot_geometry.black_box_stamp``, ``stamp_font_px``)."""

from __future__ import annotations

import matplotlib
import pytest

matplotlib.use("Agg")

from raycrafter.core.analysis import trace_fast  # noqa: E402
from raycrafter.core.folded_drawing import folded_drawing  # noqa: E402
from raycrafter.core.model import OpticalModel  # noqa: E402
from raycrafter.core.placement import make_lens, make_paraxial_lens  # noqa: E402
from raycrafter.core.plot_geometry import (  # noqa: E402
    STAMP_ALPHA,
    STAMP_SMALLEST_PX,
    black_box_short_name,
    black_box_stamp,
    stamp_font_px,
)
from raycrafter.core.state import BeamField, OpticalState, PlacedMirror  # noqa: E402
from raycrafter.lenscatalog import vendors, whitebox  # noqa: E402
from raycrafter.report.ray_diagram_figures import draw_ray_diagram  # noqa: E402

SHORT_NAMES = {
    "Pacific Optica Cousa": "Cousa",
    "Thorlabs LSM04-BB": "LSM04-BB",
    "Thorlabs LSM54-850": "LSM54-850",
    "Thorlabs SL50-2P2": "SL50-2P2",
}


def test_every_packaged_black_box_has_its_short_name():
    assert set(whitebox.load_lenses()) == set(SHORT_NAMES)  # a new box needs a line above
    for part, short in SHORT_NAMES.items():
        box = make_lens(vendors.load_catalog()[part], 100.0)
        assert black_box_short_name(box) == short


def test_a_box_that_is_not_a_packaged_one_keeps_its_part_name():
    box = make_lens(vendors.load_catalog()["Thorlabs LSM54-850"], 100.0)
    box.part_number = "My scanner"
    assert black_box_short_name(box) == "My scanner"


def test_the_stamp_is_centred_on_the_box_and_as_big_as_it():
    box = make_lens(vendors.load_catalog()["Thorlabs SL50-2P2"], 150.0)
    stamp = black_box_stamp(box)
    assert stamp is not None
    assert stamp.z_mm == pytest.approx(0.5 * (box.z + box.back_z))
    assert stamp.y_mm == 0.0
    assert stamp.width_mm == pytest.approx(box.back_z - box.z)
    assert stamp.height_mm == pytest.approx(2.0 * box.semi_aperture)


def test_the_stamp_follows_the_box_when_it_moves():
    box = make_lens(vendors.load_catalog()["Thorlabs SL50-2P2"], 150.0)
    before = black_box_stamp(box)
    box.z += 40.0
    assert black_box_stamp(box).z_mm == pytest.approx(before.z_mm + 40.0)


def test_a_lens_that_is_not_a_black_box_has_no_stamp():
    assert black_box_stamp(make_paraxial_lens(100.0)) is None


def test_the_font_fits_the_box_and_goes_when_it_is_too_small():
    size = stamp_font_px("SL50-2P2", box_width_px=400.0, box_height_px=200.0)
    assert size is not None and size >= STAMP_SMALLEST_PX
    assert size * 0.65 * len("SL50-2P2") <= 400.0  # the text is inside the box
    assert size <= 200.0
    assert stamp_font_px("SL50-2P2", 30.0, 200.0) is None
    assert stamp_font_px("SL50-2P2", 400.0, 8.0) is None
    narrow_tall = stamp_font_px("SL50-2P2", 100.0, 500.0)
    assert narrow_tall * 0.65 * 8 <= 100.0  # the width limits it, not the height


def figure_texts(state: OpticalState) -> list:
    model = OpticalModel(add_default_lens=False)
    model.state = state
    figure = draw_ray_diagram(model.state, model.trace_fast())
    return figure.axes[0].texts


def test_the_report_figure_stamps_a_box_faintly_and_a_bench_without_one_is_unchanged():
    box = make_lens(vendors.load_catalog()["Thorlabs LSM54-850"], 100.0)
    state = OpticalState(
        elements=[box],
        image_z=box.back_z + 60.0,
        fields=[BeamField(diameter_mm=8.0, wavelength_nm=850.0)],
    )
    stamps = [text for text in figure_texts(state) if text.get_text() == "LSM54-850"]
    assert len(stamps) == 1
    assert stamps[0].get_alpha() == STAMP_ALPHA
    assert stamps[0].get_position()[0] == pytest.approx(0.5 * (box.z + box.back_z))

    plain = OpticalState(
        elements=[make_paraxial_lens(100.0, 100.0)],
        image_z=250.0,
        fields=[BeamField(diameter_mm=8.0, wavelength_nm=550.0)],
    )
    assert [text.get_text() for text in figure_texts(plain)] == ["image"]  # only its tag


def test_the_folded_drawing_stamps_a_box_before_a_mirror_but_not_one_turned_by_it():
    catalog = vendors.load_catalog()
    before = make_lens(catalog["Thorlabs SL50-2P2"], 20.0)
    mirror = PlacedMirror(z=before.back_z + 20.0, turn_deg=90.0)
    after = make_lens(catalog["Thorlabs LSM54-850"], mirror.z + 20.0)
    state = OpticalState(
        elements=[before, mirror, after],
        image_z=after.back_z + 50.0,
        fields=[BeamField(diameter_mm=4.0, wavelength_nm=850.0)],
    )
    fast = trace_fast(state)
    drawing = folded_drawing(state, fast.paths, fast.aperture_open_diameters_mm)
    first, _mirror, second = drawing.elements
    assert first.stamp is not None and first.stamp.text == "SL50-2P2"
    assert first.stamp.z_mm == pytest.approx(0.5 * (before.z + before.back_z))
    # After a 90 degree turn the box lies along y: its width and height are swapped
    assert second.stamp is not None and second.stamp.text == "LSM54-850"
    assert second.stamp.height_mm == pytest.approx(after.back_z - after.z)
    assert second.stamp.width_mm == pytest.approx(2.0 * after.semi_aperture)
