"""The name stamped across a black box in the 2D drawings: its short name, and where and
how big (``element_drawing.black_box_stamp``, ``stamp_font_px``)."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from raycrafter.core.analysis import trace_fast  # noqa: E402
from raycrafter.core.element_drawing import (  # noqa: E402
    STAMP_ALPHA,
    STAMP_SMALLEST_PX,
    black_box_short_name,
    black_box_stamp,
    engraved_trace,
    stamp_font_px,
)
from raycrafter.core.folded_drawing import folded_drawing  # noqa: E402
from raycrafter.core.model import OpticalModel  # noqa: E402
from raycrafter.core.placement import make_lens, make_paraxial_lens  # noqa: E402
from raycrafter.core.state import BeamField, OpticalState, PlacedMirror  # noqa: E402
from raycrafter.lenscatalog import vendors, whitebox  # noqa: E402
from raycrafter.report.ray_diagram_figures import draw_ray_diagram  # noqa: E402

SHORT_NAMES = {
    "Pacific Optica Avocado": "Avocado",
    "Pacific Optica Cousa": "Cousa",
    "Thorlabs LSM04-BB": "LSM04-BB",
    "Thorlabs LSM54-850": "LSM54-850",
    "Thorlabs LSM54-1050": "LSM54-1050",
    "Thorlabs SL50-2P2": "SL50-2P2",
    "Thorlabs FTH100-1064": "FTH100-1064",
    "Thorlabs TL200-2P2": "TL200-2P2",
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


def test_the_engraved_trace_meets_on_the_side_the_box_focuses_to():
    box = make_lens(vendors.load_catalog()["Thorlabs TL200-2P2"], 100.0)
    for flipped in (False, True):
        box.flipped = flipped
        stamp = black_box_stamp(box)
        assert stamp is not None
        _sign, _lens, *rays = engraved_trace(stamp, font_px=12.0, mm_per_px=(0.2, 0.2))
        ends_z = {round(float(z[-1]), 6) for z, _y in rays}
        ends_y = {round(float(y[-1]), 6) for _z, y in rays}
        assert len(rays) == 3 and len(ends_z) == len(ends_y) == 1  # they meet
        assert (ends_z.pop() < stamp.z_mm) == flipped
        for z, y in rays:
            assert box.z < z.min() and z.max() < box.back_z
            assert -box.semi_aperture < y.min() and y.max() < -0.75 * 12.0 * 0.2 + 1e-9


@pytest.mark.parametrize("box_height_px", [60.0, 200.0, 2000.0])
def test_the_name_leaves_room_for_the_trace_at_any_zoom(box_height_px):
    box = make_lens(vendors.load_catalog()["Thorlabs SL50-2P2"], 100.0)
    stamp = black_box_stamp(box)
    scale = stamp.height_mm / box_height_px
    width_px = stamp.width_mm / scale
    size = stamp_font_px(stamp.text, width_px, box_height_px, trace_below=True)
    assert size is not None
    assert engraved_trace(stamp, size, (scale, scale))


def test_no_trace_where_there_is_no_room_nor_on_a_users_own_box():
    box = make_lens(vendors.load_catalog()["Thorlabs TL200-2P2"], 100.0)
    assert engraved_trace(black_box_stamp(box), font_px=9.0, mm_per_px=(2.0, 2.0)) == []
    box.part_number = "My scanner"
    assert engraved_trace(black_box_stamp(box), font_px=12.0, mm_per_px=(0.2, 0.2)) == []


def figure_texts(state: OpticalState) -> list:
    model = OpticalModel(empty=True)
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
    # The engraved trace points along the light, which the mirror turned by 90 degrees
    assert first.stamp.focus_direction == (1.0, 0.0)
    horizontal, vertical = second.stamp.focus_direction
    light = second.bodies[0][1]  # the box's corners, from its front to its back
    assert abs(horizontal) < 1e-6
    assert vertical == pytest.approx(np.sign(light[1] - light[0]))
