"""What fields are called on a bench that scans, and which line a sweep follows (#645)."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from raycrafter.core import field_names, scanners
from raycrafter.core.evaluation_plane import evaluated_state
from raycrafter.core.examples import (
    galvo_pair_scan_tube_catalogue,
    parabolic_scan_engine,
    parabolic_scan_engine_catalogue,
    relay_4f_galvos_catalogue,
)
from raycrafter.core.footprint_diagram import legend_label
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import focus_entry_labels
from raycrafter.core.scan_map import compute_scan_map, scan_grid
from raycrafter.core.scan_view import scan_views
from raycrafter.core.state import OpticalState
from raycrafter.core.svg_export import save_svg
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts
from raycrafter.core.wavefront_results import compute_wavefront_vs_field, judge_waves
from raycrafter.report import comparison, scan_fields


def engine_turned(*turns_deg: float) -> OpticalState:
    """A bench with two single mirrors that scan (not a pair, whose angle between is the maker's),
    turned (degrees) as given, in the order the light meets them."""
    state = parabolic_scan_engine()
    for mirror, turn_deg in zip(scanners.scanning_mirrors(state), turns_deg, strict=True):
        mirror.turn_deg = turn_deg
    scanners.sync_fields(state)
    return state


def without_second_scanner(state: OpticalState) -> OpticalState:
    """The bench with only its first mirror scanning."""
    scanners.scanning_mirrors(state)[1].scan = None
    scanners.sync_fields(state)
    return state


def test_a_scan_position_is_named_by_its_angles_in_x_and_y():
    """The pair's second mirror moves the beam to -y at a positive angle."""
    state = galvo_pair_scan_tube_catalogue()
    assert [field_names.field_title(state, index) for index in (0, 1, 8)] == [
        "Field 0: x=-5.00°, y=5.00°",
        "Field 1: x=-5.00°, y=0.00°",
        "Field 8: x=5.00°, y=-5.00°",
    ]


def test_without_scanners_a_field_has_its_number_alone():
    state = OpticalState(source_gap_locked=False)
    assert field_names.field_title(state, 0) == "Field 0"
    assert field_names.scan_line(state, 0) == ""


def test_the_wavelength_is_added_when_there_are_several():
    state = galvo_pair_scan_tube_catalogue()
    state.fields[1] = replace(state.fields[1], wavelength_nm=920.0)
    assert field_names.field_title(state, 1) == "Field 1: x=-5.00°, y=0.00°, 920 nm"


def test_one_scanner():
    state = without_second_scanner(galvo_pair_scan_tube_catalogue())
    assert field_names.axis_names(state) == ["x"]
    assert field_names.field_title(state, 0) == "Field 0: x=-5.00°"
    assert field_names.scan_line(state, 0) == "x swept"


def test_plus_is_the_beam_moving_to_plus_x_and_plus_y():
    """The first mirror moves the beam to -y at a positive angle, the second to +x."""
    state = engine_turned(-90.0, 0.0)
    assert field_names.axis_signs(state) == [-1.0, 1.0]
    lights = {light.scan_angles_deg: index for index, light in enumerate(state.fields)}
    index = lights[10.0, 10.0]
    assert field_names.field_title(state, index) == f"Field {index}: y=-10.00°, x=10.00°"
    assert field_names.scan_line(state, index) == "y swept towards -y, x at 10.00°"
    minus = "\N{MINUS SIGN}"
    assert scan_fields.field_label(state, index) == f"Scan {minus}10°, +10°"
    assert scan_fields.swung_text(state, index) == "Y scan swung towards -y, X scan at +10°"


def test_the_map_is_laid_out_by_where_the_beam_goes():
    """Turning the sign of a scanner's direction changes nothing that it says of +y."""
    state = engine_turned(-90.0, 0.0)
    drawn = compute_scan_map(state, points=3)
    lights = scan_grid(state.selected_field, 1, 0, drawn.across_deg, -drawn.up_deg)
    waves = trace_wavefronts(state, lights, SWEEP_PUPIL_SAMPLES)
    assert (drawn.across_name, drawn.up_name) == ("x", "y")
    assert np.array_equal(drawn.lit.ravel(), [not wave.unavailable_reason for wave in waves])
    strehl = judge_waves(state, lights, waves, [4]).strehl
    np.testing.assert_allclose(drawn.strehl.ravel(), strehl, rtol=1e-9)


@pytest.mark.parametrize("turns_deg", [(0.0, 180.0), (90.0, 135.0)])
def test_scanners_that_x_and_y_do_not_tell_apart_go_by_their_mirrors_names(turns_deg):
    """Two that move the beam the same way, and two at an odd angle."""
    state = engine_turned(*turns_deg)
    for mirror, name in zip(scanners.scanning_mirrors(state), ("Fast", "Slow")):
        mirror.label = name
    assert field_names.axis_names(state) == ["Fast", "Slow"]
    assert field_names.field_title(state, 0) == "Field 0: Fast=-10.00°, Slow=-10.00°"


def test_mirrors_of_one_name_are_numbered():
    state = engine_turned(0.0, 180.0)
    assert field_names.axis_names(state) == ["Scanning mirror 1", "Scanning mirror 2"]


def test_an_angle_that_rounds_to_nothing_has_no_sign():
    assert field_names.angle_text(-0.001) == "0.00°"
    assert field_names.angle_text(-2.345) in ("-2.35°", "-2.34°")


def test_a_sweep_says_which_line_it_follows():
    state = galvo_pair_scan_tube_catalogue()
    state.selected_field_index = 0
    assert compute_wavefront_vs_field(state, points=2).scan_line == "x swept, y at 5.00°"


def test_the_line_names_the_field_where_several_beams_are_scanned():
    state = galvo_pair_scan_tube_catalogue()
    state.fields += [replace(light, diameter_mm=1.0) for light in state.fields]
    assert field_names.scan_line(state, 0) == "Field 0: x swept, y at 5.00°"


def test_titles_have_one_kind_of_colon():
    assert field_names.titled("Field 0", "Strehl 0.9") == "Field 0: Strehl 0.9"
    assert field_names.titled("Field 0: x=1.00°", "Strehl 0.9") == "Field 0: x=1.00° · Strehl 0.9"


def test_the_report_says_the_same_line_in_its_own_words():
    state = galvo_pair_scan_tube_catalogue()
    assert scan_fields.swung_text(state, 0) == "X scan swung, Y scan at +5°"


SWEEPS = (
    "compute_wavefront_vs_field",
    "compute_rms_vs_field",
    "compute_field_curvature",
    "compute_distortion",
    "compute_vignetting",
    "compute_footprint",
    "compute_two_photon_scan",
    "compute_back_aperture",
)


@pytest.mark.parametrize("second_is_fast", [False, True])
@pytest.mark.parametrize("example", [relay_4f_galvos_catalogue, parabolic_scan_engine_catalogue])
def test_every_sweep_works_with_the_evaluation_plane_in_front_of_the_second_scanner(
    example, second_is_fast
):
    """The design is cut off there, but its fields keep both scan angles. Once at the focus
    between the scanners, and once close to the second."""
    model = OpticalModel(empty=True)
    model.state = state = example()
    for light in state.fields:
        light.wavelength_nm = 920.0  # long enough for two photons
    state.selected_field_index = 0  # off the axis for both
    first, second = scanners.scanning_mirrors(state)
    if second_is_fast:
        state.fast_scanner_id = second.element_id
    model.set_evaluation_plane(0.5 * (first.z + second.z))
    model.move_evaluation_plane_to_nearest_focus()
    plane_z = state.evaluation_z
    assert first.z < plane_z < second.z
    for name in SWEEPS:
        result = getattr(model, name)()
        assert result.unavailable_reason == "", name
        if name not in ("compute_footprint", "compute_back_aperture"):  # which names no line, and
            assert result.scan_line == "x swept", name  # which is of the whole design
    assert scan_fields.sweep_zero_name(evaluated_state(state), 0) == "axial focus"
    model.set_evaluation_plane(second.z - 20.0)
    for name in SWEEPS:
        getattr(model, name)()  # raises nothing, whether or not there is a focus


def test_everything_that_names_a_scan_position_gives_it_the_same_angles(tmp_path):
    """The report's ray diagram and its key of colours, the focus list, the footprints' legend and
    the exported drawing; the pair's second mirror is the one that goes the other way."""
    state = galvo_pair_scan_tube_catalogue()
    view = scan_views(state)[1]
    shown = [(colour, f"Y scan {scan_fields.angle_text(angle)}") for angle, colour in
             zip(view.angles_deg, view.colours)]  # fmt: skip
    assert view.angles_deg == (-5.0, 0.0, 5.0)
    assert set(shown) == set(scan_fields.colour_key(state) or [])
    index = [light.scan_angles_deg for light in state.fields].index((0.0, -5.0))
    where = "x=0.00°, y=5.00°"
    assert field_names.field_title(state, index) == f"Field {index}: {where}"
    assert focus_entry_labels(state, [(index,)]) == [where]
    footprint = SimpleNamespace(field_index=index, wavelength_nm=555.0)
    assert legend_label(state, footprint, False) == f"Field {index}: {where}"
    rays = SimpleNamespace(field_index=index)
    assert comparison._focus_title(state, rays) == f"scan angle {where}"
    assert where in save_svg(state, tmp_path / "bench.svg").read_text(encoding="utf-8")


def test_a_mirror_labelled_y_is_not_taken_for_the_axis():
    """Two that move the beam the same way go by their labels, and keep the sign as set."""
    state = engine_turned(180.0, 0.0)
    for mirror, label in zip(scanners.scanning_mirrors(state), ("x", "y")):
        mirror.label = label
    assert field_names.axis_signs(state) == [1.0, 1.0]
