"""The footprint diagram (#238): every field's rays on one chosen surface, as Zemax's.

The physics check is a 6 mm beam on a paraxial lens of 10 mm clear diameter: the rays on the
lens span the beam (max radius = beam radius, aperture diameter 10 mm), a field 2 degrees off
the axis lands shifted by the distance from the source times tan(2 degrees), and a beam wider
than the lens has the ratio of the areas inside. SMOD4.5's Zemax numbers are in the
evaluation repo (its Footprint Diagram: back aperture ray Y min -11.5586, image max radius
0.4736).
"""

import json
import math

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import footprint_diagram as footprint_diagram_module
from raycrafter.core.examples import EXAMPLES
from raycrafter.core.field_sweep import BACK_APERTURE_RAYS, compute_back_aperture
from raycrafter.core.footprint_diagram import (
    IMAGE_PLANE,
    compute_footprint_diagram,
    default_surface,
    footprint_surfaces,
    rays_drawn,
    summary_lines,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import state_to_dict
from raycrafter.report import build_report_html, figures

BEAM_MM = 6.0
LENS_DIAMETER_MM = 10.0
SOURCE_GAP_MM = 50.0
OFF_AXIS_DEG = 2.0


def model_of(bench: Bench) -> OpticalModel:
    model = OpticalModel()
    model.state = bench._state(None)
    return model


def lens_bench(beam_mm: float = BEAM_MM, off_axis: bool = True) -> Bench:
    """A beam on a paraxial lens (f 50 mm, clear diameter 10 mm) 50 mm from the source, with a
    second field 2 degrees off the axis."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 100.0, diameter_mm=LENS_DIAMETER_MM)
    bench.lock_source_gap(False)
    bench.set_source_gap(SOURCE_GAP_MM)
    bench.set_image_z(210.0)
    bench.set_field(0, diameter_mm=beam_mm)
    if off_axis:
        bench.add_field(angle_deg=OFF_AXIS_DEG, diameter_mm=beam_mm)
    return bench


# ------------------------------------------------------------------------------- physics


def test_a_beam_on_a_lens_has_the_beams_radius_and_the_lenses_aperture():
    result = lens_bench(off_axis=False).footprint_diagram(0)
    assert result.label == "Paraxial f=+50 mm"
    assert result.aperture_diameter_mm == pytest.approx(LENS_DIAMETER_MM)
    assert result.max_radius_mm == pytest.approx(BEAM_MM / 2.0, abs=1e-6)
    for low, high in (result.ray_x_range_mm, result.ray_y_range_mm):
        assert (low, high) == pytest.approx((-BEAM_MM / 2.0, BEAM_MM / 2.0), abs=1e-6)
    assert result.fraction_inside == 1.0
    assert bool(result.footprints[0].inside.all())


def test_an_off_axis_field_is_shifted_by_the_distance_times_the_tangent():
    result = lens_bench().footprint_diagram(0)
    on_axis, off_axis = result.footprints
    shift_mm = SOURCE_GAP_MM * math.tan(math.radians(OFF_AXIS_DEG))
    assert abs(on_axis.chief_ray_point[1]) == pytest.approx(0.0, abs=1e-9)
    assert abs(off_axis.chief_ray_point[1]) == pytest.approx(shift_mm, abs=1e-6)
    low, high = off_axis.y_range_mm
    assert (high - low) == pytest.approx(BEAM_MM, abs=1e-6)  # the beam keeps its width
    assert max(abs(low), abs(high)) == pytest.approx(shift_mm + BEAM_MM / 2.0, abs=1e-6)
    assert result.max_radius_mm == pytest.approx(shift_mm + BEAM_MM / 2.0, abs=1e-6)


def test_a_beam_wider_than_the_lens_has_the_ratio_of_the_areas_inside():
    result = lens_bench(beam_mm=12.0, off_axis=False).footprint_diagram(0)
    (footprint,) = result.footprints
    assert footprint.fraction_inside == pytest.approx((LENS_DIAMETER_MM / 12.0) ** 2, abs=0.005)
    assert result.max_radius_mm == pytest.approx(6.0, abs=1e-6)  # what is cut off still shows
    assert not footprint.inside.all() and footprint.inside.any()
    assert footprint.inside.tolist() == (np.hypot(footprint.x, footprint.y) <= 5.0).tolist()


def test_it_is_the_back_apertures_trace_on_the_same_surface(monkeypatch):
    # With as many rays: the diagram has three times as many, to fill its footprints.
    monkeypatch.setattr(footprint_diagram_module, "FOOTPRINT_RAYS", BACK_APERTURE_RAYS)
    bench = lens_bench()
    bench.set_back_aperture(0)
    diagram = bench.footprint_diagram()
    back = compute_back_aperture(bench._state(None), max_angle_deg=1.0, points=3)
    for each, beam in zip(diagram.footprints, back.field_footprints):
        np.testing.assert_allclose(each.plane.x, beam.x)
        assert each.fraction_inside == beam.fraction_inside


def test_the_image_plane_has_the_focused_spot_and_the_images_opening():
    bench = lens_bench(off_axis=False)
    lens_z_mm = bench.elements[0].front_z_mm
    bench.set_image_z(lens_z_mm + 50.0)  # the focus of the 50 mm lens
    open_image = bench.footprint_diagram(IMAGE_PLANE)
    assert open_image.label == "Image plane" and open_image.radius_mm is None
    assert open_image.aperture_diameter_mm is None and open_image.fraction_inside == 1.0
    assert open_image.max_radius_mm < 1e-6  # a collimated beam: a point
    bench.set_image_z(
        lens_z_mm + 60.0
    )  # 10 mm past it: a 6 mm beam on 50 mm focal length is 1.2 mm wide
    assert bench.footprint_diagram("image").max_radius_mm == pytest.approx(0.6, abs=1e-6)
    bench.set_image_semi_aperture(0.5)
    narrow = bench.footprint_diagram("image")
    assert narrow.aperture_diameter_mm == pytest.approx(1.0)
    assert narrow.fraction_inside == pytest.approx((0.5 / 0.6) ** 2, abs=0.01)


def test_each_wavelength_of_each_field_is_traced_when_asked():
    result = lens_bench().footprint_diagram(0, wavelengths_nm=[500.0, 600.0])
    assert len(result.footprints) == 4
    assert result.wavelengths_nm == [500.0, 600.0]
    assert [(each.field_index, each.wavelength_nm) for each in result.footprints] == [
        (0, 500.0),
        (0, 600.0),
        (1, 500.0),
        (1, 600.0),
    ]
    only_second = lens_bench().footprint_diagram(0, fields=[1])
    assert [each.field_index for each in only_second.footprints] == [1]


# ----------------------------------------------------------------- choosing the surface


def two_lens_bench() -> Bench:
    bench = Bench()  # the ACT508-200-A doublet: three surfaces
    bench.add_aperture(diameter_mm=8.0)
    return bench


def test_the_surfaces_list_every_surface_of_every_element_and_the_image_plane():
    bench = two_lens_bench()
    labels = [each.label for each in bench.footprint_surfaces()]
    assert labels == [
        "ACT508-200-A (front)",
        "ACT508-200-A (surface 2)",
        "ACT508-200-A (back)",
        "Aperture Ø8 mm",
        "Image plane",
    ]
    assert footprint_surfaces(bench._state(None))[-1].is_image_plane


def test_an_element_is_found_by_index_id_or_name_and_a_lens_by_its_surface():
    bench = two_lens_bench()
    by_index = bench.footprint_diagram(1)
    by_id = bench.footprint_diagram(bench.elements[1].id)
    by_name = bench.footprint_diagram("aperture Ø8 mm")
    assert by_index.label == by_id.label == by_name.label == "Aperture Ø8 mm"
    assert by_index.aperture_diameter_mm == 8.0
    back = bench.footprint_diagram(0, surface=2)
    assert back.label == "ACT508-200-A (back)"
    assert back.z_mm > bench.footprint_diagram(0).z_mm
    assert back.max_radius_mm != bench.footprint_diagram(0).max_radius_mm  # the rays have bent


def test_a_missing_element_surface_or_field_is_refused_with_a_reason():
    bench = two_lens_bench()
    with pytest.raises(ValueError, match="no element with id or name 'nothing'"):
        bench.footprint_diagram("nothing")
    with pytest.raises(ValueError, match="there is no surface 3"):
        bench.footprint_diagram(0, surface=3)
    with pytest.raises(ValueError, match="no element 7"):
        bench.footprint_diagram(7)
    with pytest.raises(ValueError, match="no field 4"):
        bench.footprint_diagram(0, fields=[4])
    with pytest.raises(ValueError, match="Say which element"):
        bench.footprint_diagram(surface=1)


def test_a_fold_mirror_is_not_offered_and_is_refused():
    bench = Bench()
    bench.add_mirror(150.0)
    assert "Fold mirror" not in [each.label for each in bench.footprint_surfaces()]
    with pytest.raises(ValueError, match="fold mirror"):
        bench.footprint_diagram(1)


def test_the_default_is_the_back_aperture_then_the_stop_then_the_first_lens():
    bench = lens_bench()
    bench.add_paraxial_lens(100.0, 200.0, diameter_mm=20.0)
    bench.add_aperture(300.0, diameter_mm=7.0)
    state = bench._state(None)
    assert default_surface(state).label == "Paraxial f=+50 mm"  # the first lens
    bench.set_stop(1)
    assert bench.footprint_diagram().label.startswith("Paraxial f=+100 mm")
    bench.set_back_aperture(2)
    assert bench.footprint_diagram().label.startswith("Aperture")
    assert "back aperture" in [each.label for each in bench.footprint_surfaces()][2]
    empty = Bench(empty=True)
    assert empty.footprint_diagram().label == "Image plane"


def test_with_no_light_at_the_surface_the_result_says_so():
    bench = lens_bench(off_axis=False)
    bench.add_aperture(120.0, diameter_mm=0.0)  # closed, in front of the lens
    result = bench.footprint_diagram("Paraxial f=+50 mm")
    assert result.footprints == []
    assert result.unavailable_reason == "No light reaches Paraxial f=+50 mm"
    assert np.isnan(result.max_radius_mm) and np.isnan(result.fraction_inside)
    assert summary_lines(result) == [result.unavailable_reason]


def test_looking_changes_nothing():
    bench = lens_bench()
    before = state_to_dict(bench._state(None))
    compute_footprint_diagram(bench._state(None), 0, fields=[1], wavelengths_nm=[700.0])
    assert state_to_dict(bench._state(None)) == before


# --------------------------------------------------------- the agent tool, plot and report


def test_the_tool_gives_zemaxs_numbers_and_the_list_of_surfaces():
    model = OpticalModel()
    model.state = lens_bench()._state(None)
    tools = DesignTools(model)
    reply = tools.get_footprint_diagram(0)
    summary = reply["summary"]
    assert summary["max_radius_mm"] == pytest.approx(
        50.0 * math.tan(math.radians(OFF_AXIS_DEG)) + BEAM_MM / 2.0, abs=1e-4
    )
    assert summary["aperture_diameter_mm"] == LENS_DIAMETER_MM
    assert summary["fraction_inside"] == 1.0
    assert len(reply["fields"]) == 2 and reply["surfaces"][-1]["label"] == "Image plane"
    json.dumps(reply)  # sendable: no NaN


def test_the_plot_and_the_report_include_it():
    bench = lens_bench()
    figure = bench.plot("footprint_diagram")
    texts = " ".join(text.get_text() for text in figure.texts)
    assert "Max Radius" in texts and "Aperture Diameter = 10.0000 mm" in texts
    assert "footprint_diagram" in figures.PLOT_KINDS
    assert 'data-key="footprint_diagram"' in build_report_html(model_of(bench))


# ------------------------------------------------------------------ rim only, as Zemax's


def test_the_default_draws_each_fields_rim_only_and_fill_beams_adds_the_area():
    result = lens_bench().footprint_diagram(0)
    for footprint in result.footprints:
        x, y, inside = rays_drawn(footprint)
        assert 0 < x.size < footprint.ray_count  # the area's rays are traced, not drawn
        assert inside.size == x.size
        centre = footprint.chief_ray_point
        radii = np.hypot(x - centre[0], y - centre[1])
        assert radii == pytest.approx(BEAM_MM / 2.0, abs=1e-6)  # a ring: all on the edge
        assert rays_drawn(footprint, fill_beams=True)[0].size == footprint.ray_count


def test_leaving_the_area_undrawn_does_not_change_the_numbers():
    result = lens_bench().footprint_diagram(0)
    rim_x = np.concatenate([rays_drawn(each)[0] for each in result.footprints])
    rim_y = np.concatenate([rays_drawn(each)[1] for each in result.footprints])
    assert (rim_x.min(), rim_x.max()) == pytest.approx(result.ray_x_range_mm, abs=1e-9)
    assert (rim_y.min(), rim_y.max()) == pytest.approx(result.ray_y_range_mm, abs=1e-9)
    assert float(np.hypot(rim_x, rim_y).max()) == pytest.approx(result.max_radius_mm, abs=1e-9)
    assert result.fraction_inside == pytest.approx(1.0)


def test_the_plot_draws_the_rim_by_default_and_every_ray_when_asked():
    bench = lens_bench()

    def drawn_points(figure) -> int:
        return sum(len(each.get_offsets()) for each in figure.axes[0].collections)

    rim = drawn_points(bench.plot("footprint_diagram"))
    filled = drawn_points(bench.plot("footprint_diagram", fill_beams=True))
    assert 0 < rim < filled
    footprints = bench.footprint_diagram(0).footprints
    assert filled == sum(each.ray_count for each in footprints)
    assert rim == sum(rays_drawn(each)[0].size for each in footprints)


def test_the_4f_scan_system_draws_a_ring_for_each_field():
    state = EXAMPLES["4f scan system"]()
    result = compute_footprint_diagram(state)
    assert result.footprints
    for footprint in result.footprints:
        x, y, _inside = rays_drawn(footprint)
        assert 0 < x.size < footprint.ray_count
        # A ring: the rim rays are all about as far from the beam's centre as its edge.
        centre = (x.mean(), y.mean())
        radii = np.hypot(x - centre[0], y - centre[1])
        assert radii.max() - radii.min() < 0.2 * radii.max()


# ------------------------------------------------- legend and summary never overlap


def many_fields_bench(count: int, wavelengths_nm: tuple[float, ...] = (555.0,)) -> Bench:
    """``count`` fields, their wavelengths taken from ``wavelengths_nm`` in turn."""
    bench = lens_bench(off_axis=False)
    for index in range(1, count):
        bench.add_field(angle_deg=0.3 * index, diameter_mm=BEAM_MM)
    for index in range(count):
        bench.set_field(index, wavelength_nm=wavelengths_nm[index % len(wavelengths_nm)])
    return bench


@pytest.mark.parametrize(
    "fields, wavelengths_nm",
    [(1, (555.0,)), (3, (555.0,)), (15, (555.0,)), (20, (555.0,)), (30, (555.0,))]
    # Several wavelengths: longer labels (review round 14: these ran off the right edge).
    + [(8, (450.0, 550.0, 650.0)), (15, (450.0, 550.0, 650.0)), (30, (450.0, 550.0, 650.0))],
)
def test_the_legend_and_the_summary_text_do_not_overlap_whatever_the_number_of_fields(
    fields, wavelengths_nm
):
    figure = many_fields_bench(fields, wavelengths_nm).plot("footprint_diagram")
    legend = figure.axes[0].get_legend()
    summary = next(text for text in figure.texts if "Max Radius" in text.get_text())
    legend_box = legend.get_window_extent()
    summary_box = summary.get_window_extent()
    assert len(legend.get_texts()) == fields
    assert not legend_box.overlaps(summary_box)
    # Nothing runs off the figure either.
    for box in (legend_box, summary_box):
        assert box.x0 >= 0 and box.y0 >= 0
        assert box.x1 <= figure.bbox.width and box.y1 <= figure.bbox.height
