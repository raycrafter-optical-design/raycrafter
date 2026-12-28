"""Of the light the objective collects, the share delivered to the detector (#301), against
values worked out by hand."""

import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.control.tool_names import TOOL_NAMES
from raycrafter.control.tools import DesignTools
from raycrafter.core import collection
from raycrafter.core.collection import BESIDE_DETECTOR, compute_collection
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_lens, make_paraxial_lens
from raycrafter.core.plot_geometry import percent_text
from raycrafter.core.state import (
    BeamField,
    Detector,
    DetectorShape,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
)
from raycrafter.core.transmission import compute_transmission
from raycrafter.lenscatalog.thorlabs import load_lenses as thorlabs_lenses
from raycrafter.report import build_report_html, comparison_metrics
from raycrafter.report.comparison import summary_rows
from tests.act508 import act508_model

FOCAL_LENGTH_MM = 50.0
BACK_APERTURE_RADIUS_MM = 10.0
FIELD_RADIUS_MM = 2.0


def relay(downstream_aperture: PlacedAperture | None = None, **settings) -> OpticalState:
    """A 4f relay of ideal lenses (magnification -1): the object on the front focal plane of
    the objective, its back aperture on the back focal plane (so every point of the field
    collects the same cone, tan(theta) up to 10 / 50), and the image 200 mm from the object.
    Object points on the axis and 2 mm up."""
    objective = make_paraxial_lens(FOCAL_LENGTH_MM, z=FOCAL_LENGTH_MM, diameter_mm=40.0)
    back_aperture = PlacedAperture(
        z=2 * FOCAL_LENGTH_MM, diameter_mm=2 * BACK_APERTURE_RADIUS_MM, is_back_aperture=True
    )
    tube_lens = make_paraxial_lens(FOCAL_LENGTH_MM, z=3 * FOCAL_LENGTH_MM, diameter_mm=40.0)
    elements = [objective, back_aperture, tube_lens]
    if downstream_aperture is not None:
        elements.insert(2, downstream_aperture)
    return OpticalState(
        elements=elements,
        fields=[
            ObjectPoint(numerical_aperture=0.1),
            ObjectPoint(height_y_mm=FIELD_RADIUS_MM, numerical_aperture=0.1),
        ],
        source_z=0.0,
        image_z=4 * FOCAL_LENGTH_MM,
        **settings,
    )


def test_the_objective_collects_the_cone_of_its_back_aperture_of_all_the_light():
    # An isotropic point emits (1 - cos(theta)) / 2 of its light into a cone of half-angle theta.
    theta = math.atan(BACK_APERTURE_RADIUS_MM / FOCAL_LENGTH_MM)
    result = compute_collection(relay())
    assert result.collected_of_all == pytest.approx(0.5 * (1 - math.cos(theta)), rel=2e-3)


def test_a_perfect_relay_delivers_all_the_light_collected():
    result = compute_collection(relay())
    assert result.delivered == 1.0
    assert result.transmission_included  # ideal lenses lose nothing
    assert result.objective == "Aperture Ø20 mm"
    assert result.target == "the image plane"


def test_a_detector_larger_than_the_image_catches_it_all():
    result = compute_collection(relay(detector=Detector(DetectorShape.ROUND, diameter_mm=10.0)))
    assert result.delivered == 1.0
    assert result.target == "the detector"


def test_a_detector_half_the_area_of_the_image_catches_half_the_light():
    # The image of the field is a disc of radius 2 mm: a detector of radius 2 / sqrt(2) holds
    # the images of half its area, and each point collects the same light.
    detector = Detector(DetectorShape.ROUND, diameter_mm=2.0 * FIELD_RADIUS_MM / math.sqrt(2.0))
    result = compute_collection(relay(detector=detector))
    assert result.delivered == pytest.approx(0.5, abs=0.005)
    assert list(result.wavelengths[0].losses) == [BESIDE_DETECTOR]


def expected_vignetted_share(aperture_radius_mm: float, distance_mm: float) -> float:
    """The share of the collected light through an aperture ``distance_mm`` behind the back
    aperture, by quadrature. In that collimated space the light of a point h up is a disc of
    radius 10 mm moved by -h d / f, a ray at height rho having left the point at
    tan(theta) = rho / f. Light even in solid angle is cos^3(theta) times even in area there."""
    rho = np.linspace(0.0, BACK_APERTURE_RADIUS_MM, 801)
    angle = np.linspace(0.0, 2 * np.pi, 721)
    rho_grid, angle_grid = np.meshgrid(rho, angle)
    weight = rho_grid * (1.0 + (rho_grid / FOCAL_LENGTH_MM) ** 2) ** -1.5
    heights = np.linspace(0.0, FIELD_RADIUS_MM, 201)
    shares = []
    for height in heights:
        shift = height * distance_mm / FOCAL_LENGTH_MM
        x = rho_grid * np.cos(angle_grid)
        y = rho_grid * np.sin(angle_grid) - shift
        through = np.hypot(x, y) <= aperture_radius_mm
        shares.append(np.trapezoid(np.trapezoid(weight * through, rho, axis=1), angle))
    whole = np.trapezoid(np.trapezoid(weight, rho, axis=1), angle)
    # Each point collects the same light, so the field's share is the mean by area.
    return float(
        np.trapezoid(np.array(shares) / whole * heights, heights) / (0.5 * heights[-1] ** 2)
    )


def test_an_aperture_behind_the_objective_cuts_the_off_axis_light_as_worked_out():
    aperture = PlacedAperture(z=2 * FOCAL_LENGTH_MM + 40.0, diameter_mm=18.0)
    result = compute_collection(relay(aperture))
    expected = expected_vignetted_share(9.0, 40.0)
    assert 0.8 < expected < 0.95  # it does cut
    assert result.delivered == pytest.approx(expected, abs=0.002)
    assert list(result.wavelengths[0].losses) == ["Aperture Ø18 mm"]
    # The uncertainty is that of the sampling, and well under 0.1 percentage points.
    assert 0.0 < result.standard_error < 0.001
    assert abs(result.delivered - expected) < 5 * result.standard_error + 5e-4


def test_each_sampling_is_independent_not_only_turned():
    """Review of 0.0.11: the samplings whose spread gives the uncertainty were the same pattern
    turned round the axis, so every one had the same radii on the object and the same angles to
    the axis. For a round system that leaves only the azimuth to vary, and with the field on
    the axis the uncertainty came out exactly 0 (the error was 3.5e-4). Each is now shifted
    too: radii and angles differ from one sampling to the next."""
    state = relay()
    objective = collection.objective_only(state)
    cap_deg = collection.acceptance_cap_deg(objective, collection.build_optic(objective), 0.555)
    first, second = collection._sampled_objective(objective, 0.555, cap_deg, 2)
    assert not np.allclose(
        np.sort(np.hypot(first.point_x_mm, first.point_y_mm)),
        np.sort(np.hypot(second.point_x_mm, second.point_y_mm)),
    )
    assert not np.allclose(np.sort(first.angle_deg), np.sort(second.angle_deg))
    # still even: the same light from each point, the cap covered to its edge
    assert first.angle_deg.max() < cap_deg and first.angle_deg.min() >= 0.0


def test_a_box_in_the_objective_without_a_measured_transmission_leaves_the_rest_counted():
    """Review of 0.0.11: the Cousa turned round as the objective, at 555 nm where it has no
    measured transmission. Its own losses do not count, so the glass and coatings of the tube
    lens behind it are still known and multiply in."""
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=555.0)
    bench.add_lens("Pacific Optica Cousa")
    bench.flip_lens(0)
    bench.set_finite_object()
    tube_lens = bench.add_lens("AC508-180-AB")
    result = bench.light_delivered()
    state = bench.state()
    assert compute_transmission(state, 0).unavailable_reason  # the whole path: unknown
    assert result.transmission_included
    tube = compute_transmission(state, 0, leave_out={0}).lenses
    assert [lens.element_index for lens in tube] == [tube_lens.index]
    assert result.wavelengths[0].transmission == pytest.approx(tube[0].total, abs=1e-4)
    assert result.delivered < result.geometric


def test_the_field_is_sampled_evenly_whatever_points_were_drawn():
    state = relay(PlacedAperture(z=2 * FOCAL_LENGTH_MM + 40.0, diameter_mm=18.0))
    crowded = relay(PlacedAperture(z=2 * FOCAL_LENGTH_MM + 40.0, diameter_mm=18.0))
    # Many drawn points near the edge do not weigh the edge more: only the farthest counts.
    crowded.fields += [ObjectPoint(height_x_mm=1.9, numerical_aperture=0.1) for _ in range(5)]
    assert compute_collection(crowded).delivered == compute_collection(state).delivered


def test_the_losses_behind_the_objective_multiply_in_and_its_own_do_not():
    state = act508_model().state  # a real achromat
    lens = state.elements[0]
    lens.z = 3 * FOCAL_LENGTH_MM
    lens.label = "Tube lens"  # looked up by its part number, not its label
    objective = make_paraxial_lens(FOCAL_LENGTH_MM, z=FOCAL_LENGTH_MM, diameter_mm=40.0)
    state.elements = [objective, lens]
    state.fields = [ObjectPoint(numerical_aperture=0.1), ObjectPoint(height_y_mm=1.0)]
    state.source_z = 0.0
    state.image_z = lens.back_z + 200.0
    result = compute_collection(state)
    passed = compute_transmission(state, 0).total
    assert passed < 0.99  # the achromat loses some
    # Each ray's own way (#540) changes little near the axis: 0.01 points, by the paths in the glass
    assert result.wavelengths[0].transmission == pytest.approx(passed, abs=2e-4)
    assert result.wavelengths[0].transmission <= passed
    assert result.delivered == pytest.approx(result.geometric * passed, abs=2e-4)


def test_a_labelled_lens_has_the_coating_of_its_part():
    state = act508_model().state
    plain = compute_transmission(state).total
    state.elements[0].label = "Scan lens"
    assert compute_transmission(state).total == plain


def test_beams_have_no_light_to_collect():
    state = relay()
    state.fields = [BeamField()]
    result = compute_collection(state)
    assert math.isnan(result.delivered)
    assert "object points" in result.unavailable_reason


def test_a_closed_objective_collects_nothing():
    state = relay()
    state.elements[1].diameter_mm = 0.0
    result = compute_collection(state)
    assert "No light from the object" in result.unavailable_reason


def test_the_cone_sampled_grows_if_the_probe_missed_light(monkeypatch):
    # A probe that sees only half the cone: the sampling finds light at its edge and widens.
    true_cap = compute_collection(relay()).wavelengths[0].cap_deg
    probe = collection.acceptance_cap_deg
    collection._kept.clear()  # the probe's result is kept by objective
    monkeypatch.setattr(collection, "acceptance_cap_deg", lambda *args: 0.5 * probe(*args))
    widened = compute_collection(relay())
    assert widened.wavelengths[0].cap_deg >= true_cap - collection.CAP_MARGIN_DEG
    theta = math.atan(BACK_APERTURE_RADIUS_MM / FOCAL_LENGTH_MM)
    assert widened.collected_of_all == pytest.approx(0.5 * (1 - math.cos(theta)), rel=3e-3)


def test_a_change_behind_the_objective_or_in_it_is_seen_though_its_rays_are_kept():
    state = relay()
    assert compute_collection(state).delivered == 1.0
    state.detector = Detector(
        DetectorShape.ROUND, diameter_mm=2.0 * FIELD_RADIUS_MM / math.sqrt(2.0)
    )
    assert compute_collection(state).delivered == pytest.approx(0.5, abs=0.005)
    state.elements[1].diameter_mm = 10.0  # a smaller back aperture collects less
    theta = math.atan(5.0 / FOCAL_LENGTH_MM)
    assert compute_collection(state).collected_of_all == pytest.approx(
        0.5 * (1 - math.cos(theta)), rel=3e-3
    )


def test_light_outside_a_boxs_fit_is_named_as_such_not_as_the_boxs_loss():
    """Review of 0.0.11: a Cousa (facing forwards) behind an ideal objective, the field wider
    than the beam it was fitted to. Rays outside that fit are lost at the box, but are not
    known to be stopped by it, and the losses say so."""
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=920.0)
    bench.add_paraxial_lens(20.0, front_z_mm=40.0, diameter_mm=40.0)
    bench.set_finite_object()
    bench.add_field(height_y_mm=4.0)
    bench.add_lens("Pacific Optica Cousa", front_z_mm=80.0)
    losses = bench.light_delivered().wavelengths[0].losses
    unknown = f"Pacific Optica Cousa ({collection.OUTSIDE_FIT})"
    assert losses[unknown] > 0.05 and losses["Pacific Optica Cousa"] > 0.05


def test_light_outside_the_fit_of_a_box_in_the_objective_is_noted():
    """The Cousa turned round as the objective, the field 4 mm wide, beyond its 8.5 degrees."""
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=920.0)
    bench.add_lens("Pacific Optica Cousa")
    bench.flip_lens(0)
    bench.set_finite_object()
    bench.add_lens("AC508-180-AB")
    assert not any("outside the beam" in note for note in bench.light_delivered().notes)
    bench.add_field(height_y_mm=4.0)
    result = bench.light_delivered()
    assert result.wavelengths[0].outside_fit > 0.1
    assert any("outside the beam a black box in the objective" in note for note in result.notes)


# ---------------------------------------------------------------- front ends


def relay_model(**settings) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.state = relay(PlacedAperture(z=2 * FOCAL_LENGTH_MM + 40.0, diameter_mm=18.0), **settings)
    return model


def test_the_report_has_the_tile_and_the_card_and_none_for_beams():
    model = relay_model()
    delivered = percent_text(model.compute_collection().delivered)
    page = build_report_html(model)
    tile = '<span class="l">Light delivered</span>'
    assert 'id="card-collection"' in page and tile in page
    assert f"{delivered} of the light Aperture Ø20 mm collects reaches the image plane" in page
    assert "Aperture Ø18 mm: " in page  # where the rest is lost
    beams = build_report_html(OpticalModel())
    assert 'id="card-collection"' not in beams and tile not in beams


def test_the_comparison_has_a_row_for_ideal_lenses_too():
    values = comparison_metrics.design_metrics(relay_model().state)
    assert values[comparison_metrics.LIGHT_DELIVERED] == pytest.approx(
        100.0 * compute_collection(relay_model().state).delivered
    )
    assert comparison_metrics.TRANSMISSION not in values  # ideal lenses: nothing to lose
    assert "Light delivered" in summary_rows(relay_model().state)


def test_agents_and_scripts_get_the_same_numbers():
    model = relay_model()
    expected = model.compute_collection()
    tools = DesignTools(model)
    assert "get_light_delivered" in TOOL_NAMES
    answer = tools.get_light_delivered()
    assert answer["delivered"] == pytest.approx(expected.delivered, abs=1e-5)
    assert answer["wavelengths"][0]["losses"] == {
        "Aperture Ø18 mm": pytest.approx(
            expected.wavelengths[0].losses["Aperture Ø18 mm"], abs=1e-5
        )
    }
    assert DesignTools(OpticalModel()).get_light_delivered()["delivered"] is None
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, front_z_mm=100.0)
    bench.set_finite_object()
    assert bench.light_delivered().delivered == 1.0


def test_a_ray_with_nan_direction_cosines_is_not_going_though_its_position_is_finite():
    """Total internal reflection in Optiland leaves NaN L, M, N with x still finite (#314)."""
    from optiland.rays import RealRays

    rays = RealRays(
        x=np.zeros(3),
        y=np.zeros(3),
        z=np.zeros(3),
        L=np.array([0.0, np.nan, 0.0]),
        M=np.array([0.0, 0.0, np.nan]),
        N=np.array([1.0, 1.0, 1.0]),
        intensity=np.ones(3),
        wavelength=np.full(3, 0.5),
    )
    assert collection._going(rays).tolist() == [True, False, False]


# ------------------------------------------------- each ray's own angle at the faces (#540)


def guide_through_condensers(part: str = "ACL2520U") -> Bench:
    """A light guide 3 mm across of NA 0.59, even across its cone, through two aspheric
    condensers (flat face to the guide, then convex face to the collimated light) onto a
    detector 5 mm across."""
    bench = Bench(empty=True)
    bench.add_lens(part, front_z_mm=11.0)
    bench.flip_lens(0)
    bench.add_lens(part)
    bench.set_gap(0, 10.0)
    bench.set_gap(1, 11.0)
    bench.set_light_guide(True, diameter_mm=3.0, numerical_aperture=0.59)
    bench.set_beam_profile("uniform")
    bench.set_field_wavelengths([550.0])
    bench.set_detector(diameter_mm=5.0)
    return bench


def test_a_wide_cone_through_bare_condensers_loses_more_than_the_central_ray_says():
    result = guide_through_condensers().light_delivered()
    (at_550,) = result.wavelengths
    head_on = at_550.glass_behind.total
    # Four bare faces of B270 met head-on pass 0.838; at the rays' own angles, 2 points less
    assert head_on == pytest.approx(0.838, abs=1e-3)
    assert at_550.geometric == pytest.approx(1.0, abs=1e-3)
    assert at_550.transmission == pytest.approx(0.817, abs=2e-3)
    assert at_550.angle_share == pytest.approx(at_550.transmission / head_on)
    # Bare glass is Fresnel's equations: nothing is assumed, so there is no range
    assert at_550.transmission_range == (at_550.transmission, at_550.transmission)
    assert not at_550.has_unknown_coating and not result.range_matters
    assert result.delivered_range == (result.delivered, result.delivered)
    assert not any("broadband coating" in note for note in result.notes)


def test_a_guides_first_lens_counts_unless_a_back_aperture_is_marked():
    bench = guide_through_condensers()
    state = bench._tools.model.state
    assert list(collection.uncounted_elements(state)) == []
    both = bench.light_delivered()
    assert [lens.lens_name for lens in both.wavelengths[0].glass_behind.lenses] == ["ACL2520U"] * 2
    assert any("of all the light the guide sends" in note for note in both.notes)

    state.elements[0].is_back_aperture = True  # now the first lens is an objective
    assert list(collection.uncounted_elements(state)) == [0]
    one = compute_collection(state, bench._tools.model.catalog)
    assert len(one.wavelengths[0].glass_behind.lenses) == 1
    assert one.delivered > both.delivered + 0.05
    # Without a guide the objective's own losses are left out, as ever
    assert list(collection.uncounted_elements(relay())) == [0, 1]


def test_coated_condensers_come_with_the_range_of_what_the_coating_may_do_at_an_angle():
    bench = guide_through_condensers("ACL2520U-A")
    result = bench.light_delivered()
    (at_550,) = result.wavelengths
    low, high = at_550.transmission_range
    assert at_550.has_unknown_coating
    assert at_550.glass_behind.total == pytest.approx(0.980, abs=1e-3)  # 0.5 % a face, head-on
    assert low < at_550.transmission < high <= at_550.glass_behind.total
    assert at_550.transmission == pytest.approx(0.963, abs=3e-3)
    assert high - low > 0.02 and result.range_matters
    assert result.delivered_range == pytest.approx(
        (at_550.geometric * low, at_550.geometric * high)
    )
    (note,) = [note for note in result.notes if "broadband coating" in note]
    assert collection.range_text(result) in note

    # The range is shown wherever the share is
    from raycrafter.report import collection_report

    shown = collection_report.delivered_text(result)
    assert shown == f"{percent_text(result.delivered)} ({collection.range_text(result)})"
    assert shown in collection_report.headline_text(result)
    assert collection.range_text(result) in collection_report.collection_tile(result)[1]
    answer = bench._tools.get_light_delivered()
    assert answer["range_matters"] is True
    assert answer["delivered_range"] == pytest.approx(result.delivered_range, abs=1e-5)
    assert answer["wavelengths"][0]["central_ray_transmission"] == pytest.approx(0.980, abs=1e-3)
    assert answer["wavelengths"][0]["transmission_range"] == pytest.approx([low, high], abs=1e-5)


def test_near_the_axis_the_angles_at_coated_faces_change_no_printed_digit_and_show_no_range():
    lenses = thorlabs_lenses()
    objective = make_paraxial_lens(FOCAL_LENGTH_MM, z=FOCAL_LENGTH_MM, diameter_mm=40.0)
    back_aperture = PlacedAperture(z=2 * FOCAL_LENGTH_MM, diameter_mm=10.0, is_back_aperture=True)
    state = OpticalState(
        elements=[
            objective,
            back_aperture,
            make_lens(lenses["AC254-050-A"], 140.0),
            make_lens(lenses["AC254-100-A"], 300.0),
        ],
        fields=[ObjectPoint(numerical_aperture=0.1), ObjectPoint(height_y_mm=0.5)],
        source_z=0.0,
        image_z=420.0,
    )
    result = compute_collection(state)
    (at_555,) = result.wavelengths
    assert at_555.has_unknown_coating
    assert at_555.transmission == pytest.approx(at_555.glass_behind.total, abs=3e-4)
    assert at_555.angle_share == pytest.approx(1.0, abs=2e-5)
    head_on = at_555.geometric * at_555.glass_behind.total
    assert percent_text(head_on * at_555.angle_share) == percent_text(head_on)
    assert not result.range_matters
    low, high = result.delivered_range
    assert high - low < 1e-4


def test_unknown_losses_leave_the_geometric_share_and_no_range(monkeypatch):
    # As for a black box behind the objective that has no measured transmission
    monkeypatch.setattr(
        collection, "_downstream_transmission", lambda *_arguments: (None, "not known")
    )
    result = guide_through_condensers("ACL2520U-A").light_delivered()
    assert not result.transmission_included
    assert result.delivered == result.geometric
    assert result.delivered_range == (result.geometric, result.geometric)
    assert not result.range_matters


# ------------------------------------------------- what the share is of, with a light guide (#540)


def test_a_first_lens_that_misses_much_of_a_guides_light_does_not_look_good():
    """The share was of the light that got through the first lens, so that a lens too far from the
    guide, or too small, delivered nearly all of it."""
    bench = guide_through_condensers()
    near = bench.light_delivered()
    assert near.is_of_all_light and near.wavelengths[0].collected_of_all == pytest.approx(1.0)
    bench.set_source_gap(25.0)  # the cone is 38 mm wide at a lens of 25 mm
    far = bench.light_delivered()
    (at_550,) = far.wavelengths
    through = at_550.collected_of_all
    assert 0.3 < through < 0.7
    assert at_550.geometric <= through
    assert at_550.losses["ACL2520U"] >= 1.0 - through - 1e-9
    # All the light is delivered or lost somewhere
    assert at_550.geometric + sum(at_550.losses.values()) == pytest.approx(1.0)

    # The share of the light that gets through it is there for the asking
    state = bench._tools.model.state
    state.elements[0].is_back_aperture = True
    marked = compute_collection(state, bench._tools.model.catalog)
    assert not marked.is_of_all_light
    assert marked.geometric == pytest.approx(far.geometric / through)
    # and so it is, as ever, without a guide
    assert not compute_collection(relay()).is_of_all_light


def test_every_front_end_says_what_a_guides_share_is_of():
    from raycrafter.report import collection_report

    bench = guide_through_condensers()
    result = bench.light_delivered()
    shown = percent_text(result.delivered)
    headline = f"{shown} of the light the guide sends reaches the detector"
    assert collection_report.headline_text(result) == headline
    value, note = collection_report.collection_tile(result)
    assert value == shown and note.startswith("of the light the guide sends")
    assert "of the light the guide sends" in collection_report.collection_card(result)["body"]
    answer = bench._tools.get_light_delivered()
    assert answer["share_of"] == "the light the guide sends"
    assert answer["delivered"] == pytest.approx(result.delivered, abs=1e-5)
    metrics = comparison_metrics.design_metrics(bench._tools.model.state)
    assert comparison_metrics.LIGHT_DELIVERED not in metrics
    assert metrics[comparison_metrics.LIGHT_COLLECTED] == 100.0 * result.delivered
    assert "of all the guide sends" in comparison_metrics.summary_table_html(["a"], [metrics])


def test_a_cone_through_thick_condensers_is_absorbed_less_than_the_central_ray():
    """The central ray crosses the thickest glass: at 350 nm it was 1.7 points too low."""
    bench = guide_through_condensers()
    state = bench._tools.model.state
    for lens in state.elements:
        for surface in lens.surfaces[:-1]:
            surface.material_after = "N-BK7"
    bench.set_field_wavelengths([350.0])
    (at_350,) = bench.light_delivered().wavelengths
    glass = at_350.glass_behind
    assert glass.absorption == pytest.approx(0.923, abs=2e-3)
    assert at_350.path_share * glass.absorption == pytest.approx(0.940, abs=3e-3)
    assert at_350.transmission == pytest.approx(
        glass.total * at_350.angle_share * at_350.path_share
    )


def test_a_glass_with_no_absorption_data_is_named():
    result = guide_through_condensers().light_delivered()
    assert any("No absorption data for B270 at 550 nm" in note for note in result.notes)
