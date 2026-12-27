"""Detectors chosen by name (#593): the packaged list, the housing that clips their light (against
counts and shares worked out here), the rules for their sizes, and their files, scripts and
drawings."""

import copy
import json
import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core.beam_profile import set_beam_profile
from raycrafter.core.collection import DETECTOR_HOUSING, compute_collection
from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.detector import changed_detector, set_detector
from raycrafter.core.detector_parts import (
    clears_housing,
    detector_parts,
    elements_in_housing,
    housing_lines,
    housing_warnings,
    short_housing_warning,
)
from raycrafter.core.folded_drawing import folded_drawing
from raycrafter.core.footprint_diagram import IMAGE_PLANE_LABEL, FootprintSurface
from raycrafter.core.image_surface import set_image_radius
from raycrafter.core.light_guide import set_light_guide
from raycrafter.core.model import OpticalModel
from raycrafter.core.phantom_footprint import phantom_on_surface
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.scattered_collection import DETECTOR, IMAGE_PLANE, compute_scattered_collection
from raycrafter.core.scene import build_scene
from raycrafter.core.state import (
    Detector,
    DetectorShape,
    MirrorShape,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    PlacedMirror,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.zmx_left_out import left_out_of_zmx
from tests.act508 import act508_model
from tests.test_unit.test_phantom_footprint import IN_AIR, POINT, SAMPLING

FOCAL_LENGTH_MM = 50.0
PMT, PDA = "PMT5101/M", "PDA45"
# Typed in again, not read from the list: each opening's edge as (mm in front of the active area,
# radius in mm).
EDGES_MM = {
    PMT: [(8.64, 12.8), (5.72, 12.8), (4.83, 6.985), (3.0, 4.4), (1.5, 4.4)],
    PDA: [(3.36, 7.125), (3.0, 5.0), (2.7, 5.0), (2.2, 4.95), (2.11, 4.95)],
}
# The steepest slope that a ray to the middle of the active area can have
STEEPEST = {PMT: 6.985 / 4.83, PDA: 5.0 / 3.0}


def wide_relay(part_number: str | None = None, defocus_mm: float = 0.0) -> OpticalState:
    """Two ideal lenses 2 f apart, wide enough for any cone here: each object point is imaged
    with magnification -1 and every ray keeps its slope (reversed). ``defocus_mm``: how far the
    image plane is behind the image."""
    f = FOCAL_LENGTH_MM
    lenses = [make_paraxial_lens(f, z=z, diameter_mm=600.0) for z in (f, 3 * f)]
    state = OpticalState(elements=lenses, source_z=0.0, image_z=4 * f + defocus_mm)
    state.fields = [ObjectPoint(numerical_aperture=0.3)]
    if part_number is not None:
        set_detector(state, part_number=part_number)
    return state


def counted_share(part_number, na, offset_mm, defocus_mm) -> float:
    """The share of an evenly filled cone that lands on the detector, counted with numpy: it
    comes to a focus ``offset_mm`` up and ``defocus_mm`` in front of the active area, and leans
    by offset / f, as the point's light is sent to the first lens's centre."""
    random = np.random.default_rng(3)
    radius = math.tan(math.asin(na)) * np.sqrt(random.random(400_000))
    angle = 2 * np.pi * random.random(radius.size)
    slope_x = radius * np.cos(angle)
    slope_y = radius * np.sin(angle) - offset_mm / FOCAL_LENGTH_MM
    x, y = defocus_mm * slope_x, offset_mm + defocus_mm * slope_y
    on = np.hypot(x, y) <= 2.5 if part_number == PMT else np.maximum(abs(x), abs(y)) <= 1.5
    for in_front_mm, edge_mm in EDGES_MM[part_number]:
        on &= np.hypot(x - in_front_mm * slope_x, y - in_front_mm * slope_y) <= edge_mm
    return float(on.mean())


# ---------------------------------------------------------------- the list


def test_every_number_in_the_list_has_a_source_and_derived_ones_say_so():
    parts = detector_parts()
    assert list(parts) == [PMT, PDA]
    for part in parts.values():
        assert part.sizes_mm and part.openings and part.notes
        assert {"active area", "openings and front", "depth of the active area"} <= set(
            part.sources
        )
        depths = [depth for hole in part.openings for depth in (hole.from_mm, hole.to_mm)]
        assert depths == sorted(depths) and depths[-1] <= part.active_depth_mm
        is_derived = "DERIVED" in part.sources["depth of the active area"]
        assert is_derived is not part.active_depth_is_known
    assert parts[PMT].shape == DetectorShape.ROUND and parts[PMT].diameter_mm == 5.0
    assert parts[PDA].sizes_mm == {"width_mm": 3.0, "height_mm": 3.0}


# ---------------------------------------------------------------- the light


@pytest.mark.parametrize("part_number", [PMT, PDA])
@pytest.mark.parametrize(
    "na, offset_mm, defocus_mm",
    [(0.3, 0.0, 8.0), (0.3, 2.0, -3.0), (0.6, 0.0, 3.0), (0.6, 1.0, -3.0), (0.6, 3.0, 3.0),
     (0.9, 0.0, 0.0), (0.9, 1.0, 0.0), (0.9, 3.0, -3.0)],
)  # fmt: skip
def test_the_light_on_it_is_that_counted_apart(part_number, na, offset_mm, defocus_mm):
    model = OpticalModel()
    model.state = wide_relay(part_number, defocus_mm)
    model.state.fields = [ObjectPoint(numerical_aperture=na, height_y_mm=-offset_mm)]
    expected = counted_share(part_number, na, offset_mm, defocus_mm)
    assert model.compute_detector()[0].fraction == pytest.approx(expected, abs=0.007)


@pytest.mark.parametrize("part_number, rim_mm", [(PMT, 2.5), (PDA, 1.5 * math.sqrt(2))])
def test_the_edge_of_the_active_area_is_clipped_from_the_angle_its_openings_give(
    part_number, rim_mm
):
    """The slope at which a ray to the edge (or corner), from its own side, meets an opening."""
    state = wide_relay(part_number)
    steepest = min((radius - rim_mm) / in_front for in_front, radius in EDGES_MM[part_number])
    along = 1.0 if part_number == PMT else math.sqrt(0.5)  # towards the corner of a square

    def gets_in(slope: float) -> bool:
        x, y = np.array([rim_mm * (1 - along**2) ** 0.5]), np.array([rim_mm * along])
        direction = np.array([-slope * x / rim_mm, -slope * y / rim_mm, [1.0]])
        return bool(clears_housing(state, x, y, direction / math.hypot(1.0, slope))[0])

    assert gets_in(0.999 * steepest) and not gets_in(1.001 * steepest)


def test_the_photocathode_is_clipped_from_the_makers_acceptance_angle():
    """Thorlabs' drawing of the PMT5101/M: 64.7 degrees in full, from each edge of the
    photocathode. Within half of it every point of the photocathode takes light."""
    part = detector_parts()[PMT]
    assert part.acceptance_angle_deg == 64.7
    state = wide_relay(PMT)
    around = np.linspace(0.0, 2.0 * np.pi, 361)

    def reach(angle_deg: float) -> np.ndarray:
        """Which rays to the photocathode's top edge, from all round at one angle, get in."""
        sine, cosine = math.sin(math.radians(angle_deg)), math.cos(math.radians(angle_deg))
        directions = np.array(
            [sine * np.cos(around), sine * np.sin(around), np.full(around.size, cosine)]
        )
        return clears_housing(state, np.zeros(around.size), np.full(around.size, 2.5), directions)

    assert reach(32.3).all()
    assert not reach(32.4).all() and reach(32.4).mean() > 0.9  # only the light from its own side


@pytest.mark.parametrize("na, lost", [(0.59, 0.0024), (0.7, 0.0326), (0.9, 0.2427)])
def test_what_an_evenly_lit_photocathode_loses(na, lost):
    """A guide as wide as the photocathode, imaged onto it at magnification -1: its light fills
    the photocathode and the cone evenly. ``lost`` was counted apart with numpy (4e6 rays)."""
    state = wide_relay(PMT)
    set_light_guide(state, diameter_mm=4.999, numerical_aperture=na)
    set_beam_profile(state, "uniform")
    result = compute_collection(state)
    assert result.wavelengths[0].losses.get(DETECTOR_HOUSING, 0.0) == pytest.approx(lost, abs=0.003)


@pytest.mark.parametrize("part_number", [PMT, PDA])
def test_light_delivered_loses_what_the_housing_stops(part_number):
    """A small guide of NA 0.9 and even radiance fills sin(theta)^2 evenly: the share within the
    steepest slope t that gets in is (sin(atan t) / 0.9)^2."""
    state = wide_relay()
    set_light_guide(state, diameter_mm=0.01, numerical_aperture=0.9)
    set_beam_profile(state, "uniform")
    set_detector(state, diameter_mm=5.0)
    assert compute_collection(state).delivered == pytest.approx(1.0)
    set_detector(state, part_number=part_number)
    result = compute_collection(state)
    expected = (math.sin(math.atan(STEEPEST[part_number])) / 0.9) ** 2
    assert result.delivered == pytest.approx(expected, abs=0.005)
    assert result.wavelengths[0].losses[DETECTOR_HOUSING] == pytest.approx(1 - expected, abs=0.005)


@pytest.mark.parametrize("part_number", [PMT, PDA])
def test_a_phantoms_photons_that_meet_the_housing_are_not_delivered(part_number):
    """From a point in air, isotropic: the share of 4 pi within the steepest slope that gets in."""
    state = wide_relay(part_number)
    image = FootprintSurface(IMAGE_PLANE_LABEL, None, 0)
    result = phantom_on_surface(state, IN_AIR, POINT, image, **SAMPLING)
    expected = 0.5 * (1 - math.cos(math.atan(STEEPEST[part_number])))
    assert result.fraction_delivered == pytest.approx(expected, rel=0.03)
    collected = compute_scattered_collection(state, IN_AIR, POINT, **SAMPLING).depths[0]
    assert collected.place(DETECTOR).fraction_of_emitted == pytest.approx(result.fraction_delivered)
    # What the housing stops never reaches the image plane, in the count as in the picture
    at_image = collected.place(IMAGE_PLANE).fraction_of_emitted
    assert at_image == pytest.approx(result.fraction_inside) and at_image < 0.45
    notes = compute_scattered_collection(state, IN_AIR, POINT, **SAMPLING).notes
    assert any(f"The housing of the {part_number} stops" in note for note in notes)


def test_on_a_curved_image_a_ray_is_followed_back_from_where_it_lands():
    state = wide_relay(PMT)
    height = 2.0

    def gets_in(slope: float) -> bool:
        direction = np.array([[0.0], [-slope], [1.0]]) / math.hypot(1.0, slope)
        return bool(clears_housing(state, np.zeros(1), np.array([height]), direction)[0])

    # The window's front edge, 4.4 mm from the axis, is 3 mm in front of the image plane
    assert gets_in(0.75) and not gets_in(1.0)
    set_image_radius(state, 2.5)  # the surface at that height is 1 mm further from it
    assert not gets_in(0.75)
    set_image_radius(state, -2.5)  # and now 1 mm nearer
    assert gets_in(1.0)


def with_apertures_for_the_housing(state: OpticalState) -> OpticalState:
    """The same bench with a custom detector, and an aperture on the bench at each edge of the
    housing's openings: the light is then clipped where it goes past, not followed back."""
    twin = copy.deepcopy(state)
    part_number = twin.detector.part_number
    set_detector(twin, part_number="custom")
    for in_front_mm, radius_mm in EDGES_MM[part_number]:
        twin.elements.append(
            PlacedAperture(
                z=twin.image_z - in_front_mm,
                diameter_mm=2 * radius_mm,
                medium_after=twin.elements[-1].medium_after,
            )
        )
    return twin


def _as_it_is(state):
    pass


def _water(state):
    state.elements[-1].medium_after = "Water"
    state.image_z += 0.33 * FOCAL_LENGTH_MM  # where the thin lens's image is then


def _curved(state):
    set_image_radius(state, 60.0)


def _fold_mirror(state):
    z = state.elements[-1].z + 20.0
    state.elements.append(
        PlacedMirror(z=z, incidence_deg=20.0, shape=MirrorShape.ROUND, diameter_mm=300.0)
    )


@pytest.mark.parametrize("part_number", [PMT, PDA])
@pytest.mark.parametrize("change", [_as_it_is, _water, _curved, _fold_mirror])
def test_a_housing_clips_as_apertures_on_the_bench_do(part_number, change):
    model, twin, bare = OpticalModel(), OpticalModel(), OpticalModel()
    model.state = wide_relay(part_number, defocus_mm=1.0)
    model.state.fields = [
        ObjectPoint(numerical_aperture=0.9, height_y_mm=height) for height in (0.0, 1.8)
    ]
    change(model.state)
    assert housing_warnings(model.state) == []
    twin.state = with_apertures_for_the_housing(model.state)
    bare.state = copy.deepcopy(model.state)
    bare.set_detector(part_number="custom")

    fractions = np.array([each.fraction for each in model.compute_detector()])
    expected = [each.fraction for each in twin.compute_detector()]
    assert fractions == pytest.approx(expected, abs=1e-9)
    without = np.array([each.fraction for each in bare.compute_detector()])
    assert (fractions < without - 0.01).any()  # the bench does put the housing to work
    delivered = compute_collection(model.state).delivered
    assert delivered == pytest.approx(compute_collection(twin.state).delivered, abs=1e-9)
    assert delivered < compute_collection(bare.state).delivered - 0.01


@pytest.mark.parametrize("part_number", [PMT, PDA])
def test_the_housing_clips_light_sent_back_through_the_lens_as_light_going_on(part_number):
    """The relay with one lens and a mirror half way: the same light at the detector."""
    straight = OpticalModel()
    straight.state = wide_relay(part_number)
    straight.state.fields = [ObjectPoint(numerical_aperture=0.9, height_y_mm=1.0)]
    back = OpticalModel()
    back.state = copy.deepcopy(straight.state)
    back.state.elements[1] = PlacedMirror(
        z=2 * FOCAL_LENGTH_MM, incidence_deg=0.0, shape=MirrorShape.ROUND, diameter_mm=600.0
    )
    back.send_light_back(1)
    back.state.image_z = 4 * FOCAL_LENGTH_MM
    assert len(back.state.elements) == 3
    (there,), (returned,) = straight.compute_detector(), back.compute_detector()
    assert returned.fraction == pytest.approx(there.fraction, abs=1e-6)
    assert returned.fraction < 0.9


def test_without_a_named_detector_nothing_is_clipped():
    state = wide_relay()
    steep = np.array([[0.999], [0.0], [math.sqrt(1 - 0.999**2)]])
    assert clears_housing(state, np.zeros(1), np.zeros(1), steep).all()
    set_detector(state, diameter_mm=5.0)
    assert clears_housing(state, np.zeros(1), np.zeros(1), steep).all()
    assert housing_lines(state) == [] and housing_warnings(state) == []


# ---------------------------------------------------------------- the rules


def test_a_named_one_sets_the_shape_and_size_and_keeps_the_acceptance():
    detector = changed_detector(Detector(acceptance_na=0.5), part_number="pda45")
    assert detector.part_number == PDA and detector.shape == DetectorShape.RECTANGLE
    assert (detector.width_mm, detector.height_mm) == (3.0, 3.0)
    assert detector.acceptance_na == 0.5
    assert detector.size_text == "PDA45, 3 × 3 mm, NA 0.5"
    assert changed_detector(detector, acceptance_na=0.0).part_number == PDA


def test_its_size_is_fixed_until_it_is_made_custom():
    detector = changed_detector(Detector(), part_number=PMT)
    for change in ({"diameter_mm": 8.0}, {"shape": "rectangle"}, {"width_mm": 2.0}):
        with pytest.raises(ValueError, match="fixed"):
            changed_detector(detector, **change)
    free = changed_detector(detector, part_number="custom")
    assert free.part_number is None and free.diameter_mm == 5.0
    assert changed_detector(detector, part_number="custom", diameter_mm=8.0).diameter_mm == 8.0


def test_an_unknown_name_is_refused_with_the_known_ones():
    with pytest.raises(ValueError, match="PMT5101/M, PDA45"):
        changed_detector(Detector(), part_number="PMT9999")


def _warning_with_lens_in(part_number: str) -> str:
    state = wide_relay(part_number)
    state.elements.append(make_paraxial_lens(100.0, z=state.image_z - 1.0, diameter_mm=5.0))
    return housing_warnings(state)[0]


def test_an_opening_is_left_out_only_in_front_of_glass_which_is_warned_about():
    """An aperture or a flat mirror in the housing leaves the light straight, so every opening
    still counts; an open aperture there has no warning to say otherwise."""
    state = wide_relay(PMT)
    steep = np.array([[0.0], [-math.sin(1.2)], [math.cos(1.2)]])
    at_axis = (np.zeros(1), np.zeros(1), steep)
    assert not clears_housing(state, *at_axis)[0]
    state.elements.append(PlacedAperture(z=state.image_z - 0.2))
    assert housing_warnings(state) == [] and not clears_housing(state, *at_axis)[0]
    state.elements[-1] = make_paraxial_lens(100.0, z=state.image_z - 0.2, diameter_mm=5.0)
    assert clears_housing(state, *at_axis)[0]
    (warning,) = housing_warnings(state)
    assert warning.endswith("The openings in front of its back stop no light here")
    state.elements[-1] = PlacedAperture(z=state.image_z - 0.2, diameter_mm=8.0)
    (warning,) = housing_warnings(
        state
    )  # it may not fit, but the light behind the lens is straight
    assert warning.endswith("check that it fits") and not clears_housing(state, *at_axis)[0]


def test_an_element_inside_the_housing_is_warned_about():
    state = wide_relay(PMT)
    assert elements_in_housing(state) == [] and short_housing_warning([]) == ""
    state.elements.append(make_paraxial_lens(100.0, z=state.image_z - 5.0, diameter_mm=20.0))
    assert elements_in_housing(state) == [2]
    (warning,) = housing_warnings(state)
    assert "3.6 mm inside the housing of the PMT5101/M" in warning
    assert "is taken to be 8.6 mm in front" in warning  # derived, not stated
    assert short_housing_warning([2]) == "Element 2 is inside the detector's housing"
    assert "is 3.4 mm in front" in _warning_with_lens_in(PDA)
    state.elements[2] = PlacedAperture(z=state.image_z - 5.0)  # open: nothing is there
    assert elements_in_housing(state) == []


def test_the_rim_of_a_lens_hollow_at_the_back_counts():
    model = act508_model()
    model.add_lens("LC1715")  # plano-concave
    if not model.state.elements[1].surfaces_in_use()[-1].radius < 1e6:
        model.flip_lens(1)
    model.set_detector(part_number=PMT)
    vertex_z = model.state.elements[1].back_z
    model.state.image_z = vertex_z + detector_parts()[PMT].active_depth_mm + 0.05
    assert elements_in_housing(model.state) == [1]  # the vertex is clear of it, the rim is not
    model.flip_lens(1)  # flat at the back
    model.state.image_z = (
        model.state.elements[1].back_z + detector_parts()[PMT].active_depth_mm + 0.05
    )
    assert elements_in_housing(model.state) == []


# ---------------------------------------------------------------- files, scripts, reports


def test_a_project_keeps_the_name_and_writes_none_for_a_custom_one():
    state = wide_relay(PDA)
    data = json.loads(json.dumps(project_to_dict(state)))
    assert data["detector"]["part_number"] == PDA
    assert project_from_dict(data).detector == state.detector
    assert state_from_dict(json.loads(json.dumps(state_to_dict(state)))).detector == state.detector
    set_detector(state, part_number="custom")
    data = json.loads(json.dumps(project_to_dict(state)))
    assert "part_number" not in data["detector"]  # so the last release opens it
    assert project_from_dict(data).detector == state.detector


def test_a_file_with_a_detector_not_in_the_list_is_refused():
    data = project_to_dict(wide_relay(PDA))
    data["detector"]["part_number"] = "PMT9999"
    with pytest.raises(ProjectFileError, match="PMT9999"):
        project_from_dict(data)


def test_a_kept_design_has_its_own_named_detector(tmp_path):
    model = OpticalModel()
    model.set_detector(part_number=PMT)
    model.add_named_design("with the PMT")
    model.set_detector(part_number=PDA)
    model.add_named_design("with the PDA")
    model.save_project(tmp_path / "two.raycrafter")
    opened = OpticalModel()
    opened.load_project(tmp_path / "two.raycrafter")
    kept = [each.state.detector.part_number for each in opened.named_designs]
    assert kept == [PMT, PDA] and opened.state.detector.part_number == PDA


def test_a_script_and_an_agent_choose_one():
    bench = Bench()
    assert [each["part_number"] for each in bench.list_detectors()] == [PMT, PDA]
    info = bench.set_detector(part_number=PMT)
    assert (info.part_number, info.diameter_mm, info.housing_front_mm) == (PMT, 5.0, 8.64)
    assert bench.detector == info and info.housing_front_is_known is False
    assert bench.list_detectors()[0]["acceptance_angle_deg"] == 64.7
    with pytest.raises(ValueError, match="fixed"):
        bench.set_detector(diameter_mm=3.0)
    info = bench.set_detector(part_number="custom")
    assert info.part_number is None and info.housing_front_mm is None


def test_the_summary_warns_and_zmx_names_what_it_leaves_out():
    model = act508_model()
    model.set_detector(part_number=PDA)
    assert "the detector (PDA45) and its housing" in left_out_of_zmx(model.state)
    model.state.image_z = model.state.elements[0].back_z + 1.0
    assert any(
        "inside the housing" in text for text in compute_design_summary(model.state).warnings
    )


def test_the_drawings_show_the_housing():
    model = act508_model()
    names = [each.name for each in build_scene(model.state).objects]
    assert "detector housing" not in names
    model.set_detector(part_number=PMT)
    above, below = housing_lines(model.state)
    assert above[0][0] == pytest.approx(model.state.image_z - 8.64)  # begins at the front
    assert above[0][-1] == pytest.approx(model.state.image_z)
    assert np.allclose(above[1], -below[1]) and above[1].min() == pytest.approx(4.4)
    assert "detector housing" in [each.name for each in build_scene(model.state).objects]
    assert len(folded_drawing(model.state, []).housing) == 2
