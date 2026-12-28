"""Focal points and foci, and putting elements exactly on them (#77, #107)."""

import json

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import key_planes
from raycrafter.core.fields import source_plane_is_placeless
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import PlacedAperture
from tests.act508 import act508_bench, act508_model
from tests.source_kinds import SOURCE_KINDS


def relay(
    scan_f: float = 50.0, tube_f: float = 200.0, spacing: float | None = None
) -> OpticalModel:
    """Paraxial scan lens at z = 100 and tube lens behind it, by default 4f apart."""
    model = act508_model()
    model.delete_element(0)
    model.insert_element(model.make_paraxial_lens(scan_f, 100.0, 20.0))
    spacing = scan_f + tube_f if spacing is None else spacing
    model.insert_element(model.make_paraxial_lens(tube_f, 100.0 + spacing, 40.0))
    model.state.image_z = 100.0 + spacing + 300.0
    return model


def plane(planes, kind: str, element_index: int):
    (found,) = [
        each for each in planes if each.kind == kind and element_index in each.element_indices
    ]
    return found


# ------------------------------------------------------------------ focal points


def test_a_thin_lens_has_its_focal_points_a_focal_length_either_side():
    planes = key_planes.all_focal_planes(relay().state)
    front, rear = plane(planes, key_planes.FRONT_FOCAL, 1), plane(planes, key_planes.REAR_FOCAL, 1)
    assert (front.z_mm, rear.z_mm) == (150.0, 550.0)
    assert front.distance_mm == rear.distance_mm == 200.0
    assert rear.label == "F′ of Paraxial f=+200 mm"


def test_a_catalogue_lens_matches_its_known_back_focal_length():
    state = act508_model().state  # ACT508-200-A, back focal length 190.6 mm
    _front, rear = key_planes.focal_planes(state, (0,))
    assert rear.distance_mm == pytest.approx(190.6, abs=0.2)
    assert rear.z_mm == pytest.approx(state.elements[0].back_z + 190.6, abs=0.2)


def test_an_assembly_has_one_pair_of_focal_points_as_one_optic():
    model = act508_model()
    model.delete_element(0)
    model.insert_element(model.make_lens("AC254-100-A", 100.0))
    model.make_plossl(0)
    assert key_planes.lens_unit(model.state, 1) == (0, 1)
    front, rear = key_planes.all_focal_planes(model.state)
    assert rear.owner == "Plossl pair"
    # A parallel beam leaving the pair crosses the axis at F′, as traced.
    model.state.fields[0].diameter_mm = 0.5
    model.state.image_z = rear.z_mm
    assert model.trace_fast().spot.rms_radius < 1e-4
    assert front.distance_mm == pytest.approx(rear.distance_mm, rel=1e-6)  # it is symmetric


def test_a_diverging_lens_has_virtual_focal_points_and_an_afocal_assembly_none():
    model = relay(scan_f=-50.0, tube_f=200.0, spacing=150.0)
    _front, rear = key_planes.focal_planes(model.state, (0,))
    assert rear.z_mm == 50.0 and rear.distance_mm == -50.0
    model.make_assembly(0, 1)
    assert key_planes.all_focal_planes(model.state) == []


def test_an_aperture_has_no_focal_points():
    model = relay()
    index = model.insert_element(model.make_aperture(130.0, 5.0))
    assert key_planes.lens_unit(model.state, index) == ()
    assert len(key_planes.all_focal_planes(model.state)) == 4


# ------------------------------------------------------------------ foci


def test_the_foci_of_a_beam_through_a_relay_are_where_paraxial_optics_puts_them():
    model = relay()
    found = key_planes.foci(model.state)
    # Collimated in, focused by the scan lens at z = 150; the tube lens collimates again.
    assert [round(each.z_mm, 6) for each in found] == [150.0]
    assert found[0].label == "focus of Field 0"


def test_a_finite_object_is_imaged_where_the_lens_equation_says():
    model = relay(scan_f=50.0, tube_f=200.0, spacing=400.0)
    model.set_finite_object(True)
    model.state.source_gap_locked = False
    model.state.source_z = 25.0  # 75 mm in front: imaged 150 mm behind the scan lens
    first, second = key_planes.foci(model.state)
    assert first.z_mm == pytest.approx(250.0, abs=0.05)
    # 250 mm in front of the tube lens: imaged 1000 mm behind it, beyond the image plane.
    assert second.z_mm == pytest.approx(500.0 + 1000.0, rel=2e-3)


def test_a_nearly_collimated_beam_has_no_focus_to_speak_of():
    model = relay(spacing=252.0)
    model.state.elements[1].paraxial_focal_length_mm = 200.0
    assert [round(each.z_mm) for each in key_planes.foci(model.state)] == [150]


# ------------------------------------------------------------------ anchors and snapping


def test_a_lens_can_be_held_by_its_focal_points_and_an_aperture_by_itself():
    model = relay()
    assert [a.name for a in key_planes.anchors(model.state, 1)] == ["itself", "its F", "its F′"]
    assert [a.offset_mm for a in key_planes.anchors(model.state, 1)] == [0.0, -200.0, 200.0]
    thick = model.make_lens("AC254-100-A", 0.0)
    assert [a.name for a in key_planes.new_element_anchors(model.state, thick)] == [
        "its F",
        "its F′",
    ]
    iris = model.make_aperture(0.0)
    assert [a.name for a in key_planes.new_element_anchors(model.state, iris)] == ["itself"]


def test_the_planes_that_move_with_an_element_are_not_its_targets():
    model = relay()
    all_planes = key_planes.targets(model.state)
    assert len(all_planes) == 5
    for_tube = key_planes.targets(model.state, (1,))
    assert {each.label for each in for_tube} == {
        "F of Paraxial f=+50 mm",
        "F′ of Paraxial f=+50 mm",
        "focus of Field 0",  # in front of the tube lens, so it stays
    }
    for_scan = key_planes.targets(model.state, (0,))
    assert all(each.element_indices == (1,) for each in for_scan)


def test_snapping_takes_the_nearest_anchor_and_plane_within_reach():
    model = relay()
    objective = model.make_paraxial_lens(10.0, 0.0)
    own = key_planes.new_element_anchors(model.state, objective)
    planes = key_planes.targets(model.state)
    snapped_z, anchor, target = key_planes.snap(541.0, own, planes, 2.0)
    # Its F (10 mm in front) on the tube lens's F′ at 550: no, its F′; or itself at 550.
    assert snapped_z == pytest.approx(540.0)
    assert (anchor.name, target.label) == ("its F′", "F′ of Paraxial f=+200 mm")
    assert key_planes.snap(530.0, own, planes, 2.0) is None


# ------------------------------------------------------------------ moving exactly


def test_an_objective_is_put_with_its_rear_focal_plane_on_the_tube_focal_point():
    """What #107 asks for: the example of an objective behind a tube lens, backwards."""
    model = relay()
    index = model.insert_element(model.make_paraxial_lens(10.0, 700.0))
    model.state.image_z = 800.0
    target = plane(key_planes.targets(model.state, (index,)), key_planes.REAR_FOCAL, 1)
    front = next(a for a in key_planes.anchors(model.state, index) if a.name == "its F")
    model.move_to(index, target.z_mm - front.offset_mm)
    own_front = key_planes.focal_planes(model.state, (index,))[0]
    assert own_front.z_mm == pytest.approx(target.z_mm)


def test_an_aperture_moves_to_a_focus_inside_a_locked_gap():
    model = relay()
    model.set_gap_locked(0, True)
    index = model.insert_element(model.make_aperture(60.0, 4.0))
    focus = key_planes.foci(model.state)[0]
    order = model.move_to(index, focus.z_mm)
    new_index = order.index(index)
    iris = model.state.elements[new_index]
    assert isinstance(iris, PlacedAperture) and iris.z == pytest.approx(150.0)
    assert [lens.z for lens in model.state.lenses] == [100.0, 350.0]
    assert model.air_gaps()[0].locked and model.air_gaps()[1].locked


def test_a_move_past_a_lens_gets_there_and_one_with_no_room_changes_nothing():
    model = relay()
    model.move_to(0, 600.0)  # past the tube lens
    assert sorted(lens.z for lens in model.state.lenses)[-1] == pytest.approx(600.0)
    before = [element.z for element in model.state.elements]
    with pytest.raises(ValueError, match="no room"):
        model.move_to(0, model.state.image_z + 50.0)  # behind the image plane
    with pytest.raises(ValueError, match="no room"):
        model.move_to(0, -50.0)  # in front of the start of the axis
    assert [element.z for element in model.state.elements] == before
    assert np.all(np.diff(before) > 0)


def test_an_afocal_relay_has_no_f_number_and_raises_no_warning():
    assert relay().compute_f_number() is None


def test_scripts_and_agents_find_the_planes_and_move_onto_them():
    bench = act508_bench()
    front, rear = [each for each in bench.key_planes() if each.kind != key_planes.FOCUS]
    assert rear.label == "F′ of ACT508-200-A" and rear.element_indices == (0,)
    assert rear.distance_mm == pytest.approx(190.6, abs=0.2)
    assert bench.move_element_to(0, 60.0).front_z_mm == 60.0
    with pytest.raises(ValueError, match="no room"):
        bench.move_element_to(0, 5000.0)

    tools = DesignTools(relay())
    result = tools.get_key_planes()
    json.dumps(result, allow_nan=False)
    assert [each["name"] for each in result["anchors"][0]] == ["itself", "its F", "its F′"]
    assert tools.move_element_to(0, 80.0)["moved_element_index"] == 0


def test_a_lens_is_put_with_its_front_focal_point_on_the_object():
    """#260: the object plane is a plane to snap to."""
    kind = "object plane"
    model = relay()
    model.set_finite_object(True)
    model.set_source_gap_locked(False)
    model.set_source_z(20.0)
    state = model.state

    (source,) = [p for p in key_planes.targets(state, (0,)) if p.kind == key_planes.SOURCE]
    assert (source.z_mm, source.label) == (20.0, f"the {kind}")
    found = key_planes.snap(69.5, key_planes.anchors(state, 0), [source], 1.0)
    assert found is not None
    assert (found[0], found[1].name) == (pytest.approx(70.0), "its F")  # 20 + f of 50
    # The thin lens itself is not put into the object.
    assert key_planes.snap(20.5, key_planes.anchors(state, 0), [source], 1.0) is None


def test_the_source_plane_is_a_target_only_where_it_stays_put():
    model = relay()
    assert key_planes.source_planes(model.state) == []  # a plain beam: nothing to build on
    model.set_finite_object(True)
    model.set_source_gap_locked(False)
    model.set_source_gap(40.0)
    model.set_source_gap_locked(True)
    assert key_planes.source_planes(model.state, (0,)) == []  # it moves with the first lens
    (tied,) = key_planes.source_planes(model.state, (1,))
    assert tied.element_indices == (0,)

    model.delete_element(1)
    model.delete_element(0)
    (free,) = key_planes.source_planes(model.state)  # a lone object plane stays put
    assert free.element_indices == ()


# ------------------------------------------------------------------ beams at several angles (#286)


def angled_bench() -> OpticalModel:
    """An empty bench with beams at 0, 2 and 4 degrees."""
    model = OpticalModel(empty=True)
    model.add_field()
    model.add_field()
    for index, angle in enumerate([0.0, 2.0, 4.0]):
        model.set_field_value(index, "angle_deg", angle)
    return model


@pytest.mark.parametrize("paraxial", [True, False])
def test_a_lens_put_behind_beams_at_several_angles_leaves_the_source_plane_where_it_is(paraxial):
    """#286: the first lens carried the source plane onto itself, and the lock kept it there."""
    model = angled_bench()
    source_z = model.state.source_z
    lens = (
        model.make_paraxial_lens(100.0, 200.0)
        if paraxial
        else model.make_lens("ACT508-200-A", 200.0)
    )
    lens.z = model.free_front_z([lens], 200.0)
    model.insert_element(lens)

    assert model.state.source_z == source_z
    assert not model.state.source_gap_locked
    model.move_element(0, 250.0)  # and the two come apart again
    assert (model.state.source_z, model.state.elements[0].z) == (source_z, 250.0)


def test_a_lens_snaps_its_front_focal_point_onto_the_source_plane_of_angled_beams():
    model = angled_bench()
    state = model.state
    new_lens = model.make_paraxial_lens(50.0, 80.0)
    (source,) = [p for p in key_planes.targets(state) if p.kind == key_planes.SOURCE]
    assert (source.z_mm, source.label) == (state.source_z, "the source plane")

    found = key_planes.snap(
        state.source_z + 50.0 + 0.5,
        key_planes.new_element_anchors(state, new_lens),
        [source],
        1.0,
    )
    assert found is not None
    assert (found[0], found[1].name) == (pytest.approx(state.source_z + 50.0), "its F")


def test_the_source_plane_is_no_target_for_beams_at_one_angle_or_held_on_the_lens():
    model = angled_bench()
    model.set_field_value(1, "angle_deg", 0.0)
    model.set_field_value(2, "angle_deg", 0.0)
    assert key_planes.source_planes(model.state) == []  # one angle: no pivot to speak of

    model = relay()
    model.set_field_value(0, "angle_deg", 0.0)
    model.add_field()
    model.set_field_value(1, "angle_deg", 3.0)
    assert model.state.source_gap_locked and model.state.source_z == 100.0
    assert key_planes.source_planes(model.state, (1,)) == []  # held on the first lens, no gap


# ------------------------------------------------------------------ any source (#300)


@pytest.mark.parametrize("how", ["insert", "append"])
@pytest.mark.parametrize("source_kind", SOURCE_KINDS)
def test_a_first_lens_does_not_carry_a_source_that_has_a_place_of_its_own(source_kind, how):
    """#300 (as #265, #286): the lock on the source gap held only where the source plane means
    nothing, a collimated beam at one angle. Any other source stays where it is, the first lens
    goes where it is put (by a drop or by ``add_lens``), and the two drag apart."""
    model = OpticalModel(empty=True)
    SOURCE_KINDS[source_kind](model)
    source_z = model.state.source_z
    if how == "insert":
        lens = model.make_paraxial_lens(100.0, 200.0)
        lens.z = model.free_front_z([lens], 200.0)
        model.insert_element(lens)
        assert lens.z == pytest.approx(200.0)
    else:
        lens = model.add_lens("ACT508-200-A")
        assert lens.z >= source_z

    placeless = source_plane_is_placeless(model.state)
    expected_source_z = lens.z if placeless else source_z  # a placeless plane goes to the lens
    assert model.state.source_gap_locked == placeless
    assert model.state.source_z == expected_source_z
    dragged_z = lens.z + 40.0
    model.move_element(0, dragged_z)
    assert model.state.elements[0].z == pytest.approx(dragged_z)
    assert model.state.source_z == (dragged_z if placeless else source_z)


def test_only_collimated_beams_at_one_angle_have_a_placeless_source_plane():
    placeless = set()
    for name, make in SOURCE_KINDS.items():
        model = OpticalModel(empty=True)
        make(model)
        if source_plane_is_placeless(model.state):
            placeless.add(name)
    assert placeless == {"collimated beam", "tilted collimated beam", "Gaussian beam"}


def test_the_point_diverging_beams_come_from_is_a_target_where_it_stays_put():
    model = OpticalModel(empty=True)
    model.set_field_value(0, "vergence_dioptres", -5.0)  # a point 200 mm in front of SP
    state = model.state
    (point,) = key_planes.source_planes(state)
    assert (point.z_mm, point.label) == (state.source_z - 200.0, "the point source")
    new_lens = model.make_paraxial_lens(300.0, 80.0)
    found = key_planes.snap(
        state.source_z + 100.5, key_planes.new_element_anchors(state, new_lens), [point], 1.0
    )
    assert found is not None
    assert (found[0], found[1].name) == (pytest.approx(state.source_z + 100.0), "its F")

    # Locked to the first lens, the point moves with it: not a target for that lens.
    lens = model.make_paraxial_lens(300.0, 150.0)
    model.insert_element(lens)
    model.set_source_gap_locked(True)
    assert key_planes.source_planes(model.state, (0,)) == []
    assert key_planes.source_planes(model.state, (1,))[0].element_indices == (0,)

    # Beams that do not all diverge alike, or that converge, have no point.
    model.set_field_value(0, "vergence_dioptres", 5.0)
    assert key_planes.source_planes(model.state) == []


def test_move_to_puts_a_lens_with_its_f_on_the_point_source():
    model = OpticalModel(empty=True)
    model.set_field_value(0, "vergence_dioptres", -5.0)
    source_z = model.state.source_z
    lens = model.make_paraxial_lens(300.0, 250.0)
    lens.z = model.free_front_z([lens], 250.0)
    model.insert_element(lens)
    (point,) = key_planes.source_planes(model.state, (0,))
    anchor = next(a for a in key_planes.anchors(model.state, 0) if a.name == "its F")
    model.move_to(0, point.z_mm - anchor.offset_mm)
    assert model.state.elements[0].z == pytest.approx(source_z + 100.0)
    assert model.state.source_z == source_z


# ------------------------------------------------------------- telescopes (#459)


def telescope_planes(kind: str, **inputs) -> list[tuple[str, str, float]]:
    """(owner, kind, distance) of every focal point of an empty bench with this telescope."""
    model = OpticalModel(empty=True)
    model.add_instrument(kind, inputs)
    return [
        (plane.owner, plane.kind, plane.distance_mm)
        for plane in key_planes.all_focal_planes(model.state)
    ]


@pytest.mark.parametrize("wavelength_nm", [486.1, 587.5618, 656.3])
def test_a_refractor_s_eyepiece_has_its_own_focal_points_not_the_afocal_whole_s(wavelength_nm):
    """The objective and the eyepiece are afocal together at the d line only: at other
    wavelengths they had F kilometres in front and F' metres behind (#459)."""
    model = OpticalModel(empty=True)
    model.add_instrument(
        "refractor",
        {"eyepiece": "plossl", "eyepiece_focal_length_mm": 15.0, "eyepiece_view": "eye"},
    )
    for light in model.state.fields:
        light.wavelength_nm = wavelength_nm
    planes = key_planes.all_focal_planes(model.state)
    owners = {plane.owner for plane in planes}
    assert owners == {"Refractor telescope", "15 mm Plössl eyepiece", "Eye"}
    assert all(abs(plane.distance_mm) < 1100.0 for plane in planes)
    [prime_focus] = [
        p for p in planes if p.owner == "Refractor telescope" and p.kind == "rear focal point"
    ]
    [eyepiece_front] = [
        p for p in planes if p.owner == "15 mm Plössl eyepiece" and p.kind == "front focal point"
    ]
    # The eyepiece's front focal point is on the objective's focus (at the d line exactly).
    assert prime_focus.z_mm == pytest.approx(eyepiece_front.z_mm, abs=2.0)


def test_a_telescope_with_mirrors_gives_its_corrector_no_focal_points():
    """The SCT's Schmidt plate alone would have them about 100 m away."""
    assert telescope_planes("sct") == []
    planes = telescope_planes("sct", eyepiece="plossl", eyepiece_focal_length_mm=15.0)
    assert {owner for owner, _kind, _distance in planes} == {"15 mm Plössl eyepiece"}


def test_a_nearly_afocal_assembly_has_no_focal_points():
    model = act508_model()
    model.add_lens("AC254-050-A")
    lenses = [element for element in model.state.elements]
    assert not key_planes.is_nearly_afocal(lenses, 120.0, 587.6, "air")
    assert key_planes.is_nearly_afocal(lenses, 3.0e5, 587.6, "air")  # over 1000 x 50 mm
    assert not key_planes.is_nearly_afocal(lenses[:1], 3.0e5, 587.6, "air")  # one lens: real


# ------------------------------------------------------------------ scanners (#483)


def scanner_relay(part_number: str = "GVS002") -> OpticalModel:
    """The relay's scan lens alone at z = 100 (f = 50 mm), with a catalogue scanner inserted at
    z = 20, in front of it."""
    model = relay()
    model.delete_element(1)
    model.insert_scanner(part_number, 20.0)
    return model


def scanner_targets(state) -> list:
    return [each for each in key_planes.targets(state) if each.kind == key_planes.SCANNER]


def test_a_pair_offers_both_mirrors_and_their_midpoint_to_focal_points():
    state = scanner_relay().state
    fast, slow = (state.elements[index] for index in (0, 1))
    targets = scanner_targets(state)
    assert [each.label for each in targets] == [
        "the GVS002 fast",
        "the GVS002 slow",
        "the midpoint of GVS002",
    ]
    assert [each.z_mm for each in targets] == pytest.approx(
        [fast.z, slow.z, 0.5 * (fast.z + slow.z)]
    )


def test_a_single_scanner_offers_itself():
    state = scanner_relay("QS7X-AG").state
    (target,) = scanner_targets(state)
    assert target.label == "the QS7X-AG"
    assert target.z_mm == state.elements[0].z


def test_a_lens_snaps_its_front_focal_point_onto_a_scanner_or_a_pairs_midpoint():
    model = scanner_relay()
    state = model.state
    lens_index = 2
    own = key_planes.anchors(state, lens_index)
    planes = key_planes.targets(state, key_planes.moving_with(state, lens_index))
    midpoint = 0.5 * (state.elements[0].z + state.elements[1].z)
    # The lens's F is 50 mm in front of it: dragged near midpoint + 50, it snaps there.
    snapped_z, anchor, target = key_planes.snap(midpoint + 50.4, own, planes, 1.0)
    assert snapped_z == pytest.approx(midpoint + 50.0)
    assert (anchor.name, target.label) == ("its F", "the midpoint of GVS002")
    key_planes.move_to(state, lens_index, snapped_z)
    focal_point = key_planes.focal_planes(state, (lens_index,))[0]
    assert focal_point.z_mm == pytest.approx(midpoint)


def test_only_a_focal_point_goes_on_a_scanner_and_a_pairs_own_planes_move_with_it():
    state = scanner_relay().state
    iris = OpticalModel().make_aperture(0.0)
    iris_anchors = key_planes.new_element_anchors(state, iris)
    assert not any(
        key_planes.takes(each, anchor) for each in scanner_targets(state) for anchor in iris_anchors
    )
    # Dragging the pair (a locked block) leaves its own planes out.
    moving = key_planes.moving_with(state, 0)
    assert set(moving) >= {0, 1}
    assert not [
        each for each in key_planes.targets(state, moving) if each.kind == key_planes.SCANNER
    ]


def test_a_dragged_pair_puts_its_midpoint_or_partner_on_a_lens_focal_point():
    state = scanner_relay().state
    fast, slow = state.elements[0], state.elements[1]
    gap_mm = slow.z - fast.z
    anchors = {each.name: each.offset_mm for each in key_planes.anchors(state, 0)}
    assert anchors == pytest.approx(
        {"itself": 0.0, "its partner": gap_mm, "its pair's midpoint": 0.5 * gap_mm}
    )
    from_slow = {each.name: each.offset_mm for each in key_planes.anchors(state, 1)}
    assert from_slow["its pair's midpoint"] == pytest.approx(-0.5 * gap_mm)
    # Put the pair's midpoint on the scan lens's F (50 mm in front of it at z = 100).
    planes = key_planes.targets(state, key_planes.moving_with(state, 0))
    snapped_z, anchor, target = key_planes.snap(
        50.0 - 0.5 * gap_mm + 0.3, key_planes.anchors(state, 0), planes, 1.0
    )
    assert (anchor.name, target.label) == ("its pair's midpoint", "F of Paraxial f=+50 mm")
    assert snapped_z + 0.5 * gap_mm == pytest.approx(50.0)


# ------------------------------------------------- off-axis parabolas (#495): a relay by hand

OAP_PART = "MPD249-P01"  # 90 degrees, RFL 101.6 mm
OAP_RFL_MM = 101.6


def test_an_off_axis_parabola_has_its_focal_points_one_rfl_either_side():
    """Paraxially about the path an OAP is a thin lens of focal length RFL, whichever way round
    it is used: its parent focus is F when it collimates, F′ when it focuses."""
    for collimates in (False, True):
        model = OpticalModel(empty=True)
        model.insert_element(model.make_mirror(200.0, OAP_PART, collimates=collimates))
        planes = key_planes.all_focal_planes(model.state)
        front, rear = (
            plane(planes, key_planes.FRONT_FOCAL, 0),
            plane(planes, key_planes.REAR_FOCAL, 0),
        )
        assert (front.z_mm, rear.z_mm) == pytest.approx((200.0 - OAP_RFL_MM, 200.0 + OAP_RFL_MM))
        assert front.distance_mm == rear.distance_mm == pytest.approx(OAP_RFL_MM)
        assert rear.label == "F′ of Thorlabs MPD249-P01"
        anchors = {each.name: each.offset_mm for each in key_planes.anchors(model.state, 0)}
        assert anchors == pytest.approx({"itself": 0.0, "its F": -OAP_RFL_MM, "its F′": OAP_RFL_MM})


def test_a_parabolic_scan_engine_is_laid_out_by_snapping_alone():
    """Scanner, OAP, OAP, scanner, each dropped a little off and snapped: OAP 1's F onto the
    first scanner, OAP 2's F onto OAP 1's F′, the second scanner onto OAP 2's F′. That is the
    PSE's 1, 2, 2, 1 RFL layout (``test_hand_built_oap_relays``). The beam's traced focus
    behind OAP 1 is offered too, 0.12 mm in front of its F′ (the OAP's aberrations, used the
    reversed way round): the one nearer the pointer is taken."""
    model = OpticalModel(empty=True)
    model.insert_scanner("QS7X-AG", 60.0, rotation_deg=0.0)
    state = model.state

    def drop(new_element, near_z: float, anchor_name: str, plane_label: str) -> float:
        own = key_planes.new_element_anchors(state, new_element)
        snapped_z, anchor, target = key_planes.snap(near_z, own, key_planes.targets(state), 2.0)
        assert (anchor.name, target.label) == (anchor_name, plane_label)
        return snapped_z

    first_z = drop(
        model.make_mirror(0.0, OAP_PART, collimates=True),
        60.0 + OAP_RFL_MM + 1.3,
        "its F",
        "the QS7X-AG",
    )
    assert first_z == pytest.approx(60.0 + OAP_RFL_MM)
    model.insert_element(model.make_mirror(first_z, OAP_PART, collimates=True))
    second_z = drop(
        model.make_mirror(0.0, OAP_PART, turn_deg=270.0),
        60.0 + 3.0 * OAP_RFL_MM + 0.5,
        "its F",
        "F′ of Thorlabs MPD249-P01",
    )
    assert second_z == pytest.approx(60.0 + 3.0 * OAP_RFL_MM)
    model.insert_element(model.make_mirror(second_z, OAP_PART, turn_deg=270.0))
    iris = model.make_aperture(0.0)  # anything put by itself: a scanner's anchor is itself
    last_z = drop(iris, 60.0 + 4.0 * OAP_RFL_MM + 0.8, "itself", "F′ of Thorlabs MPD249-P01")
    assert last_z == pytest.approx(60.0 + 4.0 * OAP_RFL_MM)


def test_the_focal_points_of_the_same_lens_are_worked_out_once(monkeypatch):
    """The side view asks for those of the lens selected at every redraw, wherever it is."""
    model = act508_model()
    builds = []
    original = key_planes.build_optic
    monkeypatch.setattr(key_planes, "build_optic", lambda s: builds.append(1) or original(s))
    key_planes._known_foci.clear()
    planes = key_planes.own_focal_planes(model.state, 0)
    assert planes and key_planes.own_focal_planes(model.state, 0) == planes
    assert len(builds) == 1
    model.state.elements[0].surfaces[0].radius *= 1.1  # another lens: worked out afresh
    changed = key_planes.own_focal_planes(model.state, 0)
    assert len(builds) == 2
    assert changed[0].distance_mm != planes[0].distance_mm
