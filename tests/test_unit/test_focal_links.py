"""Planes on lenses' focal points: the gap notes, noticing an edit that moves one off, and
putting it back."""

import pytest

from raycrafter.api import Bench
from raycrafter.core import OpticalModel, focusing, key_planes
from raycrafter.core.examples import parabolic_scan_engine_catalogue
from raycrafter.core.focal_links import (
    APERTURE,
    IMAGE,
    REAR,
    SCANNER,
    SOURCE,
    FocusWatch,
    focal_links,
    gap_notes,
    planes_matter,
    put_source_on_focus,
    put_source_on_focus_text,
    source_noun,
)
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.history import UndoHistory
from raycrafter.lenscatalog import whitebox

SCAN_Z, SCAN_F, TUBE_F = 100.0, 75.0, 300.0
TUBE_Z = SCAN_Z + SCAN_F + TUBE_F
SOURCE_KEY = (SOURCE, None, "F")
IMAGE_KEY = (IMAGE, None, REAR)


def relay(source_z: float = SCAN_Z - SCAN_F) -> OpticalModel:
    """A 4f relay of ideal lenses with the source plane (by default) on the scan lens's F, in
    a locked gap, and the image plane on the tube lens's F'."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(SCAN_F, z=SCAN_Z))
    model.insert_element(model.make_paraxial_lens(TUBE_F, z=TUBE_Z))
    model.state.source_z = source_z
    model.state.source_gap_locked = True
    model.state.image_z = TUBE_Z + TUBE_F
    return model


def replace_scan_lens(model: OpticalModel, focal_length_mm: float) -> None:
    """Replace the scan lens in place; the locked source gap keeps the source where it is."""
    model.replace_lens(0, model.make_paraxial_lens(focal_length_mm))


def test_planes_on_focal_points_are_noted_on_their_gaps():
    notes = gap_notes(relay().state, point_out_near=True)
    assert {index: note.text for index, note in notes.items()} == {
        SOURCE_GAP_INDEX: "= F",
        1: "= F′",
    }
    assert not any(note.is_warning for note in notes.values())


@pytest.mark.parametrize("offset_mm, text", [(-9.2, "9.2 off F"), (0.4, "0.40 off F")])
def test_a_plane_close_to_a_focal_point_is_warned_about_only_when_it_matters(offset_mm, text):
    state = relay(SCAN_Z - SCAN_F + offset_mm).state
    note = gap_notes(state, point_out_near=True)[SOURCE_GAP_INDEX]
    assert (note.text, note.is_warning) == (text, True)
    assert "F of Paraxial f=+75 mm" in note.explanation
    assert SOURCE_GAP_INDEX not in gap_notes(state, point_out_near=False)


def test_a_plane_far_from_a_focal_point_says_nothing():
    assert SOURCE_GAP_INDEX not in gap_notes(relay(SCAN_Z).state, point_out_near=True)


def test_a_far_source_plane_is_not_flagged():
    """Rob (#279): the source plane is not presumed to belong on F."""
    model = relay(source_z=0.0)
    assert SOURCE_GAP_INDEX not in gap_notes(model.state, point_out_near=True)
    assert SOURCE_GAP_INDEX not in gap_notes(model.state, point_out_near=False)


def unlocked_object_relay(source_z: float) -> OpticalModel:
    model = relay(source_z)
    model.set_finite_object(True)
    model.state.source_gap_locked = False
    return model


def test_the_object_plane_is_put_on_the_front_focal_point_and_nothing_else_moves():
    model = unlocked_object_relay(source_z=0.0)
    model.state.source_z = 0.0
    lens_zs = [element.z for element in model.state.elements]
    assert put_source_on_focus_text(model.state) == "Put object plane on F of Paraxial f=+75 mm"

    model.put_source_on_focus()

    assert model.state.source_z == pytest.approx(SCAN_Z - SCAN_F)
    assert [element.z for element in model.state.elements] == lens_zs
    assert put_source_on_focus_text(model.state) is None  # nothing left to do
    model.put_source_on_focus()  # a second time changes nothing
    assert model.state.source_z == pytest.approx(SCAN_Z - SCAN_F)


def test_the_source_plane_and_object_plane_are_named_for_what_they_are():
    model = relay(source_z=0.0)
    model.state.source_gap_locked = False
    assert source_noun(model.state) == "source plane"
    assert put_source_on_focus_text(model.state) == "Put source plane on F of Paraxial f=+75 mm"
    model.set_finite_object(True)
    assert source_noun(model.state) == "object plane"


def test_a_locked_source_gap_refuses_and_changes_nothing():
    model = relay(source_z=0.0)  # locked, 100 mm in front of the lens
    with pytest.raises(ValueError, match="locked.*unlock it to put it on F of Paraxial f=\\+75"):
        put_source_on_focus(model.state)
    assert model.state.source_z == 0.0


def test_a_focal_point_in_front_of_the_axis_start_is_refused():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(75.0, z=50.0))  # F at -25 mm
    model.state.source_gap_locked = False
    with pytest.raises(ValueError, match="25.0 mm in front of the start of the axis"):
        put_source_on_focus(model.state)


def test_a_diverging_first_lens_has_no_focal_point_to_put_it_on():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(-50.0, z=100.0))
    model.state.source_gap_locked = False
    assert put_source_on_focus_text(model.state) is None
    with pytest.raises(ValueError, match="no front focal point"):
        put_source_on_focus(model.state)


def test_nearness_matters_only_for_a_collimated_output_from_several_angles():
    model = relay()
    assert not planes_matter(model.state, True)  # one beam
    model.add_field()
    model.state.selected_field.angle_deg = 5.0
    assert planes_matter(model.state, True)
    assert not planes_matter(model.state, False)


def test_an_aperture_between_the_lenses_is_noted_on_the_gap_to_its_lens():
    model = relay()
    model.insert_element(model.make_aperture(z=SCAN_Z + SCAN_F, diameter_mm=5.0))
    notes = gap_notes(model.state, point_out_near=False)
    assert notes[0].text == "= F′" and notes[1].text == "= F"
    sides = {link.side for link in focal_links(model.state) if link.plane == APERTURE}
    assert sides == {"F", REAR}


def test_a_diverging_lens_offers_nothing_to_put_a_plane_on():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(-50.0, z=100.0))
    assert focal_links(model.state) == []


def test_replacing_the_lens_reports_the_source_plane_until_it_is_back():
    model, watch = relay(), FocusWatch()
    assert watch.update(model.state, include_image=True) == []

    replace_scan_lens(model, 60.0)
    (link,) = watch.update(model.state, include_image=True)
    assert link.key == SOURCE_KEY
    assert link.where_text == "15.00 mm in front of F of Paraxial f=+60 mm"
    assert watch.update(model.state, include_image=True) == [link]  # it stays reported

    model.put_back_on_focus([link.key])
    assert model.state.source_z == pytest.approx(SCAN_Z - 60.0)
    assert model.state.source_gap_locked  # the lock now holds the new length
    assert watch.update(model.state, include_image=True) == []


def test_moving_a_plane_or_a_lens_is_not_reported():
    model, watch = relay(), FocusWatch()
    watch.update(model.state, include_image=True)
    model.state.image_z += 20.0
    model.move_element(1, TUBE_Z + 30.0)
    assert watch.update(model.state, include_image=True) == []


def test_the_image_plane_is_reported_only_when_asked_for():
    for include_image, keys in ((True, [IMAGE_KEY]), (False, [])):
        model, watch = relay(), FocusWatch()
        watch.update(model.state, include_image)
        model.replace_lens(1, model.make_paraxial_lens(200.0))
        assert [link.key for link in watch.update(model.state, include_image)] == keys


def test_another_design_and_dismiss_clear_the_report():
    model, watch = relay(), FocusWatch()
    watch.update(model.state, include_image=True)
    replace_scan_lens(model, 60.0)
    assert watch.update(model.state, include_image=True)
    watch.dismiss()
    assert watch.update(model.state, include_image=True) == []

    watch.update(relay().state, include_image=True)
    other = relay()
    replace_scan_lens(other, 60.0)  # a different state object: nothing to compare with
    assert watch.update(other.state, include_image=True) == []


def test_a_focal_point_before_the_axis_start_moves_the_lenses_instead():
    model = relay()
    replace_scan_lens(model, 150.0)  # its F would be at z = -50
    model.put_back_on_focus([SOURCE_KEY])
    state = model.state
    assert state.source_z == 0.0
    assert state.lenses[0].z == pytest.approx(150.0)
    assert state.lenses[1].z - state.lenses[0].z == pytest.approx(TUBE_Z - SCAN_Z)


def test_a_move_that_cannot_be_made_changes_nothing():
    model = relay()
    model.set_finite_object(True)
    model.state.source_gap_locked = False
    model.insert_element(model.make_aperture(z=SCAN_Z - 10.0, diameter_mm=5.0))
    model.replace_lens(1, model.make_paraxial_lens(1.0))  # the aperture is now element 0
    before = model.state.source_z
    with pytest.raises(ValueError):  # the object would be behind the aperture
        model.put_back_on_focus([SOURCE_KEY])
    assert model.state.source_z == before


def test_an_aperture_is_put_back():
    model = relay()
    model.insert_element(model.make_aperture(z=SCAN_Z + SCAN_F, diameter_mm=5.0))
    model.move_element(1, SCAN_Z + SCAN_F + 12.0)
    model.put_back_on_focus([(APERTURE, 0, REAR)])
    assert model.state.elements[1].z == pytest.approx(SCAN_Z + SCAN_F)


def test_making_a_plossl_takes_the_source_off_focus_and_it_can_be_put_back():
    """The case that prompted this: the source stayed at the single achromat's focal point."""
    model, watch = OpticalModel(empty=True), FocusWatch()
    model.insert_element(model.make_lens("AC508-075-A", front_z=88.39))
    state = model.state
    state.source_gap_locked = False
    state.source_z = focal_links(state)[0].focus_z_mm
    state.source_gap_locked = True
    watch.update(state, include_image=False)

    model.replace_lens(0, model.make_lens("AC508-150-A"))
    model.make_plossl(0)
    (link,) = watch.update(state, include_image=False)
    assert link.key == SOURCE_KEY and link.owner == "Plossl pair"
    model.put_back_on_focus([link.key])
    assert focal_links(model.state)[0].is_on


def lens_and_aperture(lens_z: float, aperture_z: float, new_focal_length_mm: float, lock: bool):
    """A 100 mm ideal lens with an aperture on a focal point, then given another focal
    length: the bench and the aperture's link."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0, lens_z))
    model.insert_element(model.make_aperture(aperture_z, 10.0))
    model.set_gap_locked(0, lock)
    lens = next(n for n, each in enumerate(model.state.elements) if each is model.state.lenses[0])
    model.set_paraxial_lens(lens, new_focal_length_mm, 50.8)
    (link,) = [each for each in focal_links(model.state) if each.plane == "aperture"]
    return model, link


@pytest.mark.parametrize("lock", [False, True])
def test_the_image_plane_makes_room_for_an_aperture_whose_focus_is_beyond_it(lock):
    model, link = lens_and_aperture(100.0, 200.0, 300.0, lock)
    assert link.focus_z_mm > model.state.image_z

    model.put_back_on_focus([link.key])

    lens, aperture = model.state.elements
    assert (lens.z, aperture.z) == pytest.approx((100.0, 400.0))
    assert model.state.image_z > aperture.z


def test_a_locked_image_gap_is_said_to_be_in_the_way():
    model, link = lens_and_aperture(100.0, 200.0, 300.0, lock=False)
    model.set_gap_locked(1, True)
    before = model.state.image_z

    with pytest.raises(ValueError, match="gap to it is locked"):
        model.put_back_on_focus([link.key])

    assert model.state.image_z == before


@pytest.mark.parametrize("lock", [False, True])
def test_the_design_moves_along_for_an_aperture_whose_focus_is_before_the_axis(lock):
    model, link = lens_and_aperture(150.0, 50.0, 200.0, lock)
    assert link.focus_z_mm < 0.0
    lens_to_image = model.state.image_z - model.state.lenses[0].z

    model.put_back_on_focus([link.key])

    aperture, lens = model.state.elements
    assert lens.z - aperture.z == pytest.approx(200.0)
    assert aperture.z == pytest.approx(1.0)
    assert model.state.image_z - lens.z == pytest.approx(lens_to_image)
    assert model.state.source_z == pytest.approx(lens.z)


# ------------------------------------------------- a scanner in front of the scan lens (#501)


def scanner_bench(scanner_z: float, part: str | None = None) -> Bench:
    """A scanner (a plain mirror, or the catalogue ``part``) at ``scanner_z``, an ideal scan
    lens of 75 mm at 100 mm (so F is at 25 mm) and a tube lens whose F is on its F'."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(SCAN_F, SCAN_Z, diameter_mm=40.0)
    bench.add_paraxial_lens(TUBE_F, TUBE_Z, diameter_mm=60.0)
    bench.lock_source_gap(False)
    bench.set_source_z(0.0)
    if part is None:
        mirror = bench.add_mirror(scanner_z)
        bench.set_mirror_scan(mirror.index, max_angle_deg=5.0, angle_count=3)
    else:
        bench.add_scanner(part, z_mm=scanner_z)
    return bench


def scanner_note(bench: Bench):
    """The gap note about the scanner, and the gap it is on (None, None with none)."""
    state = bench.state()
    for link in focal_links(state):
        if link.plane == SCANNER:
            return gap_notes(state, point_out_near=False).get(link.gap_index), link.gap_index
    return None, None


@pytest.mark.parametrize("scanner_z, text", [(3.0, "22.0 off F"), (40.0, "15.0 off F")])
def test_a_front_scanner_off_F_is_pointed_out_however_far_and_put_on_it(scanner_z, text):
    bench = scanner_bench(scanner_z)
    note, gap_index = scanner_note(bench)
    assert (note.text, note.is_warning, gap_index) == (text, True, 0)
    assert note.explanation.startswith("Scanner is ")
    assert SOURCE_GAP_INDEX not in gap_notes(bench.state(), point_out_near=True)
    assert source_noun(bench.state()) == "scanner"
    assert put_source_on_focus_text(bench.state()) == "Put scanner on F of Paraxial f=+75 mm"

    lens_zs = [element.front_z_mm for element in bench.elements[1:]]
    bench.put_source_on_focus()

    assert bench.elements[0].front_z_mm == pytest.approx(SCAN_Z - SCAN_F)
    assert [element.front_z_mm for element in bench.elements[1:]] == lens_zs
    assert bench.source_z_mm == 0.0
    note, _gap = scanner_note(bench)
    assert (note.text, note.is_warning) == ("= F", False)
    assert bench.autofocus() == pytest.approx(TUBE_Z + TUBE_F, abs=0.05)


def test_a_scanner_between_lenses_is_not_this_case():
    bench = scanner_bench(250.0)
    assert [link.plane for link in focal_links(bench.state())] == [SOURCE, "image"]


def test_a_fold_mirror_between_scanner_and_scan_lens_is_looked_through():
    bench = scanner_bench(40.0)
    bench.add_mirror(70.0)
    note, gap_index = scanner_note(bench)
    assert (note.text, gap_index) == ("15.0 off F", 0)
    bench.put_source_on_focus()
    assert bench.elements[0].front_z_mm == pytest.approx(25.0)
    assert bench.elements[1].front_z_mm == pytest.approx(70.0)


def test_a_pair_counts_by_its_midpoint_or_either_mirror_and_moves_together():
    bench = scanner_bench(10.0, part="GVS002")
    first, second = (element.front_z_mm for element in bench.elements[:2])
    spacing = second - first
    note, gap_index = scanner_note(bench)
    assert gap_index == 1  # the gap behind the second mirror
    assert note.text == f"{SCAN_Z - SCAN_F - (first + spacing / 2):.1f} off F"

    bench.put_source_on_focus()

    first, second = (element.front_z_mm for element in bench.elements[:2])
    assert 0.5 * (first + second) == pytest.approx(SCAN_Z - SCAN_F)
    assert second - first == pytest.approx(spacing)
    assert scanner_note(bench)[0].text == "= F"
    for mirror_z in (first, second):  # a lens snapped to either mirror is on F too
        state = bench.state()
        for element in state.elements[2:]:
            element.z += mirror_z - (SCAN_Z - SCAN_F)
        assert gap_notes(state, False)[1].text == "= F"


def test_a_scanner_locked_to_its_scan_lens_is_refused():
    bench = scanner_bench(40.0)
    bench.lock_gap(0)
    before = bench.state()

    with pytest.raises(ValueError, match="locked gap joins the scanner"):
        bench.put_source_on_focus()

    assert bench.state().elements == before.elements


def test_a_scanner_that_cannot_reach_F_is_refused():
    bench = scanner_bench(40.0)
    bench.set_source_z(30.0)  # F, at 25 mm, is in front of the source plane

    with pytest.raises(ValueError, match="source plane"):
        bench.put_source_on_focus()

    assert bench.elements[0].front_z_mm == 40.0


def test_a_new_scan_lens_is_noticed_and_move_back_moves_the_scanner():
    bench = scanner_bench(25.0)
    model = bench._tools.model  # FocusWatch follows one state object
    watch = FocusWatch()
    watch.update(model.state, include_image=False)

    model.replace_lens(1, model.make_paraxial_lens(60.0))
    links = watch.update(model.state, include_image=False)

    assert [link.plane for link in links] == [SCANNER]
    model.put_back_on_focus([links[0].key])
    front_focus_z = key_planes.focal_planes(model.state, (1,))[0].z_mm
    assert model.state.elements[0].z == pytest.approx(front_focus_z)


def test_a_front_scanner_on_F_leaves_autofocus_nothing_to_explain():
    bench = scanner_bench(25.0)
    assert not isinstance(
        focusing.no_source_image_error(bench.state()), focusing.SourceOffFocusError
    )


# ------------------------------------------- the scan plane of a black-box scan lens (#529)

# Each scan lens box: the vendor's scan mirror distance (mm) and a wavelength (nm) it covers.
SCAN_LENS_BOXES = {
    "Thorlabs LSM04-BB": (14.4, 1064.0),
    "Thorlabs LSM54-850": (17.8, 850.0),
    "Thorlabs LSM54-1050": (17.8, 1050.0),
    "Thorlabs SL50-2P2": (37.837, 920.0),
    "Thorlabs FTH100-1064": (39.0, 1064.0),
}
BOX_Z = 200.0


def box_bench(part: str, scanner_z: float) -> Bench:
    """A plain scanning mirror at ``scanner_z`` in front of a scan lens box at BOX_Z."""
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=SCAN_LENS_BOXES[part][1])
    bench.add_lens(part, front_z_mm=BOX_Z)
    bench.lock_source_gap(False)
    bench.set_source_z(0.0)
    mirror = bench.add_mirror(scanner_z)
    bench.set_mirror_scan(mirror.index, max_angle_deg=5.0, angle_count=3)
    return bench


def front_focus_z(bench: Bench) -> float:
    return key_planes.focal_planes(bench.state(), (1,))[0].z_mm


@pytest.mark.parametrize("part", SCAN_LENS_BOXES)
def test_a_scanner_where_the_vendor_puts_it_is_on_and_one_on_F_is_not(part):
    distance_mm = SCAN_LENS_BOXES[part][0]
    assert whitebox.scan_mirror_distance_mm(part) == pytest.approx(distance_mm)
    bench = box_bench(part, BOX_Z - distance_mm)
    note, _gap = scanner_note(bench)
    assert (note.text, note.is_warning) == ("= scan plane", False)
    assert "vendor's scan mirror position" in note.explanation
    assert put_source_on_focus_text(bench.state()) is None

    focus_z = front_focus_z(bench)
    offset_mm = abs(focus_z - (BOX_Z - distance_mm))
    assert offset_mm > 0.4  # the vendor's plane is not F
    bench = box_bench(part, focus_z)
    note, _gap = scanner_note(bench)
    shown = f"{offset_mm:.1f}" if offset_mm >= 1.0 else f"{offset_mm:.2f}"
    assert (note.text, note.is_warning) == (f"{shown} off scan plane", True)
    assert "front focal point" not in note.explanation
    assert put_source_on_focus_text(bench.state()) == f"Put scanner on the scan plane of {part}"

    bench.put_source_on_focus()

    assert bench.elements[0].front_z_mm == pytest.approx(BOX_Z - distance_mm, abs=1e-6)


def test_a_scan_lens_turned_round_and_a_glass_one_still_go_by_F():
    part = "Thorlabs SL50-2P2"
    bench = box_bench(part, BOX_Z - SCAN_LENS_BOXES[part][0])
    bench.flip_lens(1)
    (link,) = [each for each in focal_links(bench.state()) if each.plane == SCANNER]
    assert not link.is_scan_plane
    assert link.focus_z_mm == pytest.approx(front_focus_z(bench))
    (link,) = [each for each in focal_links(scanner_bench(3.0).state()) if each.plane == SCANNER]
    assert (link.is_scan_plane, link.short_name) == (False, "F")


def test_only_scan_lens_boxes_have_a_scan_mirror_distance():
    for part in (None, "Thorlabs TL200-2P2", "Pacific Optica Cousa", "AC254-100-A"):
        assert whitebox.scan_mirror_distance_mm(part) is None


def test_a_scan_lens_box_in_an_assembly_with_another_lens_goes_by_F():
    part = "Thorlabs LSM54-850"
    bench = box_bench(part, 50.0)
    bench.add_paraxial_lens(200.0, front_z_mm=300.0, diameter_mm=40.0)
    bench.make_assembly(1, 2, name="Pair")
    (link,) = [each for each in focal_links(bench.state()) if each.plane == SCANNER]
    assert (link.is_scan_plane, link.owner) == (False, "Pair")


def test_a_pair_on_a_scan_lens_box_counts_by_its_midpoint_or_either_mirror():
    part = "Thorlabs LSM54-850"
    distance_mm = SCAN_LENS_BOXES[part][0]
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=850.0)
    bench.add_lens(part, front_z_mm=BOX_Z)
    bench.lock_source_gap(False)
    bench.set_source_z(0.0)
    bench.add_scanner("GVS002", z_mm=50.0)

    bench.put_source_on_focus()

    first, second = (element.front_z_mm for element in bench.elements[:2])
    assert 0.5 * (first + second) == pytest.approx(BOX_Z - distance_mm, abs=1e-6)
    assert scanner_note(bench)[0].text == "= scan plane"
    for mirror_z in (first, second):  # the lens placed by either mirror
        state = bench.state()
        state.elements[2].z = mirror_z + distance_mm
        assert gap_notes(state, False)[1].text == "= scan plane"


def test_undo_takes_the_scanner_back_off_the_scan_plane():
    model = OpticalModel(empty=True)
    model.state.fields[0].wavelength_nm = 850.0
    model.insert_element(model.make_lens("Thorlabs LSM54-850", front_z=BOX_Z))
    model.insert_element(model.make_mirror(100.0))
    model.set_mirror_scan(0, max_angle_deg=5.0, angle_count=3)
    history = UndoHistory(model.state)

    model.put_source_on_focus()
    history.record(model.state)
    assert model.state.elements[0].z == pytest.approx(BOX_Z - 17.8)

    assert history.undo().elements[0].z == 100.0


def test_a_new_glass_scan_lens_is_said_to_have_been_on_F_not_the_scan_plane():
    part = "Thorlabs LSM54-850"
    bench = box_bench(part, BOX_Z - SCAN_LENS_BOXES[part][0])
    model = bench._tools.model
    watch = FocusWatch()
    watch.update(model.state, include_image=False)

    model.replace_lens(1, model.make_paraxial_lens(60.0))
    (link,) = watch.update(model.state, include_image=False)

    assert (watch.was_on(link), link.target_name) == ("the scan plane", "F")


def test_a_scanner_off_the_scan_plane_is_named_so_when_autofocus_refuses():
    part = "Thorlabs SL50-2P2"
    bench = box_bench(part, 0.0)
    bench.add_paraxial_lens(200.0, front_z_mm=BOX_Z + 300.0, diameter_mm=60.0)

    error = focusing.no_source_image_error(bench.state())

    assert isinstance(error, focusing.SourceOffFocusError)
    assert "scan plane (the vendor's scan mirror position)" in str(error)
    assert "(F)" not in str(error)


def snapped(bench: Bench, element_index: int, near_z: float):
    """What the element dragged to ``near_z`` snaps to: its z, anchor and plane."""
    state = bench.state()
    found = key_planes.snap(
        near_z,
        key_planes.anchors(state, element_index),
        key_planes.targets(state, key_planes.moving_with(state, element_index)),
        tolerance_mm=5.0,
    )
    assert found is not None
    z_mm, anchor, plane = found
    return z_mm, anchor.name, plane.kind


def test_a_dragged_scanner_snaps_to_the_scan_plane_not_to_F():
    part = "Thorlabs LSM54-850"
    bench = box_bench(part, 100.0)
    scan_z = BOX_Z - SCAN_LENS_BOXES[part][0]

    z_mm, anchor, kind = snapped(bench, 0, front_focus_z(bench))

    assert (z_mm, anchor, kind) == (pytest.approx(scan_z), "itself", key_planes.SCAN_PLANE)


def test_a_dragged_scan_lens_puts_its_scan_plane_on_the_scanner():
    part = "Thorlabs LSM54-850"
    bench = box_bench(part, 100.0)
    distance_mm = SCAN_LENS_BOXES[part][0]
    focal_distance_mm = BOX_Z - front_focus_z(bench)

    z_mm, anchor, kind = snapped(bench, 1, 100.0 + focal_distance_mm)

    assert (anchor, kind) == ("its scan plane", key_planes.SCANNER)
    assert z_mm == pytest.approx(100.0 + distance_mm)


def test_an_aperture_still_snaps_to_F_of_a_scan_lens():
    part = "Thorlabs LSM54-850"
    bench = box_bench(part, 50.0)
    bench.add_aperture(front_z_mm=120.0, diameter_mm=10.0)
    focus_z = key_planes.focal_planes(bench.state(), (2,))[0].z_mm

    z_mm, _anchor, kind = snapped(bench, 1, focus_z + 1.0)  # the aperture

    assert (z_mm, kind) == (pytest.approx(focus_z), key_planes.FRONT_FOCAL)


def test_nothing_in_front_of_a_curved_mirror_is_measured_from_the_lens_behind_it():
    """The scan engine's first scanner is on its first parabola's focus. It was called 406.4 mm
    off the F of the scan lens behind both parabolas, and could be moved there."""
    state = parabolic_scan_engine_catalogue()
    assert not {SCANNER, SOURCE} & {link.plane for link in focal_links(state)}
    assert not [note for note in gap_notes(state, point_out_near=True).values() if note.is_warning]
    assert put_source_on_focus_text(state) is None
