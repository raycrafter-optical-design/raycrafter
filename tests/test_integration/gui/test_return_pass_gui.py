"""GUI tests: sending the light back through the same lenses, and what the window then shows and
allows (#588)."""

import re
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import QDialog, QStyle, QStyleOptionComboBox

from raycrafter.core.analysis import trace_ray_bundles
from raycrafter.core.beam_splitter_cube import make_cube
from raycrafter.core.return_pass import layout
from raycrafter.core.state import PlacedLens
from raycrafter.gui import return_pass_actions
from raycrafter.gui.bench_viewer import element_rows
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.return_pass_actions import SendBackDialog, way_out_deg
from tests.return_pass_benches import (
    check_exact,
    double_pass_bench,
    relay_with_mirror,
    tools_for_empty_bench,
)

from .helpers import FakeClick, element_menu_action, scene_point_on_axis

MIRROR = 3  # of ``relay_with_mirror``: an iris, two lenses, the mirror, a lens
SEND = "Send the light back\u2026"


def window_of(application, tools) -> MainWindow:
    window = MainWindow(tools.model)
    window.show()
    application.processEvents()
    return window


@pytest.fixture
def one_way(application) -> MainWindow:
    """The relay before its light is sent back."""
    tools = tools_for_empty_bench()
    relay_with_mirror(tools)
    return window_of(application, tools)


@pytest.fixture
def two_ways(application) -> MainWindow:
    """The relay with its light sent back through both lenses: 0 iris, 1 and 2 lenses, 3 mirror,
    4 and 5 the lenses again, 6 a lens."""
    return window_of(application, double_pass_bench())


def answer_dialog(monkeypatch, first_index: int | None = None, accept: bool = True) -> list:
    """Answer the dialog without showing it, and record each that was opened."""
    opened = []

    def answer(dialog):
        opened.append(dialog)
        if first_index is not None:
            dialog.first_box.setCurrentIndex(dialog.first_box.findData(first_index))
        return QDialog.DialogCode.Accepted if accept else QDialog.DialogCode.Rejected

    monkeypatch.setattr(return_pass_actions.SendBackDialog, "exec", answer)
    return opened


# ----------------------------------------------------------------------- the command


def test_a_mirrors_menu_sends_the_light_back_as_one_undo_step(one_way, monkeypatch):
    opened = answer_dialog(monkeypatch, first_index=2)
    before = [element.z for element in one_way.model.state.elements]
    element_menu_action(one_way, MIRROR, SEND).trigger()
    one_way.recompute_and_redraw()
    assert len(opened) == 1
    places = layout(one_way.model.state)
    assert (places.first, places.mirror, places.last) == (2, 3, 4)
    assert len(one_way.side_view.element_graphics) == len(one_way.model.state.elements) == 6
    assert "1 part" in one_way.statusBar().currentMessage()

    one_way.undo()
    assert not one_way.model.state.return_passes
    assert [element.z for element in one_way.model.state.elements] == before
    one_way.redo()
    assert layout(one_way.model.state) == places


def test_cancelling_the_dialog_changes_nothing(one_way, monkeypatch):
    answer_dialog(monkeypatch, accept=False)
    one_way.return_pass.ask(MIRROR)
    assert not one_way.model.state.return_passes
    assert len(one_way.model.state.elements) == 5


def test_the_dialog_offers_every_part_in_front_nearest_first(one_way):
    dialog = SendBackDialog(one_way, one_way.model.state, [MIRROR])
    offered = [dialog.first_box.itemData(row) for row in range(dialog.first_box.count())]
    assert offered == [2, 1, 0]
    assert dialog.first_index == 1  # the lenses, not the iris in front of them
    assert (dialog.sketch.mirror_index, dialog.sketch.first_index) == (3, 1)
    assert dialog.limit_note.text() == ""
    dialog.first_box.setCurrentIndex(0)
    assert dialog.sketch.first_index == 2
    assert not dialog.grab().isNull()  # the sketch draws


def test_the_dialog_says_what_stops_the_light(application):
    tools = tools_for_empty_bench()
    tools.add_objective(focal_length_mm=20.0, numerical_aperture=0.3)
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0)
    window = window_of(application, tools)
    dialog = SendBackDialog(window, tools.model.state, [2])
    assert dialog.first_box.count() == 1
    assert "works one way only" in dialog.limit_note.text()


def test_a_mirror_that_cannot_do_it_says_why_before_anything_is_asked(one_way, monkeypatch):
    opened = answer_dialog(monkeypatch)
    one_way.model.set_mirror(MIRROR, incidence_deg=45.0)
    action = element_menu_action(one_way, MIRROR, SEND)
    assert not action.isEnabled()
    assert "incidence 45" in action.toolTip()
    assert opened == []


def test_the_edit_menu_says_why_not(one_way, modal_messages, monkeypatch):
    opened = answer_dialog(monkeypatch)
    one_way.model.set_mirror(MIRROR, incidence_deg=45.0)
    one_way.return_pass.send_action.trigger()
    assert opened == []
    assert "angle to 0" in modal_messages[-1][1]

    one_way.model.set_mirror(MIRROR, incidence_deg=0.0)
    one_way.return_pass.send_action.trigger()
    assert len(opened) == 1
    one_way.return_pass.send_action.trigger()  # there is one now
    assert len(opened) == 1
    assert "already" in modal_messages[-1][1]


def test_an_empty_bench_says_what_is_needed(application, modal_messages):
    window = window_of(application, tools_for_empty_bench())
    window.return_pass.send_action.trigger()
    assert "flat mirror" in modal_messages[-1][1]


def test_no_menu_releases_the_return_pass(two_ways):
    """The command was taken out of the window: undo, or deleting the mirror, ends the pass."""
    bar_entries = [
        entry for menu in two_ways.menuBar().actions() for entry in menu.menu().actions()
    ]
    on_elements = [
        entry
        for index in range(len(two_ways.model.state.elements))
        for entry in two_ways.build_element_menu(index).actions()
    ]
    texts = [entry.text() for entry in bar_entries + on_elements]
    assert SEND in texts
    assert not [text for text in texts if "release" in text.lower()]


# ----------------------------------------------------------------------- the return elements


def test_selecting_a_return_lens_selects_the_lens_itself(two_ways):
    two_ways.side_view.set_selected_element(5)
    assert two_ways.side_view.selected_index == 1
    assert "met twice" in two_ways.statusBar().currentMessage()


def test_pointing_at_either_meeting_darkens_both(two_ways):
    view = two_ways.side_view
    plain = [view.element_colour(index) for index in range(7)]
    for pointed_at in (1, 5):
        view.set_hovered_element(pointed_at)
        dark = [view.element_colour(index) != plain[index] for index in range(7)]
        assert dark == [False, True, False, False, False, True, False]


def test_a_return_lens_has_the_menu_of_the_lens_itself(two_ways):
    texts = [action.text() for action in two_ways.build_element_menu(5).actions()]
    assert "met again on the way back" in texts[0]
    flipped = two_ways.model.state.elements[1].flipped
    element_menu_action(two_ways, 5, "Flip\tF").trigger()
    assert two_ways.model.state.elements[1].flipped is not flipped
    check_exact(two_ways.model.state)


def test_deleting_a_return_lens_removes_it_from_both_passes(two_ways):
    names = [element.name for element in two_ways.model.state.elements]
    two_ways.delete_element(5)
    left = [element.name for element in two_ways.model.state.elements]
    assert left == [names[0], names[2], names[3], names[4], names[6]]
    assert "both passes" in two_ways.statusBar().currentMessage()
    assert len(two_ways.side_view.element_graphics) == 5


def drag_by(window: MainWindow, index: int, distance_mm: float) -> None:
    """Drag an element's region as the mouse does."""
    graphics = window.side_view.element_graphics[index]
    region_min, region_max = graphics.region.getRegion()
    graphics.region.blockSignals(True)  # setRegion would also report that the drag ended
    graphics.region.setRegion((region_min + distance_mm, region_max + distance_mm))
    graphics.region.blockSignals(False)
    window.side_view.on_element_dragged(graphics)


def test_dragging_a_return_lens_moves_the_lens_itself(two_ways):
    elements = two_ways.model.state.elements
    first_z, return_z = elements[1].z, elements[5].z
    drag_by(two_ways, 5, 4.0)
    elements = two_ways.model.state.elements
    assert elements[5].z == pytest.approx(return_z + 4.0)
    assert elements[1].z == pytest.approx(first_z - 4.0)
    check_exact(two_ways.model.state)


def test_a_drag_held_back_by_the_mirror_changes_nothing_else(two_ways):
    behind_z = 2.0 * two_ways.model.state.elements[6].z
    drag_by(two_ways, 2, behind_z)
    assert two_ways.model.state.elements[2].back_z <= two_ways.model.state.elements[MIRROR].z
    check_exact(two_ways.model.state)


def test_a_gap_on_the_way_back_is_the_first_passs(two_ways):
    gap = two_ways.model.air_gaps()[4]  # between the lenses, on the way back
    assert two_ways.side_view.why_gap_is_fixed(gap) is None
    two_ways.model.set_gap_locked(1, True)
    assert two_ways.model.air_gaps()[4].locked
    two_ways.model.set_gap_locked(1, False)
    two_ways.model.set_gap(4, 33.0)
    gaps = two_ways.model.air_gaps()
    assert gaps[1].end_z - gaps[1].start_z == pytest.approx(33.0)
    assert gaps[4].end_z - gaps[4].start_z == pytest.approx(33.0)


# ----------------------------------------------------------------------- what is shown


def test_the_wash_covers_the_way_back_only_while_there_is_one(two_ways):
    mark, elements = two_ways.side_view.way_back, two_ways.model.state.elements
    assert mark.wash.isVisible()
    assert mark.wash.rect().left() == pytest.approx(elements[MIRROR].z)
    assert mark.wash.rect().right() == pytest.approx(elements[5].back_z)
    two_ways.model.release_return_pass()
    two_ways.recompute_and_redraw()
    assert not mark.wash.isVisible()
    assert not mark.caption.isVisible()


def test_the_bench_list_names_the_part_met_again(two_ways):
    details = [" ".join(cells) for _kind, _index, cells in element_rows(two_ways.model.state, {})]
    assert "1 again, on the way back" in details[5]
    assert "2 again, on the way back" in details[4]
    assert "through 1\u20132 again" in details[MIRROR]


def test_the_return_mirror_stays_flat_and_still(two_ways):
    settings = two_ways.context_bar.mirror_settings
    two_ways.side_view.set_selected_element(MIRROR)
    assert not settings.quick_scan.isEnabled()
    assert "delete the mirror" in settings.quick_scan.toolTip()
    two_ways.model.release_return_pass()
    two_ways.side_view.set_selected_element(None)
    two_ways.side_view.set_selected_element(MIRROR)
    assert settings.quick_scan.isEnabled()


def test_the_return_mirror_is_tilted_with_the_angle_box(two_ways):
    settings = two_ways.context_bar.mirror_settings
    box = settings.incidence_box
    two_ways.side_view.set_selected_element(MIRROR)
    assert box.isEnabled() and (box.minimum(), box.maximum()) == (0.0, 5.0)
    was_at = box.geometry()

    def image_height_mm() -> float:
        two_ways.recompute_and_redraw()
        return float(np.nanmean(trace_ray_bundles(two_ways.model.state, 2)[0].y[-1]))

    straight_mm = image_height_mm()
    for _ in range(3):  # the arrow, held: each step is shown, and they are one undo step
        box.stepUp()
    mirror = two_ways.model.state.elements[MIRROR]
    assert mirror.tilt_deg == pytest.approx(0.3) and mirror.incidence_deg == 0.0
    assert layout(two_ways.model.state).mirror == MIRROR
    up_mm = image_height_mm() - straight_mm
    assert abs(up_mm) > 0.05
    assert box.geometry() == was_at
    row = settings.direction_box.findData(270.0)
    settings.direction_box.setCurrentIndex(row)
    settings.direction_box.activated.emit(row)
    assert image_height_mm() - straight_mm == pytest.approx(-up_mm, rel=1e-3)
    assert "tilted 0.3\u00b0 to -y" in str(element_rows(two_ways.model.state, {})[MIRROR])
    two_ways.undo()  # the direction
    two_ways.undo()  # the three steps
    assert two_ways.model.state.elements[MIRROR].tilt_deg == 0.0


def test_a_fold_selected_after_the_return_mirror_has_its_own_limits(two_ways):
    settings = two_ways.context_bar.mirror_settings
    two_ways.side_view.set_selected_element(MIRROR)
    settings.incidence_box.setValue(0.25)
    two_ways.model.add_mirror(incidence_deg=45.0)
    two_ways.recompute_and_redraw()
    two_ways.side_view.set_selected_element(len(two_ways.model.state.elements) - 1)
    assert (settings.incidence_box.value(), settings.incidence_box.maximum()) == (45.0, 85.0)
    assert two_ways.model.state.elements[MIRROR].tilt_deg == 0.25


# ----------------------------------------------------------------------- placing


@pytest.mark.parametrize("on_way_back", [False, True])
def test_a_lens_placed_between_the_lenses_is_met_twice(two_ways, on_way_back):
    view, elements = two_ways.side_view, two_ways.model.state.elements
    pair = (4, 5) if on_way_back else (1, 2)
    middle_z = 0.5 * (elements[pair[0]].back_z + elements[pair[1]].z)
    two_ways.start_element_placement([two_ways.model.make_lens("LA1509-A", 0.0)])
    point: QPointF = scene_point_on_axis(view, middle_z)
    view.move_ghost(view.placement, point)
    assert view.placement.fits
    assert view.placement.note == "met twice"
    ghost_z = view.placement.elements[0].z
    view.on_scene_clicked(FakeClick(point))
    placed = two_ways.model.state.elements
    assert len(placed) == 9
    assert isinstance(placed[2], PlacedLens)
    assert placed[2].z == pytest.approx(ghost_z)
    check_exact(two_ways.model.state)


def test_a_mirror_square_on_is_refused_between_the_lenses(two_ways):
    view, elements = two_ways.side_view, two_ways.model.state.elements
    middle_z = 0.5 * (elements[1].back_z + elements[2].z)
    two_ways.start_element_placement([two_ways.model.make_mirror(0.0, incidence_deg=0.0)])
    point = scene_point_on_axis(view, middle_z)
    view.move_ghost(view.placement, point)
    assert not view.placement.fits
    assert "send the light back" in view.placement.name
    view.on_scene_clicked(FakeClick(point))
    assert len(two_ways.model.state.elements) == 7


def test_a_refused_part_is_not_said_to_be_on_a_focal_point_too(two_ways):
    """The two tags would lie over each other, and the part is on nothing."""
    two_ways.model.set_gap(1, 150.0)  # room for a focal point between the lenses
    two_ways.recompute_and_redraw()
    view, elements = two_ways.side_view, two_ways.model.state.elements
    two_ways.start_element_placement([two_ways.model.make_mirror(0.0, incidence_deg=0.0)])
    planes_z = [each.z_mm for each in view.guide.moving.planes]
    plane_z = next(z for z in planes_z if elements[1].back_z + 20.0 < z < elements[2].z - 20.0)
    view.move_ghost(view.placement, scene_point_on_axis(view, plane_z))
    assert not view.placement.fits
    assert not view.guide.snap_tag.isVisible()


def test_no_message_tells_the_user_to_release_the_return_pass():
    """The window has no such command, and its refusals are the core's, so neither may say so."""
    package = Path(return_pass_actions.__file__).parents[1]
    named = re.compile(r"release (the return|it first)|Release the return", re.IGNORECASE)
    assert [
        path.name
        for path in package.rglob("*.py")
        if named.search(path.read_text(encoding="utf-8"))
    ] == []


# ----------------------------------------------------------------------- the dialog and message


def cube_dialog(application, side_deg: float, **ways) -> SendBackDialog:
    """A polarising cube set to ``side_deg``, a quarter-wave plate, a lens and the mirror; the
    dialog as it opens."""
    tools = tools_for_empty_bench()
    tools.add_beam_splitter_cube(side_deg=side_deg, **ways)
    tools.add_polarisation_plate("quarter_wave_plate", axis_deg=45.0)
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0)
    window = window_of(application, tools)
    dialog = SendBackDialog(window, tools.model.state, [3])
    dialog.show()
    application.processEvents()
    return dialog


def test_a_long_entry_of_the_back_through_box_reads_from_its_start(application):
    dialog = cube_dialog(application, 90.0)
    box = dialog.first_box
    assert box.currentText().startswith("3 parts, as far as Beam splitter cube")
    assert box.text_alignment & Qt.AlignmentFlag.AlignLeft
    assert box.list_shows_whole_entries  # a longer name still is cut at its end
    option = QStyleOptionComboBox()
    box.initStyleOption(option)
    room = box.style().subControlRect(
        QStyle.ComplexControl.CC_ComboBox, option, QStyle.SubControl.SC_ComboBoxEditField, box
    )
    assert 1.06 * box.fontMetrics().horizontalAdvance(box.currentText()) <= room.width()


def inked(sketch, x: float, y: float) -> bool:
    """True if the sketch has something other than paper within a pixel of this point."""
    image = sketch.grab().toImage()
    ratio = image.devicePixelRatio()
    paper = image.pixelColor(1, 1)
    return any(
        image.pixelColor(int((x + i) * ratio), int((y + j) * ratio)) != paper
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
    )


def places_in_sketch(sketch) -> list[float]:
    """The x of each of the four parts, as ``paintEvent`` spaces them."""
    left, right = 74.0, sketch.width() - 62.0
    return [left + (right - left) * place / 3 for place in range(4)]


@pytest.mark.parametrize("side_deg, up, down", [(90.0, True, False), (270.0, False, True)])
def test_the_sketch_draws_the_way_out_of_the_cube_up_or_down(application, side_deg, up, down):
    sketch = cube_dialog(application, side_deg).sketch
    cube_x = places_in_sketch(sketch)[0]
    assert inked(sketch, cube_x, 72 - 28) is up
    assert inked(sketch, cube_x, 72 + 28) is down


@pytest.mark.parametrize(
    "side_deg, expected", [(90.0, 90.0), (270.0, 270.0), (0.0, 0.0), (180.0, 180.0)]
)
def test_the_way_out_is_the_cubes_side_if_the_light_coming_back_is_turned(side_deg, expected):
    cube = make_cube(side_deg=side_deg, turns=False, turns_back=True).cube
    assert way_out_deg(cube) == expected
    # Turned going in and straight back, it goes on past the diagonal, out of the other side
    cube = make_cube(side_deg=side_deg, turns=True, turns_back=False).cube
    assert way_out_deg(cube) == (expected + 180.0) % 360.0


@pytest.mark.parametrize("side_deg, words", [(0.0, "away from you"), (180.0, "towards you")])
def test_a_way_out_of_the_page_is_said_in_words(application, monkeypatch, side_deg, words):
    sketch = cube_dialog(application, side_deg).sketch
    drawn = []
    real = QPainter.drawText
    monkeypatch.setattr(QPainter, "drawText", lambda *args: drawn.append(args[-1]) or real(*args))
    sketch.grab()
    assert words in drawn
    assert not inked(sketch, places_in_sketch(sketch)[0], 72 - 28)


def test_the_sketch_draws_a_wave_plate_flat(application):
    sketch = cube_dialog(application, 90.0).sketch
    plate_x, lens_x = places_in_sketch(sketch)[1:3]
    near_top = 72 - 28  # where a lens has narrowed towards its tip, and a plate has not
    assert inked(sketch, plate_x - 4, near_top) and inked(sketch, plate_x + 4, near_top)
    assert not inked(sketch, lens_x + 7, near_top)
    assert inked(sketch, plate_x + 4, 72) and not inked(sketch, plate_x + 9, 72 - 26)


def test_the_message_after_sending_fits_and_its_detail_is_in_the_tooltip(one_way):
    one_way.resize(1280, 840)
    one_way.return_pass.send(MIRROR, 1)
    one_way.recompute_and_redraw()
    one_way.update_slow_plots()
    status_bar = one_way.statusBar()
    message = status_bar.currentMessage()
    assert message == "The light goes back through 2 parts"
    assert (
        status_bar.toolTip() == "Change a part on either side of the mirror, and the other follows"
    )
    # The readouts at the right stay: the message has what they leave
    taken = one_way.glass_readout.sizeHint().width()
    assert 1.06 * status_bar.fontMetrics().horizontalAdvance(message) < status_bar.width() - taken
    status_bar.showMessage("something else")
    assert status_bar.toolTip() == ""
