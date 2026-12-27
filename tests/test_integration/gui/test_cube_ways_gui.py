"""GUI tests: the light a cube sends the other way on the bench, and the light on the detector in the
footer, which follow a plate being turned (#592)."""

import itertools

import pytest

from raycrafter.core import light_on_target
from raycrafter.core.cube_ways import strength
from raycrafter.gui.main_window import MainWindow
from tests.test_unit.test_light_on_target import example
from tests.test_unit.test_polarisation import double_pass


def shown(bench, application, width_px: int = 1450, height_px: int = 900) -> MainWindow:
    """The window with a bench, settled, its image plane where the bench has it."""
    model = bench._tools.model
    image_z = model.state.image_z
    window = MainWindow(model)
    window.lock_focus_button.setChecked(False)
    window.resize(width_px, height_px)
    window.show()
    model.state.image_z = image_z
    window.recompute_and_redraw()
    window.update_slow_plots()
    application.processEvents()
    return window


@pytest.fixture
def window(application) -> MainWindow:
    return shown(example(0.0), application)


def words(marks) -> list[str]:
    return [label.text for label in marks.labels]


def turn_plate(window: MainWindow, steps: int) -> None:
    """Step the angle in the bar at the top, as its arrows do."""
    window.side_view.set_selected_element(0)
    box = window.context_bar.polarisation_settings.axis_box
    for _ in range(abs(steps)):
        box.stepBy(1 if steps > 0 else -1)
    window.update_timer.stop()  # draw now what the window draws at its next turn
    window.recompute_and_redraw()


# ------------------------------------------------------------------------- the footer


def test_the_light_on_the_detector_follows_each_step_of_the_plate(window, monkeypatch) -> None:
    before = window.collection_readout.text()
    assert before.startswith("On the detector ")
    monkeypatch.setattr(light_on_target, "_traced_landing", None)  # a trace would fail
    turn_plate(window, 3)
    window.slow_timer.stop()  # before the slow path has had its turn
    after = window.collection_readout.text()
    assert after != before
    light = light_on_target.follow_polarisation(window.model.state)
    assert after == light_on_target.readout_text(light)
    axis_deg = window.model.state.elements[0].polarisation.axis_deg
    assert f"{100.0 * light.polarisation:.1f}% left" in window.glass_readout.text(), axis_deg


def test_the_percentages_agree_with_the_footer(window) -> None:
    turn_plate(window, 2)
    (drawing,) = window.side_view.cube_ways.drawings
    light = window.model.compute_light_on_target()
    assert drawing.ways.ahead == pytest.approx(light.polarisation)
    assert sorted(words(window.side_view.cube_ways)) == sorted(
        [drawing.ways.ahead_text, drawing.ways.aside_text]
    )


def test_the_breakdown_counts_each_loss_once(window, application) -> None:
    window.model.set_source_power(20.0)
    window.recompute_and_redraw()
    window.update_slow_plots()
    readout = window.collection_readout
    assert readout.text().endswith(" mW")
    readout.show_dialog()
    table = readout.dialog.shares
    rows = [(table.item(r, 0).text(), table.item(r, 1).text()) for r in range(table.rowCount())]
    assert [name for name, _ in rows] == [
        "Rays that reach the detector",
        "Passed by glass and coatings",
        "Left by polarisation",
        "Light that lands",
        "Power, of 20.0 mW",
    ]
    assert not table.verticalScrollBar().isVisible()
    glass = readout.dialog.glass
    assert "Polarisation" not in [glass.item(r, 0).text() for r in range(glass.rowCount())]
    readout.dialog.close()


def test_polarisation_is_shown_without_any_glass(application) -> None:
    from raycrafter import Bench

    bench = Bench(empty=True)
    bench.set_source_polarisation("linear", 90.0)
    bench.add_mirror(z_mm=100.0)
    window = shown(bench, application)
    assert window.glass_readout.isVisible()
    assert window.glass_readout.text() == "Polarisation 100.0% left"


def test_a_power_can_be_given_beside_the_polarisation(window, application) -> None:
    row = window.field_editor.power_row
    assert row.power_box.text() == "not given"
    row.power_box.setValue(50.0)
    application.processEvents()
    assert window.model.state.source_power_mw == 50.0
    row.power_box.setValue(0.0)
    assert window.model.state.source_power_mw is None
    assert row.power_box.text() == "not given"


# ------------------------------------------------------------------------- the bench


def test_the_view_menu_switches_the_stubs_off_and_remembers(window) -> None:
    marks = window.side_view.cube_ways
    assert marks.isVisible() and window.cube_ways_action.isChecked()
    window.cube_ways_action.setChecked(False)
    assert not marks.isVisible() and not marks.labels
    assert not MainWindow(example()._tools.model).cube_ways_action.isChecked()
    window.cube_ways_action.setChecked(True)
    assert marks.isVisible() and marks.labels


@pytest.mark.parametrize("size", [(1450, 900), (1150, 700)])
def test_the_words_cover_neither_each_other_nor_captions(application, size) -> None:
    bench = double_pass(30.0, p_transmitted=0.95, s_turned=0.995)
    window = shown(bench, application, *size)
    marks = window.side_view.cube_ways
    assert words(marks) == ["5%", "95%", "24%", "76%"]
    for one, other in itertools.combinations([label.rect for label in marks.labels], 2):
        assert not one.intersects(other)
    for label in marks.labels:
        assert marks.boundingRect().contains(label.rect)
        assert not any(label.rect.intersects(box) for box in marks._captions_px())


def test_the_words_touch_no_plate_behind_the_cube(application) -> None:
    """ "95%" crossed the front of a quarter-wave plate 15 mm behind the cube by a few pixels."""
    bench = example()
    cube = bench.elements[-1]
    bench.add_polarisation_plate(
        "quarter_wave_plate",
        axis_deg=45.0,
        design_wavelength_nm=633.0,
        front_z_mm=cube.back_z_mm + 15.0,
    )
    marks = shown(bench, application, 1150, 850).side_view.cube_ways
    assert words(marks) == ["5%", "95%"]
    for label in marks.labels:
        assert not any(label.rect.intersects(marks._box_px(box)) for box in marks.elements_mm)


def test_the_folded_view_says_which_shares_are_of_the_way_back(application) -> None:
    window = shown(double_pass(30.0), application)
    window.folded.show_folded()
    window.recompute_and_redraw()
    application.processEvents()
    marks = window.folded.view.cube_ways
    assert words(marks) == ["back 25%", "back 75%"]
    (drawing,) = marks.drawings
    assert drawing.lines == [[]] and strength(drawing.ways.aside) > 0.0  # an arrow alone
    assert not window.folded.view.grab().isNull()


def test_a_share_stands_by_its_own_way_out_of_a_cube_met_twice(application) -> None:
    """The 95% going through stood over the cube, beside the light coming back out of its top."""
    bench = double_pass(45.0, p_transmitted=0.95, s_turned=0.995)
    window = shown(bench, application)
    window.folded.show_folded()
    window.recompute_and_redraw()
    application.processEvents()
    marks = window.folded.view.cube_ways
    assert {"back >99%", "back <1%", "5%"} <= set(words(marks))
    top_px = marks._to_pixels([[0.0, marks.drawings[0].half_cube_mm]])[0][1]
    for label in marks.labels:
        if label.text == "95%":
            assert label.rect.center().y() > top_px


def test_nothing_is_drawn_without_a_cube(application) -> None:
    bench = example()
    bench.delete_element(1)
    window = shown(bench, application)
    assert not window.side_view.cube_ways.isVisible()
