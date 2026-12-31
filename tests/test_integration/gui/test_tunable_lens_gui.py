"""GUI tests: the "Add custom ETL" tool, its form, and the power and focal length on the context bar."""

import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QValidator
from PyQt6.QtTest import QTest

from raycrafter.core import tunable_lens
from raycrafter.core.instruments import instrument_of
from raycrafter.gui.focal_length_box import INFINITY, FocalLengthBox
from raycrafter.gui.instrument_actions import InstrumentDialog
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import CUSTOM_FAMILY, Tool
from tests.act508 import act508_model

from .helpers import NARROW_SCREEN_PX, FakeClick, scene_point_on_axis


@pytest.fixture
def window(application, tmp_path):
    window = MainWindow(act508_model())
    window.model.parts_folder = tmp_path
    window.resize(1400, 900)
    window.show()
    application.processEvents()
    yield window
    window.close()


def place(window: MainWindow) -> None:
    """Save the ETL the form starts with, and put it 60 mm behind the bench's lens."""
    window.tool_palette.tool_actions[Tool.ADD_CUSTOM_ETL].trigger()
    window.tunable_lens_form.save_button.click()
    side_view = window.side_view
    z_mm = window.model.state.elements[0].back_z + 60.0
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, z_mm)))
    window.recompute_and_redraw()


def power_dpt(window: MainWindow) -> float:
    return instrument_of(window.model.state, 1).inputs["power_dpt"]


def test_it_is_under_custom_and_listed_apart_from_the_assemblies(window):
    assert Tool.ADD_CUSTOM_ETL in CUSTOM_FAMILY
    place(window)
    assert len(window.model.state.elements) == 3
    panel, tools = window.custom_parts_panel, window.tool_palette.tool_actions
    tools[Tool.ADD_ASSEMBLY].trigger()
    assert panel.chosen_part() is None
    tools[Tool.ADD_CUSTOM_ETL].trigger()
    assert panel.title_label.text() == "Custom ETLs"
    assert panel.chosen_part() == "ETL Ø16 -2 to 3 dpt"
    assert not panel.rename_button.isHidden() and not panel.delete_button.isHidden()


def test_the_form_says_what_the_lens_can_do_or_why_it_cannot_be_made(window):
    window.tool_palette.tool_actions[Tool.ADD_CUSTOM_ETL].trigger()
    form = window.tunable_lens_form
    assert "f = -500 mm, through no power, to f = 333.3 mm" in form.result_label.text()
    form.boxes["max_power_dpt"].setValue(-3.0)
    assert "above the smallest" in form.result_label.text()
    assert not form.save_button.isEnabled()
    form.boxes["max_power_dpt"].setValue(5.0)
    form.name_box.setText("Mine")
    form.save_button.click()
    assert window.custom_parts_panel.chosen_part() == "Mine"
    form.name_box.setText("Mine")
    form.save_button.click()
    assert form.result_label.text().startswith("Not saved")
    form.name_box.setText("Mine too")
    form.save_button.click()
    assert form.result_label.text().startswith("From f =")


def test_the_power_or_the_focal_length_is_set_on_the_bar(window):
    place(window)
    settings = window.instruments.settings
    power_box, focal_box = settings.boxes["power_dpt"], settings.focal_length_box
    assert focal_box.text() == f"{INFINITY} mm"
    text_px = focal_box.fontMetrics().horizontalAdvance("-10000.0 mm")
    assert focal_box.lineEdit().width() > text_px  # it was once 1 px wide, and blank
    assert (power_box.minimum(), power_box.maximum()) == (-2.0, 3.0)

    power_box.stepUp()
    assert power_dpt(window) == pytest.approx(0.1)
    assert focal_box.value() == pytest.approx(10000.0)
    focal_box.setValue(1234.5)
    assert power_dpt(window) == pytest.approx(1000.0 / 1234.5)  # not rounded to the power box
    assert power_box.value() == pytest.approx(0.81)
    focal_box.setValue(333.0)
    assert power_dpt(window) == 3.0

    focal_box.setValue(100.0)  # 10 dpt: refused, and both boxes say what it still is
    assert "from -2 to 3 dpt" in window.statusBar().currentMessage()
    assert power_dpt(window) == 3.0
    assert focal_box.value() == pytest.approx(333.3) and power_box.value() == 3.0

    focal_box.lineEdit().setText("inf mm")
    focal_box.interpretText()
    assert power_dpt(window) == 0.0
    assert settings.detach_button.isHidden() and not settings.inputs_button.isHidden()


def test_the_focal_length_box_takes_infinity_and_has_no_steps(application):
    box = FocalLengthBox()
    box.setRange(-1e6, 1e6)
    box.setSuffix(" mm")
    states = {
        text: box.validate(text, 0)[0] for text in ("inf", "in", f"{INFINITY} mm", "abc", "0")
    }
    assert states["inf"] == states[f"{INFINITY} mm"] == QValidator.State.Acceptable
    assert states["in"] == QValidator.State.Intermediate
    assert states["0"] == QValidator.State.Intermediate  # put back on Enter: not taken as infinity
    assert states["abc"] == QValidator.State.Invalid
    box.setValue(50.0)
    box.stepUp()
    assert box.value() == 50.0


def test_an_agent_that_makes_one_sees_it_listed(window):
    from raycrafter.gui.agent_link import AgentLink

    window.tool_palette.tool_actions[Tool.ADD_CUSTOM_ETL].trigger()
    link = AgentLink(window)
    link._run_on_model(
        "make_tunable_lens_part",
        {"min_power_dpt": 5.0, "max_power_dpt": 10.0, "diameter_mm": 8.0, "air_mm": 3.0},
    )
    assert window.custom_parts_panel.chosen_part() == "ETL Ø8 5 to 10 dpt"


def test_the_drawer_fits_a_narrow_window(window, application):
    window.resize(NARROW_SCREEN_PX, 700)
    window.tool_palette.tool_actions[Tool.ADD_CUSTOM_ETL].trigger()
    application.processEvents()
    assert window.width() <= NARROW_SCREEN_PX
    assert window.custom_drawer.width() < window.width()


def test_the_power_goes_on_changing_while_its_arrow_is_held_down(window):
    place(window)
    box = window.instruments.settings.boxes["power_dpt"]
    up_arrow = QPoint(box.width() - 6, 5)
    QTest.mousePress(box, Qt.MouseButton.LeftButton, pos=up_arrow)
    for _wait in range(100):  # at most 10 s, on a busy machine
        QTest.qWait(100)
        if power_dpt(window) > 0.35:
            break
    QTest.mouseRelease(box, Qt.MouseButton.LeftButton, pos=up_arrow)
    assert power_dpt(window) > 0.35


def test_the_inputs_dialog_refuses_a_lens_that_cannot_be_made_and_rounds_nothing(window):
    place(window)
    window.instruments.settings.focal_length_box.setValue(400.5)
    there = instrument_of(window.model.state, 1)
    dialog = InstrumentDialog(window, tunable_lens.KIND, there.inputs)
    assert dialog.input_values() == there.inputs  # OK with nothing changed changes nothing
    assert dialog.ok_button.isEnabled()
    dialog.boxes["min_power_dpt"].setValue(5.0)
    dialog.boxes["max_power_dpt"].setValue(8.0)
    assert "must be from 5 to 8 dpt" in dialog.heading.text()
    assert not dialog.ok_button.isEnabled()
    dialog.boxes["power_dpt"].lineEdit().selectAll()
    QTest.keyClicks(dialog.boxes["power_dpt"], "6")  # typed, not yet entered
    assert dialog.ok_button.isEnabled()
    assert dialog.input_values()["power_dpt"] == 6.0
