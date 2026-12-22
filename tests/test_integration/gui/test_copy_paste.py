"""GUI tests: copying an element on the bench and pasting it."""

from PyQt6.QtGui import QKeySequence

from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

from .helpers import FakeClick, element_menu_action, scene_point_on_axis


def _paste_at(window: MainWindow, z_mm: float) -> None:
    window.clipboard.paste_action.trigger()
    side_view = window.side_view
    assert side_view.placement is not None
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, z_mm)))
    assert side_view.placement is None


def test_copy_and_paste_a_selected_lens(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    state = window.model.state

    window.clipboard.paste_action.trigger()  # nothing copied yet
    assert window.side_view.placement is None

    window.side_view.set_selected_element(0)
    window.clipboard.copy_action.trigger()
    original_z = state.elements[0].z
    for _paste in range(2):  # one copy may be pasted again and again
        _paste_at(window, state.elements[-1].back_z + 30.0)

    assert [lens.part_number for lens in state.elements] == ["ACT508-200-A"] * 3
    assert len({lens.element_id for lens in state.elements}) == 3
    assert state.elements[0].z == original_z
    assert window.tool_palette.current_tool() == Tool.MOVE
    assert window.side_view.selected_index == 2
    window.close()


def test_copy_from_the_menu_takes_the_whole_assembly(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    state = window.model.state
    window.make_plossl(0)

    keys = QKeySequence(QKeySequence.StandardKey.Copy).toString(
        QKeySequence.SequenceFormat.NativeText
    )
    element_menu_action(window, 1, f"Copy\t{keys}").trigger()
    _paste_at(window, state.elements[-1].back_z + 30.0)

    assert len(state.elements) == 4
    first_id, second_id = state.elements[0].assembly_id, state.elements[2].assembly_id
    assert second_id is not None and second_id != first_id
    assert state.elements[3].assembly_id == second_id
    assert state.assembly_names[second_id] == state.assembly_names[first_id]
    window.close()


def test_a_pasted_instrument_is_live(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    state = window.model.state
    window.model.add_instrument("relay_4f")
    window.side_view.rebuild_element_graphics()

    window.clipboard.copy_element(1)
    count = len(state.elements)
    _paste_at(window, state.elements[-1].back_z + 50.0)

    assert len(state.elements) == count + (count - 1)
    assert len(state.instruments) == 2
    window.close()
