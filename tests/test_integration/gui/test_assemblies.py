"""GUI tests: plossl pairs, assemblies and replacing lenses."""

from PyQt6.QtWidgets import QInputDialog, QMessageBox

from raycrafter.gui.lens_browser import ALL_COATINGS
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from raycrafter.gui.user_part_dialog import UserPartDialog
from tests.act508 import act508_model

from .helpers import FakeClick, element_menu_action, scene_point_on_axis


def test_make_plossl_says_why_a_pair_does_not_fit(application):
    window = MainWindow(act508_model())
    window.model.insert_element(window.model.make_paraxial_lens(100.0, 90.0))  # just in front
    window.show_new_design()

    window.make_plossl(1)
    assert len(window.model.state.elements) == 2
    assert "does not fit" in window.statusBar().currentMessage()
    assert not element_menu_action(window, 0, "Make Plossl").isEnabled()  # paraxial
    window.close()


def test_locked_lenses_become_an_assembly_that_flips_saves_and_is_placed_again(
    application, monkeypatch, tmp_path
):
    window = MainWindow(act508_model())
    window.model.parts_folder = tmp_path
    window.show()
    window.model.add_lens("LA1509-A")
    window.side_view.rebuild_element_graphics()
    window.request_update()
    application.processEvents()

    menu_texts = lambda: [action.text() for action in window.build_element_menu(0).actions()]  # noqa: E731
    make_assembly = element_menu_action(window, 0, "Make assembly")
    assert not make_assembly.isEnabled()
    window.set_gap_locked(0, True)
    element_menu_action(window, 0, "Make assembly").trigger()
    assert window.model.assembly_name(1) == "Assembly 1"
    assert "Flip assembly\tF" in menu_texts() and "Split assembly" in menu_texts()

    window.flip_lens(0)  # F on a lens in an assembly flips all of it
    application.processEvents()
    assert [lens.part_number for lens in window.model.state.elements] == [
        "LA1509-A",
        "ACT508-200-A",
    ]

    monkeypatch.setattr(
        "raycrafter.gui.element_commands.QInputDialog.getText", lambda *_args, **_kw: ("Pair", True)
    )
    window.save_as_user_part(0)
    assert [part.name for part in window.model.user_parts()] == ["Pair"]

    window.tool_palette.tool_actions[Tool.ADD_ASSEMBLY].trigger()  # starts placing the part
    placement = window.side_view.placement
    assert placement is not None and placement.name == "Pair" and len(placement.ghosts) == 2
    window.side_view.on_scene_clicked(FakeClick(scene_point_on_axis(window.side_view, 40.0)))
    assert window.side_view.placement is None  # no second copy follows
    assert window.tool_palette.current_tool() == Tool.MOVE
    assert len(window.model.state.elements) == 4
    assert window.model.assembly_name(0) == "Pair" and window.model.assembly_name(1) == "Pair"
    assert len(window.side_view.element_graphics) == 4
    window.close()


def test_user_parts_are_renamed_and_deleted_from_the_custom_drawer(
    application, monkeypatch, tmp_path
):
    """Issue #62, #368: Rename and the red cross under the drawer's list; the cross asks first.
    Saved assemblies have a tool of their own, Custom > Add saved assembly."""
    window = MainWindow(act508_model())
    window.model.parts_folder = tmp_path
    window.model.add_lens("LA1509-A")
    window.model.make_assembly(0, 1)
    window.model.save_user_part(0, "first")
    window.model.save_user_part(0, "second")
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_CUSTOM_LENS].trigger()
    panel = window.custom_parts_panel
    assert [row.text(0) for row in panel.rows()] == ["No custom lenses yet"]
    window.tool_palette.tool_actions[Tool.ADD_ASSEMBLY].trigger()
    assert not window.custom_drawer.isHidden()
    assert panel.title_label.text() == "Saved assemblies" and panel.shown_form() is None
    assert not panel.form_scroll.isVisible()
    rows = [row.text(0) for row in panel.rows()]
    assert [row.split("  (")[0] for row in rows] == ["first", "second"]
    assert panel.chosen_part() == "first"

    monkeypatch.setattr(
        "raycrafter.gui.custom_part_actions.QInputDialog.getText",
        lambda *_args, **_kw: ("third", True),
    )
    panel.rename_button.click()
    assert panel.chosen_part() == "third"
    assert window.side_view.placement.name == "third"  # the ghost is of the renamed part
    assert window.tool_palette.current_tool() == Tool.ADD_ASSEMBLY

    answers = [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]
    monkeypatch.setattr(
        "raycrafter.gui.custom_part_actions.QMessageBox.question", lambda *_args: answers.pop(0)
    )
    panel.delete_button.click()  # answered No
    assert len(window.model.user_parts()) == 2
    panel.delete_button.click()
    assert [part.name for part in window.model.user_parts()] == ["second"]
    assert window.side_view.placement.name == "second"

    answers.append(QMessageBox.StandardButton.Yes)
    panel.delete_button.click()
    assert window.model.user_parts() == [] and window.side_view.placement is None
    assert not panel.rename_button.isEnabled() and not panel.delete_button.isEnabled()
    assert window.tool_palette.current_tool() == Tool.ADD_ASSEMBLY
    assert len(window.model.state.elements) == 2

    window.tools.escape()
    assert window.custom_drawer.isHidden()
    window.close()


def test_replacing_a_lens_from_the_lens_menu(application, monkeypatch):
    """Issue #63: "Replace with same f…" lists suitable lenses and swaps one in place."""
    window = MainWindow(act508_model())  # one ACT508-200-A, beam at 555 nm
    menu_texts = [action.text() for action in window.build_element_menu(0).actions()]
    assert {"Replace with same f…", "Swap lens…", "Replace with paraxial"} <= set(menu_texts)

    browser = window.lens_browser
    browser.search_box.setText("LA1")  # the user's own filters, put back afterwards
    element_menu_action(window, 0, "Replace with same f…").trigger()
    assert browser.replacing and not window.catalogue_drawer.isHidden()
    shown = {item.text(0): item for item in browser._lens_items()}
    focal_lengths = [float(item.text(1)) for item in shown.values()]
    assert focal_lengths and all(180.0 <= f <= 220.0 for f in focal_lengths)
    assert not any(part.endswith("-B") or part.endswith("-C") for part in shown)
    assert all(item.isExpanded() for item in browser._group_items())  # just scroll to choose
    assert window.side_view.placement is None  # choosing a lens makes no ghost here
    assert browser.select_part_number("AC254-200-A")
    browser.replace_button.click()
    assert not browser.replacing and window.tool_palette.current_tool() == Tool.MOVE
    assert browser.search_box.text() == "LA1"
    assert [lens.part_number for lens in window.model.state.elements] == ["AC254-200-A"]
    assert len(window.side_view.element_graphics) == 1

    element_menu_action(window, 0, "Replace with paraxial").trigger()
    assert window.model.state.elements[0].part_number == "Paraxial f=+200.2 mm"
    assert not element_menu_action(window, 0, "Replace with paraxial").isEnabled()
    window.close()


def test_replacing_one_lens_of_a_plossl_pair_asks_first(application, monkeypatch):
    window = MainWindow(act508_model())
    window.make_plossl(0)

    browser = window.lens_browser
    coatings = browser.filter_controls.coating_combo

    def choose_and_replace():
        window.replacer.replace_with_catalogue_lens(1, same_focal_length=False)
        coatings.setCurrentIndex(coatings.findText(ALL_COATINGS))
        assert browser.select_part_number("AC508-150-A")
        browser.replace_button.click()

    monkeypatch.setattr(window.replacer, "ask_about_plossl_pair", lambda **_kwargs: None)
    choose_and_replace()  # cancelled
    assert [lens.part_number for lens in window.model.state.elements] == ["ACT508-200-A"] * 2

    monkeypatch.setattr(window.replacer, "ask_about_plossl_pair", lambda **_kwargs: "both")
    choose_and_replace()
    assert [lens.part_number for lens in window.model.state.elements] == ["AC508-150-A"] * 2
    assert window.model.in_plossl_pair(0)
    window.close()


def test_a_single_lens_is_saved_as_a_user_part_from_its_menu(application, monkeypatch, tmp_path):
    """Issue #90: the menu asks for the vendor and part number too."""
    window = MainWindow(act508_model())  # one ACT508-200-A
    window.model.parts_folder = tmp_path
    dialog = UserPartDialog(window, window.model.state.elements[0])
    assert dialog.answers() == ("ACT508-200-A", "Thorlabs", "ACT508-200-A")

    monkeypatch.setattr(UserPartDialog, "ask", lambda *_args: ("My lens", "Thorlabs", ""))
    element_menu_action(window, 0, "Save as user part…").trigger()
    (part,) = window.model.user_parts()
    assert part.name == "My lens" and len(part.elements) == 1

    window.tool_palette.tool_actions[Tool.ADD_CUSTOM_LENS].trigger()
    window.side_view.on_scene_clicked(FakeClick(scene_point_on_axis(window.side_view, 40.0)))
    assert len(window.model.state.elements) == 2
    assert all(element.assembly_id is None for element in window.model.state.elements)
    window.close()


def test_an_assembly_is_named_from_the_menu_of_any_of_its_elements(application, monkeypatch):
    """#109: "Name assembly…" appears only in an assembly; the name tags its lenses."""
    window = MainWindow(act508_model())
    window.show()
    window.model.add_lens("LA1509-A")
    window.side_view.rebuild_element_graphics()
    window.request_update()
    application.processEvents()
    texts = [action.text() for action in window.build_element_menu(0).actions()]
    assert "Name…" in texts and "Name assembly…" not in texts

    window.set_gap_locked(0, True)
    window.make_assembly(0)
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **options: ("Relay", True))
    element_menu_action(window, 1, "Name assembly…").trigger()
    window.recompute_and_redraw()
    assert window.model.assembly_name(0) == "Relay"
    window.side_view.set_hovered_element(0)
    assert window.side_view.name_tag.toPlainText().endswith("· Relay")
    window.close()
