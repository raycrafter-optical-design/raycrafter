"""The context bar's coating of a lens the catalogue does not know (#316)."""

import math

import pytest

from raycrafter.core.lens_coating import FIXED_REFLECTANCE, MGF2, UNKNOWN, make_coating
from raycrafter.core.model import OpticalModel
from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import PlacedLens
from raycrafter.gui.main_window import MainWindow

from .helpers import NARROW_SCREEN_PX, WIDEST_MINIMUM_PX, element_menu_action


def imported_lens(z: float, **settings) -> PlacedLens:
    surfaces = [LensSurface(80.0, 4.0, "N-BK7"), LensSurface(-80.0, 0.0, "air")]
    return PlacedLens(f"Imported lens at {z:g}", surfaces, 10.0, z, **settings)


@pytest.fixture
def window(application):
    """A window with two imported lenses and a catalogue lens, wide as a small laptop's."""
    model = OpticalModel(empty=True)
    model.append_element(imported_lens(50.0))
    model.append_element(imported_lens(70.0))
    model.add_lens("LA1509-A")
    window = MainWindow(model)
    window.resize(NARROW_SCREEN_PX, 800)
    window.show()
    window.finish_pending_redraw()
    window.update_slow_plots()
    yield window
    window.close()


def select(window, application, index: int) -> None:
    window.tools.select_element(window.model.state.elements[index])
    application.processEvents()


def choose(settings, kind: str) -> None:
    """Choose a coating as a click in the drop-down does."""
    row = settings.coating_box.findData(kind)
    assert row >= 0
    settings.coating_box.setCurrentIndex(row)
    settings.coating_box.activated.emit(row)


def test_only_a_lens_of_unknown_coating_shows_the_control(window, application):
    bar = window.context_bar
    select(window, application, 0)
    assert bar.pages.currentWidget() is bar.lens_coating_page.parentWidget()
    assert bar.lens_coating_settings.isVisible()
    assert bar.lens_coating_settings.coating_box.currentData() == UNKNOWN
    select(window, application, 2)  # the catalogue states its coating
    assert bar.pages.currentWidget() is bar.empty_page.parentWidget()


def test_choosing_a_coating_moves_nothing_and_shows_the_number_it_needs(window, application):
    select(window, application, 0)
    settings = window.context_bar.lens_coating_settings
    controls = (settings, settings.coating_box, settings.number_place)
    before = [control.geometry() for control in controls]
    for kind, shown in (
        (MGF2, settings.wavelength_box),
        (FIXED_REFLECTANCE, settings.reflectance_box),
        ("Thorlabs A", None),
    ):
        choose(settings, kind)
        application.processEvents()
        for box in (settings.wavelength_box, settings.reflectance_box):
            assert box.isVisible() == (box is shown), kind
        assert [control.geometry() for control in controls] == before
        assert window.model.state.elements[0].coating.kind == kind


def test_a_coating_is_one_undo_step_and_traces_nothing(window, application, monkeypatch):
    select(window, application, 0)
    settings = window.context_bar.lens_coating_settings
    readout = window.glass_readout
    before = readout.text()
    drawn = window.drawn_traces
    redraws = []
    monkeypatch.setattr(window, "recompute_and_redraw", lambda: redraws.append(1))

    choose(settings, MGF2)
    settings.wavelength_box.setValue(600.0)  # joined with the choice, as made in one go
    assert window.model.state.elements[0].coating == make_coating(MGF2, 600.0)
    assert window.tools.lens_coating.timer.isActive()
    window.slow_timer.stop()
    window.tools.lens_coating.refresh_light()
    assert readout.text() != before
    assert not redraws and window.drawn_traces is drawn
    assert window.settled_trace[0] == window.model.evaluated_state()  # the spots still hold

    monkeypatch.undo()
    window.undo()
    application.processEvents()
    assert window.model.state.elements[0].coating is None


def test_the_glass_window_names_the_coating(window, application):
    window.glass_readout.show_dialog()
    table = window.glass_readout.dialog.table
    coatings = [table.item(row, 3).text() for row in range(table.rowCount())]
    assert coatings == ["Assumed uncoated (coating unknown)"] * 2 + ["A: 350-700 nm", ""]
    window.tools.lens_coating.set_coating(0, make_coating(MGF2))
    window.slow_timer.stop()
    window.tools.lens_coating.refresh_light()
    assert table.item(0, 3).text() == "MgF2, quarter wave at 550 nm"


def test_the_lens_menu_gives_a_coating_to_the_whole_assembly(window, application):
    model = window.model
    coating = make_coating("Thorlabs A")
    model.set_lens_coating(0, coating)
    name = "Use coating for whole assembly"
    with pytest.raises(AssertionError):
        element_menu_action(window, 0, name)  # in no assembly
    model.make_assembly(0, 2)
    with pytest.raises(AssertionError):
        element_menu_action(window, 2, name)  # the catalogue lens has its own
    element_menu_action(window, 0, name).trigger()
    assert [lens.coating for lens in model.state.lenses] == [coating, coating, None]


def test_a_flat_or_rectangular_lens_has_it_beside_its_own_settings(application):
    model = OpticalModel(empty=True)
    flat = [LensSurface(math.inf, 2.0, "N-BK7"), LensSurface(math.inf, 0.0, "air")]
    model.append_element(PlacedLens("Imported plate", flat, 12.5, 20.0))
    model.append_element(imported_lens(50.0, rectangle_mm=(30.0, 20.0)))
    window = MainWindow(model)
    window.resize(NARROW_SCREEN_PX, 800)
    window.show()
    bar = window.context_bar
    for index, settings in enumerate((bar.plate_coating_settings, bar.lens_turn_coating_settings)):
        select(window, application, index)
        assert settings.isVisible()
        choose(settings, "Uncoated")
        assert window.model.state.elements[index].coating == make_coating("Uncoated")
        assert window.width() == NARROW_SCREEN_PX and window.design_bar.isVisible()
        assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX
    window.close()
