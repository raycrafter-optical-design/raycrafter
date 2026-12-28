"""GUI tests: the "Card" tab (#448), the light on an alignment card at a chosen plane."""

import dataclasses
import re

import pyqtgraph as pg
import pytest

from raycrafter.core import alignment_card
from raycrafter.core.alignment_card import (
    EVALUATION_PLANE,
    AlignmentCardResult,
    default_card_plane,
)
from raycrafter.core.examples import EXAMPLES, scan_relay
from raycrafter.core.footprint_diagram import IMAGE_PLANE
from raycrafter.core.model import OpticalModel
from raycrafter.gui.alignment_card_panel import (
    diameter_text,
    glowing_picture,
    length_text,
    ring_labels,
)
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool


@pytest.fixture
def window(application):
    model = OpticalModel()
    model.state = EXAMPLES["Galilean beam expander"]()
    window = MainWindow(model)
    window.show()
    settle(window)
    window.set_analysis_mode(Mode.FIELD)
    window.show_tab(window.alignment_card_panel)
    yield window
    window.close()


def settle(window: MainWindow) -> None:
    """Redraw, then bring the slower plots up to date, as happens once changes settle."""
    window.recompute_and_redraw()
    window.slow_timer.stop()
    window.update_slow_plots()


def plane_keys(window: MainWindow) -> list[str]:
    box = window.alignment_card_panel.plane_box
    return [box.itemData(row) for row in range(box.count())]


def test_the_card_is_beside_the_footprints_and_shows_the_beam(window):
    panel = window.alignment_card_panel
    pane = window.tabs_holding(panel)
    assert pane is window.tabs_holding(window.footprint_diagram_panel)
    assert pane.tabText(pane.indexOf(panel)) == "Card"
    assert window.is_in_front(panel)
    result = panel.result
    assert result.plane.key == IMAGE_PLANE
    assert result.lights and not result.unavailable_reason
    assert panel.property("headingValue") == diameter_text(result)
    assert re.fullmatch(r"beam Ø \d+\.\d mm", panel.property("headingValue"))


def test_the_card_is_offered_for_a_focusing_design_too(application):
    model = OpticalModel()
    model.state = scan_relay()
    model.state.image_z -= 50.0  # not on any focus
    window = MainWindow(model)
    window.show()
    settle(window)
    window.show_tab(window.alignment_card_panel)
    assert window.is_in_front(window.alignment_card_panel)
    window.close()


def test_the_drop_down_offers_the_evaluation_plane_once_it_is_separate(window, application):
    assert plane_keys(window)[0] == IMAGE_PLANE
    assert EVALUATION_PLANE not in plane_keys(window)
    window.evaluation_bar.separate_box.setChecked(True)
    settle(window)
    assert plane_keys(window)[1] == EVALUATION_PLANE
    panel = window.alignment_card_panel
    assert panel.result.plane.key == EVALUATION_PLANE  # followed while none was picked
    assert panel.result.z_mm == pytest.approx(window.model.evaluation_z())


def test_a_chosen_plane_is_kept_and_drawn(window, application):
    panel = window.alignment_card_panel
    lens_key = plane_keys(window)[1]
    panel.plane_box.setCurrentIndex(1)
    panel.plane_box.activated.emit(1)
    assert panel.result.plane.key == lens_key
    settle(window)
    assert panel.plane_box.currentData() == lens_key
    assert panel.result.plane.key == lens_key


def test_the_card_follows_a_drag_with_fewer_rays(window, application, monkeypatch):
    panel = window.alignment_card_panel
    # Four fields: a field's share of the drag's rays is then below its settled share.
    window.model.state.fields += [
        dataclasses.replace(window.model.state.fields[0], angle_deg=angle) for angle in (1, 2, 3)
    ]
    asked = []
    compute = window.model.compute_alignment_card
    monkeypatch.setattr(
        window.model,
        "compute_alignment_card",
        lambda plane, rays: asked.append(rays) or compute(plane, rays),
    )
    monkeypatch.setattr(window, "is_dragging", lambda: True)
    window.model.state.image_z += 30.0
    window.recompute_and_redraw()
    assert panel.result.z_mm == pytest.approx(window.model.state.image_z)
    fields = len(window.model.state.fields)
    assert asked[-1] == alignment_card.DRAG_TOTAL_RAYS
    per_field = alignment_card.rays_per_field
    assert per_field(fields, asked[-1]) < per_field(fields, alignment_card.SETTLED_TOTAL_RAYS)
    window.slow_timer.stop()


def test_there_is_no_card_with_a_tissue_phantom(window, application):
    panel = window.alignment_card_panel
    window.model.set_tissue_phantom("ZINTER_2011_LS50")
    window.recompute_and_redraw()
    window.slow_timer.stop()
    assert window.tabs_holding(panel) is None  # its light would not be the phantom's
    window.model.clear_tissue_phantom()
    window.recompute_and_redraw()
    window.slow_timer.stop()
    assert window.tabs_holding(panel) is not None


def test_the_rings_are_every_5_mm_across_up_to_25_mm():
    assert ring_labels() == ["5", "10", "15", "20", "25"]


@pytest.mark.parametrize(
    ("length_mm", "text"),
    [
        (12.04, "12.0 mm"),
        (1.0, "1.0 mm"),
        (0.99996, "1.0 mm"),  # rounds to 1000.0 µm: given in mm
        (0.1573, "157.3 µm"),
        (0.00104, "1.0 µm"),
        (0.00094, "<1 µm"),
        (1.57e-7, "<1 µm"),  # a perfect focus: no silly digits
    ],
)
def test_beam_widths_are_given_to_a_tenth_and_not_below_a_micron(length_mm, text):
    assert length_text(length_mm) == text


def width_reading(x_mm: float, y_mm: float) -> str:
    """The heading of a card whose selected field's beam is this wide along x and y."""
    result = AlignmentCardResult(default_card_plane(galilean_state()), 0.0)
    result.diameter_x_mm, result.diameter_y_mm = x_mm, y_mm
    return diameter_text(result)


def galilean_state():
    return EXAMPLES["Galilean beam expander"]()


@pytest.mark.parametrize(
    ("x_mm", "y_mm", "text"),
    [
        (1.57e-7, 3.2e-8, "beam Ø <1 µm"),  # a paraxial lens's focus: not "<1 µm × <1 µm"
        (0.15732, 0.15738, "beam Ø 157.4 µm"),
        (12.04, 12.06, "beam Ø 12.1 mm"),  # within 1 %: one number, the larger
        (12.0, 9.8, "beam 12.0 × 9.8 mm"),
        (1.2, 0.5, "beam 1.2 mm × 500.0 µm"),
        (0.0004, 0.005, "beam <1 µm × 5.0 µm"),
    ],
)
def test_a_round_beam_has_one_width(x_mm, y_mm, text):
    assert width_reading(x_mm, y_mm) == text


def test_the_card_has_no_text_but_its_ring_numbers(window):
    """Rob, 261221: nothing written on the card changes; the plane is in the drop-down."""
    items = window.alignment_card_panel.plot_widget.getPlotItem().items
    texts = sorted(item.textItem.toPlainText() for item in items if isinstance(item, pg.TextItem))
    assert texts == sorted(ring_labels())


def test_the_laser_power_example_opens_with_its_plate_ready_to_turn(application):
    window = MainWindow()
    window.resize(1280, 800)  # in a narrow one the bar puts its settings away
    window.show()
    window.tools.choose_tool(Tool.ADD_PARAXIAL_LENS)  # whatever was in use before
    window.files.new_from_example("Laser power control, half-wave plate and cube")
    settle(window)
    tools = window.tools
    assert tools.tool is Tool.MOVE and tools.polarisation_tool.selected_index() == 0
    settings = tools.polarisation_tool.settings
    assert settings.axis_box.isVisibleTo(window)
    settings.axis_box.setValue(80.0)
    settle(window)
    assert window.model.state.elements[0].polarisation.axis_deg == 80.0
    window.close()


def test_the_card_dims_as_a_half_wave_plate_is_turned(application):
    window = MainWindow()
    window.files.new_from_example("Laser power control, half-wave plate and cube")
    panel = window.alignment_card_panel
    brightest, headings = [], []
    for plate_deg in (90.0, 67.5, 45.0):
        window.model.set_polarisation_plate(0, {"axis_deg": plate_deg})
        settle(window)
        brightest.append(glowing_picture(panel.result).max())
        headings.append(panel.property("headingValue"))
    window.close()
    assert brightest[0] > 1.5 * brightest[1] > 3.0 * brightest[2]
    assert [each.split(", ")[1] for each in headings] == [
        "95 % of light",
        "48 % of light",
        "1 % of light",
    ]
