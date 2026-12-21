"""GUI tests: the "Card" tab (#448), the light on an alignment card at a chosen plane."""

import dataclasses

import pytest

from raycrafter.core import alignment_card
from raycrafter.core.alignment_card import EVALUATION_PLANE
from raycrafter.core.examples import EXAMPLES
from raycrafter.core.footprint_diagram import IMAGE_PLANE
from raycrafter.core.model import OpticalModel
from raycrafter.gui.alignment_card_panel import diameter_text, note_text, ring_labels
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.main_window import MainWindow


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
    assert panel.property("headingValue").startswith("D4σ ⌀")


def test_the_card_is_offered_for_a_focusing_design_too(application):
    model = OpticalModel()
    model.state = EXAMPLES["4f scan system"]()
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
    assert asked[-1] == alignment_card.rays_per_field(fields, alignment_card.DRAG_TOTAL_RAYS)
    assert asked[-1] < alignment_card.rays_per_field(fields, alignment_card.SETTLED_TOTAL_RAYS)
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


def test_the_rings_are_numbered_and_the_unit_is_on_the_note():
    assert ring_labels(5.0) == ["5", "10", "15", "20", "25"]
    assert ring_labels(0.01) == ["10", "20", "30", "40", "50"]
    assert note_text(0.01).startswith("rings every 10 µm")
    assert "no diffraction" in note_text(2.0)
