"""GUI tests: the teaching overlays on the side view (#85)."""

import pytest

from raycrafter.core.overlays import GROUPS, LENGTHS, RAYS
from raycrafter.gui.main_window import MainWindow


@pytest.fixture
def window(application):
    window = MainWindow()
    window.show()
    window.model.state.fields[0].angle_deg = 2.0
    window.recompute_and_redraw()
    yield window
    window.close()


def test_switched_off_they_cost_nothing(window, monkeypatch):
    calls = []
    monkeypatch.setattr(window.model, "compute_annotations", lambda: calls.append(1))
    window.recompute_and_redraw()
    assert calls == [] and window.side_view.teaching.items == []


def test_each_group_draws_its_own_and_fades_the_rays(window):
    overlays = window.side_view.teaching
    window.teaching_actions[RAYS].setChecked(True)
    rays_only = len(overlays.items)
    assert rays_only >= 3  # chief and two marginal rays, at least
    assert window.side_view.ray_curves[0].opts["pen"].color().alphaF() < 0.5
    for group in GROUPS:
        window.teaching_actions[group].setChecked(True)
    assert len(overlays.items) > rays_only
    tips = {item.toolTip() for item in overlays.items}
    assert any(tip.startswith("Chief ray") for tip in tips)
    assert any(tip.startswith("Effective focal length") for tip in tips)

    for group in GROUPS:
        window.teaching_actions[group].setChecked(False)
    assert overlays.items == []
    assert window.side_view.ray_curves[0].opts["pen"].color().alphaF() == 1.0


def test_they_follow_the_design(window):
    window.teaching_actions[LENGTHS].setChecked(True)
    labels = lambda: sorted(  # noqa: E731
        item.toPlainText()
        for item in window.side_view.teaching.items
        if hasattr(item, "toPlainText")
    )
    before = labels()
    window.model.state.image_z += 20.0
    window.recompute_and_redraw()
    assert labels() != before
