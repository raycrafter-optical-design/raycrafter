"""GUI tests: a tissue phantom's scattered light in the side view and its angles in the phantom
panel (``gui.scattered_light``, ``gui.scatter_angle_plot``)."""

import time

import numpy as np

from raycrafter.core import scattered_collection
from raycrafter.gui.field_editor import PHANTOM_LIGHT
from tests.test_integration.gui.test_tissue_phantom import choose_light, phantom_window, settle


def wait_for_scattered_light(window, application, timeout_s: float = 60.0) -> None:
    start = time.monotonic()
    while window.scattered_light.is_busy() and time.monotonic() - start < timeout_s:
        application.processEvents()
        time.sleep(0.01)
    application.processEvents()


def band_top(window) -> np.ndarray:
    return np.asarray(window.scattered_light.upper.getData()[1])


def test_the_band_follows_the_phantom_and_goes_with_it(application):
    scattered_collection._kept.clear()
    window, editor = phantom_window(application)
    settle(window, application)
    assert not window.scattered_light.is_drawn()  # no phantom: no band

    choose_light(window, PHANTOM_LIGHT)
    window.model.set_emitter(depth_um=300.0, radius_um=25.0)
    settle(window, application)
    wait_for_scattered_light(window, application)
    assert window.scattered_light.is_drawn()
    first = band_top(window)
    assert first.size and np.all(np.isfinite(first))
    assert editor.angle_plot.acceptance_line.isVisible()
    assert "out of the objective: 90% within" in editor.angle_plot.caption.text()

    editor.phantom_boxes["scattering_length_um"].setValue(1000.0)
    settle(window, application)
    assert window.scattered_light.is_busy()  # worked out in the background
    wait_for_scattered_light(window, application)
    assert window.scattered_light.is_drawn()
    assert band_top(window)[0] < 0.5 * first[0]  # less scattering: narrower at the tissue top

    choose_light(window, True)  # object points: the phantom is taken away
    settle(window, application)
    assert window.model.state.tissue_phantom is None
    assert not window.scattered_light.is_drawn()
    window.close()


def test_a_stale_result_is_dropped(application):
    """A result for a design changed meanwhile is not drawn; the latest one is worked out."""
    window, editor = phantom_window(application)
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    light = window.scattered_light
    wait_for_scattered_light(window, application)
    light._on_computed(light.generation - 1, "an old design's")
    assert light.is_drawn() and not light.shown.unavailable_reason
    window.close()
