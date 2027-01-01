"""The drawn rays at the edge of an aperture (``core.stopped_rays``)."""

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel
from raycrafter.core.analysis import trace_fast
from raycrafter.core.stopped_rays import stopped_ends
from raycrafter.gui.main_window import MainWindow


def rays_through(diameter_mm: float) -> tuple[list[bool], int]:
    """Which drawn rays of a beam get through the Avocado (an opening 20 mm across at 800 nm, less a
    few um), and how many crosses are drawn."""
    model = OpticalModel(empty=True)
    model.add_lens("Pacific Optica Avocado", "Whitebox")
    DesignTools(model).set_field(0, diameter_mm=diameter_mm, wavelength_nm=800.0)
    model.autofocus()
    (paths,) = trace_fast(model.state).paths
    return np.isfinite(paths.y[-1]).tolist(), len(stopped_ends(paths.z, paths.y)[0])


@pytest.mark.parametrize("diameter_mm", [19.0, 20.0])
def test_a_beam_that_just_fills_a_lens_is_drawn_whole(diameter_mm):
    assert rays_through(diameter_mm) == ([True] * 5, 0)


def test_a_ray_well_outside_is_still_stopped_and_marked():
    assert rays_through(21.0) == ([False, True, True, True, False], 2)


def test_a_click_on_a_cross_is_left_for_the_lens_under_it(application):
    window = MainWindow()
    window.show()
    marks = window.side_view.stopped_marks
    marks.setData([10.0], [5.0])

    class Click:
        ignored = False

        def ignore(self):
            self.ignored = True

    click = Click()
    marks.mouseClickEvent(click)
    window.close()
    assert click.ignored
