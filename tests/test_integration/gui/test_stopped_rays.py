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


def test_an_open_iris_is_as_wide_as_the_rays_that_reach_it_not_their_stand_ins():
    model = OpticalModel(empty=True)
    model.add_lens("AC254-050-A")
    DesignTools(model).set_field(0, diameter_mm=25.43)  # the outermost rays miss the lens
    model.autofocus()
    model.add_aperture(None)
    sizes = [
        trace_fast(model.state, fan_along=along).aperture_open_diameters_mm[1] for along in "yx"
    ]

    assert sizes == pytest.approx([18.991, 18.991], abs=0.001)


def test_the_side_view_draws_the_crosses(application):
    model = OpticalModel(empty=True)
    model.add_lens("AC254-050-A")
    DesignTools(model).set_field(0, diameter_mm=30.0)
    window = MainWindow(model)
    window.show()
    window.finish_pending_redraw()
    crosses = len(window.side_view.stopped_marks.data)
    window.close()

    assert crosses == 2
