"""Tests of ``compute_mtf``'s workarounds for Optiland's FFT MTF, and where there is no MTF."""

import numpy as np
import pytest
from optiland.mtf import FFTMTF
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import mtf as mtf_module
from raycrafter.core.model import OpticalModel
from raycrafter.report import build_report_html, figures

WAVELENGTH_NM = 587.6


def stopped_down_lens(aperture_radius_mm: float) -> Optic:
    """A 100 mm singlet with a 10 mm pupil, of which only a central disc gets through."""
    optic = Optic()
    optic.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    optic.surfaces.add(
        index=1,
        radius=102.4,
        thickness=3.58,
        material="N-BK7",
        is_stop=True,
        aperture=RadialAperture(r_max=aperture_radius_mm),
    )
    optic.surfaces.add(index=2, radius=-102.4, thickness=98.806)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(WAVELENGTH_NM / 1000.0, is_primary=True)
    return optic


def test_a_clipped_beam_has_the_cutoff_of_the_light_that_gets_through():
    bench = Bench(empty=True)
    bench.add_lens("AC254-200-A", front_z_mm=100.0)
    bench.add_aperture(60.0, 8.0)
    bench.set_field(0, diameter_mm=20.0, wavelength_nm=WAVELENGTH_NM)
    bench.autofocus()

    mtf = mtf_module.compute_mtf(bench.state())

    # 2 NA / wavelength, with NA = half the 8 mm that gets through over the focal length.
    assert mtf.frequency[-1] == pytest.approx(8.0 / 200.0 / (WAVELENGTH_NM * 1e-6), rel=0.02)


def test_optiland_still_needs_the_pupil_shrunk():
    # Fails once Optiland's cutoff follows the aperture: then review the workaround.
    open_cutoff = FFTMTF(stopped_down_lens(5.0)).max_freq
    clipped_cutoff = FFTMTF(stopped_down_lens(2.5)).max_freq

    assert clipped_cutoff == pytest.approx(open_cutoff, rel=1e-6)


@pytest.mark.parametrize(
    ("part_number", "diameter_mm"),
    [
        ("AC254-100-A", 20.0),  # Optiland cannot get a working f-number
        ("LC1715", 5.0),  # Optiland gets no rays for the wavefront
    ],
)
def test_rays_that_cannot_be_traced_give_an_empty_result(part_number, diameter_mm):
    bench = Bench(empty=True)
    bench.add_lens(part_number)
    bench.set_field(0, diameter_mm=diameter_mm, angle_deg=80.0)

    assert not mtf_module.compute_mtf(bench.state()).frequency.size


@pytest.mark.parametrize("function_name", ["FFTMTF", "_optic_for_mtf"])
def test_other_errors_are_not_hidden(monkeypatch, function_name):
    def fail(*args, **kwargs):
        raise ValueError("something else went wrong")

    monkeypatch.setattr(mtf_module, function_name, fail)

    with pytest.raises(ValueError, match="something else went wrong"):
        mtf_module.compute_mtf(Bench().state())


def ideal_lens(focal_length_mm: float, diameter_mm: float, image_distance_mm: float) -> Bench:
    bench = Bench(empty=True)
    bench.add_paraxial_lens(focal_length_mm, 100.0)
    bench.set_field(0, diameter_mm=diameter_mm)
    bench.set_image_z(100.0 + image_distance_mm)
    return bench


@pytest.mark.parametrize("name", ["4f scan system", "Galilean beam expander"])
def test_a_collimated_output_has_no_mtf_and_every_front_end_says_why(name):
    """It was drawn as spikes under a diffraction limit that did not apply (#126)."""
    model = OpticalModel()
    model.new_design_from_example(name)
    reason = "No MTF: the output is collimated"

    result = model.compute_mtf()
    assert result.unavailable_reason == reason and not result.frequency.size
    assert model.unavailable_analyses()["mtf"] == reason
    assert DesignTools(model).get_mtf()["note"] == reason
    (axes,) = figures.draw_named_plot(model.state, "mtf").axes
    assert reason in axes.get_title() and not axes.lines
    assert f'<p class="unavailable">{reason}</p>' in build_report_html(model)


def test_a_defocused_image_plane_keeps_its_mtf():
    mtf = ideal_lens(200.0, 10.0, 300.0).mtf()  # the focus is 100 mm in front

    assert not mtf.unavailable_reason
    # 2 NA / wavelength, as for the image in focus.
    wavelength_mm = Bench().state().selected_field.wavelength_nm * 1e-6
    assert mtf.frequency[-1] == pytest.approx(10.0 / 200.0 / wavelength_mm, rel=0.02)
    assert mtf.tangential[len(mtf.tangential) // 4] < 0.1


def test_a_weak_lens_has_an_mtf_at_its_focus_though_it_diverges_little():
    bench = ideal_lens(1000.0, 1.0, 1000.0)
    assert bench.collimation().is_collimated

    mtf = bench.mtf()
    assert not mtf.unavailable_reason
    np.testing.assert_allclose(mtf.tangential, mtf.diffraction_limit, atol=0.03)
