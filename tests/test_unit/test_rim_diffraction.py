"""Rims far from the pupil whose own diffraction the PSF, Strehl ratio and MTF leave out (#581).

The Fresnel number of a rim is checked against its definition, with no gap summed: N = 1 / Lambda,
where Lambda is how far the rim's shadow moves across the pupil, in pupil radii, when the field
tilts by one wave per pupil radius. With thin ideal lenses that is two paraxial rays: one from the
pupil's edge (height a there), and the difference of the two fields' chief rays (height 0 at the
pupil, slope wavelength / a). Lambda is the ratio of their heights at the rim.
"""

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import rim_diffraction
from raycrafter.core.mtf import compute_mtf
from raycrafter.core.polychromatic import compute_polychromatic_mtf
from raycrafter.core.rim_diffraction import (
    DiffractingRim,
    diffracting_rims,
    is_rim_note,
    note_text,
    rim_notes,
)
from raycrafter.core.wavefront_results import compute_psf, compute_wavefront_vs_field

WAVELENGTH_NM = 587.6
WAVELENGTH_MM = WAVELENGTH_NM * 1e-6


def fresnel_number_by_definition(
    pupil_radius_mm: float, edge_slope: float, path: list[tuple[str, float]]
) -> float:
    """N of a rim reached from the pupil along ``path``: ("gap", mm) and ("lens", focal length
    in mm) in turn. ``edge_slope`` is the slope of the ray from the pupil's edge as it leaves."""
    edge = np.array([pupil_radius_mm, edge_slope])
    chief = np.array([0.0, WAVELENGTH_MM / pupil_radius_mm])
    for kind, value in path:
        step = np.array(
            [[1.0, value], [0.0, 1.0]] if kind == "gap" else [[1.0, 0.0], [-1.0 / value, 1.0]]
        )
        edge, chief = step @ edge, step @ chief
    return abs(edge[0] / chief[0])


def beam_through_aperture(
    aperture_mm: float,
    aperture_z_mm: float,
    beam_mm: float = 4.0,
    lens_z_mm: float = 210.0,
) -> Bench:
    """A beam that starts at z = 10 mm, an ideal f = 100 mm lens, the image at its focus, and an
    aperture somewhere along the way. The pupil is where the beam starts."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=lens_z_mm, diameter_mm=50.0)
    bench.lock_source_gap(False)
    bench.set_source_z(10.0)
    bench.set_field(0, diameter_mm=beam_mm, wavelength_nm=WAVELENGTH_NM)
    bench.add_aperture(front_z_mm=aperture_z_mm, diameter_mm=aperture_mm)
    bench.set_image_z(lens_z_mm + 100.0)
    return bench


def rims_of(bench: Bench) -> list[DiffractingRim]:
    state = bench.state()
    return diffracting_rims(state, [state.selected_field])[0]


def test_an_aperture_in_a_collimated_beam_has_the_beams_radius_squared_over_wavelength_and_distance():
    """N = a^2 / (wavelength x d): 2 mm, 100 mm from where the beam starts."""
    (rim,) = rims_of(beam_through_aperture(3.0, 110.0))

    assert rim.fresnel_number == pytest.approx(2.0**2 / (WAVELENGTH_MM * 100.0), rel=1e-4)
    assert rim.cuts_light
    assert rim.name == "Aperture Ø3 mm"
    assert not rim.is_lens
    # The aperture lets by a disc of 3 / 4 of the pupil's radius.
    assert rim.share_cut == pytest.approx(1.0 - 0.75**2, abs=0.02)


@pytest.mark.parametrize("behind_lens_mm", [20.0, 60.0, 95.0])
def test_an_aperture_in_the_converging_light_behind_the_lens_follows_the_definition(behind_lens_mm):
    """Behind the lens the beam narrows and the tilted field's chief ray has turned."""
    width_mm = 4.0 * (1.0 - behind_lens_mm / 100.0)
    bench = beam_through_aperture(0.8 * width_mm, 210.0 + behind_lens_mm)

    (rim,) = rims_of(bench)

    expected = fresnel_number_by_definition(
        2.0, 0.0, [("gap", 200.0), ("lens", 100.0), ("gap", behind_lens_mm)]
    )
    assert rim.fresnel_number == pytest.approx(expected, rel=2e-3)


def test_fold_mirrors_between_the_pupil_and_the_rim_change_nothing():
    """The path is what counts, not where it lies in space."""
    bench = beam_through_aperture(3.0, 110.0)
    bench.add_mirror(z_mm=40.0, incidence_deg=45.0, diameter_mm=25.0)
    bench.add_mirror(z_mm=70.0, incidence_deg=45.0, diameter_mm=25.0)

    rims = rims_of(bench)

    assert [rim.name for rim in rims] == ["Aperture Ø3 mm"]
    assert rims[0].fresnel_number == pytest.approx(2.0**2 / (WAVELENGTH_MM * 100.0), rel=1e-3)


def test_a_cone_from_an_object_point_cut_behind_its_lens_follows_the_definition():
    """The chief rays of object points go through the middle of the first lens: the pupil. The
    aperture is 40 mm behind it, in a cone that narrows towards the image."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=210.0, diameter_mm=50.0)
    bench.set_finite_object()
    bench.lock_source_gap(False)
    bench.set_source_z(10.0)
    bench.set_field(0, height_y_mm=0.0, numerical_aperture=0.01, wavelength_nm=WAVELENGTH_NM)
    bench.add_aperture(front_z_mm=250.0, diameter_mm=2.0)
    bench.set_image_z(410.0)

    (rim,) = rims_of(bench)

    radius_mm = 200.0 * np.tan(np.arcsin(0.01))
    expected = fresnel_number_by_definition(radius_mm, -radius_mm / 200.0, [("gap", 40.0)])
    assert rim.fresnel_number == pytest.approx(expected, rel=2e-3)
    assert rim.cuts_light


def test_the_stop_and_a_rim_with_many_zones_are_not_named():
    """The stop is the pupil: its edge there is sharp, however much it cuts. An aperture 1 mm
    from where the beam starts has 6800 zones."""
    stopped = beam_through_aperture(3.0, 110.0)
    stopped.set_stop(0)
    stopped.set_fields_fill_stop(True)

    assert rims_of(stopped) == []
    assert rims_of(beam_through_aperture(3.0, 11.0)) == []


def test_a_rim_that_only_comes_close_to_the_lights_edge_is_named_within_its_fringes():
    """68 zones: the fringes reach 1 / sqrt(68) = 0.12 pupil radii, 0.24 mm on a 2 mm beam."""
    (near,) = rims_of(beam_through_aperture(4.3, 110.0))

    assert not near.cuts_light
    assert near.share_cut == 0.0
    assert rims_of(beam_through_aperture(4.8, 110.0)) == []


def test_a_lens_rim_is_named_as_a_rim_and_an_obstruction_as_an_edge():
    cut_by_lens = beam_through_aperture(10.0, 110.0)
    cut_by_lens.add_paraxial_lens(-500.0, front_z_mm=150.0, diameter_mm=3.0)
    blocked = beam_through_aperture(10.0, 110.0)
    blocked.insert_obstruction(150.0, diameter_mm=1.0)

    (lens_rim,) = rims_of(cut_by_lens)
    (obstruction,) = rims_of(blocked)

    assert lens_rim.is_lens and lens_rim.cuts_light
    assert note_text([lens_rim]).startswith(f"The rim of {lens_rim.name} (element")
    assert obstruction.cuts_light and not obstruction.is_lens
    assert note_text([obstruction]).startswith("The edge of Obstruction")


def test_no_lens_no_rim_or_no_light_names_nothing():
    empty = Bench(empty=True)
    assert diffracting_rims(empty.state(), [empty.state().selected_field]) == [[]]

    blocked = beam_through_aperture(3.0, 110.0)
    blocked.insert_obstruction(150.0, diameter_mm=20.0)
    assert rims_of(blocked) == []


# The two cases left over from #558: light cut away from the first lens, the pupil close to
# the image.
def test_a_beam_cut_by_a_later_lenss_rim_with_the_pupil_close_to_the_focus_is_named():
    """A 2 mm beam starts 600 mm in front of an f = 100 mm lens that is 1.6 mm across. The pupil
    is 20 mm beyond the focus; the rim has 2.8 zones, far fewer than were studied, and the PSF
    was 0.17 of its peak off there."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=610.0, diameter_mm=1.6)
    bench.lock_source_gap(False)
    bench.set_source_z(10.0)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(710.0)

    (rim,) = rims_of(bench)

    assert rim.fresnel_number == pytest.approx(1.0 / (WAVELENGTH_MM * 600.0), rel=1e-3)
    assert rim.cuts_light and rim.is_lens
    assert not np.isfinite(rim.mtf_error)
    assert note_text([rim], "psf").endswith(
        "the PSF and the Strehl ratio can be more than 0.015 off (the PSF was 0.17 of its peak "
        "off in a test)"
    )


def test_a_cone_cut_by_an_aperture_that_is_not_the_first_lens_is_named():
    """A window just behind the object puts the pupil at the focus, so the light is summed from
    the lens (#558), and cut sharply there. The aperture that cuts it is 100 mm in front of the
    lens, where the cone is half as wide: N = 1 x 2 / (wavelength x 100)."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=300.0, diameter_mm=50.0)
    bench.set_finite_object()
    bench.lock_source_gap(False)
    bench.set_source_z(100.0)
    bench.add_window(front_z_mm=101.0, diameter_mm=20.0, thickness_mm=0.001)
    bench.set_field(0, height_y_mm=0.0, numerical_aperture=0.01, wavelength_nm=WAVELENGTH_NM)
    bench.add_aperture(front_z_mm=200.0, diameter_mm=1.6)
    bench.set_image_z(500.0)

    (rim,) = rims_of(bench)

    assert rim.name == "Aperture Ø1.6 mm"
    assert rim.fresnel_number == pytest.approx(1.0 * 2.0 / (WAVELENGTH_MM * 100.0), rel=0.01)


# The words.
def rim(
    zones: float, cuts: bool = True, name: str = "AC254-100-A", index: int = 3
) -> DiffractingRim:
    return DiffractingRim(index, name, True, zones, cuts, 0.2 if cuts else 0.0)


def test_the_note_names_the_part_what_is_left_out_and_how_large_the_error_can_be():
    assert note_text([rim(45.0)], "mtf") == (
        "The rim of AC254-100-A (element 3) cuts the light far from the pupil (Fresnel number "
        "45). Its own diffraction is left out: the MTF can be about 0.03 off"
    )
    assert note_text([rim(45.0)], "psf") == (
        "The rim of AC254-100-A (element 3) cuts the light far from the pupil (Fresnel number "
        "45). Its own diffraction is left out: the Strehl ratio can be about 0.015 off"
    )
    assert note_text([rim(213.0, cuts=False)], "strehl") == (
        "At some of the angles the rim of AC254-100-A (element 3) comes close to the light's "
        "edge far from the pupil (Fresnel number 210). Its own diffraction is left out: the "
        "Strehl ratio can be about 0.01 off"
    )


def test_several_rims_are_one_sentence_with_the_fewest_zones_error():
    text = note_text([rim(80.0), rim(400.0, name="Iris", index=5)], "mtf")

    assert text == (
        "The rim of AC254-100-A (element 3) and the rim of Iris (element 5) cut the light far "
        "from the pupil (Fresnel number 80). Their own diffraction is left out: the MTF can be "
        "about 0.02 off"
    )


@pytest.mark.parametrize(
    "zones, mtf_error, strehl_error",
    [
        (999.0, 0.005, 0.003),
        (400.0, 0.01, 0.005),
        (200.0, 0.015, 0.01),
        (100.0, 0.02, 0.01),
        (50.0, 0.03, 0.015),
    ],
)
def test_the_error_bands_are_the_sweeps_worst_errors(zones, mtf_error, strehl_error):
    """#581's sweep of one round rim: 0.033, 0.022, 0.013, 0.011 and 0.005 at N of 50, 100, 200,
    400 and 800."""
    assert rim(zones).mtf_error == mtf_error
    assert rim(zones).strehl_error == strehl_error


# Where the note is given.
def test_the_mtf_psf_and_sweep_each_say_it_once_and_not_while_dragging():
    state = beam_through_aperture(3.0, 110.0).state()

    results = [
        compute_mtf(state),
        compute_psf(state),
        compute_wavefront_vs_field(state, points=3),
        compute_polychromatic_mtf(state),
    ]
    with rim_diffraction.without_rim_notes():
        dragged = [compute_mtf(state), compute_psf(state)]

    for result in results:
        assert not result.unavailable_reason
        assert sum("Fresnel number 68" in note for note in result.notes) == 1
    assert "the MTF can be about 0.03 off" in results[0].notes[-1]
    assert "the Strehl ratio can be about 0.015 off" in results[1].notes[-1]
    assert results[2].notes[-1].startswith("At some of the angles the edge of Aperture Ø3 mm")
    assert not any(is_rim_note(note) for result in dragged for note in result.notes)
    assert all(is_rim_note(result.notes[-1]) for result in results)
    assert rim_notes(state, [state.selected_field]) != []


def test_no_note_on_a_geometric_mtf_or_a_design_nothing_cuts():
    cut = beam_through_aperture(3.0, 110.0).state()
    open_state = beam_through_aperture(10.0, 110.0).state()

    assert not any("Fresnel" in note for note in compute_mtf(cut, geometric=True).notes)
    assert compute_mtf(open_state).notes == []
    assert compute_psf(open_state).notes == []
    assert compute_wavefront_vs_field(open_state, points=3).notes == []


def test_the_notes_change_no_number():
    state = beam_through_aperture(3.0, 110.0).state()

    with rim_diffraction.without_rim_notes():
        before_mtf, before_psf = compute_mtf(state), compute_psf(state)
    after_mtf, after_psf = compute_mtf(state), compute_psf(state)

    assert np.array_equal(before_mtf.tangential, after_mtf.tangential)
    assert before_psf.strehl == after_psf.strehl
