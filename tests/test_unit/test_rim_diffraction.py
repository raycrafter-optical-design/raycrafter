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
    # The aperture lets by a disc of 3 / 4 of the pupil's radius.
    assert rim.share_cut == pytest.approx(1.0 - 0.75**2, abs=0.02)
    assert rim.share_left == pytest.approx(0.75**2, abs=0.02)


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


def test_in_water_the_wavelength_is_shorter_and_the_zones_more():
    """N = n a^2 / (wavelength x d) with the first 200 mm in water."""
    bench = beam_through_aperture(3.0, 110.0)
    bench.set_source_medium("water")
    water = bench.state().medium_at_source()

    (rim,) = rims_of(bench)

    assert water != "air"
    assert rim.fresnel_number == pytest.approx(1.333 * 2.0**2 / (WAVELENGTH_MM * 100.0), rel=2e-3)


@pytest.mark.parametrize("pinhole_z_mm", [None, 310.0, 310.01])
def test_a_pinhole_in_a_focus_does_not_hide_the_zones_of_a_rim_in_front_of_it(pinhole_z_mm):
    """The pupil is behind the focus, where the rays' height is 0: the shadow's shift is
    endless on the pinhole itself, but not in front of it. (It gave 0.0 zones.)"""
    bench = beam_through_aperture(3.0, 110.0)
    if pinhole_z_mm is not None:
        bench.add_aperture(front_z_mm=pinhole_z_mm, diameter_mm=1.0)
    bench.add_paraxial_lens(100.0, front_z_mm=410.0, diameter_mm=50.0)
    bench.add_paraxial_lens(80.0, front_z_mm=450.0, diameter_mm=50.0)
    bench.set_image_z(530.0)

    (rim,) = rims_of(bench)

    assert rim.name == "Aperture Ø3 mm"
    assert rim.fresnel_number == pytest.approx(2.0**2 / (WAVELENGTH_MM * 100.0), rel=1e-3)


def test_light_of_two_widths_has_the_zones_of_the_direction_its_shadow_moves_most_in():
    """Light that starts round (2 mm) and is 1 mm by 2 mm across 100 mm on, turned by 45 degrees:
    N = 2 x 1 / (wavelength x 100). Taken ray by ray (2 x 1.5) it was half as many again; and
    past a line focus (-2 by 2 mm) none at all, where it is 2 x 2 / (wavelength x 100)."""
    turn = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2.0)
    start = 2.0 * np.eye(2)

    for width_mm in (1.0, -2.0):
        end = turn @ np.diag([width_mm, 2.0]) @ turn.T
        shift = rim_diffraction._growth(start, end, 100.0, 1.0 / WAVELENGTH_MM)
        assert rim_diffraction._zones(shift) == pytest.approx(
            2.0 * abs(width_mm) / (WAVELENGTH_MM * 100.0)
        )


def test_a_ball_that_the_outer_rays_miss_cuts_the_light():
    """A 0.3 mm ball in a 1 mm beam: the rays beside it meet no surface, so nothing says where
    they crossed its rim. It was then taken as letting them by, and nothing was said."""
    bench = Bench(empty=True)
    bench.add_lens("46115", front_z_mm=210.0)
    bench.lock_source_gap(False)
    bench.set_source_z(10.0)
    bench.set_field(0, diameter_mm=1.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(212.0)

    (rim,) = rims_of(bench)

    assert rim.cuts_light
    assert rim.share_cut == pytest.approx(1.0 - 0.3**2, abs=0.02)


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


def test_a_lenss_rim_and_an_obstruction_are_named():
    cut_by_lens = beam_through_aperture(10.0, 110.0)
    cut_by_lens.add_paraxial_lens(-500.0, front_z_mm=150.0, diameter_mm=3.0)
    blocked = beam_through_aperture(10.0, 110.0)
    blocked.insert_obstruction(150.0, diameter_mm=1.0)

    (lens_rim,) = rims_of(cut_by_lens)
    (obstruction,) = rims_of(blocked)

    assert lens_rim.cuts_light
    assert f"at the edge of {lens_rim.name} (element" in note_text([lens_rim])
    assert obstruction.cuts_light
    assert "at the edge of Obstruction" in note_text([obstruction])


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
    assert rim.cuts_light
    assert not np.isfinite(rim.mtf_error)
    assert note_text([rim], "psf").endswith(
        "its Strehl ratio can be off, by 0.01 to 0.6 in tests (Fresnel number 2.8)"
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
    zones: float,
    cuts: bool = True,
    name: str = "AC254-100-A",
    index: int = 3,
    share_left: float = 0.8,
) -> DiffractingRim:
    return DiffractingRim(index, name, zones, cuts, 0.2 if cuts else 0.0, share_left)


def test_the_note_names_the_part_what_is_left_out_and_how_large_the_error_can_be():
    assert note_text([rim(45.0)], "mtf") == (
        "The MTF leaves out the diffraction at the edge of AC254-100-A (element 3), which cuts "
        "the light: it can be off, by up to about 0.06, usually less (Fresnel number 45)"
    )
    assert note_text([rim(45.0)], "psf") == (
        "The PSF leaves out the diffraction at the edge of AC254-100-A (element 3), which cuts "
        "the light: its Strehl ratio can be off, by up to about 0.09, usually less (Fresnel "
        "number 45)"
    )
    assert note_text([rim(213.0, cuts=False)], "strehl") == (
        "At some of the angles the Strehl ratio leaves out the diffraction at the edge of "
        "AC254-100-A (element 3), which the light only just passes: it can be off, by up to "
        "about 0.03, usually less (Fresnel number 210)"
    )


def test_with_few_zones_the_note_says_what_tests_showed_and_no_limit():
    """17 zones: 0.005 off on ``send_light_back_tilted`` (#581), so "more than 0.03" was wrong."""
    assert note_text([rim(17.0)], "mtf") == (
        "The MTF leaves out the diffraction at the edge of AC254-100-A (element 3), which cuts "
        "the light: it can be off, by 0.005 to 0.2 in tests (Fresnel number 17)"
    )


def test_several_rims_are_one_sentence_with_the_largest_error():
    iris = rim(400.0, name="Iris", index=5)

    assert note_text([rim(80.0), iris], "mtf") == (
        "The MTF leaves out the diffraction at the edges of AC254-100-A (element 3) and Iris "
        "(element 5), which cut the light: it can be off, by up to about 0.05, usually less "
        "(Fresnel number 80)"
    )
    assert "which cut the light or nearly do: " in note_text([rim(80.0, cuts=False), iris])
    assert "Iris (element 5) and 2 more, which" in note_text([rim(80.0), iris, iris, iris, iris])


def fields_with_a_rim_carried(
    zones: float, rim_radius: float, off_centre: float, defocus: float, spherical: float
) -> tuple[np.ndarray, np.ndarray]:
    """The light on the pupil (radius 1) behind a round rim ``zones`` away in a collimated beam:
    with the rim cutting it sharply on the pupil, and carried to the rim by Fresnel's integral,
    cut there and carried back. The aberrations, in waves at the edge, are put on both."""
    points, half_width = 256, 2.0
    along = (np.arange(points) - points / 2) * 2.0 * half_width / points
    x, y = np.meshgrid(along, along)
    step = along[1] - along[0]

    def disc(radius: float, centre: float) -> np.ndarray:
        return np.clip((radius - np.hypot(x - centre, y)) / step + 0.5, 0.0, 1.0)

    frequency = np.fft.fftfreq(points, step)
    squared = frequency[:, None] ** 2 + frequency[None, :] ** 2
    carry = np.exp(-1j * np.pi / zones * squared)
    beam, hole = disc(1.0, 0.0), disc(rim_radius, off_centre)
    at_rim = np.fft.ifft2(np.fft.fft2(beam) * carry) * hole
    carried = np.fft.ifft2(np.fft.fft2(at_rim) * carry.conj())
    r2 = x**2 + y**2
    aberrated = np.exp(2j * np.pi * (defocus * r2 + spherical * r2**2))
    return beam * hole * aberrated, carried * aberrated


def mtf_and_strehl(field: np.ndarray, lit_samples: float) -> tuple[np.ndarray, float]:
    psf = np.abs(np.fft.fft2(field, (512, 512))) ** 2
    transfer = np.abs(np.fft.ifft2(psf))
    curves = np.concatenate([transfer[0, :256], transfer[:256, 0]]) / transfer[0, 0]
    return curves, float(psf.max() / np.sum(np.abs(field) ** 2) / lit_samples)


@pytest.mark.parametrize("zones", [30.0, 40.0, 50.0, 100.0, 200.0, 400.0])
def test_the_error_is_within_its_band_for_a_rim_carried_by_fresnels_integral(zones):
    """The hardest cases of the sweep the bands are from. The Strehl ratio's band was half the
    MTF's, but its error is the larger of the two."""
    largest_mtf, largest_strehl = 0.0, 0.0
    for case in [(0.9, 0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 1.0), (1.0, 0.0, -1.0, 1.0)]:
        sharp, carried = fields_with_a_rim_carried(zones, *case)
        lit = float(np.sum(np.abs(sharp)))
        (mtf, strehl), (true_mtf, true_strehl) = (
            mtf_and_strehl(field, lit) for field in (sharp, carried)
        )
        largest_mtf = max(largest_mtf, np.abs(mtf - true_mtf).max())
        largest_strehl = max(largest_strehl, abs(strehl - true_strehl))

    assert 0.6 * rim(zones).mtf_error < largest_mtf < 1.05 * rim(zones).mtf_error
    assert 0.6 * rim(zones).strehl_error < largest_strehl < 1.05 * rim(zones).strehl_error


def test_where_little_light_is_left_the_error_is_that_of_fewer_zones():
    """A tenth of the pupil is lit: 100 zones count as 40."""
    assert rim(100.0, share_left=0.1).mtf_error == rim(40.0).mtf_error
    assert rim(100.0, share_left=0.3).mtf_error == rim(100.0).mtf_error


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
    assert "it can be off, by up to about 0.05" in results[0].notes[-1]
    assert "its Strehl ratio can be off, by up to about 0.08" in results[1].notes[-1]
    assert results[2].notes[-1].startswith("At some of the angles the Strehl ratio leaves out")
    assert not any(is_rim_note(note) for result in dragged for note in result.notes)
    assert all(is_rim_note(result.notes[-1]) for result in results)
    assert rim_notes(state, [state.selected_field]) != []


def test_the_sweep_of_a_collimated_output_says_it_too():
    """An afocal relay gives a Strehl ratio against a plane wave, with the light cut as sharply."""
    bench = beam_through_aperture(3.0, 110.0)
    bench.add_paraxial_lens(50.0, front_z_mm=360.0, diameter_mm=50.0)
    bench.set_image_z(400.0)

    sweep = compute_wavefront_vs_field(bench.state(), points=3)

    assert sweep.collimated
    assert sum(is_rim_note(note) for note in sweep.notes) == 1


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
