"""The points of the diffraction MTF's default curves (``mtf_points``, #440): where straight lines
between the usual ones leave the curve, more are added; elsewhere nothing changes."""

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import mtf, mtf_points
from raycrafter.core.model import OpticalModel
from raycrafter.core.polychromatic import compute_polychromatic_mtf
from tests.test_unit.test_cylinder_wavefront import bench as cylinder_bench
from tests.test_unit.test_cylinder_wavefront import cylinder_pcx, plano_convex
from tests.test_unit.test_mtf import defocused_circular_pupil
from tests.test_unit.test_mtf_far_from_focus import overlap_mtf
from tests.test_unit.test_mtf_frequencies import CURVES, WAVELENGTH_NM, defocused_lens

ONCE_DRAWN_WITHIN = 0.005  # of the exact curve, by straight lines


def exact(frequency: np.ndarray, defocus_mm: float) -> np.ndarray:
    """Hopkins' MTF of ``defocused_lens(200 + defocus_mm)``."""
    wavelength_mm, radius_mm = WAVELENGTH_NM * 1e-6, 100.0 + defocus_mm
    cutoff = 2.0 * 5.0 / (radius_mm * wavelength_mm)
    defocus_waves = 0.5 * 5.0**2 * (1.0 / 100.0 - 1.0 / radius_mm) / wavelength_mm
    return defocused_circular_pupil(frequency, cutoff, defocus_waves)


@pytest.mark.parametrize("defocus_mm", [-6.0, 1.0, 2.4, 4.0, 8.2])
def test_the_drawn_curve_is_the_exact_one_up_to_where_the_method_changes(defocus_mm):
    """At 8.2 mm the curve falls to its first null within a usual step: lines between the usual
    points were 0.25 off."""
    result = defocused_lens(200.0 + defocus_mm).mtf()
    usual = np.linspace(0.0, result.frequency[-1], mtf.MTF_FREQUENCIES)
    assert np.all(np.isin(usual, result.frequency)) and np.all(np.diff(result.frequency) > 0.0)
    assert usual.size < result.frequency.size < 3 * usual.size
    frequency = np.linspace(0.0, 0.3 * usual[-1], 700)
    expected = exact(frequency, defocus_mm)
    for name in ("tangential", "sagittal"):
        curve = getattr(result, name)
        drawn = np.interp(frequency, result.frequency, curve)
        assert np.max(np.abs(drawn - expected)) < ONCE_DRAWN_WITHIN
        before = np.interp(frequency, usual, curve[np.isin(result.frequency, usual)])
        assert np.max(np.abs(before - expected)) > 2.0 * ONCE_DRAWN_WITHIN


@pytest.mark.parametrize("shape", ["rectangle", "ring", "finite object"])
def test_other_pupils_are_drawn_as_the_overlap_of_theirs(shape):
    """Against ``overlap_mtf``, no rays, between the usual points: 6 mm out of focus."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=300.0)
    focus_mm, defocus_mm, half_widths_mm = 100.0, 6.0, (5.2, 5.2)
    if shape == "finite object":
        focus_mm, defocus_mm = 1.0 / (1.0 / 100.0 - 1.0 / 250.0), 14.0
        bench.set_finite_object(True)
        bench.set_source_z(50.0)
        bench.set_field(0, numerical_aperture=5.0 / np.hypot(5.0, 250.0))
    else:
        bench.set_field(0, diameter_mm=10.0)
    bench.set_field(0, wavelength_nm=WAVELENGTH_NM)
    if shape == "rectangle":
        bench.add_aperture(front_z_mm=299.0, width_mm=8.0, height_mm=3.0)
        half_widths_mm = (4.0, 1.5)
    elif shape == "ring":
        bench.insert_obstruction(290.0, shape="round", diameter_mm=5.0, vane_count=0)

    def mask(x, y):
        lit = x**2 + y**2 <= 25.0
        if shape == "ring":
            lit &= x**2 + y**2 >= 2.5**2
        elif shape == "rectangle":
            lit &= (np.abs(x) <= 4.0) & (np.abs(y) <= 1.5)
        return lit

    bench.set_image_z(300.0 + focus_mm + defocus_mm)
    result = bench.mtf()
    assert not result.geometric
    # The last: beside the end of the rectangle's tangential curve.
    steps = np.array([0.35, 0.6, 1.3, 1.6, 2.5, 3.4, 4.5, 37.5])
    frequency = steps * result.frequency[-1] / 100.0
    for axis, name in ((0, "tangential"), (1, "sagittal")):
        expected = overlap_mtf(
            frequency,
            axis,
            focus_mm + defocus_mm,
            (0.0, 0.0, focus_mm),
            (0.0, 0.0),
            mask,
            half_widths_mm=half_widths_mm,
        )
        drawn = np.interp(frequency, result.frequency, getattr(result, name))
        assert drawn == pytest.approx(expected, abs=ONCE_DRAWN_WITHIN)


@pytest.mark.parametrize("defocus_mm", [0.0, 0.5])
def test_a_well_drawn_curve_keeps_its_usual_points_alone(defocus_mm, monkeypatch):
    state = defocused_lens(200.0 + defocus_mm).state()
    result = mtf.compute_mtf(state)
    np.testing.assert_array_equal(
        result.frequency, np.linspace(0.0, result.frequency[-1], mtf.MTF_FREQUENCIES)
    )
    monkeypatch.setattr(mtf_points, "is_well_drawn", lambda *curve: True)
    for name in CURVES:
        np.testing.assert_array_equal(getattr(result, name), getattr(mtf.compute_mtf(state), name))


def test_the_usual_points_keep_their_values(monkeypatch):
    """And those added have the values worked out at just their frequencies."""
    state = defocused_lens(208.2).state()
    result = mtf.compute_mtf(state)
    added = np.flatnonzero(np.diff(result.frequency) < 0.5 * result.frequency[-1] / 100.0)
    given = mtf.compute_mtf(state, frequencies=result.frequency[added[:12]])
    for name in CURVES:
        assert getattr(result, name)[added[:12]] == pytest.approx(getattr(given, name), abs=0.002)
    monkeypatch.setattr(mtf_points, "is_well_drawn", lambda *curve: True)
    usual = mtf.compute_mtf(state)
    kept = np.isin(result.frequency, usual.frequency)
    for name in CURVES:
        np.testing.assert_array_equal(getattr(result, name)[kept], getattr(usual, name))


def test_two_wavelengths_together_are_drawn_as_the_mean_of_theirs():
    """The perfect lens has no colour: the OTFs' mean is that of two Hopkins curves."""
    bench = defocused_lens(206.0)
    bench.add_field(diameter_mm=10.0, wavelength_nm=486.1)
    result = compute_polychromatic_mtf(bench.state(), 0)
    assert result.frequency.size > mtf.MTF_FREQUENCIES
    frequency = np.linspace(0.0, 0.1 * result.frequency[-1], 500)
    transfers = []
    for wavelength_nm in (WAVELENGTH_NM, 486.1):
        wavelength_mm, radius_mm = wavelength_nm * 1e-6, 106.0
        defocus_waves = 0.5 * 5.0**2 * (1.0 / 100.0 - 1.0 / radius_mm) / wavelength_mm
        cutoff = 10.0 / (radius_mm * wavelength_mm)
        transfers.append(defocused_circular_pupil(frequency, cutoff, defocus_waves, signed=True))
    drawn = np.interp(frequency, result.frequency, result.tangential)
    assert drawn == pytest.approx(np.abs(np.mean(transfers, axis=0)), abs=ONCE_DRAWN_WITHIN)


def test_the_agents_get_the_curve_where_it_is():
    """``get_mtf`` thins the points by number: most of what it sends is where the curve is."""
    tools = DesignTools(OpticalModel(empty=True))
    tools.model.state = defocused_lens(208.2).state()
    sent = tools.get_mtf()
    frequency = np.array(sent["frequency_cycles_per_mm"])
    assert frequency[0] == 0.0 and np.all(np.diff(frequency) > 0.0)
    assert np.sum(frequency < 0.1 * frequency[-1]) > 8
    assert None not in sent["tangential"]


def crossed_cylinders():
    """A 5 mm beam through two crossed cylindrical lenses, a few mm in front of the focus: the
    sagittal curve must be known at eighths of a step, and stops short."""
    first = plano_convex(20.0)
    second = plano_convex(first.back_z + 10.0, 90.0)
    return cylinder_bench([first, second], 68.0, diameter_mm=5.0)


def test_cylindrical_lenses_get_points_too(monkeypatch):
    """At the points added the curves have the values worked out at just their frequencies, and
    those that stop short still do, at the same place. So they do on a finer grid."""
    state = crossed_cylinders()
    result = mtf.compute_mtf(state)
    usual = np.linspace(0.0, result.frequency[-1], mtf.MTF_FREQUENCIES)
    added = result.frequency[~np.isin(result.frequency, usual)]
    assert added.size > 50
    given = mtf.compute_mtf(state, frequencies=added[::10])
    chosen = np.isin(result.frequency, given.frequency)
    for name in ("tangential", "sagittal"):
        ours, theirs = getattr(result, name)[chosen], getattr(given, name)
        both = np.isfinite(ours) & np.isfinite(theirs)
        assert ours[both] == pytest.approx(theirs[both], abs=0.002)
    assert result.notes and np.isnan(result.sagittal[-1])
    monkeypatch.setattr(mtf_points, "is_well_drawn", lambda *curve: True)
    assert mtf.compute_mtf(state).notes == result.notes
    monkeypatch.undo()

    monkeypatch.setattr(mtf, "FEWEST_SAMPLES_ACROSS", 500)  # three times finer each way
    finer = mtf.compute_mtf(state)
    known = np.isfinite(result.sagittal)
    there = np.interp(result.frequency[known], finer.frequency, finer.sagittal)
    assert there == pytest.approx(result.sagittal[known], abs=0.004)


def test_a_line_focus_keeps_its_usual_points():
    """Across the line the curve falls within a hundredth of a step: no point of it could be given
    its value, so none is added, though the tangential curve alone would have some."""
    result = mtf.compute_mtf(cylinder_pcx())
    assert result.frequency.size == mtf.MTF_FREQUENCIES


# ------------------------------------------------------------------------------- the rules


def test_how_closely_the_curve_must_be_known_follows_the_spot():
    assert mtf_points.parts_of_a_step(2.0, 0.16) == 1  # 0.32 cycles in a step
    assert mtf_points.parts_of_a_step(2.0, 0.17) == 2
    assert mtf_points.parts_of_a_step(2.0, 0.6) == 4
    assert mtf_points.parts_of_a_step(2.0, 1.0) == 8
    assert mtf_points.parts_of_a_step(2.0, 5.0) is None  # a line focus


def test_points_are_added_only_where_the_lines_leave_the_curve():
    usual = np.linspace(0.0, 10.0, 11)
    places = mtf_points.places_up_to(usual, 5)
    curve = np.where(places < 2.0, np.abs(np.cos(3.0 * places)), np.abs(np.cos(6.0)))
    drawn = mtf_points.points_to_draw(usual, places, [curve])
    assert np.all(np.isin(usual, drawn))
    assert not np.any((drawn > 2.0) & ~np.isin(drawn, usual))
    lines = np.interp(places, drawn, curve[np.isin(places, drawn)])
    assert np.max(np.abs(lines - curve)) <= mtf_points.DRAWN_WITHIN
