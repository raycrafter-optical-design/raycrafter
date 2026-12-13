"""The field limit of the objective (#355): off by default; a front aperture or a tabulated
fall-off; calibration from a list of (height, share), with the Olympus 20x as the worked example.

Ported from the prototype's tests (2p_tissue_phantom ``test_virtual_objective_field_limit.py``).
The Olympus list is its ``forward_checks_results.json`` ("collected_share" of the variant with a
stop in the Gauss air gap sized to NA 0.94), copied here: the isotropic emitter's collected share
at each height, divided by the on-axis value."""

from __future__ import annotations

import numpy as np
import pytest

from raycrafter.core.objective import AplanaticObjective, acceptance_share
from raycrafter.core.objective_field_limit import (
    FieldFalloff,
    FrontAperture,
    _cone_fraction_below,
    _cutoff_for_share,
    calibrate_front_aperture,
    cone_directions,
    cone_share,
)

OLYMPUS_HEIGHTS_MM = np.array([0.0, 0.1, 0.33, 0.66, 1.0, 1.5])
OLYMPUS_COLLECTED = np.array(
    [
        0.1457814663462557,
        0.1391934979251355,
        0.11674000922379472,
        0.08615733013125516,
        0.05503069034339378,
        0.011362734524500857,
    ]
)
OLYMPUS_SHARES = OLYMPUS_COLLECTED / OLYMPUS_COLLECTED[0]
# Olympus 20x/0.94W: f, NA, water index, working distance (log.md, PR #44).
OLYMPUS = dict(focal_length_mm=9.005, numerical_aperture=0.94, object_index=1.333)


def test_cone_quadrature_is_a_solid_angle_average():
    directions, weights = cone_directions(0.6)
    assert weights.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.0)
    assert directions[:, 2].min() >= np.sqrt(1 - 0.36) - 1e-12
    assert np.sum(weights * directions[:, 0]) == pytest.approx(0.0, abs=1e-12)  # symmetric
    # Mean of cos(theta) over the cone: (1 + cos_max) / 2.
    assert np.sum(weights * directions[:, 2]) == pytest.approx((1 + 0.8) / 2)


def test_chord_cutoff_integral_against_the_grid():
    """The analytic share below a cutoff agrees with the grid, is 1/2 at 0 and symmetric."""
    sin_max = 0.7
    assert _cone_fraction_below(np.array([0.0]), sin_max)[0] == pytest.approx(0.5, abs=1e-12)
    cutoffs = np.array([-0.7, -0.4, -0.1, 0.2, 0.5, 0.7])
    analytic = _cone_fraction_below(cutoffs, sin_max)
    directions, weights = cone_directions(sin_max, 200, 720)
    grid = np.array([np.sum(weights * (directions[:, 0] <= c)) for c in cutoffs])
    np.testing.assert_allclose(analytic, grid, atol=2e-3)
    assert analytic[0] == pytest.approx(0.0, abs=1e-12) and analytic[-1] == pytest.approx(1.0)
    assert _cone_fraction_below(np.array([0.3]), sin_max)[0] == pytest.approx(
        1 - _cone_fraction_below(np.array([-0.3]), sin_max)[0], abs=1e-12
    )


def test_the_limit_is_off_by_default_and_changes_nothing_it_does_not_cut():
    plain = AplanaticObjective(9.0, 0.8, 1.0, working_distance_mm=2.0)
    assert plain.field_limit is None
    np.testing.assert_allclose(acceptance_share(plain, [0.0, 1.0, 3.0]), 1.0, atol=3e-3)
    limited = AplanaticObjective(
        9.0, 0.8, 1.0, working_distance_mm=2.0, field_limit=FieldFalloff((0, 1, 2), (1, 0.5, 0.1))
    )
    disc = np.random.default_rng(0).uniform(-0.5, 0.5, (200, 2))
    directions = np.column_stack([disc, np.full(200, 1.0)])
    starts = np.tile([1.0, 0.0, 0.0], (200, 1))
    kept = limited.trace(starts, directions)
    full = plain.trace(starts, directions)
    assert 0 < kept.accepted.sum() < full.accepted.sum()
    # Rays that pass are mapped and timed exactly as without the limit.
    np.testing.assert_array_equal(kept.positions_mm, full.positions_mm)
    np.testing.assert_array_equal(kept.optical_path_mm, full.optical_path_mm)
    assert not np.any(kept.accepted & ~full.accepted)


def test_front_aperture_cuts_the_outward_side_of_the_cone_first():
    """Aperture O4 mm at 2 mm: an emitter 0.5 mm off the axis loses rays heading outward."""
    objective = AplanaticObjective(
        9.0, 0.8, 1.0, working_distance_mm=1.0, field_limit=FrontAperture(4.0, 2.0)
    )

    def passes(azimuth_deg, slope):
        azimuth = np.radians(azimuth_deg)
        direction = [slope * np.cos(azimuth), slope * np.sin(azimuth), 1.0]
        return objective.trace([[0.5, 0.0, 0.0]], [direction]).inside_field_limit[0]

    assert passes(0, 0.7)  # at the plane: 0.5 + 1.4 = 1.9 <= 2
    assert not passes(0, 0.8)  # 0.5 + 1.6 = 2.1 > 2
    assert passes(180, 1.0)  # 0.5 - 2.0 = -1.5: inward, still inside
    assert not passes(180, 1.3)  # 0.5 - 2.6 = -2.1
    # On axis the same slopes are symmetric: 0.7 passes, 1.1 does not (2.2 > 2).
    on_axis = objective.trace([[0, 0, 0], [0, 0, 0]], [[0.7, 0, 1], [1.1, 0, 1]])
    assert on_axis.inside_field_limit.tolist() == [True, False]


def test_front_aperture_must_lie_in_front_of_the_principal_sphere():
    with pytest.raises(ValueError):
        AplanaticObjective(9.0, 0.5, 1.0, field_limit=FrontAperture(4.0, 8.0))
    with pytest.raises(ValueError):
        FrontAperture(-1.0, 1.0)


def test_fall_off_table_is_checked():
    for heights, shares in [
        ((0.1, 1.0), (1.0, 0.5)),  # must start at 0
        ((0.0, 1.0, 0.5), (1.0, 0.5, 0.2)),  # must increase
        ((0.0, 1.0), (0.9, 0.5)),  # 1 on axis
        ((0.0, 1.0, 2.0), (1.0, 0.4, 0.6)),  # never rises
        ((0.0, 1.0), (1.0, 1.5)),
    ]:
        with pytest.raises(ValueError):
            FieldFalloff(heights, shares)


def test_fall_off_reproduces_its_calibration_points():
    """For each tabulated height the chord leaves exactly the tabulated share of the cone:
    analytically (to the integral's precision) and by counting rays on a fine grid."""
    heights = (0.0, 0.3, 0.7, 1.1, 2.0)
    shares = (1.0, 0.8, 0.55, 0.3, 0.05)
    sin_max = 0.94 / 1.333
    falloff = FieldFalloff(heights, shares)
    np.testing.assert_allclose(falloff.share(np.array(heights)), shares, atol=1e-12)
    cutoffs = _cutoff_for_share(np.array(shares[1:]), sin_max)
    np.testing.assert_allclose(_cone_fraction_below(cutoffs, sin_max), shares[1:], atol=1e-6)
    for height, share in zip(heights, shares):
        counted = cone_share(falloff, height, sin_max, polar_nodes=300, azimuth_nodes=900)
        assert counted == pytest.approx(share, abs=2e-3)
    # Between the points the share falls smoothly and never rises; beyond the last it is 0.
    between = falloff.share(np.linspace(0, 2.0, 81))
    assert np.all(np.diff(between) <= 1e-12)
    assert falloff.field_radius_mm == 2.0
    assert cone_share(falloff, 2.5, sin_max) == 0.0
    assert cone_share(falloff, 0.0, sin_max) == pytest.approx(1.0)


def test_olympus_20x_worked_example_from_the_zemax_forward_trace():
    """The list of the issue (1.00 on axis, about 0.80 at 0.33 mm, 0.59 at 0.66 mm and 0.38 at
    1.0 mm) from the forward trace of the patent lens (2p_tissue_phantom PR #44), and a fall-off
    built from it gives the same shares."""
    heights, shares = OLYMPUS_HEIGHTS_MM, OLYMPUS_SHARES
    table = dict(zip(np.round(heights, 2), shares))
    assert table[0.0] == 1.0
    assert table[0.33] == pytest.approx(0.80, abs=0.005)
    assert table[0.66] == pytest.approx(0.59, abs=0.005)
    assert table[1.0] == pytest.approx(0.38, abs=0.005)
    falloff = FieldFalloff(tuple(heights), tuple(shares))
    sin_max = OLYMPUS["numerical_aperture"] / OLYMPUS["object_index"]
    for height, share in zip(heights, shares):
        assert cone_share(falloff, height, sin_max, polar_nodes=300, azimuth_nodes=900) == (
            pytest.approx(share, abs=2e-3)
        )


def test_measured_acceptance_of_the_whole_objective_follows_the_calibration():
    """Traced through the whole objective (NA, back aperture and field limit) the accepted share
    is the table's (the pupil, at the back focal plane, cuts the same cone as the NA): to the
    quadrature of the grid, 0.002."""
    heights, shares = OLYMPUS_HEIGHTS_MM, OLYMPUS_SHARES
    objective = AplanaticObjective(
        working_distance_mm=2.05, field_limit=FieldFalloff(tuple(heights), tuple(shares)), **OLYMPUS
    )
    measured = acceptance_share(objective, heights)
    np.testing.assert_allclose(measured, shares, atol=2e-3)


def test_front_aperture_calibration_recovers_a_known_aperture():
    # The cone's footprint on the plane 1.5 mm out is O4.0 mm, so O4.4 mm passes it on the axis.
    truth = FrontAperture(4.4, 1.5)
    sin_max, heights = 0.8, np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    shares = np.array([cone_share(truth, h, sin_max) for h in heights])
    assert shares[0] == 1.0 and shares[-1] < 0.5  # a curve with something to fit
    fixed, residual = calibrate_front_aperture(
        heights, shares, numerical_aperture=0.8, object_index=1.0, distance_mm=1.5
    )
    assert fixed.diameter_mm == pytest.approx(4.4, rel=2e-3) and residual < 1e-3
    free, residual = calibrate_front_aperture(
        heights, shares, numerical_aperture=0.8, object_index=1.0, distance_range_mm=(0.5, 3.0)
    )
    assert free.distance_mm == pytest.approx(1.5, rel=0.02)
    assert free.diameter_mm == pytest.approx(4.4, rel=0.02) and residual < 2e-3
    with pytest.raises(ValueError):
        calibrate_front_aperture(heights, shares, numerical_aperture=0.8, object_index=1.0)


def test_front_aperture_at_the_working_distance_cannot_follow_the_olympus_list():
    """A finding, not a failure to hide: one aperture at the 2.05 mm working distance falls far
    short of the 20x's fall-off (rms 0.29 on shares between 0 and 1); the best aperture is at
    0.94 mm and follows it to 0.02. So the tabulated fall-off is the faithful form, and the front
    aperture is an effective one (calibrated, not independent)."""
    heights, shares = OLYMPUS_HEIGHTS_MM, OLYMPUS_SHARES
    with pytest.warns(UserWarning, match="follows the list poorly"):
        at_working_distance, rms_stated = calibrate_front_aperture(
            heights, shares, numerical_aperture=0.94, object_index=1.333, distance_mm=2.05
        )
    effective, rms_free = calibrate_front_aperture(
        heights, shares, numerical_aperture=0.94, object_index=1.333, distance_range_mm=(0.2, 2.05)
    )
    assert rms_stated > 0.2
    assert rms_free < 0.03
    assert effective.distance_mm < 2.05


def test_front_aperture_search_stays_in_its_range_and_warns_on_a_poor_fit():
    heights, shares = OLYMPUS_HEIGHTS_MM, OLYMPUS_SHARES
    with pytest.warns(UserWarning):
        aperture, rms = calibrate_front_aperture(
            heights,
            shares,
            numerical_aperture=0.94,
            object_index=1.333,
            distance_range_mm=(0.05, 0.2),
        )
    assert 0.05 <= aperture.distance_mm <= 0.2
    assert rms > 0.1  # the range cannot hold a good fit, and the residual says so


def test_a_height_of_rounding_noise_counts_as_on_axis():
    falloff = FieldFalloff((0.0, 1.0), (1.0, 0.2))
    sin_max = 0.7
    edge = np.array([[sin_max * 0.999999, 0.0, np.sqrt(1 - (sin_max * 0.999999) ** 2)]])
    assert falloff.accepts(np.array([[1e-16, 0.0]]), edge, sin_max)[0]
