"""Tests of the tissue-phantom Monte Carlo (``raycrafter.core.tissue_scattering``)."""

import math

import numpy as np
import pytest
from scipy import integrate, stats

from raycrafter.core.tissue_scattering import (
    NON_SCATTERING,
    ZINTER_2011_LS50,
    ZINTER_2011_LS75,
    ZINTER_2011_LS100,
    Emitter,
    TissuePhantom,
    _emit,
    escaping_photons,
    free_path_mm,
    fresnel_reflectance,
    henyey_greenstein_cosine,
    scatter_direction,
    total_internal_reflection,
)

SIGMAS = 3.0
# Wide enough that no near-horizontal photon reaches a side before the top.
WIDE_BOX_MM = (1000.0, 1000.0, 10.0)


def henyey_greenstein_cdf(cos_theta: np.ndarray, g: float) -> np.ndarray:
    """Integral of the Henyey-Greenstein p(mu) = (1 - g^2) / (2 (1 + g^2 - 2 g mu)^1.5) from -1."""
    if g == 0:
        return (cos_theta + 1) / 2
    inverse_root = (1 + g * g - 2 * g * cos_theta) ** -0.5
    return (1 - g * g) / (2 * g) * (inverse_root - 1 / (1 + g))


@pytest.mark.parametrize("g", [0.0, 0.5, 0.9254, -0.6])
def test_henyey_greenstein_sampler_mean_and_distribution(g):
    """Mean cosine is g (3 sigma) and the sample passes a KS test against the HG CDF."""
    cosines = henyey_greenstein_cosine(g, np.random.default_rng(1).random(200_000))
    standard_error = cosines.std() / math.sqrt(cosines.size)
    assert abs(cosines.mean() - g) < SIGMAS * standard_error
    assert stats.kstest(cosines, lambda c: henyey_greenstein_cdf(c, g)).pvalue > 0.001


def test_free_paths_are_exponential():
    """Free paths with mean l_s pass a KS test against the exponential distribution."""
    mean_mm = 0.04895
    paths = free_path_mm(np.random.default_rng(2).random(100_000), mean_mm)
    assert stats.kstest(paths, "expon", args=(0, mean_mm)).pvalue > 0.001
    assert abs(paths.mean() - mean_mm) < SIGMAS * mean_mm / math.sqrt(paths.size)


@pytest.mark.parametrize("N", [1.0, -1.0, 0.99999, -0.9999999, 1 - 1e-11, -(1 - 1e-13), 0.6, 0.0])
def test_scatter_direction_is_unit_and_turns_by_the_sampled_angle(N):
    """The MCML update keeps unit length and turns by the requested angle, also along the z axis."""
    rng = np.random.default_rng(3)
    count = 1000
    transverse = math.sqrt(max(0.0, 1 - N * N))
    azimuth = rng.random() * 2 * np.pi
    old = np.array([transverse * math.cos(azimuth), transverse * math.sin(azimuth), N])
    cos_theta = rng.uniform(-1, 1, count)
    new = np.array(
        scatter_direction(
            np.full(count, old[0]),
            np.full(count, old[1]),
            np.full(count, old[2]),
            cos_theta,
            rng.uniform(0, 2 * np.pi, count),
        )
    )
    assert np.allclose(np.linalg.norm(new, axis=0), 1.0, atol=1e-12)
    assert np.allclose(old @ new, cos_theta, atol=1e-6)


def test_unscattered_photons_follow_the_ballistic_angle_law():
    """Photons escaping unscattered from depth d: per cos(theta) bin, (width / 2) exp(-d / (l_s cos))."""
    phantom = TissuePhantom("t", 48.95, 0.9254, 1.335, fresnel=False)
    depth_um = 100.0
    photons = 400_000
    result = escaping_photons(
        phantom,
        Emitter("box", depth_um=depth_um, thickness_um=0.0),
        photons,
        medium_above_index=1.52,  # no TIR: every upward photon can leave
        seed=4,
        sampler="random",
    )
    ballistic = result.N[result.scatter_count == 0]
    edges = np.linspace(0.1, 1.0, 10)
    observed = np.histogram(ballistic, bins=edges)[0]
    # Expected share per bin: integral of exp(-d / (l_s mu)) over mu, divided by 2 (isotropic).
    expected_share = np.array(
        [
            integrate.quad(lambda mu: math.exp(-depth_um / (48.95 * mu)) / 2, lo, hi)[0]
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ]
    )
    expected = photons * expected_share
    sigma = np.sqrt(photons * expected_share * (1 - expected_share))
    assert np.all(np.abs(observed - expected) < 3.5 * sigma)  # 3.5: nine bins are tested at once


def test_non_scattering_collects_the_cone_fraction():
    """No scattering, no Fresnel: the share escaping inside theta_NA is (1 - cos theta) / 2."""
    numerical_aperture, index = 0.95, 1.335
    cos_limit = math.sqrt(1 - (numerical_aperture / index) ** 2)
    photons = 200_000
    result = escaping_photons(
        TissuePhantom("plain", math.inf, 0.0, index, box_mm=WIDE_BOX_MM, fresnel=False),
        Emitter("box", depth_um=600.0),
        photons,
        medium_above_index=1.0,
        seed=5,
    )
    expected = (1 - cos_limit) / 2
    observed = np.sum(result.N > cos_limit) / photons
    sigma = math.sqrt(expected * (1 - expected) / photons)
    assert abs(observed - expected) < SIGMAS * sigma
    assert result.scatter_count.max() == 0
    assert result.event_cap == 0


def test_fresnel_reflectance_known_values():
    """Normal incidence, the critical angle and the s/p mean against hand-calculated values."""
    assert fresnel_reflectance(1.0, 1.0, 1.5) == pytest.approx(0.04)
    assert fresnel_reflectance(1.0, 1.5, 1.5) == 0.0
    critical = math.sqrt(1 - (1.0 / 1.335) ** 2)
    assert fresnel_reflectance(critical + 1e-6, 1.335, 1.0) < 1.0
    assert fresnel_reflectance(critical + 1e-3, 1.335, 1.0) > 0.4
    assert fresnel_reflectance(critical - 1e-6, 1.335, 1.0) == 1.0
    # 45 degrees in air onto n = 1.5: Rs = 0.0920, Rp = 0.0084 (textbook), mean 0.0502.
    r45 = fresnel_reflectance(math.cos(math.radians(45)), 1.0, 1.5)
    assert float(r45) == pytest.approx(0.0502, abs=1e-4)


def test_top_surface_fresnel_loss_matches_the_integral():
    """Without scattering, the share that escapes is the hemisphere average of 1 - R."""
    phantom = TissuePhantom("plain", math.inf, 0.0, 1.335, box_mm=WIDE_BOX_MM)
    photons = 200_000
    result = escaping_photons(
        phantom, Emitter("box", depth_um=300.0), photons, medium_above_index=1.52, seed=6
    )
    transmitted_share = integrate.quad(
        lambda mu: (1 - float(fresnel_reflectance(mu, 1.335, 1.52))) / 2, 0, 1, points=[0.5]
    )[0]
    sigma = math.sqrt(transmitted_share * (1 - transmitted_share) / photons)
    assert abs(result.fraction("escaped_top") - transmitted_share) < SIGMAS * sigma
    # Each reflecting photon (no scattering) is one event; the rest of the upward half reflects.
    reflected_share = 0.5 - transmitted_share
    sigma = math.sqrt(reflected_share * (1 - reflected_share) / photons)
    assert abs(result.reflected_back / photons - reflected_share) < SIGMAS * sigma


def test_absorption_is_beer_lambert_for_a_pencil_beam():
    """No scattering, mu_a = 10 /cm, 0.2 mm slab: transmitted share is exp(-mu_a d)."""
    phantom = TissuePhantom(
        "absorber", math.inf, 0.0, 1.0, absorption_length_um=1000.0, box_mm=(5, 5, 0.2)
    )
    photons = 100_000
    result = escaping_photons(phantom, Emitter("pencil"), photons, medium_above_index=1.0, seed=7)
    expected = math.exp(-0.2 / 1.0)
    sigma = math.sqrt(expected * (1 - expected) / photons)
    assert abs(result.fraction("lost_bottom") - expected) < SIGMAS * sigma
    assert result.absorbed + result.lost_bottom == photons


@pytest.mark.parametrize("emitter_shape", ["box", "disc"])
@pytest.mark.parametrize("fresnel", [True, False])
def test_every_photon_has_exactly_one_fate(emitter_shape, fresnel):
    """Fates add up to the photons emitted, with a small absorbing box where all fates occur."""
    phantom = TissuePhantom(
        "small",
        50.0,
        0.9,
        1.335,
        absorption_length_um=2000.0,
        box_mm=(0.4, 0.4, 0.5),
        fresnel=fresnel,
    )
    emitter = Emitter(emitter_shape, size_x_um=100, size_y_um=100, radius_um=50, depth_um=100)
    photons = 20_000
    result = escaping_photons(phantom, emitter, photons, medium_above_index=1.52, seed=8)
    assert sum(result.fates.values()) == photons == result.emitted
    assert result.escaped_top == result.x_mm.size == result.scatter_count.size
    for fate in ("escaped_top", "lost_side", "lost_bottom", "absorbed"):
        assert result.fates[fate] > 0
    assert result.event_cap == 0
    assert np.allclose(result.L**2 + result.M**2 + result.N**2, 1.0)
    assert np.all(result.N > 0)
    assert (result.reflected_back > 0) == fresnel


def test_event_cap_warns_and_keeps_the_count():
    """Photons still travelling when max_events runs out are counted and a warning is raised."""
    photons = 5_000
    with pytest.warns(UserWarning, match="still travelling"):
        result = escaping_photons(
            ZINTER_2011_LS50,
            Emitter("box", depth_um=600.0),
            photons,
            medium_above_index=1.52,
            seed=9,
            max_events=20,
        )
    assert result.event_cap > 0
    assert sum(result.fates.values()) == photons


def test_mcml_slab_benchmark():
    """Slab with mu_a = 10 /cm, mu_s = 90 /cm, g = 0.75, d = 0.02 cm, n = 1 on both sides.

    Reference (van de Hulst 1980, Table 35, as used to verify MCML in Wang, Jacques & Zheng 1995,
    Comput. Methods Programs Biomed. 47:131, and in Prahl et al. 1989): total diffuse
    reflectance 0.09739, total transmittance 0.66096. Values also found in Table 1 of
    arXiv:2110.15775 (9.739 % and 66.096 %). The tolerance is 3 SE + 0.002.
    """
    reference_reflectance, reference_transmittance = 0.09739, 0.66096
    slab = TissuePhantom(
        "MCML benchmark",
        scattering_length_um=1e4 / 90,
        anisotropy_g=0.75,
        refractive_index=1.0,
        absorption_length_um=1e4 / 10,
        box_mm=(20.0, 20.0, 0.2),
    )
    result = escaping_photons(slab, Emitter("pencil"), 400_000, medium_above_index=1.0, seed=10)
    reflectance = result.fraction("escaped_top")
    transmittance = result.fraction("lost_bottom")
    assert (
        abs(reflectance - reference_reflectance)
        < SIGMAS * result.standard_error("escaped_top") + 0.002
    )
    assert (
        abs(transmittance - reference_transmittance)
        < SIGMAS * result.standard_error("lost_bottom") + 0.002
    )
    # Photons are absorbed in the rest; the slab is wide enough that none leave by a side.
    assert result.lost_side == 0
    assert result.fraction("absorbed") == pytest.approx(
        1 - reference_reflectance - reference_transmittance, abs=0.005
    )


@pytest.mark.parametrize("sampler", ["sobol", "random"])
def test_same_seed_gives_identical_output(sampler):
    """Equal seeds reproduce every array; a different seed does not."""
    arguments = (ZINTER_2011_LS75, Emitter("disc", radius_um=50, depth_um=200), 5_000)
    first = escaping_photons(*arguments, medium_above_index=1.52, seed=11, sampler=sampler)
    second = escaping_photons(*arguments, medium_above_index=1.52, seed=11, sampler=sampler)
    other = escaping_photons(*arguments, medium_above_index=1.52, seed=12, sampler=sampler)
    for name in ("x_mm", "y_mm", "L", "M", "N", "scatter_count"):
        assert np.array_equal(getattr(first, name), getattr(second, name))
    assert first.fates == second.fates
    assert not np.array_equal(first.x_mm, other.x_mm[: first.x_mm.size])


def test_presets_and_validation():
    """The presets carry the paper's values; impossible phantoms and emitters are refused."""
    lengths = [
        p.scattering_length_um for p in (ZINTER_2011_LS50, ZINTER_2011_LS75, ZINTER_2011_LS100)
    ]
    assert lengths == [48.95, 73.43, 97.90]
    assert ZINTER_2011_LS50.anisotropy_g == 0.9254
    assert ZINTER_2011_LS50.refractive_index == 1.335
    assert ZINTER_2011_LS50.absorption_coefficient_per_mm == 0.0
    assert NON_SCATTERING.scattering_coefficient_per_mm == 0.0
    with pytest.raises(ValueError, match="anisotropy"):
        TissuePhantom("bad", 50.0, 1.0, 1.335)
    with pytest.raises(ValueError, match="below the phantom box"):
        escaping_photons(ZINTER_2011_LS50, Emitter(depth_um=20_000.0), 10, medium_above_index=1.52)
    with pytest.raises(ValueError, match="wider"):
        escaping_photons(ZINTER_2011_LS50, Emitter(size_x_um=20_000.0), 10, medium_above_index=1.52)
    with pytest.raises(ValueError, match="positive"):
        Emitter("box", size_x_um=0.0)
    with pytest.raises(ValueError, match="sampler"):
        escaping_photons(
            ZINTER_2011_LS50, Emitter("pencil"), 10, medium_above_index=1.52, sampler="halton"
        )
    with pytest.raises(ValueError, match="sampler"):
        escaping_photons(ZINTER_2011_LS50, Emitter(), 10, medium_above_index=1.52, sampler="halton")


def test_pencil_arrays_do_not_share_memory():
    """The transport updates the start arrays in place, so each must be its own array."""
    arrays = _emit(Emitter("pencil"), 10, np.random.default_rng(0), "sobol")
    for i, first in enumerate(arrays):
        for second in arrays[i + 1 :]:
            assert not np.shares_memory(first, second)


def assert_x_y_symmetric(result, relative=0.05):
    """Escape positions and directions are symmetric under x <-> y and mean zero."""
    assert result.escaped_top > 5000
    for first, second in ((result.x_mm, result.y_mm), (result.L, result.M)):
        rms_x, rms_y = np.sqrt(np.mean(first**2)), np.sqrt(np.mean(second**2))
        assert abs(rms_x / rms_y - 1) < relative
        for values in (first, second):
            assert abs(values.mean()) < 4 * values.std() / math.sqrt(values.size)


def test_pencil_escape_positions_are_symmetric_in_x_and_y():
    """MCML slab: the scattered light spreads the same way along x and y (it did not, once)."""
    slab = TissuePhantom(
        "slab", 1e4 / 90, 0.75, 1.0, absorption_length_um=1e3, box_mm=(20.0, 20.0, 0.2)
    )
    result = escaping_photons(slab, Emitter("pencil"), 100_000, medium_above_index=1.0, seed=13)
    assert_x_y_symmetric(result)
    assert np.sqrt(np.mean(result.x_mm**2)) > 0.01  # it did spread


def test_box_emitter_escape_positions_are_symmetric_in_x_and_y():
    """A square box emitter in the Zinter phantom gives x <-> y symmetric escapes."""
    result = escaping_photons(
        ZINTER_2011_LS50, Emitter("box", depth_um=300.0), 40_000, medium_above_index=1.52, seed=14
    )
    assert_x_y_symmetric(result)


@pytest.mark.parametrize("fresnel", [False, True])
def test_total_internal_reflection_with_air_above(fresnel):
    """Non-scattering tissue under air: only photons inside the critical angle escape.

    With fresnel off the escaped share is (1 - cos theta_c) / 2; with it on, the hemisphere
    average of 1 - R over the cone. Photons beyond the critical angle reflect and leave by the
    bottom: none is reported as escaped.
    """
    index = 1.335
    phantom = TissuePhantom("plain", math.inf, 0.0, index, box_mm=WIDE_BOX_MM, fresnel=fresnel)
    photons = 200_000
    result = escaping_photons(
        phantom, Emitter("box", depth_um=300.0), photons, medium_above_index=1.0, seed=15
    )
    cos_critical = math.sqrt(1 - (1 / index) ** 2)
    assert np.all(result.N > cos_critical)
    if fresnel:
        expected = integrate.quad(
            lambda mu: (1 - float(fresnel_reflectance(mu, index, 1.0))) / 2, cos_critical, 1.0
        )[0]
    else:
        expected = (1 - cos_critical) / 2
    sigma = math.sqrt(expected * (1 - expected) / photons)
    assert abs(result.fraction("escaped_top") - expected) < SIGMAS * sigma
    assert result.reflected_back > 0
    # The rest (no absorption, no scattering) go down: out of the bottom, or a side if grazing.
    assert result.lost_bottom + result.lost_side + result.escaped_top == photons


def test_total_internal_reflection_helper():
    """True at and beyond the critical angle, False inside it; never when going to higher index."""
    critical = math.sqrt(1 - (1.0 / 1.335) ** 2)
    assert total_internal_reflection(critical - 1e-6, 1.335, 1.0)
    assert not total_internal_reflection(critical + 1e-6, 1.335, 1.0)
    assert not total_internal_reflection(0.01, 1.0, 1.5)


def test_a_coverslip_under_air_reflects_partly_at_the_glass_and_totally_at_the_air():
    """Tissue, glass (1.52), air: the Fresnel share is the tissue/glass face's, and every photon
    beyond n sin(theta) = 1 is totally reflected (by the air behind the glass) and comes back.
    The escaped share is the hemisphere average of 1 - R(glass) inside the air's critical cone."""
    index, glass = 1.335, 1.52
    phantom = TissuePhantom("plain", math.inf, 0.0, index, box_mm=WIDE_BOX_MM, fresnel=True)
    photons = 200_000
    result = escaping_photons(
        phantom,
        Emitter("box", depth_um=300.0),
        photons,
        medium_above_index=glass,
        lowest_index_above=1.0,
        seed=15,
    )
    cos_critical = math.sqrt(1 - (1 / index) ** 2)
    assert np.all(result.N > cos_critical)
    expected = integrate.quad(
        lambda mu: (1 - float(fresnel_reflectance(mu, index, glass))) / 2, cos_critical, 1.0
    )[0]
    sigma = math.sqrt(expected * (1 - expected) / photons)
    assert abs(result.fraction("escaped_top") - expected) < SIGMAS * sigma
