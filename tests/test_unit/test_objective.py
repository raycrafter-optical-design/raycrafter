"""The aplanatic virtual objective (#355): mapping, focus, optical path, coma.

Ported from the prototype's tests (2p_tissue_phantom ``tests/test_unit/test_virtual_objective.py``).

Synthetic and fast; no Zemax. The wavefront checks use an independent restatement of the OPD
(``plane_wave_opd``) and a Zernike fit of it, and a negative control (Optiland's own ideal lens,
whose path depends on where a ray crosses the lens, not on its field) to show that the coma test
can fail: the control has linear coma, the objective does not.
"""

from __future__ import annotations

from math import factorial

import numpy as np
import pytest
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core.objective import AplanaticObjective, trace_rays
from tests.objective_optic import objective_optic

WAVELENGTH_MM = 520e-6


# ---- helpers ------------------------------------------------------------------------------


def hexapolar_disc(rings: int = 12) -> np.ndarray:
    """(N, 2) points filling the unit disc, the first being the centre."""
    points = [(0.0, 0.0)]
    for ring in range(1, rings + 1):
        for step in range(6 * ring):
            angle = 2 * np.pi * step / (6 * ring)
            points.append((ring / rings * np.cos(angle), ring / rings * np.sin(angle)))
    return np.array(points)


def rays_aimed_at_pupil(objective, field_xy_mm, disc, fill=0.99):
    """Starts (N, 3) and directions (N, 3) of rays from the focal-plane point ``field_xy_mm``
    whose direction cosines (L, M) fill the NA cone as ``disc`` (the unit disc) fills a circle:
    (L, M) = disc x sin(theta_max) x fill."""
    cosines = disc * objective.sin_theta_max * fill
    directions = np.column_stack([cosines, np.sqrt(1.0 - np.sum(cosines**2, axis=1))])
    starts = np.tile([field_xy_mm[0], field_xy_mm[1], 0.0], (len(disc), 1))
    return starts, directions


def plane_wave_opd(path, positions, directions, reference=0):
    """OPD (mm) against the plane through ``positions[reference]`` normal to its direction:
    each ray's path plus the way from its exit point, along its own direction, to that plane.
    (Restated here from the definition, not taken from the module.)"""
    normal = directions[reference]
    to_plane = ((positions[reference] - positions) @ normal) / (directions @ normal)
    return path + to_plane - path[reference]


def zernike_columns(u, v, max_order=8):
    """Unnormalised Zernike terms R_n^m(r) cos / sin(m theta), by (n, m, 'c' or 's')."""
    radius, angle = np.hypot(u, v), np.arctan2(v, u)
    columns = {}
    for n in range(max_order + 1):
        for m in range(n % 2, n + 1, 2):
            radial = np.zeros_like(radius)
            for k in range((n - m) // 2 + 1):
                radial += (
                    (-1) ** k
                    * factorial(n - k)
                    / (factorial(k) * factorial((n + m) // 2 - k) * factorial((n - m) // 2 - k))
                    * radius ** (n - 2 * k)
                )
            if m == 0:
                columns[(n, 0, "c")] = radial
            else:
                columns[(n, m, "c")] = radial * np.cos(m * angle)
                columns[(n, m, "s")] = radial * np.sin(m * angle)
    return columns


def zernike_fit(disc, opd_mm):
    """{(n, m, 'c'|'s'): coefficient in waves} of the OPD sampled on the unit disc."""
    columns = zernike_columns(disc[:, 0], disc[:, 1])
    keys = list(columns)
    coefficients, *_ = np.linalg.lstsq(np.stack([columns[k] for k in keys], 1), opd_mm, rcond=None)
    return {key: value / WAVELENGTH_MM for key, value in zip(keys, coefficients)}


def objective_coma_waves(objective, field_mm, disc):
    """Coefficient (waves) of the coma term (3 r^3 - 2 r) sin(theta) of the wavefront of a field
    point on the y axis, which is the meridional coma of that field."""
    starts, directions = rays_aimed_at_pupil(objective, (0.0, field_mm), disc)
    traced = objective.trace(starts, directions)
    assert traced.accepted.all()
    return zernike_fit(disc, objective.opd_mm(traced, reference_index=0))[(3, 1, "s")]


def ideal_lens_coma_waves(focal_length_mm, object_index, objective, field_mm, disc):
    """The same coefficient for Optiland's own ideal (paraxial) lens, whose path depends only on
    where a ray crosses the lens: the negative control. Same rays as the objective's."""
    radius = object_index * focal_length_mm
    optic = Optic()
    optic.surfaces.add(
        index=0, radius=np.inf, thickness=radius, material=IdealMaterial(object_index)
    )
    optic.surfaces.add(
        index=1,
        surface_type="paraxial",
        f=focal_length_mm,
        thickness=50.0,
        material=IdealMaterial(1.0),
    )
    optic.surfaces.add(index=2)
    starts, directions = rays_aimed_at_pupil(objective, (0.0, field_mm), disc)
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    rays = RealRays(
        starts[:, 0],
        starts[:, 1],
        starts[:, 2] - radius,
        directions[:, 0],
        directions[:, 1],
        directions[:, 2],
        np.ones(len(starts)),
        np.full(len(starts), 0.52),
    )
    optic.surfaces.trace(rays)
    lens = optic.surfaces.surfaces[1]
    positions = np.column_stack([lens.x, lens.y, lens.z])
    out = np.column_stack([lens.L, lens.M, lens.N])
    opd = plane_wave_opd(np.asarray(lens.opd), positions, out)
    return zernike_fit(disc, opd)[(3, 1, "s")]


def odd_polynomial_coefficients(fields, values, powers=(1, 3, 5, 7)):
    """Least-squares c_1 y + c_3 y^3 + c_5 y^5 + c_7 y^7 through (field, value) pairs (the
    coma is odd in the field; the higher terms stop them leaking into the linear one)."""
    basis = np.stack([np.asarray(fields) ** power for power in powers], axis=1)
    return np.linalg.lstsq(basis, values, rcond=None)[0]


# ---- parameters ---------------------------------------------------------------------------


def test_back_aperture_is_two_f_na_for_every_immersion_index():
    """h = n f sin(theta) with n sin(theta_max) = NA gives a back aperture of 2 f NA: the index
    changes the angle in the medium, not the aperture. Water, 1.33, and oil 1.515 included."""
    for index, numerical_aperture in [(1.0, 0.8), (1.33, 1.0), (1.515, 1.4)]:
        objective = AplanaticObjective(9.0, numerical_aperture, index)
        assert objective.back_aperture_diameter_mm == pytest.approx(2 * 9.0 * numerical_aperture)
        assert objective.object_sphere_radius_mm == pytest.approx(index * 9.0)
        # The marginal ray in the medium lands at the rim: 9 x NA, whatever the index.
        theta = np.arcsin(numerical_aperture / index)
        traced = objective.trace([[0, 0, 0]], [[np.sin(theta) * 0.999999, 0, np.cos(theta)]])
        assert traced.accepted[0]
        assert traced.positions_mm[0, 0] == pytest.approx(9.0 * numerical_aperture, rel=1e-5)
        beyond = objective.trace([[0, 0, 0]], [[np.sin(theta) * 1.001, 0, np.cos(theta)]])
        assert not beyond.accepted[0]


def test_parameters_are_checked():
    with pytest.raises(ValueError):
        AplanaticObjective(9.0, 1.2, 1.0)  # NA above the index
    with pytest.raises(ValueError):
        AplanaticObjective(-9.0, 0.5)
    with pytest.raises(ValueError):
        AplanaticObjective(9.0, 0.5, object_index=0.9)
    with pytest.raises(ValueError):
        AplanaticObjective(9.0, 0.5, working_distance_mm=50.0)  # behind the principal sphere's rim


def test_objective_round_trips_through_a_dict():
    from raycrafter.core.objective_field_limit import FieldFalloff, FrontAperture

    for limit in (None, FrontAperture(3.0, 1.0), FieldFalloff((0.0, 1.0, 2.0), (1.0, 0.5, 0.0))):
        objective = AplanaticObjective(
            9.0, 0.8, 1.0, working_distance_mm=2.0, pupil_distance_mm=15.0, field_limit=limit
        )
        assert AplanaticObjective.from_dict(objective.to_dict()) == objective


# ---- the mapping --------------------------------------------------------------------------


def test_pupil_mapping_is_sine_not_tangent():
    """NA 0.8 in air: the marginal ray lands at f * 0.8, not f * tan = 1.33 f; and a ray at 30
    degrees lands at f sin(30) = 0.5 f, not f tan(30) = 0.577 f. Azimuth is kept."""
    focal_length = 10.0
    objective = AplanaticObjective(focal_length, 0.8, 1.0)
    for angle_deg in (10.0, 30.0, np.degrees(np.arcsin(0.8)) - 1e-6):
        theta = np.radians(angle_deg)
        for azimuth in (0.0, 0.7, 2.5, -1.9):
            direction = [
                np.sin(theta) * np.cos(azimuth),
                np.sin(theta) * np.sin(azimuth),
                np.cos(theta),
            ]
            traced = objective.trace([[0, 0, 0]], [direction])
            assert traced.accepted[0]
            x, y, _ = traced.positions_mm[0]
            assert np.hypot(x, y) == pytest.approx(focal_length * np.sin(theta), rel=1e-12)
            assert np.hypot(x, y) != pytest.approx(focal_length * np.tan(theta), rel=1e-3)
            assert np.arctan2(y, x) == pytest.approx(azimuth)
            # On axis the output is parallel to the axis.
            np.testing.assert_allclose(traced.directions[0], [0, 0, 1], atol=1e-14)
    marginal = np.arcsin(0.8) - 1e-9
    traced = objective.trace([[0, 0, 0]], [[np.sin(marginal), 0, np.cos(marginal)]])
    assert traced.positions_mm[0, 0] == pytest.approx(8.0, abs=1e-6)  # f NA
    assert np.tan(marginal) * focal_length == pytest.approx(
        13.33, abs=0.01
    )  # what a thin lens gives


def test_field_point_output_is_collimated_at_the_paraxial_angle():
    """The beam of an object point at height Y leaves parallel, with slope -Y / f in both axes."""
    objective = AplanaticObjective(9.0, 0.8, 1.333)
    disc = hexapolar_disc(8)
    for field in [(0.0, 0.5), (0.4, 0.0), (-0.3, 0.2)]:
        starts, directions = rays_aimed_at_pupil(objective, field, disc)
        traced = objective.trace(starts, directions)
        assert traced.accepted.all()
        slope = traced.directions[:, :2] / traced.directions[:, 2:3]
        np.testing.assert_allclose(
            slope, np.tile(-np.array(field) / 9.0, (len(disc), 1)), atol=1e-14
        )


def test_matches_an_ideal_lens_near_the_axis():
    """Paraxially the objective is Optiland's ideal lens of focal length f with the object at its
    front focal point, a distance n f in front: the same exit height and direction for small
    angles and small fields, and the same focal length."""
    focal_length, index = 9.0, 1.333
    objective = AplanaticObjective(focal_length, 0.5, index)
    radius = objective.object_sphere_radius_mm
    ideal = Optic()
    ideal.surfaces.add(index=0, radius=np.inf, thickness=radius, material=IdealMaterial(index))
    ideal.surfaces.add(
        index=1,
        surface_type="paraxial",
        f=focal_length,
        thickness=30.0,
        material=IdealMaterial(1.0),
    )
    ideal.surfaces.add(index=2)
    ideal.wavelengths.add(value=0.55, is_primary=True)
    small = 1e-4
    rng = np.random.default_rng(1)
    starts = np.column_stack(
        [rng.uniform(-1, 1, 20) * small, rng.uniform(-1, 1, 20) * small, np.zeros(20)]
    )
    directions = np.column_stack(
        [rng.uniform(-1, 1, 20) * small, rng.uniform(-1, 1, 20) * small, np.ones(20)]
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    rays = RealRays(
        starts[:, 0],
        starts[:, 1],
        starts[:, 2] - radius,
        directions[:, 0],
        directions[:, 1],
        directions[:, 2],
        np.ones(20),
        np.full(20, 0.52),
    )
    ideal.surfaces.trace(rays)
    lens = ideal.surfaces.surfaces[1]
    traced = objective.trace(starts, directions)
    scale = small * radius  # exit heights are of this size
    np.testing.assert_allclose(
        traced.positions_mm[:, :2], np.column_stack([lens.x, lens.y]), atol=1e-6 * scale
    )
    np.testing.assert_allclose(
        traced.directions[:, :2], np.column_stack([lens.L, lens.M]), atol=1e-6 * small
    )
    # The focal length, as Optiland's paraxial trace reads it.
    assert objective_optic(objective).paraxial.f2() == pytest.approx(focal_length, rel=1e-9)
    assert ideal.paraxial.f2() == pytest.approx(focal_length, rel=1e-9)


def test_object_off_focus_obeys_the_lens_law():
    """A point source on the axis a little off the focal plane gives rays that converge where the
    thin-lens equation n / s_o + 1 / s_i = 1 / f says (s measured from the principal plane)."""
    focal_length, index = 9.0, 1.333
    objective = AplanaticObjective(focal_length, 0.5, index)
    defocus = 0.4  # the object this far behind the focal plane
    s_object = index * focal_length + defocus
    expected_image = 1.0 / (1.0 / focal_length - index / s_object)
    angle = 2e-4
    traced = objective.trace(
        [[0, 0, -defocus]] * 2,
        [[np.sin(angle), 0, np.cos(angle)], [0, np.sin(angle), np.cos(angle)]],
    )
    # Where each ray meets the axis, measured from the principal plane.
    height = np.hypot(*traced.positions_mm[:, :2].T)
    slope = np.hypot(*traced.directions[:, :2].T) / traced.directions[:, 2]
    np.testing.assert_allclose(height / slope, expected_image, rtol=1e-3)


# ---- the focus and the optical path -------------------------------------------------------


@pytest.mark.parametrize(
    "parameters",
    [
        dict(focal_length_mm=9.0, numerical_aperture=0.95, object_index=1.0),
        dict(focal_length_mm=9.0, numerical_aperture=1.0, object_index=1.333),
        dict(focal_length_mm=2.0, numerical_aperture=1.4, object_index=1.515),
    ],
)
def test_on_axis_wavefront_is_perfect_at_any_na(parameters):
    """Zero OPD on axis, for every ray to the full NA (not only paraxially), for the infinite
    conjugate (plane wave)."""
    objective = AplanaticObjective(**parameters)
    disc = hexapolar_disc(14)
    starts, directions = rays_aimed_at_pupil(objective, (0.0, 0.0), disc, fill=0.9999)
    traced = objective.trace(starts, directions)
    assert traced.accepted.all()
    opd = objective.opd_mm(traced, reference_index=0)
    assert np.max(np.abs(opd)) < 1e-12  # rounding only, mm
    # The same result from the definition: every ray's path to the plane is the same.
    independent = plane_wave_opd(traced.optical_path_mm, traced.positions_mm, traced.directions)
    np.testing.assert_allclose(independent, 0.0, atol=1e-12)
    np.testing.assert_allclose(traced.directions, [[0, 0, 1]] * len(disc), atol=1e-14)


def test_no_coma_linear_in_field_and_a_control_that_has_it():
    """The coma of the wavefront (the (3 r^3 - 2 r) sin(theta) Zernike term) of field points up
    to the rated field has no part that is linear in the field: fitted as c1 y + c3 y^3 + c5 y^5 +
    c7 y^7 the linear coefficient is zero to the fit's numerical precision. The control,
    Optiland's ideal lens with its field-independent path (which breaks the sine condition), has
    a linear coefficient of hundreds of waves per mm of field: the test would see a linear coma
    if there were one. With the plane path the wavefront of every field point is flat (tilt and
    piston only), so there is no astigmatism either: the field aberration of the prototype's
    sphere path is not here."""
    focal_length = 9.0
    objective = AplanaticObjective(focal_length, 0.8, 1.0)
    disc = hexapolar_disc(14)
    fields = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.66])  # mm, up to the rated field edge
    objective_coma = np.array([objective_coma_waves(objective, y, disc) for y in fields])
    control_coma = np.array(
        [ideal_lens_coma_waves(focal_length, 1.0, objective, y, disc) for y in fields]
    )
    objective_linear = odd_polynomial_coefficients(fields, objective_coma)[0]
    control_linear = odd_polynomial_coefficients(fields, control_coma)[0]
    assert abs(control_linear) > 300  # waves per mm of field: the check is able to fail
    assert abs(objective_linear) < 1e-8  # waves per mm
    assert abs(objective_linear) < 1e-9 * abs(control_linear)
    # The wavefront is a plane at every field (module docstring): astigmatism is zero too.
    assert np.max(np.abs(objective_coma)) < 1e-9
    starts, directions = rays_aimed_at_pupil(objective, (0.0, 0.66), disc)
    edge_fit = zernike_fit(disc, objective.opd_mm(objective.trace(starts, directions), 0))
    assert abs(edge_fit[(2, 2, "c")]) < 1e-6


def test_off_axis_chief_ray_is_parallel_to_the_axis_and_height_is_measured_from_it():
    """Telecentric in object space: the chief ray of a field point travels along z, leaves at
    the point's height Y and crosses the back focal plane on the axis; the others are at
    Y + n f sin(theta) from it, azimuth kept."""
    focal_length, index = 9.0, 1.333
    objective = AplanaticObjective(focal_length, 0.9, index)
    field = np.array([0.3, -0.2])
    chief = objective.trace([[*field, 0.0]], [[0, 0, 1]])
    np.testing.assert_allclose(chief.positions_mm[0, :2], field, atol=1e-14)
    np.testing.assert_allclose(chief.pupil_positions_mm[0], 0.0, atol=1e-14)  # the stop's centre
    theta, azimuth = np.radians(35.0), 1.1
    direction = [np.sin(theta) * np.cos(azimuth), np.sin(theta) * np.sin(azimuth), np.cos(theta)]
    ray = objective.trace([[*field, 0.0]], [direction])
    offset = ray.positions_mm[0, :2] - field
    assert np.hypot(*offset) == pytest.approx(index * focal_length * np.sin(theta), rel=1e-12)
    assert np.arctan2(offset[1], offset[0]) == pytest.approx(azimuth)
    # At the back focal plane the position is exactly that offset: the NA cone is not shifted.
    np.testing.assert_allclose(ray.pupil_positions_mm[0], offset, atol=1e-12)


# ---- limits, defocus, the function for #7 -------------------------------------------------


def test_pupil_clips_away_from_the_back_focal_plane_follow_the_tilted_beam():
    """With the back aperture 20 mm beyond the principal plane (f = 10) the beam of a field point
    slides across it: the position there is Y (1 - pupil distance / f) + n f sin(theta). A ray
    inside the NA is cut."""
    objective = AplanaticObjective(10.0, 0.5, 1.0, pupil_distance_mm=20.0)
    edge = np.arcsin(0.5) - 1e-6
    toward_negative_y = [0.0, -np.sin(edge), np.cos(edge)]
    on_axis = objective.trace([[0, 0, 0]], [toward_negative_y])
    assert on_axis.accepted[0]  # field point on axis: no tilt, no slide
    off_axis = objective.trace([[0, 1.0, 0]], [toward_negative_y])
    assert off_axis.inside_numerical_aperture[0]
    assert off_axis.pupil_positions_mm[0, 1] == pytest.approx(
        1.0 * (1 - 20.0 / 10.0) - 5.0, abs=1e-4
    )
    assert not off_axis.inside_pupil[0]
    assert not off_axis.accepted[0]
    # At the back focal plane (the default) the same ray is accepted: nothing slides.
    assert AplanaticObjective(10.0, 0.5, 1.0).trace([[0, 1.0, 0]], [toward_negative_y]).accepted[0]


def test_trace_rays_flags_rays_that_cannot_pass():
    objective = AplanaticObjective(9.0, 0.5, 1.0)
    traced = trace_rays(
        objective, [[0, 0, 0], [0, 0, 0], [0, 0, 0]], [[0, 0, -1], [0.9, 0, 0.1], [0, 0, 1]]
    )
    assert traced.accepted.tolist() == [False, False, True]
    assert traced.reached.tolist() == [False, True, True]
    assert traced.inside_numerical_aperture.tolist() == [False, False, True]


def test_defocus_object_rays_not_from_the_focal_plane_are_handled():
    """Starting z need not be 0: a ray's field point is where its line crosses the focal plane."""
    objective = AplanaticObjective(9.0, 0.5, 1.0)
    direction = np.array([0.1, 0.2, 1.0])
    direction /= np.linalg.norm(direction)
    near = objective.trace([[0, 0, 0]], [direction])
    along = objective.trace([[0, 0, 0] + direction * 0.7], [direction])  # same line, later start
    np.testing.assert_allclose(along.positions_mm, near.positions_mm, atol=1e-12)
    assert along.optical_path_mm[0] == pytest.approx(near.optical_path_mm[0] - 0.7, abs=1e-12)


def test_wavefront_tilt_is_the_tan_against_sin_difference():
    """The wavefront leaves only a tilt in the wavefront that is linear in the pupil coordinate:
    n (1 / sqrt(1 + (Y/f)^2) - 1) Y in OPD per unit direction cosine. It pins the tilt of the
    output beam (a beam tilted by 2 Y / f would give a tilt of a different size)."""
    focal_length, field = 9.0, 0.5
    disc = hexapolar_disc(14)
    objective = AplanaticObjective(focal_length, 0.8, 1.333)
    starts, directions = rays_aimed_at_pupil(objective, (0.0, field), disc)
    opd = objective.opd_mm(objective.trace(starts, directions), reference_index=0)
    tilt_waves = zernike_fit(disc, opd)[(1, 1, "s")]
    per_cosine = 1.333 * (1 / np.sqrt(1 + (field / focal_length) ** 2) - 1) * field
    expected = per_cosine * objective.sin_theta_max * 0.99 / WAVELENGTH_MM
    assert tilt_waves == pytest.approx(expected, rel=2e-3)
