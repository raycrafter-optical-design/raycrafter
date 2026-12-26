"""Each ray's loss at the glass faces it crosses (#540): against a ray trace and Fresnel's
equations written out here in numpy, with the faces' real normals and s and p kept apart."""

import math
from dataclasses import replace

import numpy as np
import pytest
from optiland.rays import RealRays

from raycrafter.core import lens_coating
from raycrafter.core.face_reflection import ASSUMED, BROADBAND, FILM, FRESNEL, HELD
from raycrafter.core.field_launch import local_z, transmitted
from raycrafter.core.glass_path import absorption_data, refractive_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_lens
from raycrafter.core.ray_losses import (
    DesignLosses,
    RayLosses,
    design_faces,
    design_losses,
    glass_runs,
    normal_incidence_share,
)
from raycrafter.core.state import ObjectPoint, OpticalState
from raycrafter.core.transmission import compute_transmission
from raycrafter.core.windows import make_window
from raycrafter.lenscatalog import edmund_optics, thorlabs, vendors

WAVELENGTH_NM = 550.0
CATALOG = vendors.load_catalog()


def bench(*parts: str, first_z: float = 12.0, **settings) -> OpticalState:
    """Thorlabs lenses one behind another, 5 mm apart, with an object point on the axis."""
    lenses, front = thorlabs.load_lenses(), first_z
    elements = []
    for part in parts:
        elements.append(make_lens(lenses[part], front))
        front = elements[-1].back_z + 5.0
    return OpticalState(
        elements=elements,
        fields=[ObjectPoint(numerical_aperture=0.2, wavelength_nm=WAVELENGTH_NM)],
        source_z=0.0,
        image_z=front + 40.0,
        **settings,
    )


def cone_of_rays(count: int = 4000, half_angle_deg: float = 40.0, height_mm: float = 2.0):
    """Starting points (on the plane z = 0, on and off the axis) and directions of rays spread
    over a cone about the axis."""
    generator = np.random.default_rng(540)
    cosine = 1.0 - generator.uniform(0.0, 1.0 - math.cos(math.radians(half_angle_deg)), count)
    azimuth = generator.uniform(0.0, 2.0 * math.pi, count)
    sine = np.sqrt(1.0 - cosine**2)
    directions = np.array([sine * np.cos(azimuth), sine * np.sin(azimuth), cosine])
    starts = np.zeros((3, count))
    starts[1, count // 2 :] = height_mm
    return starts, directions


def traced_with_losses(state: OpticalState, starts, directions, faces=None):
    """The rays traced through the design's optical system with ``RayLosses``; returns the
    share each ray kept and which rays got through."""
    optic = build_optic(state)
    count = starts.shape[1]
    rays = RealRays(
        x=starts[0].copy(),
        y=starts[1].copy(),
        z=np.full(count, local_z(state, optic, state.source_z)),
        L=directions[0].copy(),
        M=directions[1].copy(),
        N=directions[2].copy(),
        intensity=np.ones(count),
        wavelength=np.full(count, WAVELENGTH_NM / 1000.0),
    )
    if faces is None:
        faces = design_faces(state, WAVELENGTH_NM, CATALOG)
    losses = RayLosses(DesignLosses(tuple(faces)), count)
    for number, surface in enumerate(optic.surfaces.surfaces[:-1]):
        losses.trace(number, surface, rays)
    with np.errstate(invalid="ignore"):
        return losses, transmitted(rays)


def own_transmission(state: OpticalState, starts, directions) -> np.ndarray:
    """What the spherical and flat faces of the design's lenses pass of each ray, bare: an
    independent trace (intersections, normals and Snell's law written out), with the Fresnel
    amplitudes of s and p at each face. NaN for a ray that misses a face or is totally
    reflected."""
    return own_trace(state, starts, directions)[0]


def own_trace(state: OpticalState, starts, directions, k_of=lambda _material: 0.0):
    """The shares each ray keeps at the faces and in the glass (extinction coefficients
    ``k_of(material)``), by an independent trace (``own_transmission``)."""
    absorbance = np.zeros(starts.shape[1])
    material_before = state.source_medium
    points, along = starts.astype(float).copy(), directions.astype(float).copy()
    passed = np.ones(points.shape[1])
    index_before = (
        1.0
        if material_before == "air"
        else float(refractive_index(material_before, WAVELENGTH_NM)[0])
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        for lens in state.elements:
            vertex_z = lens.z
            for surface in lens.surfaces_in_use():
                material = surface.material_after
                index_after = (
                    1.0
                    if material == "air"
                    else float(refractive_index(material, WAVELENGTH_NM)[0])
                )
                if math.isinf(surface.radius):
                    distance = (vertex_z - points[2]) / along[2]
                    points = points + distance * along
                    normals = np.zeros_like(points)
                    normals[2] = 1.0
                else:
                    centre = np.array([[0.0], [0.0], [vertex_z + surface.radius]])
                    offset = points - centre
                    half_b = np.sum(offset * along, axis=0)
                    root = np.sqrt(half_b**2 - np.sum(offset**2, axis=0) + surface.radius**2)
                    # The nearer crossing for a face bulging towards the light, else the farther
                    distance = -half_b - root if surface.radius > 0 else -half_b + root
                    points = points + distance * along
                    normals = (points - centre) / surface.radius
                    normals = normals * np.sign(np.sum(normals * along, axis=0))
                k = 0.0 if material_before == "air" else k_of(material_before)
                absorbance += 4.0 * np.pi * k * distance / (WAVELENGTH_NM * 1e-6)
                material_before = material
                cos_before = np.sum(normals * along, axis=0)
                ratio = index_before / index_after
                cos_after = np.sqrt(1.0 - ratio**2 * (1.0 - cos_before**2))  # NaN: no ray
                along = ratio * along + (cos_after - ratio * cos_before) * normals
                # Fresnel's amplitudes through the face, and the power they carry
                s = (
                    2
                    * index_before
                    * cos_before
                    / (index_before * cos_before + index_after * cos_after)
                )
                p = (
                    2
                    * index_before
                    * cos_before
                    / (index_after * cos_before + index_before * cos_after)
                )
                power = index_after * cos_after / (index_before * cos_before)
                passed = passed * 0.5 * power * (s**2 + p**2)
                index_before = index_after
                vertex_z += surface.thickness_after
    return passed, np.exp(-absorbance)


def test_bare_lenses_pass_what_an_independent_trace_with_real_normals_gives():
    # Two bare plano-convex lenses close to a point: rays meet the faces at up to 60 degrees
    state = bench("LA1951", "LA1951")
    starts, directions = cone_of_rays()
    losses, through = traced_with_losses(state, starts, directions)
    expected = own_transmission(state, starts, directions)

    assert through.sum() > 2000
    assert losses.passed[ASSUMED][through] == pytest.approx(expected[through], rel=1e-9)
    # The steep rays lose much more than the 16 % of four faces met head-on
    assert expected[through].min() < 0.80
    assert expected[through].max() == pytest.approx(
        normal_incidence_share(losses._faces.values()), abs=2e-3
    )
    # Each lens's share multiplies up to the whole
    assert losses.by_element[0][ASSUMED] * losses.by_element[1][ASSUMED] == pytest.approx(
        losses.passed[ASSUMED]
    )


def test_a_cemented_doublet_passes_what_the_independent_trace_gives_when_bare():
    state = bench("AC254-050-A")
    state.elements[0].coating = None
    faces = [replace(face, model=FRESNEL) for face in design_faces(state, WAVELENGTH_NM, CATALOG)]
    faces = [
        replace(
            face,
            normal_reflectance=(
                (face.index_before - face.index_after) / (face.index_before + face.index_after)
            )
            ** 2,
        )
        for face in faces
    ]
    starts, directions = cone_of_rays(half_angle_deg=30.0)
    losses, through = traced_with_losses(state, starts, directions, faces)
    expected = own_transmission(state, starts, directions)
    assert through.sum() > 1000
    assert losses.passed[ASSUMED][through] == pytest.approx(expected[through], rel=1e-9)


def test_a_ray_the_trace_stops_keeps_what_it_had():
    state = bench("LA1951", "LA1951")
    starts, directions = cone_of_rays(half_angle_deg=70.0)
    losses, through = traced_with_losses(state, starts, directions)
    assert (~through).any()
    assert np.isfinite(losses.passed).all()
    assert np.all((losses.passed > 0.0) & (losses.passed <= 1.0))


def test_head_on_the_faces_pass_what_the_central_ray_transmission_has():
    for state in (bench("LA1951"), bench("LA1951-A", "AC254-050-A"), bench("AC254-050-B")):
        faces = design_faces(state, WAVELENGTH_NM, CATALOG)
        central = compute_transmission(state, 0, CATALOG)
        surfaces = np.prod([1.0 - surface.reflectance for surface in central.surfaces])
        assert normal_incidence_share(faces) == pytest.approx(surfaces, rel=1e-12)
        assert central.total == pytest.approx(
            surfaces * central.absorption * central.boxes_and_polarisation, rel=1e-12
        )
        # ... and so does a ray along the axis
        axis = np.array([[0.0], [0.0], [1.0]])
        losses, _through = traced_with_losses(state, np.zeros((3, 1)), axis, faces)
        assert losses.passed[:, 0] == pytest.approx(surfaces, rel=1e-9)


def test_each_face_gets_the_model_of_what_is_known_about_it():
    bare = design_faces(bench("LA1951"), WAVELENGTH_NM, CATALOG)
    assert [face.model for face in bare] == [FRESNEL, FRESNEL]
    assert not DesignLosses(tuple(bare)).has_unknown_coating

    coated = design_faces(bench("AC254-050-A"), WAVELENGTH_NM, CATALOG)
    assert [face.model for face in coated] == [BROADBAND, FRESNEL, BROADBAND]  # cemented between
    assert coated[0].band_nm == (350.0, 700.0) and coated[0].normal_reflectance == 0.005
    assert coated[1].index_before > 1.5 and coated[1].index_after > 1.5
    assert DesignLosses(tuple(coated)).has_unknown_coating

    # Outside its coating's range a lens is taken as bare, as transmission takes it
    out_of_range = design_faces(bench("AC254-050-B"), WAVELENGTH_NM, CATALOG)
    assert [face.model for face in out_of_range] == [FRESNEL, FRESNEL, FRESNEL]

    # In water a coated face is bare glass against the water
    in_water = design_faces(bench("AC254-050-A", source_medium="WATER"), WAVELENGTH_NM, CATALOG)
    assert in_water[0].model == FRESNEL and in_water[0].index_before == pytest.approx(
        1.334, abs=2e-3
    )

    left_out = design_faces(bench("LA1951", "LA1951"), WAVELENGTH_NM, CATALOG, leave_out=[0])
    assert {face.element_index for face in left_out} == {1}


def test_a_coating_the_user_gives_is_a_single_layer_or_a_held_value():
    state = bench("LA1951")
    lens = replace(state.elements[0], part_number="not in the catalogue", vendor="")
    state.elements[0] = lens
    lens.coating = lens_coating.make_coating("MgF2", design_wavelength_nm=550.0)
    film = design_faces(state, WAVELENGTH_NM, CATALOG)
    assert [face.model for face in film] == [FILM, FILM]
    assert film[0].film_thickness_nm == pytest.approx(550.0 / (4 * film[0].film_index))

    lens.coating = lens_coating.make_coating("Fixed reflectance", reflectance_percent=1.5)
    held = design_faces(state, WAVELENGTH_NM, CATALOG)
    assert [(face.model, face.normal_reflectance) for face in held] == [(HELD, 0.015)] * 2

    lens.coating = lens_coating.make_coating("Thorlabs A")
    assert [face.model for face in design_faces(state, WAVELENGTH_NM, CATALOG)] == [BROADBAND] * 2


def test_a_makers_single_layer_rises_as_the_layer_does_from_the_published_value():
    edmund = edmund_optics.load_lenses()
    part = next(
        part
        for part, entry in edmund.items()
        if entry.coating.startswith("MgF2") and len(entry.zmx_text) > 0
    )
    state = OpticalState(
        elements=[make_lens(edmund[part], 30.0)],
        fields=[ObjectPoint(numerical_aperture=0.1, wavelength_nm=WAVELENGTH_NM)],
        source_z=0.0,
        image_z=200.0,
    )
    faces = design_faces(state, WAVELENGTH_NM, CATALOG)
    outer = [face for face in faces if 1.0 in (face.index_before, face.index_after)]
    assert outer and all(face.model == FILM and face.normal_reflectance == 0.0175 for face in outer)


def test_a_window_has_its_own_coating_and_a_dichroic_is_held():
    window = make_window(25.0, 3.0, "N-BK7", "Thorlabs B", z=20.0)
    state = replace(bench("LA1951"), elements=[window])
    state.fields = [ObjectPoint(numerical_aperture=0.1, wavelength_nm=800.0)]
    faces = design_faces(state, 800.0, CATALOG)
    assert [face.model for face in faces] == [BROADBAND, BROADBAND]
    assert faces[0].band_nm == (650.0, 1050.0)

    dichroic = replace(window, window=replace(window.window, coating="Dichroic AR"))
    faces = design_faces(replace(state, elements=[dichroic]), 800.0, CATALOG)
    assert [face.model for face in faces] == [HELD, HELD]


# ------------------------------------------------------------------- absorption


def flint_bench() -> OpticalState:
    """Two thick lenses of a glass that absorbs at 550 nm, the source in water, so that the path
    in the water is measured from the source plane."""
    state = bench("LA1951", "LA1951", source_medium="WATER")
    for lens in state.elements:
        lens.surfaces[0].material_after = "N-SF11"
    return state


def losses_along(state, starts, directions, of_rays) -> RayLosses:
    """The rays' losses traced through the design with these of its losses."""
    optic = build_optic(state)
    count = starts.shape[1]
    rays = RealRays(
        x=starts[0].copy(),
        y=starts[1].copy(),
        z=np.full(count, local_z(state, optic, state.source_z)),
        L=directions[0].copy(),
        M=directions[1].copy(),
        N=directions[2].copy(),
        intensity=np.ones(count),
        wavelength=np.full(count, WAVELENGTH_NM / 1000.0),
    )
    losses = RayLosses(of_rays, count)
    for number, surface in enumerate(optic.surfaces.surfaces[:-1]):
        losses.trace(number, surface, rays)
    return losses


def test_each_ray_is_absorbed_along_its_own_path_in_the_glass_and_the_media():
    state = flint_bench()
    starts, directions = cone_of_rays(half_angle_deg=30.0)
    losses, through = traced_with_losses(state, starts, directions)
    runs = glass_runs(state, WAVELENGTH_NM)
    assert [run.surface_number for run in runs] == [1, 2, 4]  # the water, then each lens
    assert [run.element_index for run in runs] == [0, 0, 1]

    whole = losses_along(state, starts, directions, DesignLosses((), tuple(runs)))
    k = {
        material: float(np.ravel(absorption_data(material).k(WAVELENGTH_NM * 1e-3))[0])
        for material in ("WATER", "N-SF11")
    }
    _faces, expected = own_trace(state, starts, directions, k.get)
    assert through.sum() > 1000
    assert whole.passed[ASSUMED][through] == pytest.approx(expected[through], rel=1e-9)
    assert np.all(whole.faces_passed == 1.0)
    # The rays near the rims have less glass to cross than the central one
    assert expected[through].max() > expected[through].min() + 1e-3
    assert np.array_equal(losses.faces_passed[through], losses.passed[ASSUMED][through])


def test_along_the_axis_the_absorption_is_what_the_central_ray_transmission_has():
    state = flint_bench()
    axis = np.array([[0.0], [0.0], [1.0]])
    losses = losses_along(
        state, np.zeros((3, 1)), axis, design_losses(state, WAVELENGTH_NM, CATALOG)
    )
    central = compute_transmission(state, 0, CATALOG)
    assert central.absorption < 0.999
    assert losses.passed[ASSUMED, 0] / losses.faces_passed[0] == pytest.approx(
        central.absorption, rel=1e-9
    )


def test_the_glass_of_an_objective_and_the_media_that_go_with_it_are_left_out():
    runs = glass_runs(flint_bench(), WAVELENGTH_NM, leave_out=[0])
    assert [(run.surface_number, run.element_index) for run in runs] == [(4, 1)]
