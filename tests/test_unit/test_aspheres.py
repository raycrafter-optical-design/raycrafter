"""Conic and even aspheric surfaces (#2): their shape, their optics, files and Zemax export."""

import json
import math
import warnings

import numpy as np
import pytest
from optiland.rays import RealRays

from raycrafter.api import Bench
from raycrafter.core import gaps
from raycrafter.core.lens_support import unsupported_feature
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.prescription import (
    LensSurface,
    flat_base_as_parabola,
    flipped_prescription,
    surface_sag,
    unsupported_asphere_reason,
)
from raycrafter.core.project_file import (
    ProjectFileError,
    project_from_dict,
    project_to_dict,
)
from raycrafter.core.state import state_from_dict, state_to_dict
from raycrafter.core.zmx_import import ZmxImportError, load_zmx
from raycrafter.core.zmx_import_catalogue import _catalogue_curvature_key, _curvature_key

# Thorlabs' 25 mm, f = 50 mm precision asphere; a conic condenser; and an Edmund f/0.75 lens
# whose higher terms are large.
PRECISION = "AL2550G-A"
CONDENSER = "ACL2520U-A"
FAST = "67248"
ASPHERES = [PRECISION, CONDENSER, FAST]
R_SQUARED = "68117"  # Edmund AC-260: a flat base whose vertex power is all in its h^2 term


def bench_with(part_number: str, flipped: bool = False) -> OpticalModel:
    """A bench holding one lens."""
    model = OpticalModel(empty=True)
    model.add_lens(part_number)
    if flipped:
        model.flip_lens(0)
    return model


def best_spot(part_number: str, diameter_mm: float, wavelength_nm: float, surfaces=None):
    """The on-axis spot at best focus, and the image plane's distance behind the lens."""
    bench = Bench(empty=True)
    bench.add_lens(part_number, front_z_mm=100.0)
    if surfaces is not None:
        bench._tools.model.state.elements[0].surfaces = surfaces
    bench.set_field(0, diameter_mm=diameter_mm, wavelength_nm=wavelength_nm)
    bench.autofocus()
    back_z = bench.state().elements[0].back_z
    return bench.spots()[0], bench.image_z_mm - back_z


def airy_radius_mm(spot) -> float:
    return 0.61 * spot.wavelength_um / 1000.0 / spot.numerical_aperture


# -------------------------------------------------------------------- the surface's shape


def test_the_sag_of_a_paraboloid_and_of_a_polynomial():
    heights = np.array([0.0, 3.0, -3.0])
    paraboloid = LensSurface(10.0, 0.0, "air", conic=-1.0)
    flat_based = LensSurface(math.inf, 0.0, "air", aspheric_coefficients=(0.0, 1e-3))

    assert surface_sag(paraboloid, heights) == pytest.approx([0.0, 0.45, 0.45])
    assert surface_sag(flat_based, heights) == pytest.approx([0.0, 0.081, 0.081])
    assert not flat_based.is_flat and not flat_based.is_spherical


def test_a_surface_ends_where_its_conic_does():
    ellipsoid = LensSurface(10.0, 0.0, "air", conic=3.0)

    assert ellipsoid.reach_mm == pytest.approx(5.0)
    assert surface_sag(ellipsoid, np.array(8.0)) == pytest.approx(2.5)  # clipped at 5 mm
    assert LensSurface(10.0, 0.0, "air", conic=-1.0).reach_mm == math.inf


def test_one_shape_has_one_form():
    surface = LensSurface(math.inf, 0.0, "air", conic=-1.0, aspheric_coefficients=[0, 0.0])

    assert surface == LensSurface(math.inf, 0.0, "air")
    assert surface.is_flat and surface.aspheric_coefficients == ()


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("part_number", ASPHERES)
def test_the_drawn_surfaces_are_those_traced(part_number, flipped):
    model = bench_with(part_number, flipped)
    lens = model.state.elements[0]
    heights = np.linspace(0.0, lens.semi_aperture, 30)

    traced = build_optic(model.state).surfaces.surfaces[1:-1]

    assert any(not surface.is_spherical for surface in lens.surfaces)
    for surface, optiland_surface in zip(lens.surfaces_in_use(), traced, strict=True):
        expected = optiland_surface.geometry.sag(np.zeros_like(heights), heights)
        np.testing.assert_allclose(surface_sag(surface, heights), expected, atol=1e-12)


@pytest.mark.parametrize("part_number", ASPHERES)
def test_a_flipped_asphere_is_its_mirror_image(part_number):
    surfaces = bench_with(part_number).state.elements[0].surfaces
    flipped = flipped_prescription(surfaces)
    heights = np.linspace(0.0, 5.0, 11)

    for one, mirrored in zip(surfaces, reversed(flipped), strict=True):
        np.testing.assert_allclose(surface_sag(mirrored, heights), -surface_sag(one, heights))
    assert flipped_prescription(flipped)[:-1] == surfaces[:-1]


# -------------------------------------------------------------------- physics


def test_the_precision_asphere_focuses_as_its_vendor_says():
    """AL2550G-A: f = 50 mm, designed at 532 nm, and diffraction limited there."""
    model = bench_with(PRECISION)
    spot, image_distance_mm = best_spot(PRECISION, 20.0, 532.0)
    # The vendor's file puts the image 46.183 mm behind the lens.
    assert image_distance_mm == pytest.approx(46.183, abs=0.01)
    assert spot.rms_radius < 0.1 * airy_radius_mm(spot)
    model.state.selected_field.wavelength_nm = 532.0
    summary = model.trace_fast().summary
    assert summary.effective_focal_length == pytest.approx(50.0, abs=0.02)

    # Without the conic constant and the higher terms it is far from that.
    surfaces = model.state.elements[0].surfaces
    spheres = [LensSurface(s.radius, s.thickness_after, s.material_after) for s in surfaces]
    spherical_spot, _ = best_spot(PRECISION, 20.0, 532.0, surfaces=spheres)
    assert spherical_spot.rms_radius > 100 * spot.rms_radius


def test_the_higher_terms_of_a_fast_asphere_are_traced():
    """Edmund 67248, f/0.75: sharp over 40 mm of its aperture only with its h^4 to h^10 terms."""
    spot, _ = best_spot(FAST, 40.0, 587.6)
    assert spot.rms_radius < airy_radius_mm(spot)

    surfaces = bench_with(FAST).state.elements[0].surfaces
    conics = [
        LensSurface(s.radius, s.thickness_after, s.material_after, conic=s.conic) for s in surfaces
    ]
    conic_spot, _ = best_spot(FAST, 40.0, 587.6, surfaces=conics)
    assert conic_spot.rms_radius > 100 * spot.rms_radius


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("part_number", ASPHERES)
def test_a_beam_wider_than_an_asphere_is_clipped_without_trouble(part_number, flipped):
    model = bench_with(part_number, flipped)
    model.state.selected_field.diameter_mm = 80.0
    model.add_field()
    model.state.fields[1].angle_deg = 25.0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        trace = model.trace_fast()

    assert trace.spots[0].has_light and np.isfinite(trace.spots[0].rms_radius)


def surface_misses_mm(optic) -> np.ndarray:
    """For each ray that reaches the image, how far (mm) it is from the surfaces it met."""
    surfaces = optic.surfaces
    arrived = (surfaces.intensity[-1] > 0) & np.isfinite(surfaces.y[-1])
    misses = []
    for number, surface in enumerate(surfaces.surfaces[1:-1], start=1):
        geometry = surface.geometry
        vertex_z = float(np.ravel(geometry.cs.z)[0])
        sag = geometry.sag(surfaces.x[number], surfaces.y[number])
        misses.append(np.abs(surfaces.z[number] - vertex_z - sag)[arrived])
    return np.concatenate(misses)


def steep_rays(lens_z: float, semi_aperture: float, angle_deg: float) -> RealRays:
    """A fan of tilted rays much wider than the lens, from just in front of it."""
    heights = np.linspace(-3.0 * semi_aperture, 3.0 * semi_aperture, 2000)
    slope = np.tan(np.radians(angle_deg))
    along_z = np.full(heights.size, 1.0 / np.sqrt(1.0 + slope**2))
    zero = np.zeros(heights.size)
    return RealRays(
        x=zero,
        y=heights - 5.0 * slope,
        z=zero + lens_z - 5.0,
        L=zero,
        M=slope * along_z,
        N=along_z,
        intensity=zero + 1.0,
        wavelength=zero + 0.587,
    )


@pytest.mark.parametrize("part_number", ["ACL2520U", "ACL7560U", "AL100100"])
def test_no_ray_gets_through_an_asphere_without_meeting_it(part_number):
    model = bench_with(part_number)
    lens = model.state.elements[0]
    for angle_deg in (0.0, 15.0, 30.0, 45.0):
        optic = build_optic(model.state)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            optic.surfaces.trace(steep_rays(lens.z, lens.semi_aperture, angle_deg))

        assert np.all(surface_misses_mm(optic) < 1e-5)


def test_facing_aspheres_are_not_allowed_to_overlap():
    model = bench_with(CONDENSER)  # its back is a plane
    model.add_lens(PRECISION)
    left, right = model.state.elements
    right.flipped = True  # the asphere, now concave towards the left lens's plane

    sag = surface_sag(right.surfaces_in_use()[0], np.linspace(0.0, 12.5, 200))

    assert gaps.closest_sag_difference_mm(left, right) == pytest.approx(min(0.0, sag.min()))


# -------------------------------------------------------------------- files


def test_aspheres_are_kept_by_projects_and_by_the_window_link():
    state = bench_with(PRECISION, flipped=True).state

    reopened = project_from_dict(json.loads(json.dumps(project_to_dict(state))))
    sent = state_from_dict(json.loads(json.dumps(state_to_dict(state))))

    assert reopened.elements[0].surfaces == state.elements[0].surfaces
    assert sent.elements[0].surfaces == state.elements[0].surfaces


def test_a_project_with_an_r_squared_term_is_refused():
    data = project_to_dict(OpticalModel().state)
    data["elements"][0]["surfaces"][0]["aspheric_coefficients"] = [1e-3]

    with pytest.raises(ProjectFileError, match="r\\^2"):
        project_from_dict(data)


def test_which_coefficients_can_be_modelled():
    assert unsupported_asphere_reason((0.0,) + (1e-9,) * 7) is None
    assert "r^2" in unsupported_asphere_reason((1e-3,))
    assert "r^16" in unsupported_asphere_reason((0.0,) * 8 + (1e-30,))


def test_a_flat_base_with_an_r_squared_term_is_the_same_surface_as_a_parabola():
    """#144: a_1 h^2 + a_2 h^4 + ... on a flat base is a parabola of curvature 2 a_1 plus a_2 h^4."""
    coefficients = (0.1489523758891, 0.001516328572903, 1.724207725678e-05, -9.007578939741e-07)
    radius, conic, rewritten = flat_base_as_parabola(math.inf, 0.3, coefficients)
    assert (conic, rewritten) == (-1.0, (0.0,) + coefficients[1:])
    assert unsupported_asphere_reason(rewritten) is None

    heights = np.linspace(0.0, 2.45, 50)
    polynomial = sum(a * heights ** (2 * (i + 1)) for i, a in enumerate(coefficients))
    parabola = LensSurface(radius, 1.0, "N-BK7", conic=conic, aspheric_coefficients=rewritten)
    assert surface_sag(parabola, heights) == pytest.approx(polynomial, rel=1e-12, abs=1e-15)

    # A curved base is left as it is, to be refused, by the catalogue build too.
    assert flat_base_as_parabola(10.0, 0.0, (1e-3,)) == (10.0, 0.0, (1e-3,))
    flat_text = "SURF 1\n  TYPE EVENASPH\n  CURV 0.0\n  PARM 1 0.1\nSURF 2\n"
    assert unsupported_feature(flat_text) is None
    assert "r^2" in unsupported_feature(flat_text.replace("CURV 0.0", "CURV 0.05"))


def test_edmunds_flat_based_aspheres_focus_as_their_vendor_says():
    """68117 (AC-260): f = 4.6 mm, NA 0.53, written as a flat base with an h^2 term (#144)."""
    model = bench_with(R_SQUARED)
    model.state.selected_field.wavelength_nm = 655.0
    assert model.trace_fast().summary.effective_focal_length == pytest.approx(4.6, rel=0.001)

    bench = Bench(empty=True)
    bench.add_lens(R_SQUARED, front_z_mm=100.0)
    bench.set_field(0, diameter_mm=4.6, wavelength_nm=655.0)
    bench.autofocus()
    spot = bench.spots()[0]
    assert spot.rms_radius < 0.1 * airy_radius_mm(spot)

    # A ZMX import finds such a lens among the catalogue's by its curvatures, read from its file.
    # (68105: 68117's file has a curved image surface, which the key counts too.)
    other = bench_with("68105")
    radii = [surface.radius for surface in other.state.elements[0].surfaces]
    assert _catalogue_curvature_key(other.catalog["68105"].zmx_text) == _curvature_key(radii)


# -------------------------------------------------------------------- Zemax files


def zemax_terms(zmx_path) -> dict[int, float]:
    """The aspheric terms of a file's EVENASPH surfaces, by PARM number."""
    lines = zmx_path.read_text().splitlines()
    return {int(line.split()[1]): float(line.split()[2]) for line in lines if "  PARM " in line}


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("part_number", ["AL2550G", "ACL2520U", FAST, "33944", "AL7560"])
def test_an_exported_asphere_loads_back_as_the_same_lens(tmp_path, part_number, flipped):
    model = bench_with(part_number, flipped)
    lens = model.state.elements[0]
    zmx_path = tmp_path / "asphere.zmx"
    model.save_zmx(str(zmx_path))

    loaded = load_zmx(str(zmx_path), model.catalog).state.elements[0]

    assert (loaded.part_number, loaded.flipped) == (part_number, flipped)
    # Every term is written, to full precision.
    expected = {
        term: value
        for surface in lens.surfaces_in_use()
        for term, value in enumerate(surface.aspheric_coefficients, start=1)
        if value != 0.0
    }
    assert zemax_terms(zmx_path) == pytest.approx(expected, rel=1e-15, abs=0.0)


def test_an_asphere_not_in_the_catalogue_keeps_its_shape(tmp_path):
    model = bench_with(PRECISION)
    lens = model.state.elements[0]
    zmx_path = tmp_path / "changed.zmx"
    model.save_zmx(str(zmx_path))
    text = zmx_path.read_text()
    old_conic = next(line for line in text.splitlines() if line.startswith("  CONI "))
    zmx_path.write_text(text.replace(old_conic, "  CONI -0.5"))

    loaded = load_zmx(str(zmx_path), model.catalog).state.elements[0]

    assert loaded.part_number == "Imported lens 1"
    assert loaded.surfaces[0].conic == -0.5
    assert loaded.surfaces[0].aspheric_coefficients == lens.surfaces[0].aspheric_coefficients


def test_a_file_with_an_r_squared_term_is_refused(tmp_path):
    model = bench_with(PRECISION)
    zmx_path = tmp_path / "r2.zmx"
    model.save_zmx(str(zmx_path))
    text = zmx_path.read_text().replace("TYPE EVENASPH", "TYPE EVENASPH\n  PARM 1 0.001")
    zmx_path.write_text(text)

    with pytest.raises(ZmxImportError, match="r\\^2"):
        load_zmx(str(zmx_path), model.catalog)
