"""Glass singlets designed from focal length and diameter, saved as user parts (#368).

The physics checks trace the lens with RayCrafter's own trace (Optiland), not with the
meridional trace the design module solves its asphere with.
"""

import math

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import optic_builder
from raycrafter.core.analysis import trace_spot
from raycrafter.core.model import OpticalModel
from raycrafter.core.prescription import LensSurface
from raycrafter.core.replacement import focal_length_mm, lenses_alone
from raycrafter.core.singlet_design import (
    BEST_FORM,
    CONIC,
    EQUI,
    EVEN_ASPHERE,
    MENISCUS,
    PLANO,
    SingletSpec,
    best_form_shape_factor,
    curvatures_for,
    default_min_thickness_mm,
    design_singlet,
)
from raycrafter.core.state import BeamField, PlacedLens
from raycrafter.core.user_parts import UserPartError, load_part

WAVELENGTH_NM = 587.6
GLASS = "N-BK7"


def index_of(glass: str = GLASS, wavelength_nm: float = WAVELENGTH_NM) -> float:
    return float(optic_builder.glass(glass).n(wavelength_nm / 1000.0)[0])


def paraxial_numbers(lens: PlacedLens, wavelength_nm: float = WAVELENGTH_NM) -> tuple[float, float]:
    """The traced effective and back focal lengths (mm) of one lens."""
    state = lenses_alone([lens], wavelength_nm)
    paraxial = optic_builder.build_optic(state).paraxial
    back_focal_length = state.image_z + float(paraxial.F2()) - lens.back_z
    return float(paraxial.f2()), back_focal_length


def rms_at_paraxial_focus_um(lens: PlacedLens, beam_diameter_mm: float) -> float:
    """The on-axis RMS spot radius (um) at the paraxial focus of a collimated beam."""
    state = lenses_alone([lens], WAVELENGTH_NM)
    state.image_z = lens.back_z + paraxial_numbers(lens)[1]
    state.fields = [BeamField(diameter_mm=beam_diameter_mm, wavelength_nm=WAVELENGTH_NM)]
    return 1000.0 * trace_spot(state).rms_radius


@pytest.mark.parametrize(
    ("focal_length", "diameter"), [(100.0, 25.4), (-100.0, 25.4), (40.0, 12.7)]
)
@pytest.mark.parametrize(
    ("shape", "shape_factor"), [(PLANO, None), (EQUI, None), (BEST_FORM, None), (MENISCUS, 2.5)]
)
def test_the_focal_length_matches_the_thick_lens_formula_and_the_trace(
    focal_length, diameter, shape, shape_factor
):
    spec = SingletSpec(
        focal_length, diameter, wavelength_nm=WAVELENGTH_NM, shape=shape, shape_factor=shape_factor
    )
    design = design_singlet(spec)
    n = index_of()
    front, back = design.surfaces
    thickness = design.centre_thickness_mm
    # The textbook (lensmaker's) formula for a thick lens in air.
    power = (n - 1.0) * (
        1.0 / front.radius
        - 1.0 / back.radius
        + (n - 1.0) * thickness / (n * front.radius * back.radius)
    )
    assert 1.0 / power == pytest.approx(focal_length, rel=1e-9)
    # The back focal length of a thick lens: f (1 - (n - 1) t / (n R1)).
    expected_back_focal_length = focal_length * (1.0 - (n - 1.0) * thickness / (n * front.radius))
    assert design.back_focal_length_mm == pytest.approx(expected_back_focal_length, rel=1e-9)

    traced_focal_length, traced_back_focal_length = paraxial_numbers(design.lens(z=10.0))
    assert traced_focal_length == pytest.approx(focal_length, rel=1e-9)
    assert traced_back_focal_length == pytest.approx(expected_back_focal_length, rel=1e-9)
    assert design.refractive_index == pytest.approx(n)


def test_the_shape_factor_is_that_asked_for():
    n = index_of()
    for shape, expected in [(PLANO, 1.0), (EQUI, 0.0), (BEST_FORM, best_form_shape_factor(n))]:
        design = design_singlet(SingletSpec(100.0, 25.4, wavelength_nm=WAVELENGTH_NM, shape=shape))
        front, back = design.surfaces
        q = (1 / front.radius + 1 / back.radius) / (1 / front.radius - 1 / back.radius)
        assert q == pytest.approx(expected, abs=1e-12)
    plano = design_singlet(SingletSpec(100.0, 25.4, shape=PLANO)).surfaces
    assert plano[0].radius > 0 and math.isinf(plano[1].radius)  # the curved face to the light
    plano_concave = design_singlet(SingletSpec(-100.0, 25.4, shape=PLANO)).surfaces
    assert plano_concave[0].radius < 0 and math.isinf(plano_concave[1].radius)


def test_the_best_form_is_the_textbook_one_and_has_the_least_spherical_aberration():
    """Hecht's q = 2 (n^2 - 1) / (n + 2) (0.7397 for N-BK7 at the d line), and a scan of the
    bending by RayCrafter's trace finds the least spherical aberration there."""
    n = index_of()
    assert best_form_shape_factor(n) == pytest.approx(2.0 * (n * n - 1.0) / (n + 2.0))
    assert best_form_shape_factor(1.5168) == pytest.approx(0.7397, abs=1e-4)

    thickness = 3.0
    shape_factors = np.linspace(0.3, 1.2, 19)
    rms_values = []
    for q in shape_factors:
        front_curvature, back_curvature = curvatures_for(100.0, n, thickness, q)
        back_radius = math.inf if back_curvature == 0.0 else 1.0 / back_curvature
        lens = PlacedLens(
            part_number="scan",
            surfaces=[
                LensSurface(1.0 / front_curvature, thickness, GLASS),
                LensSurface(back_radius, 0.0, "air"),
            ],
            semi_aperture=12.7,
            z=10.0,
        )
        rms_values.append(rms_at_paraxial_focus_um(lens, 25.0))
    quadratic = np.polyfit(shape_factors, rms_values, 2)
    traced_best = -quadratic[1] / (2.0 * quadratic[0])
    # A thin lens's third-order result; this one is 3 mm thick and f/4.
    assert traced_best == pytest.approx(best_form_shape_factor(n), abs=0.03)


@pytest.mark.parametrize(("shape", "tolerance"), [(BEST_FORM, 0.05), (EQUI, 0.05), (PLANO, 0.12)])
def test_a_spherical_singlet_shows_the_third_order_spherical_aberration(shape, tolerance):
    """The RMS spot at the paraxial focus against the thin lens's Seidel S_I (Welford,
    "Aberrations of Optical Systems", 7.3: S_I = h^4 K^3 / 4 [(n/(n-1))^2 + (n+2)/(n(n-1)^2)
    (B + 2(n^2-1)/(n+2) C)^2 - n/(n+2) C^2], C = -1 for an object at infinity). The
    transverse aberration is S_I rho^3 / (2 u'), whose RMS over a full pupil is S_I f / (4 h)."""
    focal_length, beam_radius = 100.0, 12.5
    design = design_singlet(
        SingletSpec(focal_length, 25.4, wavelength_nm=WAVELENGTH_NM, shape=shape)
    )
    n, bending, conjugate = design.refractive_index, design.shape_factor, -1.0
    bracket = (
        (n / (n - 1.0)) ** 2
        + (n + 2.0)
        / (n * (n - 1.0) ** 2)
        * (bending + 2.0 * (n * n - 1.0) / (n + 2.0) * conjugate) ** 2
        - n / (n + 2.0) * conjugate**2
    )
    seidel_spherical = beam_radius**4 / focal_length**3 / 4.0 * bracket
    expected_rms_um = 1000.0 * seidel_spherical * focal_length / (4.0 * beam_radius)
    traced_rms_um = rms_at_paraxial_focus_um(design.lens(z=10.0), 2.0 * beam_radius)
    assert traced_rms_um == pytest.approx(expected_rms_um, rel=tolerance)
    assert traced_rms_um > 50.0  # about 100 um: plainly aberrated


@pytest.mark.parametrize("asphere", [CONIC, EVEN_ASPHERE])
@pytest.mark.parametrize(
    ("shape", "shape_factor"), [(PLANO, None), (BEST_FORM, None), (MENISCUS, 2.0)]
)
def test_the_asphere_removes_the_spherical_aberration_on_axis(asphere, shape, shape_factor):
    spec = SingletSpec(
        50.0, 25.4, wavelength_nm=WAVELENGTH_NM, shape=shape, shape_factor=shape_factor
    )  # f/2: a strongly aberrated sphere
    spherical = design_singlet(spec)
    aspheric = design_singlet(SingletSpec(**{**vars(spec), "asphere": asphere}))
    front = aspheric.surfaces[0]
    assert front.conic != 0.0
    assert bool(front.aspheric_coefficients) == (asphere == EVEN_ASPHERE)
    # The asphere's sag at the rim changes the centre thickness a little, so the radii too.
    assert front.radius == pytest.approx(spherical.surfaces[0].radius, rel=1e-2)

    beam = 25.0
    spherical_rms = rms_at_paraxial_focus_um(spherical.lens(z=10.0), beam)
    aspheric_rms = rms_at_paraxial_focus_um(aspheric.lens(z=10.0), beam)
    assert spherical_rms > 200.0
    limit_um = 1.0 if asphere == EVEN_ASPHERE else 10.0  # a conic leaves some higher orders
    assert aspheric_rms < limit_um
    assert aspheric.rms_spot_um == pytest.approx(aspheric_rms, abs=0.5)  # its own trace agrees
    assert paraxial_numbers(aspheric.lens(z=10.0))[0] == pytest.approx(50.0, rel=1e-9)


def test_the_glass_is_nowhere_thinner_than_the_rule():
    positive = design_singlet(SingletSpec(100.0, 25.4))
    assert positive.edge_thickness_mm == pytest.approx(default_min_thickness_mm(25.4))
    assert positive.centre_thickness_mm > positive.edge_thickness_mm
    negative = design_singlet(SingletSpec(-100.0, 25.4, min_thickness_mm=3.0))
    assert negative.centre_thickness_mm == pytest.approx(3.0)
    assert negative.thinnest_mm == pytest.approx(3.0)
    given = design_singlet(SingletSpec(100.0, 25.4, centre_thickness_mm=6.0))
    assert given.centre_thickness_mm == 6.0 and given.surfaces[0].thickness_after == 6.0
    aspheric = design_singlet(SingletSpec(50.0, 25.4, asphere=EVEN_ASPHERE, min_thickness_mm=2.5))
    assert aspheric.thinnest_mm == pytest.approx(2.5, abs=1e-5)


@pytest.mark.parametrize(
    ("spec", "words"),
    [
        (SingletSpec(0.0, 25.4), "focal length"),
        (SingletSpec(100.0, -1.0), "diameter"),
        (SingletSpec(100.0, 25.4, glass="NOT-A-GLASS"), "catalogues"),
        (SingletSpec(100.0, 25.4, glass="air"), "glass"),
        (SingletSpec(100.0, 25.4, shape="round"), "shape"),
        (SingletSpec(100.0, 25.4, shape=MENISCUS), "|q| > 1"),
        (SingletSpec(100.0, 25.4, shape=MENISCUS, shape_factor=0.5), "|q| > 1"),
        (SingletSpec(100.0, 25.4, shape_factor=3.0), "only for a meniscus"),
        (SingletSpec(10.0, 25.4), "cannot reach the rim"),
        (SingletSpec(100.0, 25.4, centre_thickness_mm=0.5), "cross"),
    ],
)
def test_a_singlet_that_cannot_be_made_is_refused(spec, words):
    with pytest.raises(ValueError, match=words.replace("|", r"\|")):
        design_singlet(spec)


def test_a_glass_is_named_by_its_label_too():
    design = design_singlet(SingletSpec(100.0, 25.4, glass="UV fused silica"))
    assert design.spec.glass == "SILICA" and design.surfaces[0].material_after == "SILICA"
    assert design.name == "UV fused silica f=100 Ø25.4 best form"


def test_a_singlet_part_is_saved_read_back_and_traces_the_same(tmp_path):
    model = OpticalModel(empty=True)
    model.parts_folder = tmp_path
    spec = SingletSpec(75.0, 12.7, glass="N-SF11", asphere=CONIC)
    design, part = model.make_singlet_part(spec)
    assert part.name == design.name == "N-SF11 f=75 Ø12.7 best form, conic asphere"
    assert part.file_path is not None and part.file_path.parent == tmp_path

    (lens,) = load_part(part.file_path).elements
    assert isinstance(lens, PlacedLens)
    assert lens.part_number == part.name and lens.vendor is None and not lens.is_negative
    assert lens.surfaces == design.surfaces
    assert lens.semi_aperture == pytest.approx(6.35)
    assert focal_length_mm(lens, WAVELENGTH_NM) == pytest.approx(75.0, rel=1e-9)

    with pytest.raises(UserPartError, match="already"):
        model.make_singlet_part(spec)
    with pytest.raises(UserPartError, match="catalogue"):
        model.make_singlet_part(spec, name="AC254-050-A")
    _design, renamed = model.make_singlet_part(SingletSpec(-50.0, 25.4), name=" Diverger ")
    assert renamed.name == "Diverger" and renamed.elements[0].is_negative


def test_a_renamed_singlet_is_placed_under_its_new_name(tmp_path):
    """A designed singlet's part number is its part's name, so a rename changes both: the
    lens placed after a rename is not named after the old part. A catalogue lens's number is
    refused, and a lens saved with a vendor keeps its number."""
    model = OpticalModel(empty=True)
    model.parts_folder = tmp_path
    _design, part = model.make_singlet_part(SingletSpec(50.0, 12.7), name="Collector")
    model.rename_user_part("Collector", "Condenser")
    (lens,) = model.user_part("Condenser").elements
    assert lens.part_number == "Condenser" and lens.vendor is None
    with pytest.raises(UserPartError, match="catalogue"):
        model.rename_user_part("Condenser", "AC254-050-A")
    assert model.user_part("Condenser").elements[0].part_number == "Condenser"  # unchanged

    model.add_lens("AC254-050-A")
    model.save_user_part(0, "My doublet")
    model.rename_user_part("My doublet", "Relay doublet")
    (doublet,) = model.user_part("Relay doublet").elements
    assert doublet.part_number == "AC254-050-A"  # a catalogue lens keeps its number


def test_a_script_makes_and_inserts_a_singlet(tmp_path):
    bench = Bench(empty=True)
    bench._tools.model.parts_folder = tmp_path  # a headless bench keeps its own model
    name = bench.make_singlet_part(100.0, 25.4, wavelength_nm=WAVELENGTH_NM, shape="plano")
    assert name == "N-BK7 f=100 Ø25.4 plano" and name in bench.user_parts()
    (lens,) = bench.insert_user_part(name, front_z_mm=50.0)
    assert lens.part_number == name and lens.clear_diameter_mm == pytest.approx(25.4)

    result = bench._tools.make_singlet_part(
        -40.0, 12.7, glass="CAF2", shape="meniscus", shape_factor=-3.0, asphere="even"
    )
    design = result["design"]
    assert result["name"] in [part["name"] for part in result["user_parts"]]
    assert design["glass"] == "CAF2" and design["shape_factor"] == pytest.approx(-3.0)
    assert design["wavelength_nm"] == bench._tools.model.state.selected_field.wavelength_nm
    assert design["surfaces"][0]["conic"] != 0.0 and design["rms_spot_um"] < 0.1
    with pytest.raises(ValueError, match="already"):
        bench.make_singlet_part(
            -40.0, 12.7, glass="CAF2", shape="meniscus", shape_factor=-3.0, asphere="even"
        )
