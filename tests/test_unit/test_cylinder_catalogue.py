"""The vendors' cylindrical lenses in the lens catalogues (#365, stage 3).

Thorlabs' and Edmund's lens files give a cylinder as Zemax's ``TOROIDAL`` surface, flat in its
x-z section (radius of rotation 0), and a rectangular one with ``SQAP``. They are read as the
ZMX import reads them: a cylinder with its power in y, clipped to its rectangle.
"""

import math
import warnings

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import project_file, zmx_export
from raycrafter.core.analysis import trace_spot
from raycrafter.core.cylinder_focus import section_summaries
from raycrafter.core.glass_path import refractive_index
from raycrafter.core.lens_support import (
    _shaped_glass_crosses,
    file_rectangle_mm,
    paraxial_focal_length_mm,
    unsupported_feature,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_lens
from raycrafter.core.prescription import LensSurface, prescription_from_zmx_text
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.state import BeamField, PlacedLens
from raycrafter.core.zmx_import import load_zmx
from raycrafter.core.zmx_import_catalogue import match_catalogue
from raycrafter.lenscatalog.catalog import CYLINDRICAL_LENSES, LensCatalog
from raycrafter.lenscatalog.selection import group_for_tree, size_key, size_label
from raycrafter.lenscatalog.vendors import load_catalog

WAVELENGTH_NM = 587.6  # the d line, at which the vendors give focal lengths
PLANO_CONVEX = "LJ1075L1-A"  # Thorlabs, R 12.86 mm, 6.74 mm of N-BK7, 22 x 20 mm
ROUND_CYLINDER = "33214"  # Edmund, plano-convex, 12.5 mm round
CYLINDRICAL_ACHROMAT = "ACY254-050-A"  # Thorlabs, N-BK7 and N-SF10, round
PLANO_CONCAVE = "LK1085L1-A"  # Thorlabs, diverging


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


def bench_with(entry, beam_diameter_mm: float = 4.0, rotation_deg: float = 0.0):
    """The catalogue lens alone at the d line, with one beam, the image 100 mm behind it."""
    lens = make_lens(entry, 10.0)
    lens.rotation_deg = rotation_deg
    state = lenses_alone([lens], WAVELENGTH_NM)
    state.image_z = lens.back_z + 100.0
    state.fields = [BeamField(diameter_mm=beam_diameter_mm, wavelength_nm=WAVELENGTH_NM)]
    return state


# ------------------------------------------------------------------ the catalogue


def test_both_vendors_offer_their_cylinders(catalog):
    cylinders = [entry for entry in catalog.values() if entry.category == CYLINDRICAL_LENSES]
    vendors = {entry.vendor for entry in cylinders}
    assert vendors == {"Thorlabs", "Edmund Optics"}
    # 713 Thorlabs and 550 Edmund in the December 2026 builds.
    assert len(cylinders) >= 1200
    # Thorlabs' cylindrical achromats are listed with the cylinders, not the round achromats.
    assert catalog.find(CYLINDRICAL_ACHROMAT).category == CYLINDRICAL_LENSES


@pytest.mark.parametrize("part_number", ["34618", "34621", "34989", "35001", "35013"])
def test_cylinders_whose_faces_cross_within_their_outline_are_not_offered(catalog, part_number):
    """#475 review: five of Edmund's cylinders have glass thinner than nothing at their rims
    (34621: -3.9 mm), which no solid can be, and a trace through is wrong. The catalogue build
    leaves them out (``lens_support.unsupported_reason``)."""
    with pytest.raises(ValueError):
        catalog.find(part_number, "Edmund Optics")


def test_glass_thinner_than_nothing_inside_a_rectangle_is_found():
    """A plano-convex cylinder of R 12.86 mm, 2 mm thick at the centre: 20 mm high, its sag at
    the top and bottom edges (4.77 mm) leaves it 2.8 mm too thin there; 4 mm high (sag 0.16 mm)
    it is sound."""
    convex = LensSurface(12.86, 2.0, "N-BK7", is_cylinder=True)
    flat = LensSurface(math.inf, 0.0, "air")
    assert _shaped_glass_crosses([convex, flat], 10.0, (22.0, 20.0))
    assert not _shaped_glass_crosses([convex, flat], 10.0, (22.0, 4.0))


def test_every_catalogue_cylinder_reads_as_one_with_its_power_in_y(catalog):
    """Every curved face of a cylinder from the catalogue is a cylinder, and none of another
    category has one; checked on every hundredth, to stay quick."""
    entries = sorted(catalog.values(), key=lambda entry: (entry.vendor, entry.part_number))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for entry in entries[::100]:
            if not entry.zmx_text:
                continue  # a black box
            surfaces = prescription_from_zmx_text(entry.zmx_text, entry.per_surface_apertures)
            curved = [surface for surface in surfaces if not surface.is_flat]
            is_cylinder = entry.category == CYLINDRICAL_LENSES
            assert curved and all(surface.is_cylinder == is_cylinder for surface in curved)


@pytest.mark.parametrize(
    "part_number", [PLANO_CONVEX, ROUND_CYLINDER, CYLINDRICAL_ACHROMAT, PLANO_CONCAVE]
)
def test_the_focal_length_of_the_power_section_is_the_vendors(catalog, part_number):
    entry = catalog.find(part_number)
    focal_length_mm = paraxial_focal_length_mm(entry.zmx_text)
    assert focal_length_mm == pytest.approx(entry.focal_length, rel=0.005)
    assert (focal_length_mm < 0) == entry.is_negative


def test_a_plano_convex_cylinder_focuses_as_its_thick_lens_formula_says(catalog):
    """Curved face first, the effective focal length of a plano-convex lens is R / (n - 1)
    whatever its thickness, in its power section; the other section has no power."""
    state = bench_with(catalog.find(PLANO_CONVEX))
    radius_mm = state.lenses[0].surfaces[0].radius
    index = float(refractive_index("N-BK7", WAVELENGTH_NM)[0])
    sections = section_summaries(state)
    assert sections.y.effective_focal_length == pytest.approx(radius_mm / (index - 1.0), rel=1e-6)
    assert math.isinf(sections.x.effective_focal_length)

    # Real rays: the beam converges in y and leaves parallel in x.
    spot = trace_spot(state)
    assert np.ptp(spot.position_x) == pytest.approx(4.0, rel=1e-6)  # its width unchanged
    assert np.ptp(spot.position_y) > 4.0  # past the focus, 100 mm behind the lens


def test_turned_90_degrees_its_sections_swap(catalog):
    entry = catalog.find(PLANO_CONVEX)
    upright = section_summaries(bench_with(entry))
    turned = section_summaries(bench_with(entry, rotation_deg=90.0))
    assert turned.x.effective_focal_length == pytest.approx(upright.y.effective_focal_length)
    assert turned.x.back_focal_length == pytest.approx(upright.y.back_focal_length)
    assert math.isinf(turned.y.effective_focal_length)


# ------------------------------------------------------------------ rectangles


def test_a_rectangular_cylinder_is_clipped_to_its_clear_rectangle(catalog):
    """LJ1075L1's file has SQAP 11 10: 22 mm along the cylinder's axis (x), 20 mm across it
    (y, its power section). Thorlabs states 90 % of each side as clear (#145)."""
    entry = catalog.find(PLANO_CONVEX)
    assert entry.outer_rectangle_mm == (22.0, 20.0)
    assert entry.rectangle_mm == pytest.approx((19.8, 18.0))
    assert entry.semi_aperture == pytest.approx(9.0)
    assert entry.outer_diameter_mm == 22.0
    lens = make_lens(entry)
    assert lens.rectangle_mm == entry.rectangle_mm and lens.semi_aperture == entry.semi_aperture

    # A beam 19 mm wide passes in x but is cut in y; turned, the other way round.
    state = bench_with(entry, beam_diameter_mm=19.0)
    spot = trace_spot(state)
    assert spot.position_x.size > 0
    turned_spot = trace_spot(bench_with(entry, beam_diameter_mm=19.0, rotation_deg=90.0))
    assert turned_spot.position_x.size == spot.position_x.size


def test_a_round_cylinder_has_no_rectangle(catalog):
    entry = catalog.find(ROUND_CYLINDER)
    assert entry.rectangle_mm is None
    assert make_lens(entry).rectangle_mm is None


def test_faces_with_different_rectangles_give_the_one_inside_both():
    text = "SURF 1\n  SQAP 11 10 0\nSURF 2\n  SQAP 12 9 0\n"
    assert file_rectangle_mm(text) == (22.0, 18.0)
    assert file_rectangle_mm("SURF 1\n  CLAP 0 5 0\n") is None


def test_the_lens_browser_groups_a_rectangle_by_its_size(catalog):
    entry = catalog.find(PLANO_CONVEX)
    assert size_key(entry) == (22.0, 20.0)
    assert size_label((22.0, 20.0)) == "22 x 20 mm"
    tree = group_for_tree([entry, catalog.find(ROUND_CYLINDER)])
    # Round by its mechanical diameter (13.5 mm), the rectangle by its larger side.
    assert list(tree[CYLINDRICAL_LENSES]) == [13.5, (22.0, 20.0)]


def test_agents_are_told_a_lens_is_a_rectangular_cylinder():
    bench = Bench(empty=True)
    found = bench._call("get_lens", part_number=PLANO_CONVEX)
    assert found["rectangle_mm"] == [19.8, 18.0] and found["cylindrical"] is True
    round_lens = bench._call("get_lens", part_number="LA1509-A")
    assert "rectangle_mm" not in round_lens and "cylindrical" not in round_lens


# ------------------------------------------------------------------ what is refused


def test_a_toroid_curved_in_both_sections_is_left_out():
    text = "SURF 1\n  TYPE TOROIDAL\n  CURV 0.1\n  PARM 1 20\nSURF 2\n"
    assert unsupported_feature(text) == "a toroid curved in both sections"


def test_a_cylinder_with_its_power_in_x_is_left_out():
    """A lens file's lens is not turned, so its power must be in y."""
    text = "SURF 1\n  TYPE TOROIDAL\n  CURV 0\n  PARM 1 20\nSURF 2\n"
    assert unsupported_feature(text) == "a cylinder with its power in x"


def test_a_plain_cylinder_is_supported(catalog):
    assert unsupported_feature(catalog.find(PLANO_CONVEX).zmx_text) is None


# ------------------------------------------------------------------ files


def test_a_round_lens_in_a_zmx_file_is_not_taken_for_a_catalogue_cylinder(catalog):
    """A spherical lens with a cylinder's radii, thickness and glass is another lens: matching
    it to the catalogue cylinder would trace it with power in one section only."""
    cylinder_surfaces = make_lens(catalog.find(PLANO_CONVEX)).surfaces
    spherical = [
        LensSurface(surface.radius, surface.thickness_after, surface.material_after)
        for surface in cylinder_surfaces
    ]
    rectangle_mm = catalog.find(PLANO_CONVEX).rectangle_mm
    assert match_catalogue(spherical, [None, None], 0.0, catalog, rectangle_mm) is None
    matched = match_catalogue(cylinder_surfaces, [None, None], 0.0, catalog, rectangle_mm)
    assert matched is not None and matched.surfaces[0].is_cylinder


@pytest.mark.parametrize("rotation_deg", [0.0, 90.0])
def test_a_catalogue_cylinder_reads_back_from_its_zmx_file(tmp_path, catalog, rotation_deg):
    state = bench_with(catalog.find(PLANO_CONVEX), beam_diameter_mm=19.0, rotation_deg=rotation_deg)
    path = tmp_path / "cylinder.zmx"
    zmx_export.save_zmx(state, str(path))
    loaded = load_zmx(str(path), LensCatalog([])).state
    (lens,) = loaded.lenses
    assert lens.rotation_deg == rotation_deg and lens.rectangle_mm == pytest.approx((19.8, 18.0))
    before, after = section_summaries(state), section_summaries(loaded)
    for name in ("y", "x"):
        assert getattr(after, name).effective_focal_length == pytest.approx(
            getattr(before, name).effective_focal_length
        )
    spots = trace_spot(state), trace_spot(loaded)
    np.testing.assert_allclose(spots[1].position_x, spots[0].position_x, atol=1e-9)
    np.testing.assert_allclose(spots[1].position_y, spots[0].position_y, atol=1e-9)


@pytest.mark.parametrize("rotation_deg", [0.0, 90.0])
@pytest.mark.parametrize("part_number", [PLANO_CONVEX, CYLINDRICAL_ACHROMAT])
def test_a_catalogue_cylinder_in_a_zmx_file_is_its_part(
    tmp_path, catalog, part_number, rotation_deg
):
    """#476: read with the catalogue, it comes back as the part, with its rectangle and turn
    (or as its uncoated twin, as a round lens does: the file holds no coating)."""
    state = bench_with(catalog.find(part_number), rotation_deg=rotation_deg)
    path = tmp_path / "cylinder.zmx"
    zmx_export.save_zmx(state, str(path))
    (lens,) = load_zmx(str(path), catalog).state.lenses
    (original,) = state.lenses
    assert part_number.startswith(lens.part_number) and lens.rotation_deg == rotation_deg
    assert lens.rectangle_mm == original.rectangle_mm and lens.flipped == original.flipped


def test_a_catalogue_cylinder_is_saved_and_read_back(catalog):
    state = bench_with(catalog.find(CYLINDRICAL_ACHROMAT), rotation_deg=90.0)
    (lens,) = project_file.project_from_dict(project_file.project_to_dict(state)).lenses
    assert lens.part_number == CYLINDRICAL_ACHROMAT and lens.rotation_deg == 90.0
    assert all(surface.is_cylinder for surface in lens.surfaces)


# ------------------------------------------------------------------ replacing


def test_a_cylinder_in_place_of_a_turned_one_keeps_its_turn(catalog):
    """Its power stays in the section the old lens had it in; a round lens has no turn."""
    model = OpticalModel()
    model.state = bench_with(catalog.find(PLANO_CONVEX), rotation_deg=90.0)
    model.replace_lens(0, model.make_lens("LJ1095L1-A"))
    assert model.state.lenses[0].rotation_deg == 90.0
    assert section_summaries(model.state).y.effective_focal_length == math.inf
    model.replace_lens(0, model.make_lens("LA1509-A"))
    assert model.state.lenses[0].rotation_deg == 0.0


@pytest.mark.parametrize("rotation_deg", [0.0, 90.0])
def test_a_steep_rectangular_cylinder_passes_light_at_its_corners(catalog, rotation_deg):
    """A beam wider than the rectangle: what gets through is the rectangle's share of it. Its
    corners are further from the axis than the face's radius (12.9 mm against a half-diagonal of
    14.9 mm), where Optiland's toroid lost rays at turn 0 (59.8 % through, not 62.2 %;
    Optiland 0.6.3 without RayCrafter's seed; 0.7.0 seeds such a ray on the vertex plane)."""
    from raycrafter.core.analysis import transmitted
    from raycrafter.core.detector import pupil_points
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import launch_rays, trace_rays

    beam_diameter_mm = 30.0
    bench = Bench(empty=True)
    bench.add_lens(PLANO_CONVEX, front_z_mm=20.0)
    bench.set_lens_rotation(0, rotation_deg)
    bench.set_field(0, diameter_mm=beam_diameter_mm, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(60.0)
    state = bench.state()
    width_mm, height_mm = state.elements[0].rectangle_mm
    assert math.hypot(width_mm, height_mm) / 2 > abs(state.elements[0].surfaces[0].radius)
    x, y = (np.asarray(each) for each in pupil_points(600))
    optic = build_optic(state)
    rays = trace_rays(optic, launch_rays(state, state.fields[0], optic, x, y))
    rectangle_share = width_mm * height_mm / (math.pi * (beam_diameter_mm / 2) ** 2)
    assert float(np.mean(transmitted(rays))) == pytest.approx(rectangle_share, abs=0.005)


@pytest.mark.parametrize("rotation_deg", [0.0, 90.0])
def test_a_ray_clipped_by_a_rectangle_is_drawn_to_its_rim(catalog, rotation_deg):
    """The side view's rays, with a beam wider than a rectangular lens: a ray its rim stops
    ends on the plane of the rim in the y-z section (this raised AttributeError: a rectangle has
    no ``r_max``)."""
    from raycrafter.core.analysis import trace_fast

    bench = Bench(empty=True)
    bench.add_lens(PLANO_CONVEX, front_z_mm=20.0)
    bench.set_lens_rotation(0, rotation_deg)
    bench.set_field(0, diameter_mm=24.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(60.0)
    state = bench.state()
    paths = trace_fast(state).paths[0]
    lens = state.elements[0]
    stopped = np.isnan(paths.z[-1]) & np.isfinite(paths.z[1])
    assert stopped.any()
    # The front face's rim in the y-z section: the curve's sag at half the height at turn 0, the
    # flat section at 90 degrees.
    rim_z = lens.z + (
        lens.surfaces[0].radius - math.sqrt(lens.surfaces[0].radius ** 2 - 9.0**2)
        if rotation_deg == 0.0
        else 0.0
    )
    assert np.allclose(paths.z[1][stopped], rim_z, atol=1e-6)


@pytest.mark.parametrize("rotation_deg", [0.0, 90.0])
def test_the_footprint_on_a_rectangular_lens_is_measured_against_its_rectangle(
    catalog, rotation_deg
):
    """The share of a 30 mm beam inside a 19.8 x 18 mm rectangle is the rectangle's share, not that of
    the circle of half its height (0.360, not 0.504), at either turn; the footprint
    diagram and the back aperture give the rectangle, turned with the lens."""
    from raycrafter.core.field_sweep import compute_back_aperture
    from raycrafter.core.footprint_diagram import compute_footprint_diagram, summary_lines

    bench = Bench(empty=True)
    bench.add_lens(PLANO_CONVEX, front_z_mm=20.0)
    bench.set_lens_rotation(0, rotation_deg)
    bench.set_field(0, diameter_mm=30.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(60.0)
    state = bench.state()
    rectangle_share = 19.8 * 18.0 / (math.pi * 15.0**2)
    half_sides = (9.9, 9.0) if rotation_deg == 0.0 else (9.0, 9.9)

    diagram = compute_footprint_diagram(state, 0, 0)
    assert diagram.rectangle_half_sides_mm == pytest.approx(half_sides)
    assert diagram.fraction_inside == pytest.approx(rectangle_share, abs=0.01)
    width, height = (2 * half for half in half_sides)
    lines = summary_lines(diagram)
    assert f"Aperture = {width:.4f} x {height:.4f} mm (x by y)" in lines
    assert any(line.startswith("Inside the aperture:") for line in lines)

    state.elements[0].is_back_aperture = True
    back = compute_back_aperture(state, 0, max_angle_deg=1.0, points=3)
    assert back.rectangle_half_sides_mm == pytest.approx(half_sides)
    # 500 rays (``BACK_APERTURE_RAYS``): their grid samples the rectangle's edges to about 0.02.
    share = back.field_footprints[0].fraction_inside
    assert share == pytest.approx(rectangle_share, abs=0.025)


def test_turning_a_cylinder_updates_its_focal_points(catalog):
    """The focal points beside a lens are remembered by what decides its optics; its turn is part
    of that (they were still the y-z section's after a cylinder was turned). Turned a quarter
    turn, its focal points are those of the x-z section, where its power now is (#404): at the
    same distances, as it is the same lens."""
    from raycrafter.core import key_planes
    from raycrafter.core.focal_links import focal_links

    bench = Bench(empty=True)
    bench.add_lens(PLANO_CONVEX, front_z_mm=20.0)
    bench.set_image_z(60.0)
    upright = focal_links(bench.state())
    assert upright  # its rear focal point is beside the image plane

    def sections() -> set[str]:
        planes = key_planes.focal_planes(bench.state(), (0,))
        return {plane.section for plane in key_planes.one_section(planes)}

    assert sections() == {"y"}
    bench.set_lens_rotation(0, 90.0)
    assert sections() == {"x"}
    turned = focal_links(bench.state())
    assert [link.focal_distance_mm for link in turned] == pytest.approx(
        [link.focal_distance_mm for link in upright]
    )


@pytest.mark.parametrize("rotation_deg", [0.0, 90.0])
def test_a_cylinders_line_focus_is_a_focus(catalog, rotation_deg):
    """A lone cylinder's light comes to a line focus, where autofocus puts the image; it is one
    of the foci the evaluation plane moves to (there were none: the spot only halves)."""
    from raycrafter.core.key_planes import foci

    bench = Bench(empty=True)
    bench.add_lens(PLANO_CONVEX, front_z_mm=20.0)
    bench.set_lens_rotation(0, rotation_deg)
    bench.set_field(0, diameter_mm=8.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(60.0)
    bench.autofocus()
    state = bench.state()
    (focus,) = foci(state)
    section = "y" if rotation_deg == 0.0 else "x"
    assert focus.label.endswith(f"{section} line")
    assert focus.z_mm == pytest.approx(state.image_z, abs=0.01)


def test_two_crossed_cylinders_have_a_line_focus_each(catalog):
    """Two crossed cylinders whose line foci are 20 mm apart: a focus in each section, where
    each section's paraxial focus is (a narrow beam, so little spherical aberration). Without
    the line foci there was none: the whole spot never shrank enough."""
    from raycrafter.core.key_planes import foci

    bench = Bench(empty=True)
    bench.add_lens(CYLINDRICAL_ACHROMAT, front_z_mm=20.0)
    bench.set_lens_rotation(0, 90.0)
    bench.add_lens(PLANO_CONVEX, front_z_mm=30.0)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(100.0)
    state = bench.state()
    sections = section_summaries(state)
    found = {plane.label.rsplit(", ", 1)[1]: plane.z_mm for plane in foci(state)}
    assert set(found) == {"x line", "y line"}
    for name in ("x", "y"):
        paraxial_z = state.elements[1].back_z + getattr(sections, name).back_focal_length
        # The least spread is nearer the lens than the paraxial focus by a part of the beam's
        # spherical aberration: about 0.02 mm on LJ1075L1-A's y section.
        assert found[f"{name} line"] == pytest.approx(paraxial_z, abs=0.05)


def test_the_eyepiece_view_says_it_is_not_for_cylinders(catalog):
    """A telescope with a cylindrical lens has no eyepiece view, and says why (it said "The
    design has no entrance pupil")."""
    from raycrafter.core import eyepiece_view
    from raycrafter.core.availability import unavailable_reasons
    from raycrafter.core.cylinders import CYLINDER_REASON

    model = OpticalModel(empty=True)
    model.add_instrument("refractor", {"eyepiece": "plossl", "eyepiece_focal_length_mm": 10.0})
    state = model.state
    assert eyepiece_view.telescope_pupil(state).unavailable_reason == ""
    first_z = min(element.z for element in state.elements)
    weak_cylinder = [
        LensSurface(1033.6, 3.0, "N-BK7", is_cylinder=True),
        LensSurface(math.inf, 0.0, "air"),
    ]
    state.elements.insert(0, PlacedLens("Cylinder", weak_cylinder, 25.0, first_z - 20.0))
    assert eyepiece_view.telescope_pupil(state).unavailable_reason == CYLINDER_REASON
    assert unavailable_reasons(state)["eyepiece_view"] == CYLINDER_REASON


@pytest.mark.parametrize("rotation_deg", [0.0, 90.0])
def test_a_cylindrical_beam_expander_is_described_in_each_section(catalog, rotation_deg):
    """A 2x Galilean expander of two cylinders: the output is twice as wide in their power
    section only, and only there turns by half as much. Without the sections, turned 90 degrees
    it said angle 1.00x, and "Ø8.04 mm" for an 8 x 4 mm beam."""
    from raycrafter.core.collimation import compute_collimation
    from raycrafter.core.plot_geometry import collimation_text

    bench = Bench(empty=True)
    bench.add_lens("LK1662L1-A", front_z_mm=20.0)  # f = -50 mm
    bench.add_lens(CYLINDRICAL_ACHROMAT.replace("050", "100"), front_z_mm=60.0)  # f = 100 mm
    for index in (0, 1):
        bench.set_lens_rotation(index, rotation_deg)
    bench.set_field(0, diameter_mm=4.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_gap(0, 47.7975)  # afocal at the d line (the evaluation design of #365)
    bench.set_image_z(200.0)
    result = compute_collimation(bench.state())
    assert result.is_collimated
    power, flat = (
        (result.y_section, result.x_section)
        if rotation_deg == 0.0
        else (result.x_section, result.y_section)
    )
    assert power.width_ratio == pytest.approx(2.0, abs=0.01)
    assert flat.width_ratio == pytest.approx(1.0, abs=0.001)
    assert power.angular_magnification == pytest.approx(0.5, abs=0.01)  # Galilean: upright
    assert flat.angular_magnification == pytest.approx(1.0, abs=1e-6)
    assert math.isnan(result.output_diameter_mm) and math.isnan(result.angular_magnification)
    assert "x " in collimation_text(result) and "Ø" not in collimation_text(result)


def test_a_section_a_little_out_of_afocal_has_no_focal_length(catalog):
    """A cylindrical expander a hair from afocal: its power section is given as afocal, as a
    round design's would be, not as a focal length of metres (it showed "EFL 25848 mm")."""
    from raycrafter.report.report_header import focal_length_chips

    bench = Bench(empty=True)
    bench.add_lens("LK1662L1-A", front_z_mm=20.0)
    bench.add_lens("ACY254-100-A", front_z_mm=60.0)
    bench.set_field(0, diameter_mm=4.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_gap(0, 47.7975 + 0.05)
    bench.set_image_z(200.0)
    state = bench.state()
    sections = section_summaries(state)
    assert math.isinf(sections.y.effective_focal_length)
    assert sections.y_f_number is None and sections.y.magnification is None
    chips = dict(focal_length_chips(None, sections, has_image=True))
    assert "Magnification (y section)" not in chips
    assert "Magnification (x section)" not in chips  # the x image is at infinity too


@pytest.mark.parametrize("rectangular", [True, False])
@pytest.mark.parametrize("rotation_deg", [0.0, 90.0])
def test_the_spot_of_a_cone_a_cylinder_cuts_is_measured_over_its_light(
    catalog, rectangular, rotation_deg
):
    """A point's cone of NA 0.2 overfills LJ1075L1-A (flat side first, 100 mm away): the RMS
    spot widths 118 mm from the point, along the cylinder's axis and across it, are those of an
    independent trace (Snell's law, 2 million rays; scratch scripts of the #365 audit). They
    were 17 % small along the axis at turn 0, measured by the 47 pattern rays through, and 2 %
    small with a round rim, measured by the fitted pattern."""
    bench = Bench(empty=True)
    bench.add_lens(PLANO_CONVEX)
    bench.flip_lens(0)
    bench.set_lens_rotation(0, rotation_deg)
    bench.set_finite_object(True)
    bench.set_source_z(0.0)
    bench.set_field(0, height_y_mm=0.0, height_x_mm=0.0, numerical_aperture=0.2)
    bench.remove_fields(list(range(1, len(bench.state().fields))))
    bench.set_image_z(118.0)
    state = bench.state()
    # Clear over the whole glass, as the independent trace had it; or round, half its height.
    state.elements[0].semi_aperture = 10.0
    state.elements[0].rectangle_mm = (22.0, 20.0) if rectangular else None
    spot = trace_spot(state)
    share = spot.weight / spot.weight.sum()
    widths = [
        math.sqrt(share @ (positions - share @ positions) ** 2)
        for positions in (spot.position_x, spot.position_y)
    ]
    along_axis, across = sorted(widths, reverse=True)  # wider along the cylinder's axis
    independent = (7.1437, 2.1478) if rectangular else (5.6536, 2.1075)
    assert along_axis == pytest.approx(independent[0], rel=0.005)
    assert across == pytest.approx(independent[1], rel=0.01)
    assert (widths[0] > widths[1]) == (rotation_deg == 0.0)  # the axis is along x at turn 0


def test_a_converging_pair_of_cylinders_keeps_its_long_focal_length(catalog):
    """+100 and -100 mm cylinders 3 mm apart: a focal length of 3.3 m, which focuses a 10 mm
    beam (1.5 mrad RMS), as a round pair does; it is not taken for an afocal system a little out
    of adjustment (the section was given as afocal, with no focal length, in review)."""
    bench = Bench(empty=True)
    bench.add_lens("LJ1567L1-A", front_z_mm=20.0)  # f = +100 mm
    bench.add_lens("LK1743L1-A", front_z_mm=30.0)  # f = -100 mm
    bench.set_gap(0, 3.0)
    bench.set_field(0, diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(3000.0)
    sections = section_summaries(bench.state())
    assert abs(sections.y.effective_focal_length) > 1000.0
    assert math.isfinite(sections.y.effective_focal_length)
    assert sections.y_f_number is not None
