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
    file_rectangle_mm,
    paraxial_focal_length_mm,
    unsupported_feature,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_lens
from raycrafter.core.prescription import LensSurface, prescription_from_zmx_text
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.state import BeamField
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
    # 713 Thorlabs and 555 Edmund in the December 2026 builds.
    assert len(cylinders) >= 1200
    # Thorlabs' cylindrical achromats are listed with the cylinders, not the round achromats.
    assert catalog.find(CYLINDRICAL_ACHROMAT).category == CYLINDRICAL_LENSES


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


def test_a_rectangular_cylinder_is_clipped_to_its_files_rectangle(catalog):
    """LJ1075L1's file has SQAP 11 10: 22 mm along the cylinder's axis (x), 20 mm across it
    (y, its power section), which is the clear diameter it is listed and labelled by."""
    entry = catalog.find(PLANO_CONVEX)
    assert entry.rectangle_mm == (22.0, 20.0)
    assert entry.semi_aperture == 10.0
    assert entry.outer_diameter_mm == 22.0
    lens = make_lens(entry)
    assert lens.rectangle_mm == (22.0, 20.0) and lens.semi_aperture == 10.0

    # A beam 21 mm wide passes in x but is cut in y; turned, the other way round.
    state = bench_with(entry, beam_diameter_mm=21.0)
    spot = trace_spot(state)
    assert spot.position_x.size > 0
    turned_spot = trace_spot(bench_with(entry, beam_diameter_mm=21.0, rotation_deg=90.0))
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
    assert found["rectangle_mm"] == [22.0, 20.0] and found["cylindrical"] is True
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
    assert match_catalogue(spherical, [None, None], 0.0, catalog) is None
    matched = match_catalogue(cylinder_surfaces, [None, None], 0.0, catalog)
    assert matched is not None and matched.surfaces[0].is_cylinder


@pytest.mark.parametrize("rotation_deg", [0.0, 90.0])
def test_a_catalogue_cylinder_reads_back_from_its_zmx_file(tmp_path, catalog, rotation_deg):
    state = bench_with(catalog.find(PLANO_CONVEX), beam_diameter_mm=21.0, rotation_deg=rotation_deg)
    path = tmp_path / "cylinder.zmx"
    zmx_export.save_zmx(state, str(path))
    loaded = load_zmx(str(path), LensCatalog([])).state
    (lens,) = loaded.lenses
    assert lens.rotation_deg == rotation_deg and lens.rectangle_mm == pytest.approx((22.0, 20.0))
    before, after = section_summaries(state), section_summaries(loaded)
    for name in ("y", "x"):
        assert getattr(after, name).effective_focal_length == pytest.approx(
            getattr(before, name).effective_focal_length
        )
    spots = trace_spot(state), trace_spot(loaded)
    np.testing.assert_allclose(spots[1].position_x, spots[0].position_x, atol=1e-9)
    np.testing.assert_allclose(spots[1].position_y, spots[0].position_y, atol=1e-9)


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
