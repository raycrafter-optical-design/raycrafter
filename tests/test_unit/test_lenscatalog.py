"""Tests of the packaged lens catalogue.

The catalogue is read with importlib.resources, so under tox (which installs the built
package, not the source folder) these tests also check that the data file is in the wheel.
"""

import dataclasses
import json
import math
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import pytest
from optiland.fileio import load_zemax_file

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel, optic_builder
from raycrafter.core.collection import compute_collection
from raycrafter.core.lens_support import unsupported_feature
from raycrafter.core.zmx_optiland_text import for_optiland
from raycrafter.gui.lens_browser import provenance_line
from raycrafter.lenscatalog import (
    cousa,
    edmund_optics,
    mirrors,
    off_axis_parabolas,
    other,
    thorlabs,
    vendors,
    whitebox,
)
from raycrafter.lenscatalog.catalog import (
    ACHROMATS,
    CATEGORY_ORDER,
    COATING_NOT_STATED,
    DESIGN_CATEGORIES,
    EYEPIECES,
    MICROSCOPE_OBJECTIVES,
    PROVENANCE_MEANINGS,
    SCAN_LENSES,
    TUBE_LENSES,
    UNCOATED,
    LensCatalog,
    read_packaged_catalog,
)

# The vendors whose catalogues are lens files (all but the black boxes, ``whitebox``)
ZMX_VENDORS = [vendor for vendor in vendors.VENDORS if not hasattr(vendor, "package")]


@pytest.fixture(scope="module")
def lenses():
    """The packaged Thorlabs lenses, loaded once for this module."""
    return thorlabs.load_lenses()


@pytest.fixture(scope="module")
def edmund():
    """The packaged Edmund Optics lenses."""
    return edmund_optics.load_lenses()


def test_the_package_holds_the_thorlabs_lenses_that_can_be_modelled(lenses):
    assert len(lenses) == 3912  # with the 15 discontinued AC508 achromats (2026-12-25)
    assert not any(part.endswith("-Z") for part in lenses)


def test_the_package_holds_the_edmund_lenses_offered(edmund):
    assert len(edmund) == 6301  # 558 cylindrical (#365; 5 left out, #475); 24 r^2 aspheres (#144)
    assert not any(part.upper().endswith("INK") for part in edmund)
    assert {entry.category for entry in edmund.values()} <= set(CATEGORY_ORDER)
    assert {entry.vendor for entry in edmund.values()} == {"Edmund Optics"}


def test_the_package_holds_the_other_designs_that_can_be_modelled():
    designs = other.load_lenses()

    # 74 from lens-designs.com, 9 patent objectives (#318); 197 of model glasses and 4 whose
    # glasses are judged by their GCAT, not Optiland's reading (#144); 10 patent and 7 generic eyepieces (#386);
    # a coma corrector (#397); the published Cousa (test_cousa); 99 more from
    # lens-designs.com since Optiland 0.7.0 (2026-12-22)
    assert len(designs) == 402
    left_out = other.UNREADABLE_GLASS_PARTS | other.MISSING_IMMERSION_PARTS
    assert not left_out & designs.keys()
    assert not other.NOT_YET_REVIEWED_PARTS & designs.keys()  # #319
    # Scan and tube lenses are so far only black boxes (``whitebox``)
    assert {entry.category for entry in designs.values()} == DESIGN_CATEGORIES - {
        SCAN_LENSES,
        TUBE_LENSES,
    }
    assert {entry.vendor for entry in designs.values()} == {"Other"}


def test_designs_have_short_names_and_types():
    designs = other.load_lenses()
    names = [design.list_name for design in designs.values()]
    assert len(set(names)) == len(names)

    # Every design has a short name (#359): none is listed by part number or patent number.
    assert [part for part, design in designs.items() if design.short_name in ("", part)] == [
        cousa.PART_NUMBER
    ]
    assert not any(name.startswith(("#", "Note", "US ", "US0")) for name in names)
    assert max(len(name) for name in names) <= 28  # "Ross-type coma corrector f/4"

    # A design whose lens-vault record says no type is listed by its category's usual one.
    assert all(design.family for design in designs.values())
    assert designs["Note60-Fig1"].family == "SLR lens"
    assert designs["US07173776-1"].family == "Fisheye lens"
    assert designs["US08970966-1"].family == "Camera lens"


# The patent objectives (#318): stated focal length and NA, as in lens-vault's records
PATENT_OBJECTIVES = {
    "OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4": (9.005, 0.94),
    "OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4-GAUSS-STOP": (9.005, 0.94),
    "NIKON-CFI75-LWD16XW-JP2005189732-EX1": (12.5, 0.8),
    "NIKON-CFI75-LWD16XW-JP2005189732-EX2": (12.5, 0.8),
    "NIKON-CFI75-LWD16XW-JP2005189732-EX3": (12.5, 0.8),
    "OLYMPUS-LUMPLFLN40XW-JPH08292374-EX1": (4.5, 0.8),
    "OLYMPUS-LUMPLFLN40XW-JPH08292374-EX1-AIR-GAP-STOP": (4.5, 0.8),
    "OLYMPUS-LUMPLFLN40XW-JPH08292374-EX2": (4.5, 0.8),
}


def test_the_patent_objectives_are_listed_with_what_their_patents_state():
    designs = other.load_lenses()

    for part_number, (focal_length_mm, numerical_aperture) in PATENT_OBJECTIVES.items():
        design = designs[part_number]
        assert design.category == MICROSCOPE_OBJECTIVES
        assert design.focal_length == pytest.approx(focal_length_mm, rel=0.005)
        assert design.numerical_aperture == numerical_aperture
        assert design.immersion.startswith("water (n_d 1.333")
        assert design.apertures_derived and design.working_distance_mm > 0
        assert "Source/licence: " in design.notes and "No cover glass" in design.notes
        assert "Rob" not in design.notes
    assert designs["OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4"].working_distance_mm == 2.05


def test_a_dry_patent_objective_states_no_immersion_and_its_cover_glass():
    design = other.load_lenses()["OLYMPUS-UPLSAPO10X-US7158310-EMB4"]

    assert design.category == MICROSCOPE_OBJECTIVES
    assert design.focal_length == pytest.approx(18.0, rel=0.005)
    assert (design.numerical_aperture, design.working_distance_mm) == (0.4, 3.8)
    assert design.immersion == ""  # the object is in air
    assert design.apertures_derived
    assert "cover glass" in design.notes and "inferred" in design.notes
    assert "Source/licence: " in design.notes and "Rob" not in design.notes
    assert "not yet confirmed" in design.notes  # a release must not ship it before that


def test_only_the_lens_designs_com_designs_carry_its_mit_notice():
    records = read_packaged_catalog(other.CATALOG_FILE_NAME)["lenses"]
    patent = records["OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4"]

    assert other.licence_notice(records["Note60-Fig1"]) == other.LICENCE_NOTICE
    assert other.licence_notice(patent).startswith("US 6,501,603 B2")
    lens_designs = other.load_lenses()["Note60-Fig1"]
    assert (lens_designs.numerical_aperture, lens_designs.immersion, lens_designs.notes) == (
        None,
        "",
        "",
    )


# The 2p_tissue_phantom user part of the Olympus 20x (objectives/olympus_xlumplfln20xw/user_part
# at its commit 0c87d56), rewritten from part format 12 to 11 by leaving out the stop and back
# aperture marks, which this RayCrafter does not read: the test marks the back aperture.
USER_PARTS = Path(__file__).parents[1] / "data" / "user_parts"
OLYMPUS_20X_PART = "Olympus XLUMPLFLN20XW (US6501603)"


def collected_share(insert, height_mm: float) -> float:
    """The share of all its light that an object point collects through the 20x put on the
    bench by ``insert(tools)``, as 2p_tissue_phantom does (``design_with_part``): the first
    vertex at 100 mm, the object in the patent's water at its working distance, 520 nm."""
    model = OpticalModel(empty=True)
    model.parts_folder = USER_PARTS
    tools = DesignTools(model)
    insert(tools)
    tools.set_source_medium(refractive_index=1.333, abbe_number=55.79)
    model.set_source_gap_locked(False)
    model.set_source_z(100.0 - 2.05)
    model.set_finite_object(True)
    tools.set_field(0, height_y_mm=height_mm, numerical_aperture=0.94, wavelength_nm=520.0)
    return compute_collection(model.state).wavelengths[0].collected_of_all


def insert_user_part(tools: DesignTools) -> None:
    tools.insert_user_part(OLYMPUS_20X_PART, 100.0)
    tools.model.set_back_aperture(len(tools.model.state.elements) - 1)  # its rear aperture


@pytest.mark.parametrize("height_mm", [0.0, 0.33])
def test_a_placed_patent_objective_collects_as_much_as_the_user_part(height_mm):
    from_catalogue = collected_share(
        lambda tools: tools.insert_lens("OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4", 100.0), height_mm
    )
    from_part = collected_share(insert_user_part, height_mm)

    assert from_catalogue == pytest.approx(from_part, rel=1e-6)
    # On axis, the cone of NA 0.949 in that water at 520 nm (n 1.33549): the back aperture's
    if height_mm == 0.0:
        numerical_aperture = 1.33549 * math.sqrt(1.0 - (1.0 - 2.0 * from_part) ** 2)
        assert numerical_aperture == pytest.approx(0.949, abs=0.001)


DRY_PART = "OLYMPUS-UPLSAPO10X-US7158310-EMB4"
DRY_USER_PART = "Olympus UPLSAPO10X (US7158310)"


def dry_collected_share(insert, height_mm: float) -> float:
    """As ``collected_share`` for the dry 10x (as 2p_tissue_phantom's ``design_with_part``): a
    0.17 mm window (n_d 1.521, V_d 56.02) with the source a nanometre in front of it, the first
    vertex 3.8 mm behind it, 520 nm."""
    model = OpticalModel(empty=True)
    model.parts_folder = USER_PARTS
    tools = DesignTools(model)
    insert(tools)
    model.set_source_gap_locked(False)
    window_front_mm = 100.0 - 3.8 - 0.17
    model.set_source_z(window_front_mm - 1e-6)
    tools.add_window(
        front_z_mm=window_front_mm,
        diameter_mm=25.0,
        thickness_mm=0.17,
        refractive_index=1.521,
        abbe_number=56.02,
    )
    model.set_finite_object(True)
    model.set_source_z(window_front_mm - 1e-6)
    tools.set_field(0, height_y_mm=height_mm, numerical_aperture=0.6, wavelength_nm=520.0)
    return compute_collection(model.state).wavelengths[0].collected_of_all


@pytest.mark.parametrize("height_mm", [0.0, 0.6625])
def test_a_placed_dry_patent_objective_collects_as_much_as_the_user_part(height_mm):
    def insert_part(tools):
        tools.insert_user_part(DRY_USER_PART, 100.0)
        tools.model.set_back_aperture(len(tools.model.state.elements) - 1)

    def insert_lens(tools):
        tools.insert_lens(DRY_PART, 100.0)
        tools.model.set_back_aperture(len(tools.model.state.elements) - 1)

    from_catalogue = dry_collected_share(insert_lens, height_mm)
    from_part = dry_collected_share(insert_part, height_mm)

    assert from_catalogue == pytest.approx(from_part, rel=1e-6)
    if height_mm == 0.0:  # an NA 0.4 cone in air takes 4.17 % of an isotropic emitter's light
        assert from_part == pytest.approx(0.0417, abs=0.0003)


def test_a_design_with_a_wrong_conic_constant_is_left_out():
    (part_number,) = other.WRONG_CONIC_PARTS
    assert other.exclusion_reason(part_number, {}).startswith("wrong conic")
    assert part_number not in other.load_lenses()


def test_designs_whose_model_glass_has_an_implausible_dpgf_are_left_out():
    for part_number in other.IMPLAUSIBLE_MODEL_GLASS_PARTS:
        assert other.exclusion_reason(part_number, {}) == "model glass with an implausible dPgF"
        assert part_number not in other.load_lenses()


def test_a_design_is_listed_whatever_the_wavelengths_of_the_beams():
    designs = other.load_lenses().values()

    assert all(
        entry.coating == COATING_NOT_STATED or cousa.is_cousa(entry.part_number)
        for entry in designs
    )
    assert all(entry.suits_wavelengths([266.0, 1550.0]) for entry in designs)


@pytest.mark.parametrize(
    "record, reason",
    [
        ({"category": "Achromats", "description": ""}, None),
        ({"category": "Aspheres", "description": ""}, None),
        ({"category": "Ball, rod and drum lenses", "description": "Ball Lens"}, None),
        ({"category": "Eyepieces and relay lenses", "description": "EYEPIECE RKE 8MM"}, None),
        ({"category": "Eyepieces and relay lenses", "description": "f/4 30mm Relay Lens"}, "relay"),
        ({"category": "Cylindrical lenses", "description": ""}, None),  # since #365
        ({"category": "Other", "description": ""}, "category not listed"),
    ],
)
def test_which_edmund_records_are_offered(record, reason):
    found = edmund_optics.exclusion_reason("12345", record)

    assert found is None if reason is None else found.startswith(reason)
    assert edmund_optics.exclusion_reason("12345ink", record).startswith("inked")


def test_a_thorlabs_category_raycrafter_does_not_list_is_left_out():
    assert thorlabs.exclusion_reason("AL1210", {"category": "Aspheres"}) is None
    reason = thorlabs.exclusion_reason("F220APC-780", {"category": "Fiber collimators"})
    assert reason == "category not listed: Fiber collimators"


def test_the_edmund_aspheres_with_a_wrong_thickness_are_left_out(edmund):
    reason = edmund_optics.exclusion_reason("33017", {"category": "Aspheres", "description": ""})

    assert reason == "wrong centre thickness in the lens file"
    assert not {"33009", "33020"} & set(edmund)
    assert {entry.category for entry in edmund.values()} >= {"Aspheres"}


def test_every_edmund_coating_has_a_name(edmund):
    names = {name for name, _range, _bands in edmund_optics.COATINGS.values()}
    names |= {edmund_optics.UV_VIS_ACHROMAT_COATING[0], UNCOATED, COATING_NOT_STATED}

    assert {entry.coating for entry in edmund.values()} <= names


def test_every_edmund_asphere_coating_has_a_range_and_a_reflectance(edmund):
    """#162: the aspheres' VIS, NIR and UV codes had no range, so these lenses were never
    offered as suiting the beams, and traced as uncoated."""
    records = read_packaged_catalog(edmund_optics.CATALOG_FILE_NAME)["lenses"]
    codes = {record["coating"] for record in records.values() if record["category"] == "Aspheres"}
    assert {"VIS", "NIR", "UV"} <= codes
    for code in ("VIS", "NIR", "UV"):
        name, range_nm, bands = edmund_optics.COATINGS[code]
        assert name.startswith("BBAR") and range_nm is not None
        assert bands == ((range_nm, 0.015),)
    asphere = edmund["67250"]
    assert asphere.coating == "BBAR (425-675 nm)" and asphere.suits_wavelengths([532.0])
    assert asphere.coating_reflectance(532.0) == 0.015


def test_a_wrong_coating_code_in_the_edmund_file_is_corrected(edmund):
    """#67-260 is coded VIS in the file; Edmund sells it as the 30 mm NIR asphere."""
    assert edmund["67260"].coating == "BBAR (600-1050 nm)"
    assert edmund["67253"].coating == "BBAR (425-675 nm)"


def test_an_edmund_coating_is_uncoated_only_if_the_file_says_so(edmund):
    assert edmund["08068"].coating == UNCOATED  # "250mm FL, Uncoated"
    not_stated = [entry for entry in edmund.values() if entry.coating == COATING_NOT_STATED]
    assert not_stated
    assert not any("uncoated" in entry.zmx_text.lower() for entry in not_stated)
    assert not not_stated[0].suits_wavelengths([555.0])


def test_the_near_ultraviolet_achromats_coating_starts_later(edmund):
    coatings = {
        (e.category == ACHROMATS, e.coating) for e in edmund.values() if "UV-VIS" in e.coating
    }

    assert coatings == {(True, "UV-VIS: 345-700 nm"), (False, "UV-VIS: 250-700 nm")}


def test_no_two_vendors_share_a_part_number_so_far():
    catalog = vendors.load_catalog()

    assert len(list(catalog)) == len(catalog)


@pytest.mark.parametrize("vendor", ZMX_VENDORS, ids=lambda vendor: vendor.VENDOR_NAME)
def test_no_packaged_lens_has_a_shape_the_bench_cannot_hold(vendor):
    # Toroids, mirrors and the like would be traced with the wrong shape (#144).
    records = read_packaged_catalog(vendor.CATALOG_FILE_NAME)["lenses"]

    assert not {part: f for part, r in records.items() if (f := unsupported_feature(r["zmx"]))}


@pytest.mark.parametrize("vendor", ZMX_VENDORS, ids=lambda vendor: vendor.VENDOR_NAME)
def test_a_packaged_catalogue_says_only_these_things_about_its_source(vendor):
    packaged = read_packaged_catalog(vendor.CATALOG_FILE_NAME)

    assert set(packaged) == {"source", "lenses"}
    assert set(packaged["source"]) == {"vendor", "built_on", "optiland_version", "n_lenses"}
    assert packaged["source"]["n_lenses"] == len(packaged["lenses"])


def test_the_black_box_catalogue_says_whose_it_is_and_how_many():
    packaged = read_packaged_catalog(whitebox.CATALOG_FILE_NAME)

    assert packaged["source"] == {"vendor": "Whitebox", "n_lenses": len(packaged["lenses"])}


def test_every_lens_has_a_known_category_and_a_coating_name(lenses):
    assert {entry.category for entry in lenses.values()} <= set(CATEGORY_ORDER)
    assert lenses["LA1050"].coating == UNCOATED
    assert lenses["LA1050-A"].coating == "A: 350-700 nm"
    assert lenses["AC254-100-C"].coating == "C: 1050-1700 nm"
    assert lenses["ACA254-030-1064"].coating == "1064 coating"


def one_lens_per_family(lenses) -> list[str]:
    """The first part number of each product family: a small sample covering every kind."""
    first_of_family = {}
    for part_number, entry in lenses.items():
        first_of_family.setdefault(entry.family, part_number)
    return sorted(first_of_family.values())


# Optiland has no FK51, so its import models the glass from n_d and V_d, which is 6e-4 out in
# index at this design's 365 nm: its focal length is 0.3 % short.
OPTILAND_APPROXIMATES_GLASS = {"Imaging_Optics_Figure_7_7"}


@pytest.mark.parametrize("vendor", ZMX_VENDORS, ids=lambda vendor: vendor.VENDOR_NAME)
def test_bench_rebuilds_each_kind_of_lens_like_optiland_imports_it(vendor):
    """Our prescription reading and system building must give the same EFL as Optiland's own
    ZMX import, at the lens's design wavelength. (At the default 555 nm, IR-designed lenses differ
    from their catalogue focal length by a few percent because of dispersion.)
    """
    lenses = vendor.load_lenses()
    for part_number in one_lens_per_family(lenses):
        with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Optiland warns about unused catalogue details
            zmx_path = Path(folder) / "lens.zmx"
            # RayCrafter's glass numbers, as the bench reads the file: Optiland 0.7.0's reader
            # refuses a glass its database lacks if the file gives no n_d and V_d.
            zmx_path.write_text(for_optiland(lenses[part_number].zmx_text), encoding="utf-8")
            imported = load_zemax_file(str(zmx_path))
        design_wavelength_um = imported.wavelengths.primary_wavelength.value

        model = OpticalModel(catalog=lenses, empty=True)
        model.add_lens(part_number)
        model.state.selected_field.wavelength_nm = design_wavelength_um * 1000.0
        rebuilt_efl = float(optic_builder.build_optic(model.state).paraxial.f2())

        # Not to 1e-4: RayCrafter's glass data are Zemax's (B270's, 8e-5 away from the table
        # Optiland's reader loads, moves the EFL by 1e-4; Edmund's IG6 by 2e-4).
        catalogue_efl = lenses[part_number].focal_length
        assert rebuilt_efl == pytest.approx(catalogue_efl, rel=5e-3), part_number
        # Optiland's import is compared only where it can model the lens itself: it has no
        # data for some glasses (LightPath's moulded ones: no focal length), and its data for
        # some crystals do not reach their design wavelength (ZnSe at 10.6 um), #144.
        imported_efl = float(imported.paraxial.f2())
        if part_number in OPTILAND_APPROXIMATES_GLASS:
            continue
        if imported_efl == pytest.approx(catalogue_efl, rel=5e-3):
            assert rebuilt_efl == pytest.approx(imported_efl, rel=5e-4), part_number


# ------------------------------------------------------------------ two vendors, one part number

SHARED_PART = "AC254-100-A"
OTHER_VENDOR = "Acme"


@pytest.fixture()
def two_vendors(lenses) -> LensCatalog:
    """A catalogue where a second vendor sells an uncoated lens under a Thorlabs number."""
    other = dataclasses.replace(
        lenses["LA1509"], part_number=SHARED_PART, vendor=OTHER_VENDOR, reflectance_bands=()
    )
    return LensCatalog([*lenses.values(), other])


def test_a_zemax_file_of_an_edmund_lens_is_recognised(tmp_path):
    model = OpticalModel(empty=True)
    model.add_lens("32886")
    model.save_zmx(str(tmp_path / "edmund.zmx"))

    model.load_zmx(str(tmp_path / "edmund.zmx"))

    assert [(lens.part_number, lens.vendor) for lens in model.state.lenses] == [
        ("32886", "Edmund Optics")
    ]


def test_the_combined_catalogue_holds_every_vendors_lenses():
    catalog = vendors.load_catalog()

    lens_count = sum(len(vendor.load_lenses()) for vendor in vendors.VENDORS)
    # The off-axis parabolas (#481) are listed after the vendors' lenses.
    mirror_count = len(mirrors.load_mirrors()) + len(off_axis_parabolas.load_off_axis_parabolas())
    assert len(catalog) == lens_count + mirror_count
    assert catalog.find("LA1509", "thorlabs").vendor == "Thorlabs"  # case does not matter


def test_a_part_number_two_vendors_use_needs_the_vendor(two_vendors):
    assert SHARED_PART in two_vendors
    assert two_vendors.get(SHARED_PART) is None
    with pytest.raises(ValueError, match="say which vendor"):
        two_vendors.find(SHARED_PART)
    with pytest.raises(KeyError):
        two_vendors[SHARED_PART]
    assert two_vendors.find(SHARED_PART, OTHER_VENDOR).vendor == OTHER_VENDOR
    assert two_vendors.find(SHARED_PART, "Thorlabs").vendor == "Thorlabs"


def test_unknown_lenses_are_refused_with_a_reason(two_vendors):
    assert two_vendors.get("LA1509", OTHER_VENDOR) is None
    with pytest.raises(ValueError, match="Unknown part number"):
        two_vendors.find("LA1509", OTHER_VENDOR)


def test_agents_choose_between_vendors(two_vendors):
    tools = DesignTools(OpticalModel(two_vendors, empty=True))

    with pytest.raises(ValueError, match="say which vendor"):
        tools.add_lens(SHARED_PART)
    tools.add_lens(SHARED_PART, vendor=OTHER_VENDOR)
    tools.insert_lens(SHARED_PART, 300.0, vendor="Thorlabs")

    assert [lens.vendor for lens in tools.model.state.lenses] == [OTHER_VENDOR, "Thorlabs"]
    tools.replace_lens(0, SHARED_PART, vendor="Thorlabs")
    assert tools.model.state.lenses[0].vendor == "Thorlabs"


def test_transmission_uses_the_coating_of_the_lens_vendor(two_vendors):
    model = OpticalModel(two_vendors, empty=True)
    model.add_lens(SHARED_PART, "Thorlabs")
    coated = model.compute_transmission()
    model.delete_element(0)
    model.add_lens(SHARED_PART, OTHER_VENDOR)
    other = model.compute_transmission()

    assert coated.surfaces[0].coating == "A: 350-700 nm"
    assert other.surfaces[0].coating == UNCOATED


def test_lens_catalogue_and_core_do_not_import_qt():
    # Run in a fresh interpreter, since this test process may already have imported Qt.
    code = (
        "import sys, raycrafter.lenscatalog.vendors, raycrafter.lenscatalog.selection,"
        " raycrafter.core, raycrafter.report;"
        "sys.exit(any(name.startswith('PyQt6') for name in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# ------------------------------------------------------------------ provenance tags


def test_every_patent_objective_is_tagged_pre_2010_with_the_year_its_patent_was_filed():
    """US 6,501,603 (filed 2001), JP 2005-189732 (2003), JP H08-292374 (1995), US 7,158,310
    (2005): filing dates from Google Patents; lens-vault puts the tag in each record."""
    records = read_packaged_catalog(other.CATALOG_FILE_NAME)["lenses"]
    filed_by_patent = {}
    designs = other.load_lenses()
    for part_number, record in records.items():
        if "patent_eyepiece" in record or "generic_eyepiece" in record:  # checked below
            continue
        if "coma_corrector" in record:  # test_coma_corrector
            continue
        if "patent_objective" not in record:
            assert designs[part_number].provenance == ""  # lens-designs.com: no tier
            continue
        stated = record["patent_objective"]
        filed_by_patent[stated["patent"]] = stated["patent_filed"]
        assert stated["patent_filed"] < "2010-01-01"
        assert stated["provenance"] == "patent-pre-2010", part_number
        assert designs[part_number].provenance == "patent-pre-2010", part_number
    assert filed_by_patent == {
        "US 6,501,603 B2": "2001-06-20",
        "JP 2005-189732 A": "2003-12-26",
        "JP H08-292374 A": "1995-04-25",
        "US 7,158,310 B2": "2005-08-18",
    }


def test_the_black_boxes_are_tagged_black_box_and_vendor_lens_files_have_no_tag():
    assert whitebox.load_lenses()["Pacific Optica Cousa"].provenance == "black-box"
    assert all(entry.provenance == "black-box" for entry in whitebox.load_lenses().values())
    for vendor in (thorlabs, edmund_optics):
        assert {entry.provenance for entry in vendor.load_lenses().values()} == {""}


def test_every_provenance_has_a_meaning_and_an_unknown_one_is_refused():
    assert set(PROVENANCE_MEANINGS) == {
        "datasheet-only",
        "patent-pre-2010",
        "patent-post-2010",
        "full-prescription",
        "generic",
        "published-design",
        "measured",
        "black-box",
    }
    assert all(meaning.endswith(".") for meaning in PROVENANCE_MEANINGS.values())
    cousa = whitebox.load_lenses()["Pacific Optica Cousa"]
    assert cousa.provenance_meaning == PROVENANCE_MEANINGS["black-box"]
    with pytest.raises(ValueError, match="Unknown provenance 'guess'"):
        dataclasses.replace(cousa, provenance="guess")


def test_the_tooltip_and_the_agent_summary_show_the_provenance():
    design = other.load_lenses()["OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4"]
    assert provenance_line(design).startswith("Provenance: patent-pre-2010. A prescription")
    assert provenance_line(other.load_lenses()["Note60-Fig1"]) == ""
    summary = DesignTools._lens_summary(design)
    assert summary["provenance"] == "patent-pre-2010"
    assert "provenance" not in DesignTools._lens_summary(other.load_lenses()["Note60-Fig1"])


# ------------------------------------------------------------------ eyepieces (#386)

PATENT_EYEPIECES = (
    "US1159233-Ex1",
    "US1159233-Ex2",
    "US1159233-Ex3",
    "US1159233-Ex4",
    "US4286844-T1",
    "US4286844-T2",
    "US4747675-T1",
    "US4747675-T2",
    "US4747675-T3",
    "US4747675-T4",
)
GENERIC_EYEPIECES = (
    "Erfle-1in",
    "Erfle-modified-1in",
    "Huygenian-1in",
    "Kellner-1in",
    "Orthoscopic-1in",
    "Plossl-1in",
    "Ramsden-1in",
)
ALL_EYEPIECES = PATENT_EYEPIECES + GENERIC_EYEPIECES
BANNED_WORD = "text" + "book"  # Rob's rule: never in the catalogue, whatever its source


def eyepiece_record(record: dict) -> dict:
    """The ``patent_eyepiece`` or ``generic_eyepiece`` record of a catalogue record."""
    return record.get("patent_eyepiece") or record["generic_eyepiece"]


def test_the_eyepieces_are_listed_with_their_provenance_and_notes():
    """No NA, working distance or immersion; the caveats and the field used reach the notes;
    a patent eyepiece's notes carry its licence, a generic one's name no source or licence."""
    records = read_packaged_catalog(other.CATALOG_FILE_NAME)["lenses"]
    designs = other.load_lenses()

    eyepieces = {part for part, design in designs.items() if design.category == EYEPIECES}
    assert set(ALL_EYEPIECES) <= eyepieces  # lens-designs.com has eyepieces too
    for part_number in ALL_EYEPIECES:
        design = designs[part_number]
        record = eyepiece_record(records[part_number])
        is_patent = part_number in PATENT_EYEPIECES
        assert design.provenance == ("patent-pre-2010" if is_patent else "generic")
        assert design.provenance in PROVENANCE_MEANINGS
        assert design.family == "Eyepiece"
        assert design.vendor == "Other"
        assert design.numerical_aperture is None
        assert design.working_distance_mm is None
        assert design.immersion == ""
        assert "Eye side first" in design.notes  # the caveats
        narrower = record["clear_half_field_deg"] < record["half_field_deg"]
        assert ("Field used: half-field" in design.notes) == (
            narrower or record["eye_relief_mm"] < record["eye_relief_nominal_mm"]
        )
        assert "Tele Vue" not in design.short_name and "Nagler" not in design.short_name
        if is_patent:
            assert "Source/licence: " + record["licence"] in design.notes
            assert other.licence_notice(records[part_number]) == record["licence"]
        else:
            assert "licence" not in design.notes.lower()
            assert "Source" not in design.notes
            assert other.licence_notice(records[part_number]) == ""
    assert design_apertures_derived(designs) == {
        part: not part.startswith("US4747675")
        for part in ALL_EYEPIECES  # the patent prints those
    }
    assert "stated: 45 deg" in designs["US4286844-T1"].notes
    assert "all of the pupil's rays pass" in designs["US4747675-T3"].notes
    assert "at least 98% of the pupil's rays pass" in designs["US4747675-T4"].notes


def design_apertures_derived(designs: dict) -> dict[str, bool]:
    return {part: designs[part].apertures_derived for part in ALL_EYEPIECES}


def test_no_eyepiece_record_or_note_uses_the_banned_word_and_generic_ones_have_no_licence():
    records = read_packaged_catalog(other.CATALOG_FILE_NAME)["lenses"]
    designs = other.load_lenses()

    for part_number in ALL_EYEPIECES:
        record = records[part_number]
        assert BANNED_WORD not in json.dumps(record).lower(), part_number
        assert BANNED_WORD not in designs[part_number].notes.lower()
    for part_number in GENERIC_EYEPIECES:
        assert "licence" not in records[part_number]["generic_eyepiece"]
        assert "licence" not in json.dumps(records[part_number]["generic_eyepiece"]).lower()
    assert "generic" in PROVENANCE_MEANINGS


@pytest.mark.parametrize("part_number", ALL_EYEPIECES)
def test_an_eyepiece_has_its_focal_length_and_passes_its_clear_field(part_number):
    """Light from the eye side, the stop the eye's pupil: the stated focal length to 0.5 %
    (lens-vault's own limit, repeated on the bench), and at least 95 % of the pupil's rays pass
    at the edge of the clear field its record states (lens-vault searched it for this)."""
    record = read_packaged_catalog(other.CATALOG_FILE_NAME)["lenses"][part_number]
    stated = eyepiece_record(record)
    bench = Bench(empty=True)
    bench.add_lens(part_number, vendor="Other")
    bench.set_field_wavelengths([587.5618])
    bench.set_fields_fill_stop(True)
    bench.set_field(0, diameter_mm=record["entrance_pupil_diameter_mm"])

    assert bench.elements[0].is_stop
    assert bench.summary().effective_focal_length_mm == pytest.approx(
        stated["stated_efl_mm"], rel=5e-3
    )
    vignetting = bench.vignetting(max_angle_deg=stated["clear_half_field_deg"], points=2)
    assert vignetting.transmitted[-1] >= 0.95
