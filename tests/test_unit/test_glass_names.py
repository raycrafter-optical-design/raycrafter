"""The glass a name means: Zemax's catalogues by exact name, with Zemax's data (#216, #213)."""

import json

import numpy as np
import pytest

from raycrafter.core import glass_catalogues
from raycrafter.core.glass_catalogues import (
    DEFAULT_CATALOGUES,
    catalogue_glasses,
    file_catalogues,
    find_glass,
    has_formula,
    material_of,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import glass
from raycrafter.core.zmx_import import ZmxImportError, load_zmx


def index(material, wavelength_um: float) -> float:
    return float(np.ravel(material.n(wavelength_um))[0])


# Zemax's own index of a glass at a wavelength (um), as OpticStudio gave it for the designs of
# the evaluation repo (``system.json`` in the design's ``Zemax_reference_output``). The data
# are Zemax's catalogue entries, so they agree to rounding.
ZEMAX_INDEX = {
    # (name, wavelength, evaluation design the number is from)
    ("B270", 0.5876, "asphere_ACL2520U"): 1.5230782550519089,
    ("B270", 0.546074, "twinkle_collection"): 1.5252087934342382,
    ("K50", 0.5875618, "US02158507-1"): 1.5225721722635372,
    ("BASF2", 0.5875618, "US02158507-1"): 1.664460328724288,
    ("BK7", 0.92, "twinkle_excitation"): 1.5086801609301619,
    ("BK7", 0.5875618, "US02158507-1"): 1.5168000345005883,
    ("LASFN8", 0.5875618, "US08964096-2"): 1.8349979540266366,
    ("SFL57", 0.5875618, "US08964096-2"): 1.846663025439275,
    ("SF2", 0.92, "twinkle_tube_lens"): 1.6308775884270659,
    ("SF5", 0.5875618, "relay_custom_spha"): 1.6726974920306557,
    ("SF10", 0.555, "finite_object_distortion"): 1.732868647427305,
    ("N-BK7", 0.532, "Galilean_beam_expander"): 1.5194725830654814,
    ("N-SF6HT", 0.85, "SMOD4.5"): 1.7815497400268858,
}


@pytest.mark.parametrize(("name", "wavelength_um", "design"), list(ZEMAX_INDEX))
def test_a_glass_has_the_index_zemax_gives_it(name, wavelength_um, design):
    zemax = ZEMAX_INDEX[(name, wavelength_um, design)]
    assert index(glass(name), wavelength_um) == pytest.approx(zemax, abs=1e-9)


def test_b270_is_zemaxs_formula_not_the_four_digit_table_of_a_datasheet():
    """#216: Optiland's B270 is a table of eight indices to four digits, 8e-5 from Zemax's."""
    assert has_formula(glass("B270"))
    assert catalogue_glasses("SCHOTT")["B270"].record is not None  # RayCrafter's own copy


def test_a_name_of_two_catalogues_is_the_first_searched():
    # F2 is Schott's (n_d 1.62004), Hikari's (the same) and CDGM's (1.61293).
    schott, cdgm = find_glass("F2"), find_glass("F2", ("CDGM", "SCHOTT"))
    assert (schott.catalogue, cdgm.catalogue) == ("SCHOTT", "CDGM")
    assert index(material_of(schott), 0.5875618) == pytest.approx(1.62004, abs=5e-5)
    assert index(material_of(cdgm), 0.5875618) == pytest.approx(1.61293, abs=5e-5)


def test_the_glass_of_a_name_does_not_depend_on_the_case_it_is_written_in():
    assert find_glass("n-bk7") == find_glass("N-BK7")
    assert find_glass("n-bk7").name == "N-BK7"


@pytest.mark.parametrize("name", ["SF5", "SF10", "SF11"])
def test_an_old_schott_glass_is_its_own_not_its_n_successor(name):
    assert abs(index(glass(name), 1.064) - index(glass(f"N-{name}"), 1.064)) > 5e-5


def test_sf3_is_schotts_not_the_glass_with_the_nearest_name():
    """#213: SF3 became LASF35 (n_d 2.022) by the likeness of the names."""
    assert index(glass("SF3"), 0.5875618) == pytest.approx(1.740002, abs=1e-6)
    assert find_glass("SF3").catalogue == "SCHOTT"


@pytest.mark.parametrize("name", ["SF3X", "NOSUCHGLASS", "BK", "LASF3X"])
def test_a_name_no_catalogue_has_is_refused_not_given_to_another_glass(name):
    assert find_glass(name) is None
    with pytest.raises(ValueError, match="no data for it"):
        glass(name)


def test_a_catalogue_that_is_not_searched_is_not_looked_in():
    assert find_glass("S-BSL7", ("SCHOTT",)) is None
    assert find_glass("S-BSL7", ("SCHOTT", "OHARA")).catalogue == "OHARA"


def test_the_catalogues_of_a_file_are_read_from_its_gcat_line():
    text = "VERS 1\nGCAT SCHOTT hoya sumita.agf\nSURF 0\n"
    assert file_catalogues(text) == ("SCHOTT", "HOYA", "SUMITA")
    assert file_catalogues("SURF 0\n") == ()


def test_the_default_catalogues_all_have_data():
    assert all(catalogue_glasses(name) for name in DEFAULT_CATALOGUES)


@pytest.mark.parametrize("catalogue", ["SCHOTT", "SUMITA", "LIGHTPATH", "CORNING", "HERAEUS"])
def test_every_shipped_glass_has_the_nd_its_file_says(catalogue):
    """The coefficients were copied right: the index at d is the glass's n_d (the column rounds
    it to 5 or 6 digits). The n_d of Zemax's MISC and INFRARED entries is not always given, nor
    that of an infrared glass (written as 1)."""
    path = glass_catalogues.SHIPPED_FOLDER / f"{catalogue}.json"
    shipped = json.loads(path.read_text(encoding="utf-8"))["glasses"]
    assert shipped
    for name, record in shipped.items():
        stated = float(record["COMMENTS"].split("nd ")[1].split(",")[0])
        if stated <= 1.2:
            continue
        material = material_of(catalogue_glasses(catalogue)[name.upper()])
        assert index(material, 0.5875618) == pytest.approx(stated, abs=2e-5), name


def herzberger(coefficients, wavelength_um):
    """Zemax's Herzberger formula (AGF formula 3), written out."""
    a, b, c, d, e, f = coefficients
    big_l = 1.0 / (wavelength_um**2 - 0.028)
    powers = d * wavelength_um**2 + e * wavelength_um**4 + f * wavelength_um**6
    return a + b * big_l + c * big_l**2 + powers


def conrady(coefficients, wavelength_um):
    """Zemax's Conrady formula (AGF formula 5), written out."""
    n0, a, b = coefficients
    return n0 + a / wavelength_um + b / wavelength_um**3.5


# Coefficients as the LIGHTPATH and INFRARED catalogue files give them (their CD lines, #144).
HERZBERGER_GLASSES = {
    "BD2": (2.61445159, 0.14913534, -0.287509165, -9.57306751e-05, -5.10891622e-07, 9.89417441e-10),
    "GAAS": (
        3.30027731,
        0.169509791,
        -0.0147539997,
        -2.42819823e-04,
        1.49822668e-07,
        -1.12068202e-09,
    ),
    "ZNS_IR": (
        2.25782977,
        0.0363264418,
        -0.00254894212,
        -5.04871979e-04,
        -7.67494675e-07,
        2.15389204e-10,
    ),
}


@pytest.mark.parametrize("name", list(HERZBERGER_GLASSES))
def test_a_herzberger_glass_has_zemaxs_index(name):
    material = material_of(find_glass(name))
    for wavelength_um in (3.0, 5.0, 10.0, 12.0):
        zemax = herzberger(HERZBERGER_GLASSES[name], wavelength_um)
        assert index(material, wavelength_um) == pytest.approx(zemax, abs=1e-12)


def test_a_conrady_glass_has_zemaxs_index():
    coefficients = (1.47444837, 0.0103147698, 0.00026742387)  # NICHIA_MELT1 (LIGHTPATH)
    material = material_of(find_glass("NICHIA_MELT1"))
    for wavelength_um in (0.45, 0.5875618, 0.8, 1.55):
        zemax = conrady(coefficients, wavelength_um)
        assert index(material, wavelength_um) == pytest.approx(zemax, abs=1e-12)


def test_a_sellmeier_4_glass_has_zemaxs_index():
    """Zemax's Sellmeier 4 (AGF formula 9): n^2 = A + B l^2 / (l^2 - C) + D l^2 / (l^2 - E)."""
    a, b, c, d, e = (9.280654, 6.73018925, 0.44096752, 0.213136565, 3870.35255)  # GERMANIUM
    material = material_of(find_glass("GERMANIUM"))
    for wavelength_um in (3.0, 5.0, 10.0, 12.0):
        squared = wavelength_um**2
        zemax = np.sqrt(a + b * squared / (squared - c) + d * squared / (squared - e))
        assert index(material, wavelength_um) == pytest.approx(zemax, abs=1e-12)
    assert index(material, 10.6) == pytest.approx(4.0, abs=0.01)  # germanium in the far IR


def test_a_moulded_glass_is_its_own_not_the_glass_it_is_moulded_from():
    """D-ZK3M, made by moulding, has data of its own (n_d 1.586420)."""
    moulded = find_glass("D-ZK3M")
    assert moulded.catalogue == "LIGHTPATH"
    assert index(material_of(moulded), 0.5875618) == pytest.approx(1.586420, abs=2e-6)


def test_catalogues_added_later_take_no_name_from_those_searched_before():
    """Sapphire as AL2O3 is BIREFRINGENT's ordinary index; a name of an earlier catalogue stays
    there (SAPPHIRE is INFRARED's)."""
    assert DEFAULT_CATALOGUES[-3:] == ("HERAEUS", "VITAL", "BIREFRINGENT")
    assert find_glass("AL2O3").catalogue == "BIREFRINGENT"
    assert find_glass("SAPPHIRE").catalogue == "INFRARED"
    assert index(material_of(find_glass("AL2O3")), 0.5875618) == pytest.approx(1.768172, abs=2e-6)


def test_a_shipped_glass_is_saved_to_zmx_by_name(tmp_path):
    # Optiland's ZMX writer names only a ``Material``; a bare file would be a model glass.
    model = OpticalModel()
    model.add_lens("ACL2520U")  # an asphere of B270
    zmx_path = tmp_path / "design.zmx"
    model.save_zmx(str(zmx_path))
    glass_lines = [line.split() for line in zmx_path.read_text().splitlines() if "GLAS" in line]
    assert glass_lines[-1][:2] == ["GLAS", "B270"]
    assert not any(words[1] == "MODEL" for words in glass_lines)


# ------------------------------------------------------------ a ZMX file's glasses (#213)

ZMX_WITH_GLASS = """VERS 260127 957 1055371 01055371
MODE SEQ
UNIT MM X W X CM MR CPMM LU
ENPD 4
GCAT {catalogues}
FTYP 0 0 1 1 0 0 0
XFLN 0
YFLN 0
WAVM 1 0.55 1
PWAV 1
SURF 0
  TYPE STANDARD
  CURV 0.0
  DISZ INFINITY
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.0
  DISZ 10
SURF 2
  TYPE STANDARD
  CURV 0.02
  DISZ 5
  GLAS {glass} 0 0 1.5 40 0 0 0 0 0 0
  FLAP 0 12.7 0
SURF 3
  TYPE STANDARD
  CURV -0.02
  DISZ 30
  FLAP 0 12.7 0
SURF 4
  TYPE STANDARD
  CURV 0.0
  DISZ 0
"""


def glass_after_the_first_surface(tmp_path, glass_name: str, catalogues: str = "SCHOTT") -> str:
    """The glass RayCrafter gives the lens of ``ZMX_WITH_GLASS`` made of ``glass_name``."""
    zmx_path = tmp_path / "glass.zmx"
    zmx_path.write_text(ZMX_WITH_GLASS.format(glass=glass_name, catalogues=catalogues))
    loaded = load_zmx(str(zmx_path), OpticalModel().catalog)
    return loaded.state.lenses[0].surfaces[0].material_after


def test_an_imported_glass_is_the_one_of_that_name_in_the_files_catalogues(tmp_path):
    name = glass_after_the_first_surface(tmp_path, "SF3")
    assert name == "SF3"
    assert index(glass(name), 0.5875618) == pytest.approx(1.74, abs=1e-5)  # not LASF35's 2.02


def test_a_glass_no_catalogue_has_refuses_the_import_and_names_it(tmp_path):
    with pytest.raises(ZmxImportError, match=r"Surface 2: .*SF3X.*no data for it"):
        glass_after_the_first_surface(tmp_path, "SF3X")


def test_a_glass_of_a_catalogue_the_file_does_not_list_is_not_used(tmp_path):
    with pytest.raises(ZmxImportError, match="S-BSL7"):
        glass_after_the_first_surface(tmp_path, "S-BSL7", "SCHOTT")
    assert glass_after_the_first_surface(tmp_path, "S-BSL7", "SCHOTT OHARA") == "S-BSL7"


def test_a_glass_the_bench_would_read_as_another_is_refused(tmp_path):
    """The bench keeps only the name, and F2 is Schott's there: a file asking for CDGM's F2
    first would get another glass, so it is not imported."""
    assert glass_after_the_first_surface(tmp_path, "F2", "SCHOTT CDGM") == "F2"
    with pytest.raises(ZmxImportError, match="F2.*CDGM.*other data"):
        glass_after_the_first_surface(tmp_path, "F2", "CDGM SCHOTT")


# ------------------------------------------------------------ the Optiland faults worked around


def test_optiland_still_needs_the_glass_lookup_workaround():
    """Optiland's ``Material(name)`` gives SF3 the glass LASF35 (optiland_fix.md, "A glass name
    is taken for the nearest name"; its B270 is Schott's formula from 0.7.0). When this fails,
    the entry can go."""
    import warnings

    from optiland.materials import Material

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sf3 = Material("SF3")
    assert index(sf3, 0.5875618) > 2.0  # LASF35's, not SF3's 1.74


def test_a_catalogue_glass_keeps_the_nd_and_vd_it_was_exported_with(tmp_path):
    """An export that changes needs a new Zemax run: SF5's GLAS line has had its n_d and V_d
    since before #216. N-BK7's has had them since Optiland 0.7.0, whose writer gives every
    catalogue glass its numbers (Zemax takes a catalogue glass by its name, and ignores them)."""
    model = OpticalModel()
    model.add_lens("AC254-100-A")  # N-BK7 and SF5
    path = tmp_path / "design.zmx"
    model.save_zmx(str(path))
    lines = {
        words[1]: words
        for words in (line.split() for line in path.read_text().splitlines())
        if words[:1] == ["GLAS"]
    }
    assert float(lines["SF5"][4]) == pytest.approx(1.6726934618905656)
    assert float(lines["SF5"][5]) == pytest.approx(32.196378117236392)
    assert float(lines["N-BK7"][4]) == pytest.approx(1.5167984379050088)


@pytest.mark.parametrize(
    ("file_name", "read_as"),
    [
        ("OHARA-2018-10-19", "OHARA"),
        ("OHARA-CALDWELL", "OHARA"),
        ("OHARA-CALDWELL2", "OHARA"),
        ("ohara2018", "OHARA"),
        ("SUMITA_NEW.AGF", "SUMITA"),
        ("SCHOTT 2017", "SCHOTT"),
        ("SCHOTT", "SCHOTT"),
        ("HOYA", "HOYA"),
        ("OHARAS", "OHARAS"),  # no separator: not a maker's file
        ("MYGLASS", "MYGLASS"),
        ("SOHARA-2018", "SOHARA-2018"),  # the maker is not at the start
    ],
)
def test_renamed_maker_catalogue_is_read_as_the_maker(file_name, read_as):
    """#358: a dated or suffixed variant of a maker's catalogue is the maker's; nothing else is."""
    assert glass_catalogues.read_catalogue(file_name) == read_as


def test_catalogue_design_with_a_renamed_catalogue_reimports_with_same_glasses(tmp_path):
    """#358: US03744881-2 names OHARA-2018-10-19; its export imports again, with a note."""
    from raycrafter.api import Bench

    def glasses(bench):
        return [
            surface.material_after
            for lens in bench._state().lenses
            for surface in lens.surfaces
            if surface.material_after != "air"
        ]

    bench = Bench(empty=True)
    bench.add_lens("US03744881-2", vendor="Other")
    path = tmp_path / "a.zmx"
    bench.save_zmx(path)
    again = Bench.from_zmx(path)
    assert glasses(again) == glasses(bench)


def test_vendor_file_that_omits_a_glass_catalogue_exports_it_too(tmp_path):
    """#358: Note37-Fig1's file lists only OHARA-CALDWELL2 but has CDGM's H-F1."""
    from raycrafter.api import Bench

    bench = Bench(empty=True)
    bench.add_lens("Note37-Fig1", vendor="Other")
    path = tmp_path / "a.zmx"
    bench.save_zmx(path)
    gcat = next(line for line in path.read_text().splitlines() if line.startswith("GCAT "))
    assert gcat.split()[1] == "OHARA-CALDWELL2" and "CDGM" in gcat.split()
    again = Bench.from_zmx(path)
    glasses = lambda b: [  # noqa: E731
        s.material_after
        for lens in b._state().lenses
        for s in lens.surfaces
        if s.material_after != "air"
    ]
    assert glasses(again) == glasses(bench)


@pytest.mark.parametrize(
    ("catalogue", "name", "index_d", "abbe_number"),
    [  # n_d and V_d as Zemax's catalogue files state them, beside the coefficients
        ("SUMITA", "K-GIR79", 1.8592, 33.0),  # Optiland's coefficients give 1.85588
        ("SUMITA", "K-SFLDn3", 1.8467, 23.8),
        ("OHARA", "L-LAH85", 1.854, 40.38),
        ("CDGM", "H-LAK67", 1.67, 51.74),
        ("CDGM", "H-ZLAF56B", 1.8061, 33.27),
        ("CDGM", "F4GTI", 1.62005, 36.43),
    ],
)
def test_glasses_optiland_has_with_other_data_are_zemaxs(catalogue, name, index_d, abbe_number):
    """#221: these six of Optiland's glasses are not Zemax's."""
    entry = glass_catalogues.find_glass(name)
    assert entry.catalogue == catalogue and entry.record is not None
    n_f, n_d, n_c = np.ravel(
        glass_catalogues.material_of(entry).n(np.array([0.4861327, 0.5875618, 0.6562725]))
    )
    assert n_d == pytest.approx(index_d, abs=5e-6)
    assert (n_d - 1.0) / (n_f - n_c) == pytest.approx(abbe_number, abs=0.04)


# ------------------------------------------------------------ tables Optiland would refuse

# Glasses with a table that cannot be read, and why.
UNREADABLE_TABLES = {
    # k: two tables joined, with different values at 0.6, 0.7 and 0.8 um (#535, not planned).
    ("RPO", "VC78_MOLD"): "k",
}

# Glasses whose table is put in order. A new one here must be looked at: is the row really only
# written twice, or only in the wrong place?
TABLES_PUT_IN_ORDER = {
    # k: the row at 0.37 um is written twice.
    ("OHARA", "L-BAL35P"),
    *(("HIKARI", name) for name in ("NICF-A", "NICF-U", "NICF-V")),
    *(("HIKARI", name) for name in ("NIFS-A", "NIFS-S", "NIFS-U", "NIFS-V")),
    # n: one row out of its place. Its value is right for its wavelength: see the test below.
    ("LZOS", "CTK8"),
    ("LZOS", "OF1"),
}


def test_every_catalogue_glass_can_be_asked_its_index_and_absorption(monkeypatch):
    """A lens failed as soon as it was analysed if a table of its glass had a wavelength twice or
    out of order. Every glass gives an n, and a k where it has a table, but those named above."""
    put_in_order = set()
    original = glass_catalogues.rows_in_order

    def recorded(table):
        ordered = original(table)
        if ordered != table:
            put_in_order.add((entry.catalogue, entry.name.upper()))
        return ordered

    monkeypatch.setattr(glass_catalogues, "rows_in_order", recorded)
    unreadable = {}

    for catalogue in glass_catalogues.known_catalogues():
        for name, entry in catalogue_glasses(catalogue).items():
            material = material_of(entry)
            for quantity in ("n", "k"):
                range_um = material.spectral_range(quantity)
                if range_um is None:
                    assert quantity == "k", f"{name} ({catalogue}) has no index"
                    continue
                try:
                    value = getattr(material, quantity)(sum(range_um) / 2.0)
                except ValueError:
                    unreadable[(catalogue, name)] = quantity
                    continue
                assert np.all(np.isfinite(value)), f"{quantity} of {name} ({catalogue})"

    assert unreadable == UNREADABLE_TABLES
    assert put_in_order == TABLES_PUT_IN_ORDER


def test_a_table_is_put_in_order_only_where_nothing_is_guessed():
    in_order = "0.4 1.52\n0.5 1.51\n0.6 1.50\n"
    rows_in_order = glass_catalogues.rows_in_order
    assert rows_in_order(in_order) is in_order
    assert (
        rows_in_order("0.4 1.52\n0.5 1.51\n0.50 1.510\n0.6 1.50\n")
        == "0.4 1.52\n0.5 1.51\n0.6 1.5\n"
    )
    assert rows_in_order("0.4 1.52\n0.6 1.50\n0.5 1.51\n") == "0.4 1.52\n0.5 1.51\n0.6 1.5\n"
    two_values = "0.4 1.52\n0.5 1.51\n0.5 1.49\n0.6 1.50\n"
    assert rows_in_order(two_values) is two_values


@pytest.mark.parametrize(
    ("name", "wavelength_um", "coefficients"),
    [  # the row out of its place, and the glass's coefficients in Zemax's LZOS.agf (LZ_CTK8, LZ_OF1)
        (
            "CTK8",
            1.0600,
            (2.84102463, -0.013753593, 0.0206432357, 0.000529280078, -8.75604019e-06,
             1.29178159e-06, 0.00220188778, -0.000467902049),
        ),
        (
            "OF1",
            0.5682,
            (2.30073716, -0.00936385477, 0.0138267403, 0.000178973045, 1.37320476e-05,
             -2.10965254e-07, -0.000227743993, -2.43553077e-05),
        ),
    ],
)  # fmt: skip
def test_a_row_out_of_its_place_has_the_index_of_its_wavelength(name, wavelength_um, coefficients):
    """The maker's formula (AGF formula 12) gives the row's index at the row's wavelength, so the
    row is only in the wrong place."""
    powers = (0, 2, -2, -4, -6, -8, 4, 6)
    squared = sum(c * wavelength_um**power for c, power in zip(coefficients, powers))
    glass_of_name = material_of(find_glass(name))
    assert index(glass_of_name, wavelength_um) == pytest.approx(np.sqrt(squared), abs=5e-6)


def test_l_lah85_absorbs_as_the_glass_its_index_is_of():
    """Ohara's entry of L-LAH85 holds two transmittance curves. The second is L-LAH85V's, whose
    coefficients the entry has too, so it is the one kept."""
    kept, successor = (material_of(find_glass(name)) for name in ("L-LAH85", "L-LAH85V"))
    for wavelength_um in (0.36, 0.45, 0.55, 1.0, 1.7, 2.2):
        assert index(kept, wavelength_um) == pytest.approx(
            index(successor, wavelength_um), abs=1e-9
        )
        absorption, expected = (float(np.ravel(m.k(wavelength_um))[0]) for m in (kept, successor))
        assert absorption == pytest.approx(expected, rel=2e-4)


def test_optiland_still_needs_the_glass_table_workaround():
    """Optiland refuses its own table of L-BAL35P (optiland_fix.md, "Glass tables with a row twice
    or out of its place"). When this fails, see whether ``rows_in_order`` can go."""
    from optiland.materials import Material

    with pytest.raises(ValueError, match="distinct and increasing"):
        Material("L-BAL35P").k(0.55)
