"""Catalogue lenses whose files use a Zemax model glass (#144): an index, Abbe number and
partial dispersion offset with no glass name. A surface holds it by those numbers
(``prescription.model_glass_name``), traced with Zemax's model glass formula."""

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core.glass_path import refractive_index
from raycrafter.core.lens_support import unsupported_reason
from raycrafter.core.model_glass import model_glass_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.prescription import (
    model_glass_numbers,
    model_glass_of_line,
    model_glass_offset,
    model_glasses_in_zmx_text,
    prescription_from_zmx_text,
)
from raycrafter.lenscatalog import thorlabs, vendors

NIKKOR_85 = "US004396256_Example01P"  # a camera lens of six model glasses (lens-designs.com)
HYBRID = "49665"  # Edmund's 25 x 50 mm hybrid achromat: a moulded layer of model glass
WAVELENGTHS_UM = np.array([0.4861327, 0.5875618, 0.6562725, 0.92])


def hybrid_like_achromat() -> str:
    """ACT508-200-A with its flint given as a model glass of N-SF2's numbers and a dPgF."""
    text = thorlabs.load_lenses()["ACT508-200-A"].zmx_text
    return text.replace("GLAS N-SF2", "GLAS ___BLANK 1 0 1.64769 33.82 0.0045 0 0 0 0 0", 1)


def model_glasses_of(part_number: str, vendor: str) -> list[str]:
    entry = vendors.load_catalog().get(part_number, vendor)
    surfaces = prescription_from_zmx_text(entry.zmx_text, entry.per_surface_apertures)
    return [surface.material_after for surface in surfaces]


@pytest.mark.parametrize(
    "line, name",
    [
        ("  GLAS ___BLANK 1 0 1.5597 42.43 0 0 0 0 0 0", "MODEL nd=1.5597 Vd=42.43"),
        ("  GLAS ___BLANK 1 0 1.5597 42.43 -0.002 0 0", "MODEL nd=1.5597 Vd=42.43 dPgF=-0.002"),
        ("  GLAS ___BLANK 1 0 1,4866 84,5", "MODEL nd=1.4866 Vd=84.5"),  # decimal commas
        ("  GLAS N-BK7 0 0 1.5168 64.17", None),
    ],
)
def test_a_model_glass_line_is_named_by_its_numbers(line, name):
    assert model_glass_of_line(line) == name


@pytest.mark.parametrize("line", ["GLAS ___BLANK 1 0 1.5", "GLAS ___BLANK 1 0 1.0 40"])
def test_a_model_glass_line_that_is_no_glass_is_refused(line):
    with pytest.raises(ValueError):
        model_glass_of_line(line)


def test_the_model_glasses_of_a_lens_file_are_found_by_surface():
    # The object's water (SURF 0) is no part of the lens: ``immersion.object_medium`` reads it.
    text = "SURF 0\n  GLAS ___BLANK 1 0 1.333\nSURF 1\n  GLAS N-BK7\nSURF 2\n"
    text += "  GLAS ___BLANK 1 0 1.6 40 0\nSURF 3\n"

    assert model_glasses_in_zmx_text(text) == {2: "MODEL nd=1.6 Vd=40"}


def test_a_lens_of_a_model_glass_holds_it_and_is_supported():
    # Before #144, Optiland's nameless material made the flint "air".
    text = hybrid_like_achromat()
    surfaces = prescription_from_zmx_text(text)

    assert [surface.material_after for surface in surfaces] == [
        "N-BK7",
        "MODEL nd=1.64769 Vd=33.82 dPgF=0.0045",
        "air",
    ]
    assert unsupported_reason(text, 200.0, 25.4) is None


def test_the_bench_traces_a_catalogue_model_glass_with_zemax_s_formula():
    glasses = {name for name in model_glasses_of(NIKKOR_85, "Other") if model_glass_numbers(name)}
    bench = Bench(empty=True)
    bench.add_lens(NIKKOR_85, vendor="Other")
    optic_materials = [surface.material_post for surface in build_optic(bench.state()).surfaces]

    assert len(glasses) == 6
    for name in glasses:
        index_d, abbe_d = model_glass_numbers(name)
        zemax = model_glass_index(index_d, abbe_d, model_glass_offset(name), WAVELENGTHS_UM)
        np.testing.assert_allclose(
            refractive_index(name, WAVELENGTHS_UM * 1000.0), zemax, atol=1e-12
        )
        built = [m for m in optic_materials if getattr(m, "index_d", None) == index_d]
        assert built, name
        np.testing.assert_allclose(np.ravel(built[0].n(WAVELENGTHS_UM)), zemax, atol=1e-12)


@pytest.mark.parametrize("part_number, vendor", [(NIKKOR_85, "Other"), (HYBRID, "Edmund Optics")])
def test_a_catalogue_model_glass_has_the_stated_focal_length(part_number, vendor):
    bench = Bench(empty=True)
    bench.add_lens(part_number, vendor=vendor)
    bench.set_field_wavelengths([587.5618])

    stated = bench.catalog.get(part_number, vendor).focal_length

    assert bench.summary().effective_focal_length_mm == pytest.approx(stated, rel=0.005)


def test_the_hybrid_achromats_are_offered():
    catalog = vendors.load_catalog()
    hybrids = [f"4965{n}" for n in (6, 7, 8, 9)] + [f"4966{n}" for n in (0, 2, 3, 4, 5)]

    assert all(catalog.get(part, "Edmund Optics") is not None for part in hybrids)
    assert any(model_glass_numbers(name) for name in model_glasses_of(HYBRID, "Edmund Optics"))


@pytest.fixture(scope="module")
def nikkor_bench():
    bench = Bench(empty=True)
    bench.add_lens(NIKKOR_85, vendor="Other")
    bench.set_field_wavelengths([587.5618])
    bench.set_fields_fill_stop(True)
    bench.autofocus()
    return bench


def test_a_project_keeps_a_catalogue_model_glass(nikkor_bench, tmp_path):
    path = nikkor_bench.save_project(tmp_path / "nikkor.raycrafter")
    reopened = Bench.from_project(path)

    assert reopened.state().lenses[0].surfaces == nikkor_bench.state().lenses[0].surfaces
    assert reopened.summary().rms_spot_radius_um == pytest.approx(
        nikkor_bench.summary().rms_spot_radius_um, rel=1e-9
    )


def test_zmx_export_writes_a_catalogue_model_glass_as_zemax_s_and_reads_it_back(
    nikkor_bench, tmp_path
):
    path = nikkor_bench.save_zmx(tmp_path / "nikkor.zmx")
    written = model_glasses_in_zmx_text(path.read_text(encoding="utf-8", errors="replace"))
    reimported = Bench.from_zmx(path)
    glasses = {name for name in model_glasses_of(NIKKOR_85, "Other") if model_glass_numbers(name)}
    back = {
        surface.material_after
        for lens in reimported.state().lenses
        for surface in lens.surfaces
        if model_glass_numbers(surface.material_after)
    }

    assert set(written.values()) == glasses  # the file's own numbers, not a fit (#241)
    assert back == glasses
    assert reimported.summary().rms_spot_radius_um[0] == pytest.approx(
        nikkor_bench.summary().rms_spot_radius_um[0], rel=1e-6
    )


def test_a_model_glass_absorbs_nothing_and_says_so(nikkor_bench):
    # As for an imported file's model glass: its numbers say nothing about absorption.
    result = nikkor_bench.transmission()
    model_pieces = [piece for piece in result.pieces if model_glass_numbers(piece.glass)]

    assert len(model_pieces) == 7  # six glasses, one of them in two pieces
    assert all(piece.internal_transmission == 1.0 and not piece.has_data for piece in model_pieces)
    assert any(note.startswith("No absorption data for Custom (nd ") for note in result.notes)
