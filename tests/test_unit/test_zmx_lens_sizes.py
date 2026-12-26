"""The two sizes of a lens in ZMX files (#145): the clear one as the aperture and semi-diameter, the
outside one as a mechanical semi-diameter (MEMA) marked as fixed, which stops no light."""

from __future__ import annotations

from dataclasses import replace

import pytest

from raycrafter.api import Bench
from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import BeamField, OpticalState, PlacedLens
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_import import load_zmx
from raycrafter.lenscatalog.catalog import LensCatalog
from tests.test_unit.test_lens_sizes import CATALOG, EDMUND, model_with, passes


def lens_faces(path) -> list[dict[str, list[str]]]:
    """The words after each keyword of every surface with a glass face, in the file's order."""
    blocks = path.read_text(encoding="utf-8").split("SURF ")[1:]
    surfaces = [
        {line.split()[0]: line.split()[1:] for line in block.splitlines()[1:] if line.split()}
        for block in blocks
    ]
    return [surface for surface in surfaces if "MEMA" in surface]


@pytest.mark.parametrize(("part_number", "clear_mm", "outside_mm"), [EDMUND])
def test_a_zmx_file_has_both_sizes_and_gives_the_same_lens_back(
    tmp_path, part_number, clear_mm, outside_mm
):
    model, lens = model_with(part_number)
    path = tmp_path / "lens.zmx"
    save_zmx(model.state, str(path))
    for face in lens_faces(path)[-2:]:
        assert float(face["CLAP"][1]) == float(face["DIAM"][0]) == pytest.approx(0.5 * clear_mm)
        assert float(face["MEMA"][0]) == pytest.approx(0.5 * outside_mm)
        assert face["MEMA"][1] == "1"  # fixed: Zemax would work out its own otherwise

    (found,) = load_zmx(str(path), CATALOG).state.lenses
    assert replace(found, z=lens.z, element_id=lens.element_id, is_stop=lens.is_stop) == lens
    # Without the catalogue the sizes come from the file alone.
    (found,) = load_zmx(str(path), LensCatalog([])).state.lenses
    assert found.surface_semi_apertures_mm() == pytest.approx([0.5 * clear_mm] * len(lens.surfaces))
    assert found.outside_diameter_mm == pytest.approx(outside_mm)


def test_each_lens_of_a_bench_has_its_own_outside_size_in_the_file(tmp_path):
    """With an aperture, a folding mirror and a rectangular lens among them, which all shift or
    replace surfaces."""
    bench = Bench(empty=True)
    bench.add_aperture(20.0, diameter_mm=8.0)
    bench.add_lens("32919", 50.0)
    bench.add_mirror(100.0)
    bench.add_lens("ACT508-200-A", 150.0)  # one size, as the next
    bench.add_lens("LJ1075L1", 200.0)
    bench.add_lens("354060-A", 240.0)
    bench.set_image_z(300.0)
    path = tmp_path / "bench.zmx"
    save_zmx(bench.state(), str(path))
    fixed = [float(face["MEMA"][0]) for face in lens_faces(path) if face["MEMA"][1] == "1"]
    faces = len(bench.state().lenses[0].surfaces)
    assert fixed == pytest.approx([12.5] * faces + [3.1625] * 2)

    opened = load_zmx(str(path), CATALOG).state
    assert [(lens.part_number, lens.outside_diameter_mm) for lens in opened.lenses] == [
        (lens.part_number, lens.outside_diameter_mm) for lens in bench.state().lenses
    ]


def test_a_lens_with_one_size_is_written_as_before(tmp_path):
    model, _lens = model_with("LA1509-A")
    path = tmp_path / "lens.zmx"
    save_zmx(model.state, str(path))
    for face in lens_faces(path)[-2:]:
        assert (float(face["MEMA"][0]), face["MEMA"][1]) == (12.7, "0")


def imported_with(tmp_path, mechanical_lines: list[str], radius_mm: float = 60.0) -> PlacedLens:
    """The lens read from a file whose two faces, clear over 20 mm, have these MEMA lines."""
    lens = PlacedLens(
        "own",
        [LensSurface(radius_mm, 5.0, "N-BK7"), LensSurface(-radius_mm, 0.0, "air")],
        semi_aperture=10.0,
        z=20.0,
    )
    beam = BeamField(diameter_mm=5.0, wavelength_nm=550.0)
    state = OpticalState(elements=[lens], image_z=80.0, fields=[beam])
    path = tmp_path / "own.zmx"
    save_zmx(state, str(path))
    text = path.read_text(encoding="utf-8")
    ours = '  MEMA 10.0 0 0 0 1 ""'
    assert text.count(ours) == 2
    for line in mechanical_lines:
        text = text.replace(ours, line, 1)
    path.write_text(text, encoding="utf-8")
    imported = load_zmx(str(path), LensCatalog([])).state
    # Whatever the file says of the glass, its light stops at the clear aperture.
    assert passes(imported, [9.9, 10.1]) == [True, False]
    return imported.lenses[0]


@pytest.mark.parametrize(
    ("mechanical_lines", "outside_mm"),
    [
        (['  MEMA 12.7 1 0 0 1 ""'] * 2, 25.4),
        (
            ['  MEMA 12.7 0 0 0 1 ""', '  MEMA 12.7 1 0 0 1 ""'],
            25.4,
        ),  # as LB1607-A in a user's file
        (['  MEMA 12.7 0 0 0 1 ""'] * 2, None),  # Zemax's own
        (['  MEMA 8 1 0 0 1 ""'] * 2, None),  # smaller than what is clear
    ],
)
def test_only_a_mechanical_size_marked_as_fixed_is_the_glass(
    tmp_path, mechanical_lines, outside_mm
):
    assert imported_with(tmp_path, mechanical_lines).outside_diameter_mm == outside_mm


def test_a_mechanical_size_the_faces_do_not_reach_is_left_out(tmp_path):
    """Faces of radius 25 mm, 5 mm apart, meet 10.9 mm from the axis."""
    lens = imported_with(tmp_path, ['  MEMA 12.7 1 0 0 1 ""'] * 2, radius_mm=25.0)
    assert lens.outside_diameter_mm is None
