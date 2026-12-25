"""Inserting the lenses of a ZMX or Optiland JSON file into the open design (#479)."""

import numpy as np
import pytest
from optiland.fileio import save_optiland_file, save_zemax_file
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.physical_apertures import EllipticalAperture, RectangularAperture

from raycrafter.api import Bench
from raycrafter.core.model import OpticalModel

RADII = [(61.3, -44.1, -128.7), (80.2, np.inf)]  # a cemented doublet, then a plano-convex lens


def designed_optic(second_glass="N-SF5", **first_surface) -> Optic:
    """A lens group that is in no catalogue, as a designer might make it in Optiland."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    first = {"radius": 61.3, "thickness": 7, "material": "N-BK7", "is_stop": True}
    optic.surfaces.add(index=1, **{**first, **first_surface})
    optic.surfaces.add(index=2, radius=-44.1, thickness=2.5, material=second_glass)
    optic.surfaces.add(index=3, radius=-128.7, thickness=15)
    optic.surfaces.add(index=4, radius=80.2, thickness=5, material="N-BK7")
    optic.surfaces.add(index=5, radius=np.inf, thickness=50)
    optic.surfaces.add(index=6)
    optic.set_aperture("EPD", 15)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def write(optic: Optic, path):
    """Save the system in the format the file's suffix asks for."""
    save = save_optiland_file if path.suffix == ".json" else save_zemax_file
    save(optic, str(path))
    return path


@pytest.mark.parametrize("suffix", [".zmx", ".json"])
def test_the_lenses_go_in_as_one_assembly_named_after_the_file(tmp_path, suffix):
    path = write(designed_optic(), tmp_path / f"mine{suffix}")
    bench = Bench()
    fields = bench.fields

    doublet, singlet = bench.insert_from_file(path, front_z_mm=400.0)[0]

    assert [doublet.part_number, singlet.part_number] == ["mine lens 1", "mine lens 2"]
    assert doublet.assembly_name == singlet.assembly_name == "mine"
    assert doublet.front_z_mm == pytest.approx(400.0)
    assert doublet.thickness_mm == pytest.approx(9.5)
    assert doublet.gap_after_mm == pytest.approx(15.0)
    assert bench.fields == fields  # the file's fields are left behind


@pytest.mark.parametrize("suffix", [".zmx", ".json"])
def test_the_part_keeps_the_files_radii_and_glasses(tmp_path, suffix):
    path = write(designed_optic(), tmp_path / f"mine{suffix}")
    part, _notes = OpticalModel(empty=True).part_from_file(str(path))
    for lens, radii in zip(part.elements, RADII, strict=True):
        assert [surface.radius for surface in lens.surfaces] == pytest.approx(list(radii))
    assert [surface.material_after for surface in part.elements[0].surfaces] == [
        "N-BK7",
        "N-SF5",
        "air",
    ]


@pytest.mark.parametrize("suffix", [".zmx", ".json"])
def test_reading_a_glass_without_absorption_data_prints_nothing(tmp_path, suffix, capsys):
    """Optiland prints a warning when such a glass is traced, as the import does with the file's
    own system: on the MCP server's channel."""
    path = write(designed_optic(second_glass=("BF1", "lzos")), tmp_path / f"mine{suffix}")
    capsys.readouterr()  # Optiland's own reading and writing above

    part, _notes = OpticalModel(empty=True).part_from_file(str(path))

    assert part.elements[0].surfaces[1].material_after == "BF1"
    assert capsys.readouterr().out == ""


def test_a_json_file_with_glasses_named_with_and_without_a_catalogue_is_read(tmp_path):
    # Optiland's writer put only Hikari in the ZMX file's catalogues, so N-BK7 was not found.
    path = write(designed_optic(second_glass=("SF15", "hikari")), tmp_path / "mixed.json")
    part, _notes = OpticalModel(empty=True).part_from_file(str(path))
    assert [surface.material_after for surface in part.elements[0].surfaces] == [
        "N-BK7",
        "SF15",
        "air",
    ]


def test_the_files_stop_is_used_only_by_a_design_with_none(tmp_path):
    path = write(designed_optic(), tmp_path / "mine.zmx")
    bench = Bench(empty=True)
    first = bench.insert_from_file(path, front_z_mm=100.0)[0][0]
    second = bench.insert_from_file(path, front_z_mm=400.0)[0][0]
    assert first.is_stop and not second.is_stop


@pytest.mark.parametrize(
    "first_surface, reason",
    [
        ({"aperture": EllipticalAperture(4, 3)}, "EllipticalAperture"),
        ({"material": IdealMaterial(n=1.6)}, "n = 1.6000"),
        ({"dy": 2.0}, "Could not read"),
    ],
)
def test_what_a_json_file_would_lose_is_refused(tmp_path, first_surface, reason):
    path = write(designed_optic(**first_surface), tmp_path / "bad.json")
    bench = Bench()
    before = bench.elements
    with pytest.raises(ValueError, match=reason):
        bench.insert_from_file(path, front_z_mm=400.0)
    assert bench.elements == before


@pytest.mark.parametrize("suffix", [".zmx", ".json"])
def test_a_rectangular_aperture_is_read_at_its_size(tmp_path, suffix):
    # Optiland 0.6.3 wrote it as a circle (evaluation#218), so a JSON file with one was refused.
    optic = designed_optic()
    for surface in optic.surfaces.surfaces[1:4]:  # every face of the doublet
        surface.aperture = RectangularAperture(-4, 4, -3, 3)
    path = write(optic, tmp_path / f"mine{suffix}")

    part, notes = OpticalModel(empty=True).part_from_file(str(path))

    doublet, singlet = part.elements
    assert doublet.rectangle_mm == pytest.approx((8.0, 6.0))
    assert singlet.rectangle_mm is None
    assert not any("rectang" in note for note in notes)


def test_a_rectangle_off_the_axis_in_a_json_file_is_centred_with_a_note(tmp_path):
    path = write(designed_optic(aperture=RectangularAperture(-3, 5, -3, 3)), tmp_path / "off.json")
    part, notes = OpticalModel(empty=True).part_from_file(str(path))
    assert part.elements[0].rectangle_mm == pytest.approx((8.0, 6.0))
    assert any("centred off the axis on surface 1" in note for note in notes)
