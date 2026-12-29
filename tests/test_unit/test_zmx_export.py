"""What an exported ZMX file says to Zemax, line by line."""

import dataclasses
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.core import OpticalModel, fold_mirrors, gaps, scanners, zmx_export
from raycrafter.core.analysis import trace_spot
from raycrafter.core.examples import EXAMPLES, basic_microscope, galilean_telescope, scan_relay
from raycrafter.core.fields import pivoted
from raycrafter.core.materials import AIR, WATER
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    launch_rays,
    trace_rays,
)
from raycrafter.core.state import BeamField, MirrorScan, PlacedAperture, PlacedMirror
from raycrafter.core.stop import stop_radius_mm
from raycrafter.core.zmx_errors import read_zmx_text
from raycrafter.core.zmx_export import (
    file_pivot_z_mm,
    glass_catalogues,
    save_zmx,
    set_afocal_image_space,
    set_glass_catalogues,
    source_plane_stop_gap_mm,
    source_plane_surface_gap_mm,
    virtual_stop_pivot_z,
)
from raycrafter.core.zmx_import import _read_optic, load_zmx
from raycrafter.core.zmx_import_surfaces import SOURCE_PLANE_MARKER
from raycrafter.core.zmx_left_out import left_out_of_zmx
from raycrafter.core.zmx_virtual_stop import take_out_virtual_stop
from raycrafter.lenscatalog import vendors
from tests.act508 import act508_model


def surface_blocks(state, tmp_path) -> list[list[str]]:
    """The exported file's surfaces (object first), each as its lines without indentation."""
    path = tmp_path / "design.zmx"
    save_zmx(state, str(path))
    blocks = path.read_text(encoding="ascii").split("\nSURF ")[1:]
    return [[line.strip() for line in block.split("\n")[1:]] for block in blocks]


def values(block: list[str], operand: str) -> list[str] | None:
    """The values on a surface's line starting with ``operand``; None if it has no such line."""
    found = [line.split()[1:] for line in block if line.split()[:1] == [operand]]
    assert len(found) <= 1
    return found[0] if found else None


@pytest.mark.parametrize("make_example", EXAMPLES.values(), ids=EXAMPLES.keys())
def test_every_surface_with_an_aperture_has_a_fixed_semi_diameter(make_example, tmp_path):
    state = make_example()
    # The glass of an Edmund lens is wider than its clear aperture (#145): (clear, outside) radii
    two_sizes = [
        (lens.semi_aperture, lens.outside_semi_diameter_mm)
        for lens in state.lenses
        if lens.has_outside_size
        for _surface in lens.surfaces
    ]
    blocks = surface_blocks(state, tmp_path)

    with_aperture = [block for block in blocks if values(block, "CLAP")]
    assert with_aperture
    for block in with_aperture:
        radius_mm = float(values(block, "CLAP")[1])
        # An off-axis parabola's aperture is decentred (OBDC) to where the light meets it: the
        # semi-diameter about the parent's vertex reaches its far edge (#367's example).
        decentre = values(block, "OBDC")
        if decentre:
            radius_mm += math.hypot(float(decentre[0]), float(decentre[1]))
        semi_diameter, mechanical = values(block, "DIAM"), values(block, "MEMA")
        assert float(semi_diameter[0]) == pytest.approx(radius_mm, rel=1e-12)
        assert semi_diameter[1:] == ["1", "0", "0", "1", '""']
        if mechanical[1] == "1":  # the outside size of a lens, one of its faces each
            assert (radius_mm, float(mechanical[0])) == pytest.approx(two_sizes.pop(0), rel=1e-12)
        else:
            assert float(mechanical[0]) == pytest.approx(radius_mm, rel=1e-12)
        assert mechanical[2:] == ["0", "0", "1", '""']
    assert not two_sizes  # every face of every such lens has it
    # The object and image surfaces are sized by Zemax.
    assert values(blocks[0], "DIAM") is None
    assert values(blocks[-1], "DIAM") is None


def test_semi_diameters_are_those_of_the_lenses(tmp_path):
    state = galilean_telescope()  # a 2 inch objective, a 1 inch eyepiece and a 40 mm eye

    blocks = surface_blocks(state, tmp_path)

    radii_mm = [float(values(block, "DIAM")[0]) for block in blocks[1:-1]]
    assert radii_mm == [25.4, 25.4, 25.4, 12.7, 12.7, 20.0]


def test_a_filled_stop_has_its_radius_as_semi_diameter(tmp_path):
    model = OpticalModel()
    model.add_lens("AC254-100-A")
    model.add_aperture(diameter_mm=6.0)
    model.set_stop(len(model.state.elements) - 1)
    model.set_fields_fill_stop(True)

    blocks = surface_blocks(model.state, tmp_path)

    stop = next(block for block in blocks if "STOP" in block)
    assert float(values(stop, "DIAM")[0]) == 3.0  # not 6, the diameter Optiland writes
    assert values(stop, "DIAM")[1] == "1"

    # Reading it back, the stop is as wide as it was.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # as load_zmx does: ambiguous glass names
        assert _read_optic(read_zmx_text(tmp_path / "design.zmx")).aperture.value == 6.0


def test_ideal_lenses_ask_for_the_perfect_opd_mode(tmp_path):
    blocks = surface_blocks(basic_microscope(), tmp_path)

    ideal = [block for block in blocks if "TYPE PARAXIAL" in block]
    assert len(ideal) == 2
    # Optiland writes it from 0.7.0: once, as 1.
    assert all(
        [float(line.split()[2]) for line in block if line.startswith("PARM 2 ")] == [1.0]
        for block in ideal
    )
    assert not any("PARM 2 1" in block for block in blocks if block not in ideal)


def test_glass_catalogues_are_those_of_the_vendor_files(tmp_path):
    state = scan_relay()  # AC254-100-A twice, then ACT508-250-A, then an aperture

    assert glass_catalogues(state) == ["SCHOTT", "INFRARED", "MISC"]
    assert glass_catalogues(galilean_telescope())[:3] == ["SCHOTT", "OHARA", "INFRARED"]

    path = tmp_path / "design.zmx"
    save_zmx(state, str(path))
    header = path.read_text(encoding="ascii").split("\nSURF ")[0].split("\n")
    assert [line for line in header if line.startswith("GCAT")] == ["GCAT SCHOTT INFRARED MISC"]


def test_an_imported_designs_glasses_are_named_with_their_catalogues(tmp_path):
    """Lenses imported from a file (no vendor) use glasses such as Sumita's LASFN8: the export
    names the catalogue each is found in, so the file reads back (and Zemax finds them)."""
    path = Path(__file__).parent.parent / "data" / "zemax" / "US08964096-2_patent_lens.zmx"
    model = OpticalModel()
    loaded = load_zmx(str(path), model.catalog)
    assert "SUMITA" in glass_catalogues(loaded.state)
    exported = tmp_path / "exported.zmx"
    model.state = loaded.state
    model.save_zmx(str(exported))
    load_zmx(str(exported), model.catalog)  # raised: LASFN8 in none of the catalogues


def test_a_bench_without_catalogue_lenses_names_the_default_catalogue():
    assert glass_catalogues(basic_microscope()) == ["SCHOTT"]


def test_the_stop_goes_to_a_source_plane_in_front_of_the_first_lens(tmp_path):
    state = scan_relay()  # the scanner is the source plane, in front of the scan lens
    gap_mm = state.first_surface_z() - state.source_z

    blocks = surface_blocks(state, tmp_path)

    assert [number for number, block in enumerate(blocks) if "STOP" in block] == [1]
    assert float(values(blocks[1], "DISZ")[0]) == pytest.approx(gap_mm)
    assert values(blocks[1], "GLAS") is None and values(blocks[1], "DIAM") is None
    # The object, the new stop, the three lenses' surfaces and the image.
    lens_surfaces = sum(element.surface_count for element in state.elements)
    assert len(blocks) == 3 + lens_surfaces


def test_the_beams_of_the_exported_scan_relay_are_raycrafters(tmp_path):
    state = scan_relay()
    path = tmp_path / "relay.zmx"
    save_zmx(state, str(path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(path))
    pupil_y = np.array([-1.0, 0.0, 1.0])
    largest_angle_deg = max(field.angle_deg for field in state.fields)

    for field in state.fields:
        system = build_optic(state)
        rays = launch_rays(state, field, system, np.zeros(3), pupil_y)
        trace_rays(system, rays)
        for py, ours_mm in zip(pupil_y, system.surfaces.y[-1]):
            optic.trace_generic(
                0.0, field.angle_deg / largest_angle_deg, 0.0, py, field.wavelength_um
            )
            # The file's glasses are loaded by name by Optiland, which gets SF5 slightly
            # wrong, hence the tolerance.
            assert float(optic.surfaces.y[-1][0]) == pytest.approx(float(ours_mm), abs=0.01)


# A diverging beam is a real object, which loads back as an object point (#65).
@pytest.mark.parametrize("vergence_dioptres", [0.0, 2.0])
def test_a_beam_with_its_source_plane_in_front_loads_back(vergence_dioptres, tmp_path):
    model = act508_model()
    model.state.source_z = model.state.first_surface_z() - 40.0
    beam = model.state.fields[0]
    beam.vergence_dioptres = vergence_dioptres
    path = tmp_path / "design.zmx"

    save_zmx(model.state, str(path))
    loaded = OpticalModel(empty=True)
    loaded.load_zmx(str(path))

    state = loaded.state
    assert state.first_surface_z() - state.source_z == pytest.approx(40.0)
    assert state.fields[0].diameter_mm == pytest.approx(beam.diameter_mm)
    assert state.fields[0].vergence_dioptres == pytest.approx(vergence_dioptres)


def test_the_stop_stays_on_the_bench_with_the_source_plane_at_the_first_lens():
    assert source_plane_stop_gap_mm(galilean_telescope()) is None


def test_the_stop_stays_where_the_fields_fill_it():
    model = act508_model()
    model.state.source_z = model.state.first_surface_z() - 40.0
    model.set_stop(0)
    model.set_fields_fill_stop(True)

    assert source_plane_stop_gap_mm(model.state) is None


# A converging beam: its virtual object comes 40 mm nearer to surface 1, the new surface.
@pytest.mark.parametrize("vergence_dioptres", [0.0, 2.0])
def test_a_source_plane_in_front_of_a_filled_stop_behind_the_lens_loads_back_there(
    vergence_dioptres, tmp_path
):
    """#548: the stop stays behind the lens, and a flat surface marked as the source plane is put
    in front of it. The source plane was read back at the lens, which lost what was in front."""
    model = act508_model()
    model.state.source_z = model.state.first_surface_z() - 40.0
    model.state.fields[0].vergence_dioptres = vergence_dioptres
    model.add_aperture(20.0)
    model.set_stop(1)
    model.set_fields_fill_stop(True)

    blocks = surface_blocks(model.state, tmp_path)
    loaded = OpticalModel(empty=True)
    loaded.load_zmx(str(tmp_path / "design.zmx"))

    lens_surfaces = model.state.elements[0].surface_count
    assert [number for number, block in enumerate(blocks) if "STOP" in block] == [2 + lens_surfaces]
    assert SOURCE_PLANE_MARKER in " ".join(values(blocks[1], "COMM"))
    assert float(values(blocks[1], "DISZ")[0]) == pytest.approx(40.0)
    state = loaded.state
    assert state.fields_fill_stop
    assert state.first_surface_z() - state.source_z == pytest.approx(40.0)
    assert state.fields[0].vergence_dioptres == pytest.approx(vergence_dioptres)


def test_a_filled_stop_on_the_front_of_the_lens_gets_no_source_plane_surface():
    """The importer keeps the source plane at that front, where the beams fill the stop (#556)."""
    model = act508_model()
    model.state.source_z = model.state.first_surface_z() - 40.0
    model.set_stop(0)
    model.set_fields_fill_stop(True)

    assert source_plane_surface_gap_mm(model.state) is None


def image_rays_y_mm(state) -> np.ndarray:
    """The image height (mm) of the bottom, chief and top ray of each field, field by field."""
    optic = build_optic(state)
    pupil = np.array([-1.0, 0.0, 1.0])
    heights = [
        np.asarray(trace_rays(optic, launch_rays(state, light, optic, 0.0 * pupil, pupil)).y)
        for light in state.fields
    ]
    return np.concatenate(heights)


def optiland_image_rays_y_mm(path) -> np.ndarray:
    """As ``image_rays_y_mm``, from Optiland's own reading and trace of the file (real aiming),
    for fields along y."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(path))
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)
    max_field = float(optic.fields.max_field) or 1.0
    heights = []
    for field in optic.fields.fields:
        for pupil_y in (-1.0, 0.0, 1.0):
            optic.trace_generic(0.0, float(field.y) / max_field, 0.0, pupil_y, wavelength_um)
            heights.append(float(np.asarray(optic.surfaces.y)[-1][0]))
    return np.array(heights)


def beams_filling_a_stop_in_front(medium: str | None) -> OpticalModel:
    """Beams at 0 and 2 degrees filling an 8 mm aperture stop 10 mm in front of an AC254-100-A,
    from a source plane 10 mm in front of the stop, in ``medium`` up to the stop."""
    model = OpticalModel(empty=True)
    beam = dataclasses.replace(model.state.fields[0], diameter_mm=5.0, angle_deg=0.0)
    model.state.fields = [beam, dataclasses.replace(beam, angle_deg=2.0)]
    model.add_aperture(8.0)
    model.add_lens("AC254-100-A")
    model.state.source_z = model.state.elements[0].z - 10.0
    if medium is not None:
        model.set_gap_medium(-1, medium)
    model.set_stop(0)
    model.set_fields_fill_stop(True)
    model.set_image_z(model.state.elements[-1].back_z + 95.0)
    return model


@pytest.mark.parametrize("medium", [None, "water", "N-BK7"])
def test_a_source_plane_in_front_of_a_filled_stop_in_front_of_the_lens_loads_back_there(
    medium, tmp_path
):
    """#555: the import put the source plane at the stop, left the stop out and, with the source
    in water, put the beams in air: the 2 degree beam imaged 1.15 mm off. The source plane now
    gets its marked surface here too, and the stop comes back as the aperture the beams fill."""
    model = beams_filling_a_stop_in_front(medium)
    path = tmp_path / "design.zmx"
    save_zmx(model.state, str(path))
    loaded = OpticalModel(empty=True)
    loaded.load_zmx(str(path))
    back = loaded.state

    assert SOURCE_PLANE_MARKER in path.read_text()
    assert back.source_medium == model.state.source_medium
    stop, lens = back.elements
    assert isinstance(stop, PlacedAperture) and stop.is_stop and back.fields_fill_stop
    assert stop.diameter_mm == pytest.approx(8.0)
    assert stop.medium_after == "air"
    assert stop.z - back.source_z == pytest.approx(10.0)
    assert lens.z - stop.z == pytest.approx(10.0)
    assert image_rays_y_mm(back) == pytest.approx(image_rays_y_mm(model.state), abs=1e-9)
    if medium != "water":  # water is written as a model glass, whose index differs by 1e-5
        expected = optiland_image_rays_y_mm(path)
        assert image_rays_y_mm(model.state) == pytest.approx(expected, abs=1e-6)


def test_a_stop_in_a_medium_in_front_of_the_lens_holds_it(tmp_path):
    """#555: water from the source plane to the lens, through the stop: the stop holds it."""
    model = beams_filling_a_stop_in_front("water")
    model.set_gap_medium(0, "water")
    path = tmp_path / "design.zmx"
    save_zmx(model.state, str(path))
    loaded = OpticalModel(empty=True)
    loaded.load_zmx(str(path))
    back = loaded.state

    assert back.elements[0].is_stop and back.elements[0].medium_after == model.state.source_medium
    assert image_rays_y_mm(back) == pytest.approx(image_rays_y_mm(model.state), abs=1e-9)


@pytest.mark.parametrize("mirror_behind_lens_mm", [30.0, 3.0])
def test_a_marked_source_plane_keeps_the_mirrors_behind_the_lens_in_place(
    mirror_behind_lens_mm, tmp_path
):
    """#555 with a fold behind the lens: the marked source-plane surface, never with #553's
    stop surface in one file, is placed in front of the stop, and the fold where it was."""
    model = beams_filling_a_stop_in_front("water")
    lens = model.state.elements[-1]
    model.insert_element(fold_mirrors.make_mirror(lens.back_z + mirror_behind_lens_mm))
    model.set_image_z(model.state.elements[-1].z + 65.0)
    assert source_plane_stop_gap_mm(model.state) is None  # no stop surface of #553
    path = tmp_path / "folded.zmx"
    save_zmx(model.state, str(path))
    blocks = [
        [line.strip() for line in block.split("\n")[1:]]
        for block in path.read_text(encoding="ascii").split("\nSURF ")[1:]
    ]
    loaded = OpticalModel(empty=True)
    loaded.load_zmx(str(path))
    back = loaded.state

    assert SOURCE_PLANE_MARKER in " ".join(values(blocks[1], "COMM"))
    assert [number for number, block in enumerate(blocks) if "STOP" in block] == [2]

    def layout(state) -> list[tuple[str, float]]:
        """Each element, and the image, by its distance from the source plane."""
        placed = [(type(each).__name__, each.z - state.source_z) for each in state.elements]
        return [*placed, ("image", state.image_z - state.source_z)]

    expected, got = layout(model.state), layout(back)
    assert [name for name, _ in got] == [name for name, _ in expected]
    assert [z for _, z in got] == pytest.approx([z for _, z in expected], abs=1e-9)
    assert back.source_medium == model.state.source_medium and back.elements[0].is_stop
    assert image_rays_y_mm(back) == pytest.approx(image_rays_y_mm(model.state), abs=1e-9)


def test_a_stop_touching_the_lens_behind_the_source_plane_loads_back(tmp_path):
    """#555: the stop against the lens's front, which a file's stop in front may not touch
    (#547), is RayCrafter's own here: it comes back as the stop (it was left out, 6 um off)."""
    model = beams_filling_a_stop_in_front("water")
    stop, lens = model.state.elements
    stop.z = lens.z - gaps.touching_gap_mm(stop, lens)
    model.state.source_z = stop.z - 10.0
    path = tmp_path / "design.zmx"
    save_zmx(model.state, str(path))
    loaded = OpticalModel(empty=True)
    loaded.load_zmx(str(path))
    back = loaded.state

    assert back.elements[0].is_stop and back.fields_fill_stop
    assert image_rays_y_mm(back) == pytest.approx(image_rays_y_mm(model.state), abs=1e-9)


# A converging beam's rays were 36 um off, a collimated one's 2 um (#556).
@pytest.mark.parametrize("vergence_dioptres", [0.0, 2.0])
def test_beams_filling_a_stop_on_the_curved_front_of_the_lens_load_back_filling_it(
    vergence_dioptres, tmp_path
):
    """#556: the file floats the stop on the lens's curved front and aims real rays, which Zemax
    and Optiland aim at the face itself. The import left it unfilled, the rays aimed at the plane
    of the face's vertex."""
    model = act508_model()
    beam = dataclasses.replace(model.state.fields[0], vergence_dioptres=vergence_dioptres)
    model.state.fields = [beam, dataclasses.replace(beam, angle_deg=3.0)]
    model.state.source_z = model.state.first_surface_z() - 40.0
    model.set_stop(0)
    model.set_fields_fill_stop(True)
    path = tmp_path / "design.zmx"
    save_zmx(model.state, str(path))
    loaded = OpticalModel(empty=True)
    notes = loaded.load_zmx(str(path))
    back = loaded.state

    assert back.fields_fill_stop and back.elements[0].is_stop
    assert any("real ray aiming is reproduced" in note for note in notes)
    assert image_rays_y_mm(back) == pytest.approx(image_rays_y_mm(model.state), abs=1e-9)
    # The fields fill the rim to stop.STOP_FILL_FRACTION (1 - 1e-7): 1.2e-6 mm at the image.
    expected = optiland_image_rays_y_mm(path)
    assert image_rays_y_mm(back) == pytest.approx(expected, abs=1e-5)


def beams_filling_part_of_a_stop(where: str) -> OpticalModel:
    """Beams that fill 0.4 of the stop: the ACT508-200-A's front, an aperture behind it, or an
    aperture in front of an AC254-100-A."""
    if where == "aperture in front":
        model = beams_filling_a_stop_in_front(None)
    else:
        model = act508_model()
        beam = model.state.fields[0]
        model.state.fields = [beam, dataclasses.replace(beam, angle_deg=2.0)]
        model.state.source_z = model.state.first_surface_z() - 40.0
        if where == "aperture behind":
            model.add_aperture(20.0)
            model.set_stop(1)
        else:
            model.set_stop(0)
        model.set_fields_fill_stop(True)
    model.set_stop_fill_fraction(0.4)
    return model


@pytest.mark.parametrize("where", ["lens front", "aperture behind", "aperture in front"])
def test_beams_filling_part_of_the_stop_load_back_filling_the_same_part(where, tmp_path):
    """#557: Zemax's floating stop fills the stop surface's semi-diameter (DIAM), whatever its
    clear aperture (CLAP). The file now has the part the beams fill as the stop's DIAM, its CLAP
    still the rim. It was the whole rim, and the import filled all of it: 2.5 times the pupil."""
    model = beams_filling_part_of_a_stop(where)
    stop_element = next(element for element in model.state.elements if element.is_stop)
    rim_mm = stop_radius_mm(stop_element)
    path = tmp_path / "design.zmx"
    save_zmx(model.state, str(path))
    blocks = path.read_text(encoding="ascii").split("\nSURF ")[1:]
    (stop,) = [
        [line.strip() for line in block.split("\n")[1:]] for block in blocks if "  STOP" in block
    ]
    assert float(values(stop, "DIAM")[0]) == pytest.approx(0.4 * rim_mm, rel=1e-12)
    assert float(values(stop, "CLAP")[1]) == pytest.approx(rim_mm, rel=1e-12)
    assert "fill only part of the stop" not in " ".join(left_out_of_zmx(model.state))

    loaded = OpticalModel(empty=True)
    loaded.load_zmx(str(path))
    back = loaded.state

    assert back.fields_fill_stop
    assert back.stop_fill_fraction == pytest.approx(0.4, rel=1e-9)
    back_stop = next(element for element in back.elements if element.is_stop)
    assert stop_radius_mm(back_stop) == pytest.approx(rim_mm, rel=1e-9)
    assert image_rays_y_mm(back) == pytest.approx(image_rays_y_mm(model.state), abs=1e-6)


def test_a_rectangular_aperture_beside_a_partly_filled_stop_loads_back_as_both(tmp_path):
    """#23: the rectangle (SQAP) comes back as it was, and the stop with the part the beams fill
    (#557). The same rays get through: the rectangle cuts the beams, more in y than in x."""
    model = beams_filling_part_of_a_stop("aperture behind")
    model.add_aperture(rectangle_mm=(6.0, 3.0))
    model.set_image_z(model.state.elements[-1].z + 150.0)
    path = tmp_path / "design.zmx"
    save_zmx(model.state, str(path))
    text = path.read_text(encoding="ascii")
    assert text.count("  SQAP 3.0 1.5 0") == 1

    loaded = OpticalModel(empty=True)
    loaded.load_zmx(str(path))
    _lens, stop, slit = loaded.state.elements
    assert stop.is_stop and stop.diameter_mm == pytest.approx(20.0)
    assert loaded.state.stop_fill_fraction == pytest.approx(0.4, rel=1e-9)
    assert slit.rectangle_mm == pytest.approx((6.0, 3.0)) and slit.diameter_mm is None
    assert slit.z - stop.z == pytest.approx(model.state.elements[2].z - model.state.elements[1].z)
    uncut = dataclasses.replace(model.state, elements=model.state.elements[:2])
    for before, after in zip(model.state.fields, loaded.state.fields, strict=True):
        spot, spot_after = trace_spot(model.state, before), trace_spot(loaded.state, after)
        assert 0 < spot.pattern_rays_through < trace_spot(uncut, before).pattern_rays_through
        assert spot_after.pattern_rays_through == spot.pattern_rays_through


@pytest.mark.parametrize("source_on_it", [False, True])
def test_a_rectangular_aperture_with_no_lens_survives_save_and_load(tmp_path, source_on_it):
    """#23: with the source plane on it, its surface is the file's STOP, though the bench has
    none: it is read back as the aperture it was."""
    model = OpticalModel(empty=True)
    model.add_aperture(rectangle_mm=(12.0, 6.0))
    model.set_image_z(model.state.elements[0].z + 100.0)
    if source_on_it:
        model.state.source_z = model.state.elements[0].z
    path = tmp_path / "design.zmx"
    save_zmx(model.state, str(path))
    loaded = OpticalModel(empty=True)
    loaded.load_zmx(str(path))
    (slit,) = loaded.state.elements
    assert slit.rectangle_mm == pytest.approx((12.0, 6.0)) and not slit.is_stop
    assert loaded.state.image_z - slit.z == pytest.approx(100.0)


def test_a_finite_object_gets_no_stop_at_the_source_plane():
    assert source_plane_stop_gap_mm(basic_microscope()) is None


def test_a_source_plane_on_an_aperture_in_front_of_the_lens_gets_the_stop(tmp_path):
    """#549: the stop stayed on the lens behind the aperture, so the file's beams pivoted at the
    lens, which the import took as the source plane: a 5 degree beam imaged 0.007 mm off."""
    model = OpticalModel(empty=True)
    model.state.fields[0] = dataclasses.replace(
        model.state.fields[0], diameter_mm=5.0, angle_deg=5.0
    )
    model.add_aperture(diameter_mm=8.0)
    model.add_lens("AC254-100-A")
    model.set_image_z(model.state.elements[-1].back_z + 95.0)
    model.state.source_z = model.state.elements[0].z  # on the aperture
    assert source_plane_stop_gap_mm(model.state) == 0.0
    path = tmp_path / "design.zmx"
    save_zmx(model.state, str(path))
    read_back_model = OpticalModel()
    read_back_model.load_zmx(str(path))
    read_back = read_back_model.state

    lens_z = read_back.first_lens_z()
    assert lens_z - read_back.source_z == pytest.approx(10.0)
    assert chief_ray_image_height_mm(read_back) == pytest.approx(
        chief_ray_image_height_mm(model.state), abs=1e-6
    )


def chief_ray_image_height_mm(state) -> float:
    """Where the selected field's chief ray meets the image (y, mm), as the bench traces it."""
    optic = build_optic(state)
    launched, unaimable = launch_fields_reporting(
        state, [state.selected_field], optic, np.zeros(1), np.zeros(1)
    )
    assert not unaimable
    return float(trace_rays(optic, join_rays(launched)).y[0])


@pytest.mark.parametrize("medium", [AIR, WATER])
def test_a_source_plane_behind_an_aperture_gets_the_stop_behind_it(medium, tmp_path):
    """#553: the stop stayed on the lens, 5 mm behind the source plane, so the file's beams
    pivoted there: a 5 degree beam imaged 0.0037 mm off in air, 0.233 mm with water between the
    aperture and the source plane."""
    model = OpticalModel(empty=True)
    model.state.fields[0] = dataclasses.replace(
        model.state.fields[0], diameter_mm=5.0, angle_deg=5.0, wavelength_nm=550.0
    )
    model.add_aperture(diameter_mm=8.0)
    model.add_lens("AC254-100-A")
    model.set_gap_medium(0, medium)
    model.set_image_z(model.state.elements[-1].back_z + 95.0)
    model.state.source_z = model.state.elements[0].z + 5.0  # 5 mm behind the aperture
    assert source_plane_stop_gap_mm(model.state) == pytest.approx(-5.0)
    path = tmp_path / "design.zmx"
    save_zmx(model.state, str(path))

    blocks = surface_blocks(model.state, tmp_path)
    assert "STOP" in blocks[2]  # behind the aperture, surface 1
    assert values(blocks[1], "DISZ") == ["5.0"] and float(values(blocks[2], "DISZ")[0]) == 5.0
    read_back_model = OpticalModel()
    read_back_model.load_zmx(str(path))
    bench_mm = chief_ray_image_height_mm(model.state)
    assert chief_ray_image_height_mm(read_back_model.state) == pytest.approx(bench_mm, abs=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(path))
    optic.trace_generic(0.0, 1.0, 0.0, 0.0, 0.55)
    # Water is written as a model glass from its n_d and V_d, which Optiland's index at 550 nm
    # follows to about 1e-5: 7e-5 mm at the image, as with the source plane on the aperture.
    tolerance_mm = 1e-6 if medium == AIR else 2e-4
    assert float(np.asarray(optic.surfaces.y)[-1][0]) == pytest.approx(bench_mm, abs=tolerance_mm)


@pytest.mark.parametrize(
    ("mirror_behind_lens_mm", "scanning"), [(30.0, False), (3.0, False), (30.0, True)]
)
def test_a_stop_behind_an_aperture_keeps_the_mirrors_behind_the_lens_in_place(
    mirror_behind_lens_mm, scanning, tmp_path
):
    """#553 review: the folds took the stop behind the aperture for a surface in front of it,
    so every surface after it was placed 5 mm short: a fold 30 mm behind the lens came back
    25 mm behind it, and one 3 mm behind it could not be saved ("inside the glass")."""
    model = OpticalModel(empty=True)
    model.state.fields[0] = dataclasses.replace(
        model.state.fields[0], diameter_mm=5.0, angle_deg=5.0, wavelength_nm=550.0
    )
    model.add_aperture(diameter_mm=8.0)
    lens = model.add_lens("AC254-100-A")
    model.insert_element(fold_mirrors.make_mirror(lens.back_z + mirror_behind_lens_mm))
    model.set_image_z(model.state.elements[-1].z + 65.0)
    model.state.source_z = model.state.elements[0].z + 5.0  # 5 mm behind the aperture
    if scanning:
        scanners.set_scan(model.state, 2, MirrorScan(6.0, 3, 0.0))
    assert source_plane_stop_gap_mm(model.state) == pytest.approx(-5.0)
    path = tmp_path / "folded.zmx"
    save_zmx(model.state, str(path))

    read_back = OpticalModel()
    read_back.load_zmx(str(path))

    def layout(state) -> list[tuple[str, float]]:
        """Each lens and mirror, and the image, by its distance from the source plane."""
        placed = [
            (type(element).__name__, element.z - state.source_z)
            for element in state.elements
            if not isinstance(element, PlacedAperture)
        ]
        return [*placed, ("image", state.image_z - state.source_z)]

    expected, got = layout(model.state), layout(read_back.state)
    assert [name for name, _ in got] == [name for name, _ in expected]
    assert [z for _, z in got] == pytest.approx([z for _, z in expected], abs=1e-9)
    (mirror,) = [each for each in read_back.state.elements if isinstance(each, PlacedMirror)]
    assert (mirror.scan is not None) == scanning
    bench_mm = chief_ray_image_height_mm(model.state)
    assert chief_ray_image_height_mm(read_back.state) == pytest.approx(bench_mm, abs=1e-6)


def diverging_beam_behind_an_aperture(
    vergence_dioptres: float, aperture_mm: float = 8.0, mirror_behind_lens_mm: float | None = None
) -> OpticalModel:
    """#561's bench: an aperture, the source plane 5 mm behind it and an AC254-100-A 5 mm
    behind that, with a 5 degree beam from a point source between the aperture and the source
    plane (-250 D: 4 mm in front of the source plane); a fold mirror behind the lens if asked."""
    model = OpticalModel(empty=True)
    model.state.fields[0] = dataclasses.replace(
        model.state.fields[0],
        diameter_mm=5.0,
        angle_deg=5.0,
        wavelength_nm=550.0,
        vergence_dioptres=vergence_dioptres,
    )
    model.add_aperture(diameter_mm=aperture_mm)
    lens = model.add_lens("AC254-100-A")
    if mirror_behind_lens_mm is not None:
        model.insert_element(fold_mirrors.make_mirror(lens.back_z + mirror_behind_lens_mm))
        model.set_image_z(model.state.elements[-1].z + 65.0)
    else:
        model.set_image_z(lens.back_z + 95.0)
    model.state.source_z = model.state.elements[0].z + 5.0  # 5 mm behind the aperture
    return model


def bench_image_rays(state, pupil_y) -> tuple[np.ndarray, np.ndarray]:
    """The selected field's rays at the image (y, mm, and intensity), from pupil points on y,
    as the bench traces them."""
    optic = build_optic(state)
    pupil_y = np.asarray(pupil_y, dtype=float)
    launched, unaimable = launch_fields_reporting(
        state, [state.selected_field], optic, np.zeros_like(pupil_y), pupil_y
    )
    assert not unaimable
    rays = trace_rays(optic, join_rays(launched))
    return np.asarray(rays.y, dtype=float), np.asarray(rays.i, dtype=float)


@pytest.mark.parametrize(
    ("vergence_dioptres", "aperture_mm"), [(-250.0, 8.0), (-250.0, 0.5), (-1000.0, 8.0)]
)
def test_a_point_source_behind_an_aperture_in_front_of_the_source_plane_keeps_the_stop_there(
    vergence_dioptres, aperture_mm, tmp_path
):
    """#561: the stop stayed on the lens for a point source behind the aperture, so the file's
    beams pivoted there: the chief ray landed 3.5 um off at the image, a marginal ray 0.39 mm.
    The object is now behind surface 1 (a virtual object), and the aperture still cuts the rays
    the bench cuts (a 0.5 mm aperture stops the chief ray and the upper ones)."""
    model = diverging_beam_behind_an_aperture(vergence_dioptres, aperture_mm)
    assert source_plane_stop_gap_mm(model.state) == pytest.approx(-5.0)
    path = tmp_path / "design.zmx"
    save_zmx(model.state, str(path))

    blocks = surface_blocks(model.state, tmp_path)
    assert "STOP" in blocks[2]  # behind the aperture, surface 1
    point_source_to_aperture_mm = 1000.0 / -vergence_dioptres - 5.0
    assert float(values(blocks[0], "DISZ")[0]) == pytest.approx(point_source_to_aperture_mm)
    pupil_y = [0.0, 1.0, -1.0, 0.5, -0.5]
    bench_y_mm, bench_intensity = bench_image_rays(model.state, pupil_y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(path))
    for pupil, expected_y_mm, expected_intensity in zip(
        pupil_y, bench_y_mm, bench_intensity, strict=True
    ):
        optic.trace_generic(0.0, 1.0, 0.0, pupil, 0.55)
        assert float(np.asarray(optic.surfaces.intensity)[-1][0]) == pytest.approx(
            expected_intensity, abs=1e-6
        )
        if expected_intensity > 0.0:
            y_mm = float(np.asarray(optic.surfaces.y)[-1][0])
            assert y_mm == pytest.approx(expected_y_mm, abs=1e-6)
    read_back = OpticalModel()
    read_back.load_zmx(str(path))
    assert read_back.state.selected_field.vergence_dioptres == pytest.approx(vergence_dioptres)
    read_back_y_mm, read_back_intensity = bench_image_rays(read_back.state, pupil_y)
    passed = bench_intensity > 0.0
    assert read_back_y_mm[passed] == pytest.approx(bench_y_mm[passed], abs=1e-6)
    # #552: the aperture comes back in front of the source plane and stops the same rays (it
    # was left out, so the chief ray got through a 0.5 mm aperture).
    assert list(read_back_intensity > 0.0) == list(passed)


def test_a_point_source_behind_an_aperture_keeps_a_fold_behind_the_lens_in_place(tmp_path):
    """#561 with a fold mirror behind the lens: the object behind surface 1 must not move the
    folds, which #553's review found placed short with surfaces in front of the source plane."""
    model = diverging_beam_behind_an_aperture(-250.0, mirror_behind_lens_mm=30.0)
    path = tmp_path / "folded.zmx"
    save_zmx(model.state, str(path))

    read_back = OpticalModel()
    read_back.load_zmx(str(path))

    def layout(state) -> list[tuple[str, float]]:
        """Each lens and mirror, and the image, by its distance from the source plane."""
        placed = [
            (type(element).__name__, element.z - state.source_z)
            for element in state.elements
            if not isinstance(element, PlacedAperture)
        ]
        return [*placed, ("image", state.image_z - state.source_z)]

    expected, got = layout(model.state), layout(read_back.state)
    assert [name for name, _ in got] == [name for name, _ in expected]
    assert [z for _, z in got] == pytest.approx([z for _, z in expected], abs=1e-9)
    bench_mm = chief_ray_image_height_mm(model.state)
    assert chief_ray_image_height_mm(read_back.state) == pytest.approx(bench_mm, abs=1e-6)


def test_a_catalogue_line_already_written_is_replaced():
    lines = ["MODE SEQ", "GCAT OLD", "SURF 0", "  DISZ INFINITY"]

    assert set_glass_catalogues(lines, ["SCHOTT"]) == [
        "MODE SEQ",
        "GCAT SCHOTT",
        "SURF 0",
        "  DISZ INFINITY",
    ]


# ---------------------------------------------------------------- afocal image space (#124)


def field_type_line(state, tmp_path) -> list[str]:
    """The words of the exported file's ``FTYP`` line."""
    path = tmp_path / "design.zmx"
    save_zmx(state, str(path))
    (line,) = [line for line in path.read_text(encoding="ascii").split("\n") if line[:4] == "FTYP"]
    return line.split()


def test_an_afocal_output_ticks_afocal_image_space(tmp_path):
    # Zemax saved this system with the box ticked as "FTYP 0 0 3 1 0 0 1 3" (the seventh
    # number), against "FTYP 0 0 3 1 0 0 0 3" without it; a file with only that changed
    # read as afocal in Zemax, round 04 of the Zemax checks.
    assert field_type_line(scan_relay(), tmp_path)[:8] == "FTYP 0 0 3 1 0 0 1".split()


@pytest.mark.parametrize("make_example", [basic_microscope, galilean_telescope])
def test_other_designs_leave_it_unticked(make_example, tmp_path):
    # A finite object, and a telescope with an eye lens that focuses.
    assert field_type_line(make_example(), tmp_path)[7] == "0"


def test_an_object_imaged_at_infinity_ticks_it_too(tmp_path):
    """An objective alone, its object at its focal plane (#166). Whether Zemax then measures
    distortion against object height as RayCrafter does is not yet checked."""
    model = OpticalModel(empty=True)
    model.state = basic_microscope()
    model.delete_element(1)  # the tube lens
    assert field_type_line(model.state, tmp_path)[7] == "1"


def test_a_lens_that_focuses_leaves_it_unticked(tmp_path):
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A")
    assert field_type_line(model.state, tmp_path)[7] == "0"


def test_only_the_seventh_number_of_the_field_type_line_changes():
    lines = ["MODE SEQ", "FTYP 0 0 3 1 0 0 0", "XFLN 0 0 0"]
    assert set_afocal_image_space(lines) == ["MODE SEQ", "FTYP 0 0 3 1 0 0 1", "XFLN 0 0 0"]
    assert set_afocal_image_space(["FTYP 3 0 2 3 0 0 0 2"])[0] == "FTYP 3 0 2 3 0 0 1 2"
    with pytest.raises(ValueError, match="afocal"):
        set_afocal_image_space(["FTYP 0 0"])


def test_an_exported_afocal_design_loads_back(tmp_path):
    path = tmp_path / "design.zmx"
    save_zmx(scan_relay(), str(path))
    loaded = load_zmx(str(path), vendors.load_catalog()).state
    assert [lens.part_number for lens in loaded.lenses] == [
        "AC254-100-A",
        "AC254-100-A",
        "ACT508-250-A",
    ]


# --- Gaussian beam profile as Zemax's pupil apodization (#140) ---


def exported_lines(state, tmp_path) -> list[str]:
    path = tmp_path / "design.zmx"
    save_zmx(state, str(path))
    return path.read_text(encoding="ascii").split("\n")


def gaussian_bench_with_stop_at_source_plane() -> OpticalModel:
    model = OpticalModel()
    model.add_lens("AC254-100-A")
    model.state.source_z = model.state.first_surface_z() - 40.0
    model.set_beam_profile("gaussian")
    return model


def gaussian_bench_filling_a_stop() -> OpticalModel:
    model = OpticalModel()
    model.add_lens("AC254-100-A")
    model.add_aperture(diameter_mm=6.0)
    model.set_stop(len(model.state.elements) - 1)
    model.set_fields_fill_stop(True)
    model.set_beam_profile("gaussian")
    return model


def test_a_gaussian_beam_with_no_stop_is_written_as_apodization_over_the_beams_width(tmp_path):
    model = gaussian_bench_with_stop_at_source_plane()
    assert source_plane_stop_gap_mm(model.state) is not None

    lines = exported_lines(model.state, tmp_path)

    assert lines.count("GFAC 1 1") == 1
    # The stop is the new surface at the source plane, and the pupil is the beam's width.
    assert lines.index("GFAC 1 1") < next(n for n, line in enumerate(lines) if line == "SURF 0")
    pupil_mm = float(next(line for line in lines if line.startswith("ENPD ")).split()[1])
    assert pupil_mm == pytest.approx(model.state.selected_field.diameter_mm)


def test_a_gaussian_beam_filling_a_stop_is_written_as_apodization(tmp_path):
    model = gaussian_bench_filling_a_stop()
    assert source_plane_stop_gap_mm(model.state) is None

    assert exported_lines(model.state, tmp_path).count("GFAC 1 1") == 1


def test_the_apodization_factor_is_one_over_the_fill_factor_squared(tmp_path):
    """Intensity exp(-2 G rho^2) in Zemax, exp(-2 rho^2 / F^2) in RayCrafter (#141)."""
    model = gaussian_bench_filling_a_stop()
    model.set_gaussian_fill_factor(2.0)

    assert exported_lines(model.state, tmp_path).count("GFAC 0.25 1") == 1


def test_apodization_goes_before_the_glass_catalogues(tmp_path):
    lines = exported_lines(gaussian_bench_filling_a_stop().state, tmp_path)

    gfac = lines.index("GFAC 1 1")
    assert lines[gfac + 1].startswith("GCAT ")


@pytest.mark.parametrize("make_model", [OpticalModel, gaussian_bench_with_stop_at_source_plane])
def test_uniform_beams_have_no_apodization(make_model, tmp_path):
    model = make_model()
    if not model.state.elements:
        model.add_lens("AC254-100-A")
    model.set_beam_profile("uniform")

    assert not any(line.startswith("GFAC") for line in exported_lines(model.state, tmp_path))


def test_object_points_are_uniform_so_have_no_apodization(tmp_path):
    state = basic_microscope()
    model = OpticalModel()
    model.state = state
    model.set_beam_profile("gaussian")

    assert not any(line.startswith("GFAC") for line in exported_lines(model.state, tmp_path))


def _pivoting_act508(source_gap_mm: float, pivot_behind_lens_mm: float) -> OpticalModel:
    """The ACT508-200-A bench with three tilted beams that pivot ``pivot_behind_lens_mm``
    behind the lens's front vertex (negative: in front of it), as a ZMX import gives them."""
    model = act508_model()
    state = model.state
    state.source_z = state.first_surface_z() - source_gap_mm
    pivot_z = state.first_surface_z() + pivot_behind_lens_mm
    state.fields = [
        pivoted(
            state,
            BeamField(diameter_mm=10.0, angle_deg=angle, wavelength_nm=587.6, pivot_z_mm=pivot_z),
        )
        for angle in (0.0, 2.0, 4.0)
    ]
    return model


def _chief_ray_image_y_mm(state, beam) -> float:
    system = build_optic(state)
    rays = launch_rays(state, beam, system, np.zeros(1), np.zeros(1))
    trace_rays(system, rays)
    return float(system.surfaces.y[-1][0])


@pytest.mark.parametrize(
    "source_gap_mm, pivot_behind_lens_mm", [(0.0, 6.0), (40.0, 6.0), (40.0, -20.0), (40.0, -60.0)]
)
def test_beams_that_pivot_off_the_source_plane_keep_their_pivot(
    source_gap_mm, pivot_behind_lens_mm, tmp_path
):
    """The file's stop is a virtual one, surface 1 at the pivot, with the distance back to the
    source plane behind it (negative when the pivot is behind it): Zemax's paraxial pupil is
    then the pivot. Read back, the beams pivot there again; Optiland, aiming at that pupil as
    Zemax does with aiming off, gives the bench's chief rays. A pivot in front of the source
    plane reads back as an ordinary stop in front of the lens: the source plane moves onto it,
    and the rays are the same."""
    state = _pivoting_act508(source_gap_mm, pivot_behind_lens_mm).state
    assert left_out_of_zmx(state) == []
    path = tmp_path / "pivot.zmx"
    save_zmx(state, str(path))

    blocks = surface_blocks(state, tmp_path)
    assert [number for number, block in enumerate(blocks) if "STOP" in block] == [1]
    pivot_z = state.fields[0].pivot_z_mm
    assert float(values(blocks[1], "DISZ")[0]) == pytest.approx(state.source_z - pivot_z)

    back = load_zmx(str(path), OpticalModel(empty=True).catalog).state
    lens_z, back_lens_z = state.first_surface_z(), back.first_surface_z()
    assert back_lens_z - back.source_z == pytest.approx(max(source_gap_mm, -pivot_behind_lens_mm))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(path))
    for beam, read in zip(state.fields, back.fields):
        read_pivot_z = back.source_z if read.pivot_z_mm is None else read.pivot_z_mm
        assert read_pivot_z - back_lens_z == pytest.approx(pivot_z - lens_z)
        ours_mm = _chief_ray_image_y_mm(state, beam)
        assert _chief_ray_image_y_mm(back, read) == pytest.approx(ours_mm, abs=1e-9)
        optic.trace_generic(0.0, beam.angle_deg / 4.0, 0.0, 0.0, beam.wavelength_um)
        assert float(optic.surfaces.y[-1][0]) == pytest.approx(ours_mm, abs=1e-6)


def test_offsets_that_aim_the_beams_at_one_place_are_kept(tmp_path):
    """Beams with a typed offset and no pivot, aimed at a stop that they do not fill: the file had
    them all cross at the source plane, on other parts of the lenses. In x too, and with a beam
    along the axis."""
    state = _pivoting_act508(40.0, 6.0).state
    state.fields[1].angle_x_deg = -1.5
    state.fields = [
        dataclasses.replace(pivoted(state, beam), pivot_z_mm=None, diameter_mm=5.0)
        for beam in state.fields
    ]
    assert virtual_stop_pivot_z(state) == pytest.approx(state.first_surface_z() + 6.0)
    assert not any("offset" in part for part in left_out_of_zmx(state))

    path = tmp_path / "offsets.zmx"
    save_zmx(state, str(path))
    back = load_zmx(str(path), OpticalModel(empty=True).catalog).state
    read_by_tilt = {round(read.angle_deg, 6): read for read in back.fields}
    for beam in state.fields:
        read = read_by_tilt[round(beam.angle_deg, 6)]
        assert read.offset_mm == pytest.approx(beam.offset_mm, abs=1e-6)
        assert abs(read.offset_x_mm) == pytest.approx(abs(beam.offset_x_mm), abs=1e-6)
        assert _chief_ray_image_y_mm(back, read) == pytest.approx(
            _chief_ray_image_y_mm(state, beam), abs=1e-6
        )


@pytest.mark.parametrize("change", ["another place", "along the axis", "nearly parallel"])
def test_offsets_that_meet_nowhere_are_still_left_out(change):
    """One stop cannot aim them: the stop stays at the source plane, and Save ZMX says so."""
    state = _pivoting_act508(40.0, 6.0).state
    state.fields = [
        dataclasses.replace(pivoted(state, beam), pivot_z_mm=None) for beam in state.fields
    ]
    if change == "another place":
        state.fields[1].offset_mm += 0.1
    elif change == "along the axis":
        state.fields[0].offset_mm = 1.0
    else:
        state.fields = [dataclasses.replace(state.fields[0], angle_deg=0.001, offset_mm=3.0)]
    assert virtual_stop_pivot_z(state) is None
    assert any("offset" in part for part in left_out_of_zmx(state))


def test_an_imported_pupil_inside_the_lens_survives_a_round_trip(tmp_path):
    """US08964096-2's beams pivot in its paraxial pupil, 29.6 mm inside the lens (#224): saved
    and read back, they pivot there again and their chief rays meet the image as before."""
    catalog = OpticalModel(empty=True).catalog
    path = Path(__file__).parents[1] / "data" / "zemax" / "US08964096-2_patent_lens.zmx"
    state = load_zmx(str(path), catalog).state
    written = tmp_path / "again.zmx"
    save_zmx(state, str(written))
    back = load_zmx(str(written), catalog).state
    for beam, read in zip(state.fields, back.fields):
        assert read.pivot_z_mm - back.first_surface_z() == pytest.approx(
            beam.pivot_z_mm - state.first_surface_z()
        )
        assert _chief_ray_image_y_mm(back, read) == pytest.approx(
            _chief_ray_image_y_mm(state, beam), abs=1e-6
        )


def test_converging_or_mixed_pivots_are_still_left_out(tmp_path):
    """A file has one object and one stop: beams with a vergence, or pivoting in two places,
    keep the stop at the source plane, and Save ZMX lists the pivot as left out."""
    for change in ("vergence", "two pivots"):
        state = _pivoting_act508(40.0, 6.0).state
        if change == "vergence":
            for beam in state.fields:
                beam.vergence_dioptres = 2.0
        else:
            state.fields[1].pivot_z_mm += 3.0
        assert virtual_stop_pivot_z(state) is None
        assert file_pivot_z_mm(state) == state.source_z
        assert any("where the beams pivot" in part for part in left_out_of_zmx(state))


def test_only_a_stop_that_leads_back_is_read_as_virtual():
    """An ordinary stop in front of the lens (a positive thickness behind it) or one with an
    aperture of its own is read as the file has it (#433)."""
    surfaces = [
        "SURF 0",
        "  DISZ INFINITY",
        "SURF 1",
        "  STOP",
        "  CURV 0.0",
        "  DISZ {thickness}",
        "{extra}",
        "SURF 2",
        "  DISZ 5",
    ]
    text = "\n".join(surfaces)
    virtual = text.format(thickness="-12.5", extra="")
    read, thickness_mm = take_out_virtual_stop(virtual)
    assert thickness_mm == -12.5 and "  DISZ 0" in read.split("\n")
    for thickness, extra in (("12.5", ""), ("-12.5", "  CLAP 0 5"), ("-12.5", "  TYPE EVENASPH")):
        other = text.format(thickness=thickness, extra=extra)
        assert take_out_virtual_stop(other) == (other, None)


def test_a_virtual_stop_counts_from_an_aperture_in_front_of_the_source_plane(tmp_path):
    """An aperture in front of the source plane is the first surface, and the source plane's
    surface is written on it (gap 0): the virtual stop's thickness leads back to it, not to
    the source plane, so Zemax's pupil is still the pivot (the review of #433)."""
    model = _pivoting_act508(40.0, 6.0)
    state = model.state
    state.elements.insert(0, PlacedAperture(z=state.source_z - 20.0, diameter_mm=30.0))
    path = tmp_path / "aperture_in_front.zmx"
    save_zmx(state, str(path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(path))
    for beam in state.fields:
        optic.trace_generic(0.0, beam.angle_deg / 4.0, 0.0, 0.0, beam.wavelength_um)
        ours_mm = _chief_ray_image_y_mm(state, beam)
        assert float(optic.surfaces.y[-1][0]) == pytest.approx(ours_mm, abs=1e-6)


def test_a_virtual_stop_saved_again_by_zemax_is_still_read(tmp_path):
    """OpticStudio adds its own lines to every surface when it saves (SSID, FIMP, MEMA, POPS,
    FLAP, a PARM of 0): the stop is still virtual, and the beams keep their pivot."""
    state = _pivoting_act508(40.0, 6.0).state
    path = tmp_path / "pivot.zmx"
    save_zmx(state, str(path))
    lines = path.read_text().split("\n")
    stop_at = lines.index("SURF 1")
    zemax_lines = ["  SSID 0", "  FIMP ", "  MEMA 0 0 0 0 1 \"\"", "  POPS 0 0 0 0 0 0 0 0 1 1 1 1 0 0 0 0",
                   "  FLAP 0 0 0", "  PARM 1 0"]  # fmt: skip
    path.write_text("\n".join(lines[: stop_at + 1] + zemax_lines + lines[stop_at + 1 :]))
    back = load_zmx(str(path), OpticalModel(empty=True).catalog).state
    lens_z = state.first_surface_z()
    for beam, read in zip(state.fields, back.fields):
        assert read.pivot_z_mm - back.first_surface_z() == pytest.approx(beam.pivot_z_mm - lens_z)


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be", "utf-8"])
def test_a_zmx_file_is_read_in_utf_16_as_optiland_writes_it_and_in_utf_8(tmp_path, encoding):
    """Optiland's writer saves UTF-16 from 0.7.0, as OpticStudio does; Save ZMX read its file
    as UTF-8 and failed."""
    path = tmp_path / "design.zmx"
    bom = {"utf-16-le": b"\xff\xfe", "utf-16-be": b"\xfe\xff", "utf-8": b""}[encoding]
    path.write_bytes(bom + "VERS 1\nSURF 0\n  COMM Lens µ\n".encode(encoding))

    assert read_zmx_text(path).splitlines() == ["VERS 1", "SURF 0", "  COMM Lens µ"]


def test_optilands_writer_saves_utf_16_and_save_zmx_reads_it(tmp_path):
    from optiland.fileio import save_zemax_file

    optic = build_optic(act508_model().state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        save_zemax_file(optic, str(tmp_path / "optiland.zmx"))
    assert (tmp_path / "optiland.zmx").read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff")

    act508_model().save_zmx(str(tmp_path / "design.zmx"))  # reads Optiland's file first

    assert read_zmx_text(tmp_path / "design.zmx").startswith("VERS ")


@pytest.mark.parametrize("stop_at_source", [False, True])
def test_save_zmx_writes_the_same_file_where_optiland_ends_lines_as_windows_does(
    tmp_path, monkeypatch, stop_at_source
):
    """#584: on Windows Optiland's lines end in "\\r\\n". The "\\r" was left on each line, so the
    old STOP stayed beside the new one, and every line was followed by a blank one."""
    model = act508_model()
    if stop_at_source:
        model.state.fields_fill_stop = False
    model.save_zmx(str(tmp_path / "here.zmx"))
    save = zmx_export.save_zemax_file

    def save_as_on_windows(optic, file_path):
        save(optic, file_path)
        # On Windows the file has them already.
        text = Path(file_path).read_bytes().decode("utf-16").replace("\r\n", "\n")
        Path(file_path).write_bytes(text.replace("\n", "\r\n").encode("utf-16"))

    monkeypatch.setattr(zmx_export, "save_zemax_file", save_as_on_windows)
    model.save_zmx(str(tmp_path / "windows.zmx"))

    written = (tmp_path / "windows.zmx").read_bytes()
    assert written == (tmp_path / "here.zmx").read_bytes()
    assert b"\r" not in written
    assert [line.strip() for line in written.decode().split("\n")].count("STOP") == 1
