"""The table of lens shapes and its arrays (#593): what is merged, what is chosen, and the arrays
against Optiland's trace."""

import math
import random
from dataclasses import replace

import numpy as np
import pytest
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import lens_shapes
from raycrafter.core.lens_file_reader import read_lens_surfaces
from raycrafter.core.lens_shape_arrays import lens_faces, surface_arrays
from raycrafter.core.lens_shapes import USUAL_KINDS, LensShape, lens_shape_table
from raycrafter.core.optic_builder import glass
from raycrafter.core.placement import make_lens
from raycrafter.core.prescription import prescription_from_zmx_text
from raycrafter.core.ray_losses import design_losses
from raycrafter.core.state import ObjectPoint, OpticalState
from raycrafter.core.transmission import compute_transmission
from raycrafter.lenscatalog.catalog import (
    ACHROMATS,
    ASPHERES,
    CAMERA_LENSES,
    CYLINDRICAL_LENSES,
    TUBE_LENSES,
)
from raycrafter.lenscatalog.vendors import load_catalog

GREEN_NM = 555.0


def shape_of(part_number: str) -> LensShape:
    table = lens_shape_table()
    return table.shapes[table.number_of(load_catalog().find(part_number))]


def bench_with(part_number: str, turned: bool = False) -> OpticalState:
    """The part alone on a bench."""
    lens = make_lens(load_catalog().find(part_number), 100.0)
    lens.flipped = turned
    state = OpticalState()
    state.elements = [lens]
    state.source_z, state.image_z = 50.0, 300.0
    return state


@np.errstate(invalid="ignore")  # a ray that misses a surface is NaN from there on
def trace(arrays, x, y, cosine_x, cosine_y, wavelength=0):
    """One ray through each lens of ``SurfaceArrays``, from its first vertex plane to its last:
    x, y, and the direction cosines L, M, N. NaN for a ray that is stopped."""
    lenses = len(arrays.surface_count)
    x, y, cosine_l, cosine_m = (np.full(lenses, float(v)) for v in (x, y, cosine_x, cosine_y))
    cosine_n = np.sqrt(1.0 - cosine_l**2 - cosine_m**2)
    z = np.zeros(lenses)
    index_before = np.ones(lenses)
    orders = np.arange(1, arrays.aspheric_terms.shape[2] + 1)
    for surface in range(arrays.curvature_per_mm.shape[1]):
        c, k = arrays.curvature_per_mm[:, surface], arrays.conic[:, surface]
        terms, vertex = arrays.aspheric_terms[:, surface], arrays.position_mm[:, surface]
        distance = (vertex - z) / cosine_n
        for _ in range(30):  # Newton's method for where the ray meets the surface
            at_x, at_y = x + distance * cosine_l, y + distance * cosine_m
            squared = at_x**2 + at_y**2
            powers = squared[:, None] ** (orders - 1)
            root = np.sqrt(1.0 - (1.0 + k) * c**2 * squared)
            sag = c * squared / (1.0 + root) + squared * (terms * powers).sum(axis=1)
            slope = c / root + (2.0 * orders * terms * powers).sum(axis=1)  # (dz/dh) / h
            miss = z + distance * cosine_n - vertex - sag
            distance -= miss / (cosine_n - slope * (at_x * cosine_l + at_y * cosine_m))
        x, y, z = x + distance * cosine_l, y + distance * cosine_m, z + distance * cosine_n
        blocked = x**2 + y**2 > arrays.semi_diameter_mm[:, surface] ** 2
        x = np.where(blocked, np.nan, x)
        normal = np.array([-slope * x, -slope * y, np.ones(lenses)])
        normal /= np.sqrt(1.0 + slope**2 * (x**2 + y**2))
        index_after = arrays.index_after[:, surface, wavelength]
        ratio = index_before / index_after
        cosine_in = cosine_l * normal[0] + cosine_m * normal[1] + cosine_n * normal[2]
        extra = np.sqrt(1.0 - ratio**2 * (1.0 - cosine_in**2)) - ratio * cosine_in
        cosine_l, cosine_m, cosine_n = (
            ratio * cosine + extra * along
            for cosine, along in zip((cosine_l, cosine_m, cosine_n), normal)
        )
        index_before = index_after
    to_plane = (arrays.position_mm[:, -1] - z) / cosine_n
    x, y = x + to_plane * cosine_l, y + to_plane * cosine_m
    return np.array([x, y, cosine_l, cosine_m, cosine_n])


def optiland_trace(part_number, turned, x, y, cosine_x, cosine_y, wavelength_nm):
    """The same, through the lens as it is placed on the bench, with Optiland's own surfaces."""
    surfaces = bench_with(part_number, turned).elements[0].surfaces_in_use()
    optic = Optic()
    optic.surfaces.add(index=0, thickness=1.0)
    for number, surface in enumerate(surfaces, start=1):
        shape = {}
        if surface.aspheric_coefficients:
            shape = {
                "surface_type": "even_asphere",
                "coefficients": list(surface.aspheric_coefficients),
            }
        material = surface.material_after
        optic.surfaces.add(
            index=number,
            radius=surface.radius,
            conic=surface.conic,
            thickness=0.0 if number == len(surfaces) else surface.thickness_after,
            material=material if material == "air" else glass(material),
            is_stop=number == 1,
            **shape,
        )
    optic.surfaces.add(index=len(surfaces) + 1)
    optic.wavelengths.add(value=wavelength_nm * 1e-3, is_primary=True)
    cosine_z = math.sqrt(1.0 - cosine_x**2 - cosine_y**2)
    rays = RealRays(
        x - cosine_x / cosine_z,  # from the object plane, 1 mm in front of the first vertex
        y - cosine_y / cosine_z,
        -1.0,
        cosine_x,
        cosine_y,
        cosine_z,
        1.0,
        wavelength_nm * 1e-3,
    )
    optic.surfaces.trace(rays)
    return np.array([rays.x[0], rays.y[0], rays.L[0], rays.M[0], rays.N[0]])


# --------------------------------------------------------------------- the table


def test_counts():
    """The prototype (#593) had 3,367 shapes of the same 10,620 lenses: it counted the image
    distance behind the last surface (206 shapes too many) and rounding beyond the tenth digit
    (51 too many), but not the outer diameter (10 too few). The published Cousa,
    the LSM54-1050 and the Avocado came after it."""
    table = lens_shape_table()
    parts = [part for shape in table.shapes for part in shape.parts]
    lenses = [entry for entry in load_catalog().values() if not entry.is_mirror]
    assert len(parts) == len(lenses) == 10623
    assert {(each.vendor, each.part_number) for each in parts} == {
        (each.vendor, each.part_number) for each in lenses
    }
    assert len(table.shapes) == 3123
    usual = [shape for shape in table.shapes if shape.kind in USUAL_KINDS]
    assert len(usual) == 2101
    assert sum(shape.is_symmetric for shape in usual) == 298
    assert lens_shape_table() is table  # made once


def test_the_direct_reader_reads_what_optiland_reads():
    """The whole catalogue was compared once (10,614 files, none different): here one file of
    each kind of lens and supplier, some more, and all with a pickup."""
    entries = [entry for entry in load_catalog().values() if entry.zmx_text]
    some = [
        *{(entry.vendor, entry.category): entry for entry in entries}.values(),
        *random.Random(1).sample(entries, 60),
        *(entry for entry in entries if "PZUP" in entry.zmx_text),
    ]
    for entry in some:
        arguments = entry.zmx_text, entry.per_surface_apertures
        assert read_lens_surfaces(*arguments) == prescription_from_zmx_text(*arguments), (
            entry.part_number
        )


def test_no_two_parts_of_one_shape_trace_differently():
    """Each part whose file is not exactly that of its shape, traced both ways round beside it."""
    listed, own = [], []
    for shape in lens_shape_table().shapes:
        for part in shape.parts:
            surfaces = lens_shapes._surfaces_of(part) if shape.is_traceable else shape.surfaces
            if surfaces != shape.surfaces:
                listed.append(shape)
                own.append(replace(shape, surfaces=surfaces, parts=(part,)))
    assert len(own) == 76
    compared = 0
    for turned in (False, True):
        first = surface_arrays(listed, [2500.0], turned)
        second = surface_arrays(own, [2500.0], turned)
        assert np.array_equal(first.semi_diameter_mm, second.semi_diameter_mm)
        for height_mm in (0.5, 2.0, 5.0, 10.0):
            for slope in (0.0, -0.1):
                ray = (0.1, height_mm, 0.02, slope)
                difference = trace(first, *ray) - trace(second, *ray)
                compared += np.isfinite(difference).all(axis=0).sum()
                assert np.nanmax(np.abs(difference)) < 1e-8  # mm, and direction cosines
    assert compared > 600


def test_known_parts():
    achromat = shape_of("AC254-100-A")
    assert (achromat.kind, achromat.focal_length_mm) == (ACHROMATS, 100.1)
    assert achromat.glasses == ("N-BK7", "SF5")
    assert [s.radius for s in achromat.surfaces] == pytest.approx([62.75, -45.71, -128.23])
    assert [s.thickness_after for s in achromat.surfaces] == [4.0, 2.5, 0.0]
    assert achromat.clear_diameter_mm == achromat.outer_diameter_mm == 25.4

    asphere = shape_of("ACL25416U-A")
    assert (asphere.kind, asphere.glasses) == (ASPHERES, ("B270",))
    numbers = [part.part_number for part in asphere.parts]
    assert numbers == ["ACL25416U", "ACL25416U-A", "ACL25416U-B"]
    assert asphere.surfaces[0].conic == pytest.approx(-0.99917152)
    assert not asphere.is_symmetric and shape_of("LB1471").is_symmetric


# --------------------------------------------------------------------- choosing


def best_part(part_number, wavelengths_nm, **wanted):
    """The part chosen for the shape this part has, the choice, and its place there; or, if the
    shape was left out, why."""
    choice = lens_shape_table().choose(wavelengths_nm, **wanted)
    number = lens_shape_table().number_of(load_catalog().find(part_number))
    for reason, numbers in choice.left_out.items():
        if number in numbers:
            return reason
    place = list(choice.shapes).index(number)
    return choice.parts[place].part_number, choice, place


def test_the_best_coating_is_chosen():
    assert best_part("LA1509", [GREEN_NM])[0] == "LA1509-A"
    assert best_part("LA1509", [920.0, 1040.0])[0] == "LA1509-B"
    assert best_part("LA1509", [500.0, 1000.0])[0] == "LA1509"  # no coating does both
    assert best_part("AC254-100-A", [1300.0]) == lens_shapes.OTHER_COATING


def test_an_unknown_coating_range_is_marked_and_can_be_left_out():
    part_number, choice, place = best_part("ACA254-075-1064", [1064.0])
    assert part_number == "ACA254-075-1064" and choice.coating_unknown[place]
    assert (
        best_part("ACA254-075-1064", [1064.0], allow_unknown_coating=False)
        == lens_shapes.COATING_UNKNOWN
    )
    # This shape has parts of known coating too: one of those is chosen, and nothing is marked.
    _part, choice, place = best_part("LA1509-YAG", [GREEN_NM])
    assert not choice.coating_unknown[place]
    unknown = [
        part
        for shape in lens_shape_table().shapes
        for part in shape.parts
        if part.category in USUAL_KINDS and lens_shapes.has_unknown_coating(part)
    ]
    assert len(unknown) == 2087


def test_a_part_no_longer_sold_is_chosen_only_if_asked_for():
    assert best_part("AC508-200-A", [GREEN_NM]) == lens_shapes.NO_LONGER_SOLD
    assert best_part("AC508-200-A", [GREEN_NM], allow_discontinued=True)[0] == "AC508-200-A"
    assert not any(part.discontinued for part in lens_shape_table().choose([GREEN_NM]).parts)


def test_silicon_and_germanium_are_refused_in_the_visible():
    opaque = [
        shape
        for shape in lens_shape_table().shapes
        if shape.kind in USUAL_KINDS and {"SILICON", "GERMANIUM"} & set(shape.glasses)
    ]
    assert len(opaque) > 50
    refused = lens_shape_table().choose([GREEN_NM]).left_out[lens_shapes.NO_INDEX]
    assert {id(lens_shape_table().shapes[number]) for number in refused} >= {
        id(shape) for shape in opaque
    }
    assert best_part("LA8019-E", [GREEN_NM]) == lens_shapes.NO_INDEX


def test_glasses_without_absorption_data_are_marked_not_left_out():
    """B270's table has zeros only; fused silica has none."""
    for part_number, glass_name in (("ACL25416U-A", "B270"), ("LA4148-A", "SILICA")):
        _part, choice, place = best_part(part_number, [GREEN_NM])
        assert choice.absorption_unknown[place]
        assert shape_of(part_number).glasses_without_absorption([GREEN_NM]) == (glass_name,)
    _part, choice, place = best_part("AC254-100-A", [GREEN_NM])
    assert not choice.absorption_unknown[place]


def test_every_shape_is_chosen_or_left_out_with_a_reason():
    table = lens_shape_table()
    choice = table.choose(
        [GREEN_NM],
        kinds=[ACHROMATS, TUBE_LENSES, CYLINDRICAL_LENSES],
        vendors=["Thorlabs"],
        focal_length_ranges_mm=[(-60.0, -40.0), (90.0, 110.0)],
        diameter_range_mm=(20.0, 30.0),
    )
    numbers = np.concatenate([choice.shapes, *choice.left_out.values()])
    assert sorted(numbers) == list(range(len(table.shapes)))
    assert any(part.focal_length < 0 for part in choice.parts)
    assert any(part.focal_length > 0 for part in choice.parts)
    for part in choice.parts:
        assert part.vendor == "Thorlabs" and part.category == ACHROMATS
        assert -60 <= part.focal_length <= -40 or 90 <= part.focal_length <= 110
        assert 20 <= part.outer_diameter_mm <= 30
    assert lens_shapes.NOT_TRACEABLE in choice.left_out  # the cylinders
    with pytest.raises(ValueError, match="at least one wavelength"):
        table.choose([])


@pytest.mark.parametrize("part_number", ["AC254-100-A", "ACL25416U-A", "LA1509", "47311"])
def test_transmission_is_that_of_the_analysis(part_number):
    wavelengths_nm = (GREEN_NM, 600.0)
    chosen, choice, place = best_part(part_number, wavelengths_nm)
    state = bench_with(chosen)
    for column, wavelength_nm in enumerate(wavelengths_nm):
        state.fields = [ObjectPoint(wavelength_nm=wavelength_nm, numerical_aperture=0.01)]
        expected = compute_transmission(state, 0).total
        assert choice.transmission[place, column] == pytest.approx(expected, rel=1e-6)


# --------------------------------------------------------------------- the arrays


@pytest.mark.parametrize("turned", [False, True])
def test_arrays_trace_as_optiland_does(turned):
    """A skew ray through lenses of 2 to over 10 surfaces, filled up to the same number."""
    camera_lens = next(
        shape
        for shape in lens_shape_table().shapes
        if shape.kind == CAMERA_LENSES and shape.clear_diameter_mm > 20 and len(shape.surfaces) > 10
    )
    part_numbers = ["AC254-100-A", "ACL25416U-A", "LA1509", "ACA254-075-1064"]
    part_numbers.append(camera_lens.parts[0].part_number)
    ray = (0.4, 1.5, 0.02, -0.05)
    wavelengths_nm = [486.0, 656.0]
    arrays = surface_arrays([shape_of(each) for each in part_numbers], wavelengths_nm, turned)
    assert arrays.curvature_per_mm.shape[1] == arrays.surface_count.max() > 10
    for column, wavelength_nm in enumerate(wavelengths_nm):
        traced = trace(arrays, *ray, wavelength=column)
        for place, part_number in enumerate(part_numbers):
            expected = optiland_trace(part_number, turned, *ray, wavelength_nm)
            assert traced[:, place] == pytest.approx(expected, abs=1e-8), part_number


def test_arrays_of_a_turned_lens_and_its_padding():
    achromat, singlet = shape_of("AC254-100-A"), shape_of("LA1509")
    arrays = surface_arrays([achromat, achromat, singlet], [587.56], [False, True, True])
    assert arrays.surface_count.tolist() == [3, 3, 2]
    assert arrays.position_mm.tolist() == [[0.0, 4.0, 6.5], [0.0, 2.5, 6.5], [0.0, 3.59, 3.59]]
    assert arrays.curvature_per_mm[1] == pytest.approx(-arrays.curvature_per_mm[0, ::-1])
    assert arrays.index_after[0, :, 0] == pytest.approx([1.5168, 1.6727, 1.0], abs=5e-5)
    assert arrays.index_after[1, :2, 0] == pytest.approx(arrays.index_after[0, 1::-1, 0])
    assert arrays.index_after[2, 2, 0] == 1.0 and math.isinf(arrays.semi_diameter_mm[2, 2])


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("part_number", ["AC254-100-A", "ACL25416U-A", "LA1509"])
def test_faces_and_absorption_are_those_of_the_lens_on_a_bench(part_number, turned):
    wavelength_nm = 400.0
    losses = design_losses(bench_with(part_number, turned), wavelength_nm)
    shape, part = shape_of(part_number), load_catalog().find(part_number)
    faces = lens_faces(shape, part, wavelength_nm, turned)
    # On the bench the lens's surfaces are numbered from 1, behind the object surface.
    first_number = losses.faces[0].surface_number
    assert [replace(face, surface_number=face.surface_number + first_number) for face in faces] == (
        list(losses.faces)
    )
    expected = {run.surface_number: run.absorption_per_mm for run in losses.runs}
    arrays = surface_arrays([shape], [wavelength_nm], turned)
    for number in range(len(shape.surfaces)):
        behind = expected.get(first_number + number + 1, 0.0)
        assert arrays.absorption_per_mm[0, number, 0] == pytest.approx(behind)


def test_arrays_refuse_what_is_not_round():
    for kind in (CYLINDRICAL_LENSES, TUBE_LENSES):  # the one tube lens is a black box
        shape = next(shape for shape in lens_shape_table().shapes if shape.kind == kind)
        with pytest.raises(ValueError, match="no surfaces of revolution"):
            surface_arrays([shape], [GREEN_NM])
