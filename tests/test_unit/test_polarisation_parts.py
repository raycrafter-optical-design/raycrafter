"""Catalogue wave plates, polarisers and polarising cubes (#592)."""

from __future__ import annotations

import json

import pytest

from raycrafter import Bench
from raycrafter.core.clear_aperture import stated_clear_mm
from raycrafter.core.glass_path import refractive_index
from raycrafter.core.model import OpticalModel
from raycrafter.core.polarisation import retardance_waves
from raycrafter.core.polarisation_parts import cube_of, make_part, part_of, plate_of
from raycrafter.core.state import state_from_dict, state_to_dict
from raycrafter.core.state_elements import PolarisationPlate, PolarisationPlateKind
from raycrafter.core.windows import coating_of, stated_coating
from raycrafter.lenscatalog.polarisation_parts import (
    PART_KINDS,
    find_polarisation_part,
    get_polarisation_part,
    kind_of,
    load_polarisation_parts,
    search_polarisation_parts,
)


def bench_with(part_number: str, wavelength_nm: float, angle_deg: float = 90.0, **settings):
    """A bench of linear light and one part."""
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=wavelength_nm)
    bench.set_source_polarisation("linear", angle_deg)
    bench.add_polarisation_part(part_number, **settings)
    return bench


# --------------------------------------------------------------------------- the catalogue


def test_every_part_can_be_placed_and_is_found_by_its_number():
    parts = load_polarisation_parts()
    numbers = [part.part_number for part in parts]
    assert len(set(numbers)) == len(numbers)
    for part in parts:
        elements, name = make_part(part.part_number)
        assert all(part_of(element) is part for element in elements)
        assert (name is None) == (len(elements) == 1)
        assert kind_of(part) in PART_KINDS
        for element in elements:  # every coating is one that can be read, over the part's light
            coating = coating_of(element.window)
            if element.window.coating != "Uncoated":
                assert coating.coating_reflectance(sum(part.wavelengths_nm) / 2) is not None


def test_a_metric_number_is_the_same_part():
    assert get_polarisation_part("ccm1-pbs251/m") is find_polarisation_part("CCM1-PBS251")
    assert get_polarisation_part("PBS251/M") is None  # a bare cube has no thread
    with pytest.raises(ValueError, match="no wave plate"):
        find_polarisation_part("AC254-100-A")


def test_searching_by_words_wavelength_and_kind():
    cubes = search_polarisation_parts("broadband 25.4", [532.0], "cube")
    assert {"PBS251", "CCM1-PBS251"} <= {part.part_number for part in cubes}
    assert "PBS252" not in {part.part_number for part in cubes}  # 620 nm and longer
    assert all(kind_of(part) == "linear_polariser" for part in search_polarisation_parts("glan"))


# ------------------------------------------------------------------------------ the physics


def test_a_multi_order_plate_drifts_as_its_quartz_does():
    """WPMQ05M-633 is 1.00 mm of quartz, whose birefringence is 0.00905 at 633 nm: 14.3 waves, so
    14.25. At 650 nm that is 14.25 x 633 / 650 less the little its birefringence falls."""
    plate = plate_of(find_polarisation_part("WPMQ05M-633"), 45.0).polarisation
    assert plate.waves == 14.25
    assert retardance_waves(plate, 633.0) == pytest.approx(14.25)
    assert retardance_waves(plate, 650.0) == pytest.approx(13.85, abs=0.01)


def test_a_multi_order_plate_makes_light_circular_only_at_its_wavelength():
    at_design = bench_with("WPMQ05M-633", 633.0, axis_deg=45.0)
    assert at_design.polarisation()[0].final.axis_ratio == pytest.approx(1.0, abs=1e-6)
    beside = bench_with("WPMQ05M-633", 641.0, axis_deg=45.0)
    assert beside.polarisation()[0].final.axis_ratio < 0.4  # 0.2 waves away


def test_a_variable_beam_splitter_shares_the_light_by_the_angle_of_its_plate():
    """Light along y (p of a cube that turns to +y): a half-wave plate at A turns it by 2A from its
    axis, so the cube lets Tp cos2(2B) + Ts sin2(2B) through, B from the light to the axis."""
    for axis_deg, p_share in ((90.0, 1.0), (67.5, 0.5), (45.0, 0.0)):
        bench = Bench(empty=True)
        bench.set_field(0, wavelength_nm=633.0)
        bench.set_source_polarisation("linear", 90.0)
        plate, cube = bench.add_polarisation_part("VA5-633", axis_deg=axis_deg)
        assert plate.assembly_name == cube.assembly_name == "VA5-633"
        step = bench.polarisation()[0].steps[-1]
        assert step.share == pytest.approx(0.95 * p_share + 0.95 / 3000.0 * (1 - p_share), abs=1e-6)
        assert step.leaves == pytest.approx(0.05 * p_share + 0.995 * (1 - p_share), abs=1e-6)
        assert step.share + step.leaves + step.absorbed == pytest.approx(1.0)


def test_a_wire_grid_cube_absorbs():
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=550.0)
    bench.add_polarisation_part("WPBS254-VIS")
    [step] = bench.polarisation()[0].steps  # of unpolarised light, half p and half s
    assert step.share == pytest.approx(0.5 * (0.75 + 0.00075))
    assert step.leaves == pytest.approx(0.5 * 0.70)
    assert step.absorbed == pytest.approx(1.0 - step.share - step.leaves)


def test_a_glan_polariser_has_the_index_calcite_has_for_the_light_it_passes():
    lens = plate_of(find_polarisation_part("GL10"), 0.0)
    # Calcite's extraordinary index at the sodium line is 1.486
    assert refractive_index(lens.window.material, 589.3)[0] == pytest.approx(1.486, abs=0.001)
    assert lens.polarisation.extinction_ratio == 100_000.0


def test_an_achromatic_plate_says_where_it_is_not_known():
    plate = PolarisationPlate(
        PolarisationPlateKind.HALF_WAVE, 45.0, 600.0, 1e3, achromatic_nm=(400.0, 800.0)
    )
    assert retardance_waves(plate, 450.0) == retardance_waves(plate, 800.0) == 0.5
    bench = bench_with("VA5-PBS251", 900.0)
    assert any("is made for 420 to 680 nm" in each for each in bench.polarisation()[0].warnings)


def test_a_stated_coating_is_read_from_its_name():
    coating = stated_coating("AR 0.25% 627-639 nm")
    assert coating.coating_reflectance(633.0) == pytest.approx(0.0025)
    assert coating.coating_reflectance(700.0) is None
    for wrong in ("AR 0.25%", "AR 101% 400-700 nm", "AR 1% 700-400 nm", "Thorlabs A"):
        assert stated_coating(wrong) is None


# ------------------------------------------------------------------------------- on the bench


def test_only_the_axis_or_the_ways_of_a_part_can_be_set():
    bench = Bench(empty=True)
    plate, cube = bench.add_polarisation_part("VA5-633")
    assert (
        bench.set_polarisation_plate(plate.id, axis_deg=10.0).polarisation_plate["axis_deg"] == 10
    )
    changed = bench.set_beam_splitter_cube(cube.id, turns=True, side_deg=270.0)
    assert changed.part_number == "VA5-633" and changed.beam_splitter_cube["side_deg"] == 270.0
    assert changed.assembly_name == "VA5-633"
    with pytest.raises(ValueError, match="only axis_deg"):
        bench.set_polarisation_plate(plate.id, thickness_mm=5.0)
    with pytest.raises(ValueError, match="only side_deg"):
        bench.set_beam_splitter_cube(cube.id, p_transmitted=0.99)
    with pytest.raises(ValueError, match="only axis_deg"):
        bench.add_polarisation_part("GL10", turns=True)


def test_the_project_file_and_undo_keep_a_part(tmp_path):
    model = OpticalModel()
    model.add_polarisation_part("VA5-633", None, {"axis_deg": 20.0, "turns": True})
    model.add_polarisation_part("WPMQ05M-633", None, {"axis_deg": 70.0})
    model.add_polarisation_part("GT5")
    path = tmp_path / "parts.raycrafter"
    model.save_project(path)
    saved = json.loads(path.read_text())
    assert "WPMQ05M-633" in json.dumps(saved)
    again = OpticalModel()
    again.load_project(path)
    assert again.state.elements == model.state.elements
    copied = state_from_dict(json.loads(json.dumps(state_to_dict(model.state))))
    assert copied.elements == model.state.elements


def test_the_parts_list_orders_them_once_each():
    bench = Bench(empty=True)
    for number in ("VA5-633", "WPMQ05M-633", "WPMQ05M-633", "PBS251"):
        bench.add_polarisation_part(number)
    bench.add_polarisation_plate("half_wave_plate")
    parts = bench.parts_list()
    assert {row.part_number: row.quantity for row in parts.to_order} == {
        "VA5-633(/M)": 1,
        "WPMQ05M-633": 2,
        "PBS251": 1,
    }
    assert len(parts.not_to_order) == 1


def test_a_cube_in_a_cage_states_the_opening_of_its_mount():
    assert stated_clear_mm(cube_of(find_polarisation_part("CCM1-PBS251"))) is not None
    assert stated_clear_mm(cube_of(find_polarisation_part("PBS25-633"))) == (20.32, 20.32)
    assert stated_clear_mm(cube_of(find_polarisation_part("PBS251"))) is None  # none is stated


def test_the_mount_of_a_plate_stops_light_outside_its_clear_aperture():
    lens = plate_of(find_polarisation_part("WPMQ05M-633"), 0.0)
    assert lens.semi_aperture == 5.0 and lens.outside_diameter_mm == 12.7


def test_a_crystal_goes_into_a_zmx_file_as_a_glass_of_its_index(tmp_path):
    """Zemax's own names for crystals would trace another index."""
    model = OpticalModel()
    model.add_polarisation_part("GL10-B")
    path = tmp_path / "prism.zmx"
    model.save_zmx(path)
    opened = OpticalModel()
    opened.load_zmx(path)
    [surface] = [each for each in opened.state.lenses[-1].surfaces if each.material_after != "air"]
    assert refractive_index(surface.material_after, 633.0)[0] == pytest.approx(
        refractive_index("CALCITE-E", 633.0)[0], abs=1e-4
    )


def test_a_plate_turned_round_is_the_same_part(tmp_path):
    model = OpticalModel()
    [index] = model.add_polarisation_part("WPMQ05M-633", None, {"axis_deg": 20.0})
    model.flip_lens(index)
    plate = model.state.elements[index]
    assert plate.polarisation.axis_deg == 160.0 and plate.polarisation.waves == 14.25
    path = tmp_path / "turned.raycrafter"
    model.save_project(path)
    opened = OpticalModel()
    opened.load_project(path)
    assert opened.state.elements[index].polarisation == plate.polarisation
