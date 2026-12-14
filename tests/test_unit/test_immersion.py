"""An immersion objective on the bench (#318): placing it fills nothing; a warning names the gap
on its front (in front of it, or after it if turned round) until that gap holds its medium."""

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.immersion import design_medium, immersion_warnings
from raycrafter.core.materials import WATER
from raycrafter.core.media import medium_index
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.lenscatalog import other

IMMERSION_DESIGNS = sorted(part for part, entry in other.load_lenses().items() if entry.immersion)
OLYMPUS_20X = "OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4"
OLYMPUS_40X = "OLYMPUS-LUMPLFLN40XW-JPH08292374-EX1"


def bench_with(part_number: str, turned_round: bool = False) -> OpticalModel:
    """An empty bench with the design added (as ``add_lens``), facing the source or not."""
    model = OpticalModel(empty=True)
    DesignTools(model).add_lens(part_number)
    if turned_round:
        model.flip_lens(0)
    return model


def front_gap(turned_round: bool) -> int:
    """The gap on the front of the only element: the source gap, or the one after it."""
    return 0 if turned_round else SOURCE_GAP_INDEX


def test_every_immersion_design_is_known():
    assert len(IMMERSION_DESIGNS) == 8


@pytest.mark.parametrize("turned_round", [False, True], ids=["facing the source", "turned round"])
@pytest.mark.parametrize("part_number", IMMERSION_DESIGNS)
def test_it_warns_while_its_front_is_in_air_and_not_once_it_is_filled(part_number, turned_round):
    model = bench_with(part_number, turned_round)
    medium = design_medium(model.state.elements[0])

    # Placing it changes no medium (Rob, 2026-12-07)
    assert (model.state.source_medium, model.state.image_medium()) == ("air", "air")
    (warning,) = immersion_warnings(model.state)
    assert ("after it" if turned_round else "in front of it") in warning
    assert warning.endswith("holds Air: fill it with the Immersion tool → Water")

    model.set_gap_medium(front_gap(turned_round), medium)

    assert immersion_warnings(model.state) == []


def test_the_medium_on_its_back_does_not_count():
    model = bench_with(OLYMPUS_20X, turned_round=True)
    model.set_gap_medium(SOURCE_GAP_INDEX, design_medium(model.state.elements[0]))

    assert len(immersion_warnings(model.state)) == 1


@pytest.mark.parametrize("turned_round", [False, True], ids=["facing the source", "turned round"])
@pytest.mark.parametrize("part_number", IMMERSION_DESIGNS)
def test_the_immersion_tools_water_will_do(part_number, turned_round):
    # Rob, 2026-12-07: RayCrafter's Water (n_d 1.3334) for the patents' (n_d 1.333 to 1.33306)
    model = bench_with(part_number, turned_round)
    model.set_gap_medium(front_gap(turned_round), WATER)

    assert immersion_warnings(model.state) == []


def test_a_medium_far_from_its_water_is_not_its_medium():
    model = bench_with(OLYMPUS_20X)
    model.set_gap_medium(SOURCE_GAP_INDEX, "MODEL nd=1.34 Vd=55.79")

    assert len(immersion_warnings(model.state)) == 1


def test_get_summary_gives_the_warning():
    warnings = DesignTools(bench_with(OLYMPUS_20X)).get_summary()["warnings"]

    assert any("is designed for water" in warning for warning in warnings)


def test_an_ordinary_lens_has_no_design_medium():
    model = OpticalModel()

    assert design_medium(model.state.elements[0]) is None
    assert immersion_warnings(model.state) == []


def test_turned_round_it_focuses_a_beam_into_its_water_at_its_working_distance():
    # Excitation: the 40x's back aperture (O7.2 mm) filled by a collimated beam, focusing into
    # the patent's water after it at its working distance, 3.3 mm, with NA 0.8.
    model = bench_with(OLYMPUS_40X, turned_round=True)
    tools = DesignTools(model)
    model.set_fields_fill_stop(False)
    tools.set_field(0, diameter_mm=7.2, angle_deg=0.0, wavelength_nm=587.56)
    model.set_gap_medium(0, design_medium(model.state.elements[0]))

    model.autofocus(criterion="spot")

    state = model.state
    assert state.image_z - state.elements[0].back_z == pytest.approx(3.3, abs=0.005)
    optic = build_optic(state)
    optic.trace_generic(0.0, 0.0, 0.0, 1.0, 0.58756)  # the marginal ray
    sin_theta = np.hypot(float(optic.surfaces.L[-1][0]), float(optic.surfaces.M[-1][0]))
    assert medium_index(state.image_medium(), 587.56) * sin_theta == pytest.approx(0.8, abs=0.005)
    assert immersion_warnings(state) == []


def test_wavefront_autofocus_of_the_turned_round_40x_finds_the_spot_focus_from_any_start():
    # #321: the search began at the image plane wherever it was (164 mm for a collimated beam
    # into the lens) and drifted on along the axis, ending about 170 mm behind the lens.
    model = bench_with(OLYMPUS_40X, turned_round=True)
    tools = DesignTools(model)
    model.set_fields_fill_stop(False)
    tools.set_field(0, diameter_mm=7.2, angle_deg=0.0, wavelength_nm=520.0)
    model.set_gap_medium(0, design_medium(model.state.elements[0]))
    back_z = model.state.elements[0].back_z

    model.autofocus(criterion="spot")
    spot_mm = model.state.image_z - back_z
    found = []
    for start_mm in (1.0, 5.0, 164.0):
        model.state.image_z = back_z + start_mm
        model.autofocus(criterion="wavefront")
        found.append(model.state.image_z - back_z)

    assert spot_mm == pytest.approx(3.30, abs=0.01)
    assert found == pytest.approx([spot_mm] * 3, abs=0.05)
