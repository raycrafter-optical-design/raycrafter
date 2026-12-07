"""An immersion objective's medium on the bench (#318): filled when placed first, else a warning."""

import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.immersion import design_medium, immersion_warnings
from raycrafter.core.materials import WATER
from raycrafter.core.model import OpticalModel
from raycrafter.lenscatalog import other

IMMERSION_DESIGNS = sorted(part for part, entry in other.load_lenses().items() if entry.immersion)
OLYMPUS_20X = "OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4"


def bench_with(part_number: str) -> OpticalModel:
    """An empty bench with the design added (as ``add_lens``), so first and facing the source."""
    model = OpticalModel(empty=True)
    DesignTools(model).add_lens(part_number)
    return model


def test_every_immersion_design_is_known():
    assert len(IMMERSION_DESIGNS) == 8


@pytest.mark.parametrize("part_number", IMMERSION_DESIGNS)
def test_placed_first_it_fills_the_source_gap_and_never_goes_unwarned(part_number):
    model = bench_with(part_number)
    medium = design_medium(model.state.elements[0])

    assert medium is not None and medium.startswith("MODEL nd=1.333")
    assert model.state.source_medium == medium
    assert immersion_warnings(model.state) == []

    model.set_gap_medium(SOURCE_GAP_INDEX, "air")  # the user empties the gap

    (warning,) = immersion_warnings(model.state)
    assert "designed with its object in water" in warning and "holds Air" in warning


def test_turned_round_its_object_side_is_behind_it():
    model = bench_with(OLYMPUS_20X)

    model.flip_lens(0)

    (warning,) = immersion_warnings(model.state)
    assert "Olympus 20x 0.94W" in warning


def test_placed_behind_another_lens_it_fills_nothing_and_warns():
    model = OpticalModel()  # the default design: an ACT508-200-A
    DesignTools(model).add_lens(OLYMPUS_20X)

    assert model.state.source_medium == "air"
    assert len(immersion_warnings(model.state)) == 1


def test_a_medium_the_user_chose_is_kept():
    model = OpticalModel(empty=True)
    model.set_gap_medium(SOURCE_GAP_INDEX, WATER)
    DesignTools(model).add_lens(OLYMPUS_20X)

    assert model.state.source_medium == WATER
    assert len(immersion_warnings(model.state)) == 1  # RayCrafter's water is not the patent's


def test_get_summary_gives_the_warning():
    model = bench_with(OLYMPUS_20X)
    model.set_gap_medium(SOURCE_GAP_INDEX, "air")

    warnings = DesignTools(model).get_summary()["warnings"]

    assert any("designed with its object in water" in warning for warning in warnings)


def test_an_ordinary_lens_has_no_design_medium():
    model = OpticalModel()

    assert design_medium(model.state.elements[0]) is None
    assert immersion_warnings(model.state) == []
