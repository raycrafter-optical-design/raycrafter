"""What the form says of how much a search tries (#620)."""

import pytest

from raycrafter.core import collection_adapter, search_coverage
from raycrafter.core.search_forms import EXPANDER, ONTO_DETECTOR, PHANTOM_PATH, SCAN_LENS, TUBE_LENS
from raycrafter.core.source_forms import IMAGING


def said(key, **values):
    form = collection_adapter.joined_form().starting_values() if key == ONTO_DETECTOR else {}
    return " ".join(
        search_coverage.coverage_words(key, {**form, "cubes": True, "most_lenses": 2, **values})
    )


@pytest.mark.parametrize("key", [PHANTOM_PATH, ONTO_DETECTOR, SCAN_LENS])
def test_many_lenses_are_not_exhaustive(key):
    assert "not exhaustive" in said(key, most_lenses=4).lower()


def test_no_search_claims_more_than_it_does():
    assert "not" in said(IMAGING, most_lenses=3).lower()
    assert "not for three" in said(EXPANDER, most_lenses=3)
    for key in (PHANTOM_PATH, TUBE_LENS, EXPANDER, IMAGING, SCAN_LENS):
        assert search_coverage.SAME_AGAIN in said(key) or "same" in said(key)


def test_what_is_said_fits_the_number_of_lenses():
    assert "pair" not in said(IMAGING, most_lenses=1)
    assert "gap in between" not in said(TUBE_LENS) and "gap in between" in said(IMAGING)
    assert "exchanged" in said(SCAN_LENS, most_lenses=3)
