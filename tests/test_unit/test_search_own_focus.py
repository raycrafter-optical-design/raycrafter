"""Searches for scan lenses and relays whose focal plane may be curved (#646)."""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import fast_trace, focal_bow, scan_lens_search, tube_lens_search
from raycrafter.core.own_focus import ignores_field_curvature
from raycrafter.core.relay_request import RelayRequest, checked_relay, light_of
from raycrafter.core.scan_lens_adapter import joined_form, request_of
from raycrafter.core.scan_lens_request import ScanLensRequest, checked_scan
from raycrafter.core.scan_lens_search import find_scan_lenses
from raycrafter.core.scan_lens_task import even_focus
from raycrafter.core.search_forms import FLAT_FIELD, FOR_SCANNING, USED_FOR, tube_lens_form
from raycrafter.core.tube_lens_adapter import request_of as tube_request_of
from raycrafter.core.tube_lens_request import TubeLensRequest
from tests.small_scan_lens_table import ASKED, small_scan_catalog


def points(seed: int = 1) -> fast_trace.Traced:
    """Made-up designs whose wavefront errors change with the focus in a known way."""
    random = np.random.default_rng(seed)
    shape = (40, 3, 2)
    square, linear = random.uniform(0.5, 2.0, shape), random.normal(0.0, 1.0, shape)
    left = random.uniform(0.0, 0.2, shape)
    nothing = np.zeros(shape)
    return fast_trace.Traced(
        np.sqrt(left + linear**2 / square),
        np.zeros(40),
        np.ones(40),
        nothing.copy(),
        nothing.copy(),
        linear,
        square,
    )


def test_each_angle_and_colour_alone_keeps_only_what_no_focus_takes_out():
    traced = points()
    left = traced.rms_waves**2 - traced.focus_linear**2 / traced.focus_square
    even_focus(traced, own_focus=True, flat_field=False)
    np.testing.assert_allclose(traced.rms_waves**2, left, atol=1e-9)


@pytest.mark.parametrize("own_focus", [False, True])
def test_more_freedom_is_never_worse(own_focus):
    flat, free = points(), points()
    even_focus(flat, own_focus, flat_field=True)
    even_focus(free, own_focus, flat_field=False)
    assert (free.rms_waves.max(axis=(1, 2)) <= flat.rms_waves.max(axis=(1, 2)) + 2e-3).all()


def test_who_has_to_be_flat_unless_told_otherwise():
    assert TubeLensRequest(200.0, 20.0, 3.0, (550.0,)).flat_field
    assert not checked_scan(ScanLensRequest(50.0)).flat_field
    assert not light_of(checked_relay(RelayRequest(back_aperture_mm=20.0))).flat_field
    assert tube_lens_search._light(checked_scan(ScanLensRequest(50.0, flat_field=True))).flat_field


def test_the_forms_ask_and_an_older_search_was_judged_flat():
    form = joined_form()
    values = form.starting_values()
    assert values[FLAT_FIELD] is False and not request_of(values).flat_field
    assert request_of({**values, FLAT_FIELD: True}).flat_field
    older = {key: value for key, value in values.items() if key != FLAT_FIELD}
    assert request_of(older).flat_field
    tube = {**tube_lens_form().starting_values(), FLAT_FIELD: False}
    assert tube_request_of(tube).flat_field  # a camera is flat whatever the hidden row says
    assert not tube_request_of({**tube, USED_FOR: FOR_SCANNING}).flat_field


@pytest.fixture(scope="module")
def found():
    """The same search with a focal plane that may be curved, and with a flat one."""
    asked = replace(ASKED, as_built=True, as_built_builds=20, designs=2, most_lenses=2)
    return [
        find_scan_lenses(replace(asked, flat_field=flat), small_scan_catalog())
        for flat in (False, True)
    ]


def test_the_search_judges_as_asked_and_says_so(found):
    free, flat = (each.designs[0] for each in found)
    assert min(free.measures.strehl) >= min(flat.measures.strehl) - 0.01
    assert min(free.measures.strehl) >= min(free.measures.strehl_on_flat_plane)
    assert flat.measures.strehl_on_flat_plane == []
    assert "each in its own focus" in free.field_sentence()
    assert "on one flat plane" in flat.field_sentence()
    assert free.measures.bow_mm > 0.0 and flat.measures.bow_mm > 0.0
    assert free.to_plain()["bow_mm"] == pytest.approx(free.measures.bow_mm)


def test_the_builds_and_the_bench_are_judged_as_the_search(found):
    for result, free in zip(found, (True, False), strict=True):
        design = result.designs[0]
        built = design.measures.as_built
        assert built.design_strehl == pytest.approx(min(design.measures.strehl), abs=0.03)
        assert ignores_field_curvature(design.state) is free
        assert ignores_field_curvature(design.on_bench[0].state) is free


def test_the_bow_at_the_sample():
    assert focal_bow.at_sample_um(1.0) == pytest.approx(1330.0 * (15.0 / 200.0) ** 2)
    assert focal_bow.at_sample_um(-1.0, 100.0, 10.0) == pytest.approx(13.3)
    assert not focal_bow.is_large(10.0) and focal_bow.is_large(10.1)
    assert focal_bow.bow_words(12.0).startswith("LARGE") and "assumed" in focal_bow.bow_words(12.0)
    assert "your objective" in focal_bow.bow_words(3.0, 16.0, assumed=False)


def test_the_scan_lens_search_has_the_state_it_ranked(found):
    design = found[0].designs[0]
    light = tube_lens_search._light(found[0].request)
    again = scan_lens_search.measure_as_asked(design.state, light, small_scan_catalog())
    assert again.rms_wavefront_waves == pytest.approx(design.measures.rms_wavefront_waves, rel=0.05)
