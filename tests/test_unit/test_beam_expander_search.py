"""The search for a beam expander among catalogue lenses (#593), on a dozen lenses."""

import json
import math
from dataclasses import asdict, replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.control.tube_lens_worker import request_from_plain
from raycrafter.core.beam_profile import equivalent_airy_ratio
from raycrafter.core.examples import galilean_beam_expander
from raycrafter.core.expander_request import ExpanderRequest, checked_expander
from raycrafter.core.expander_search import (
    _bought_expander_note,
    _lenses_for,
    _task,
    find_beam_expanders,
)
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.state import BeamField
from raycrafter.core.wavefront import trace_wavefronts, with_quadrature
from raycrafter.core.wavefront_results import compute_psf
from tests.small_expander_table import PARTS, small_expander_catalog

NEAR_INFRARED_NM = (920.0, 980.0, 1040.0)
ASKED = ExpanderRequest(4.0, NEAR_INFRARED_NM, ratio=3.0, designs=4, as_built=False)


@pytest.fixture(scope="module")
def result():
    return find_beam_expanders(ASKED, small_expander_catalog())


def rebuilt(design) -> Bench:
    """A design built again with ordinary ``Bench`` calls, from its parts and gaps."""
    bench = Bench(empty=True)
    z_mm = 100.0
    for number, part in enumerate(design.parts):
        bench.add_lens(part.part_number, z_mm)
        if part.reversed:
            bench.flip_lens(number)
        z_mm = bench.state().elements[number].back_z + 1.0
    for number, gap_mm in enumerate(design.gaps_mm):
        bench.set_gap(number, gap_mm)
    bench.set_field(0, diameter_mm=6.0, wavelength_nm=980.0, vergence_dioptres=0.0, angle_deg=0.0)
    bench.set_beam_profile("gaussian", fill_factor=4.0 / 6.0)
    return bench


def test_the_designs_give_the_ratio_and_parallel_light(result):
    assert len(result.designs) >= 3
    assert {design.lens_count for design in result.designs} == {2, 3}
    for design in result.designs:
        expander = design.expander
        assert expander.ratio == pytest.approx(3.0, rel=0.05)
        if abs(expander.ratio / 3.0 - 1.0) > 0.003:
            assert any("times as wide, not 3" in note for note in design.notes)
        assert expander.inner_focus is None and expander.kind == "no focus"
        assert min(expander.strehl) > 0.95
        assert design.measures.light_through == 1.0
    assert result.designs[0].expander.ratio == pytest.approx(3.0, rel=0.01)  # the nearest first


def test_a_design_is_the_same_built_by_ordinary_bench_calls(result):
    for design in result.designs[:2]:
        bench = rebuilt(design)
        collimation = bench.collimation()
        ratio = collimation.output_diameter_mm / collimation.input_diameter_mm
        assert ratio == pytest.approx(design.expander.ratio, rel=1e-3)
        light = bench.state().fields[0]
        (wave,) = with_quadrature(
            bench.state(),
            [light],
            [w.against_plane_wave() for w in trace_wavefronts(bench.state(), [light], 33)],
        )
        strehl, _ = wave.strehl(over_quadrature=True)
        assert strehl == pytest.approx(design.expander.strehl[1], abs=1e-3)
        assert bench.dispersion().gdd_fs2 == pytest.approx(design.space_and_pulse.gdd_fs2)


def test_the_strehl_ratio_is_that_of_the_psf_of_parallel_light(result):
    # ``core.far_field`` (#596) is what the PSF tab shows of the design once it is opened
    design = result.designs[0]
    for number, strehl in enumerate(design.expander.strehl):
        shown = compute_psf(replace(design.state, selected_field_index=number))
        assert shown.far_field is not None
        assert shown.strehl == pytest.approx(strehl, abs=2e-3)


def test_the_programs_own_galilean_pair_is_found_at_its_gap():
    example = galilean_beam_expander()
    gap_mm = example.elements[1].z - example.elements[0].back_z
    others = tuple(part for part in PARTS if part not in ("LC1715", "LA1708"))
    found = find_beam_expanders(
        ExpanderRequest(
            2.5, (632.8,), ratio=4.0, any_coating=True, leave_out=others, as_built_builds=20
        ),
        small_expander_catalog(),
    )
    (design,) = found.designs
    assert [part.part_number for part in design.parts] == ["LC1715", "LA1708"]
    assert [part.reversed for part in design.parts] == [False, True]  # as in the example
    # The example's gap leaves the least divergence, the search's the least wavefront error
    assert design.gaps_mm[0] == pytest.approx(gap_mm, abs=0.05)
    assert design.expander.spacing_error_mm > 0.2
    built = design.measures.as_built
    assert built.builds == 20 and built.median_strehl > 0.95
    assert design.expander.spacing_travel_mm > 0.1  # the focal lengths are off by a per cent


def test_the_fast_code_agrees_with_raycrafter(result):
    request = checked_expander(ASKED)
    catalog = small_expander_catalog()
    lenses = _lenses_for(request, LensShapeTable(catalog))
    task = _task(request, lenses.oriented)
    design = next(each for each in result.designs if each.lens_count == 3)
    ways = [
        next(
            way
            for way in range(len(lenses.oriented))
            if lenses.parts[lenses.oriented.shape_index[way]].part_number == part.part_number
            and bool(lenses.oriented.reversed[way]) == part.reversed
        )
        for part in design.parts
    ]
    rays = task.trace(np.array([ways]), np.array([design.gaps_mm]))
    assert rays.rms_waves[0] == pytest.approx(design.expander.rms_wavefront_waves, abs=2e-3)
    assert abs(rays.gap_change_mm[0]) < 0.02  # RayCrafter set it to the same place
    # The edge of the beam has the ratio asked for, so the light near the axis has another one
    assert rays.ratio[0] == pytest.approx(3.0, rel=1e-3)
    on_axis = 3.0
    for _time in range(3):
        gaps_mm, _ = task.solved(np.array([ways]), ratio=on_axis)
        on_axis *= 3.0 / task.trace(np.array([ways]), gaps_mm).ratio[0]
    assert gaps_mm[0] == pytest.approx(design.gaps_mm, abs=0.3)
    assert task.fan[0][-1] == 1.0


def test_a_focus_is_had_only_if_asked_for():
    only = find_beam_expanders(replace(ASKED, focus="only", designs=2), small_expander_catalog())
    assert only.designs
    for design in only.designs:
        focus = design.expander.inner_focus
        assert focus is not None and focus.airy_radius_um > 1.0
        assert any("ionise the air" in note for note in design.notes)
    both = find_beam_expanders(replace(ASKED, focus="allowed", designs=3), small_expander_catalog())
    assert {design.expander.kind for design in both.designs} == {"no focus", "with a focus"}


def test_the_inner_focus_is_where_and_as_small_as_the_first_lens_makes_it():
    found = find_beam_expanders(replace(ASKED, focus="only"), small_expander_catalog())
    design = next(d for d in found.designs if d.expander.inner_focus.behind_lens == 1)
    focus = design.expander.inner_focus
    # Nearly: the back focal length for the focal length. A Gaussian's beam is lit 6 mm wide
    f_number = focus.distance_mm / 6.0
    airy_um = 1.22 * 0.98 * f_number * equivalent_airy_ratio(4.0 / 6.0)
    assert focus.airy_radius_um == pytest.approx(airy_um, rel=0.1)


def test_each_wavelength_may_have_its_own_spacing(result):
    each = find_beam_expanders(
        replace(ASKED, one_spacing=False, most_lenses=2), small_expander_catalog()
    )
    simple, together = each.simple_pair.expander, result.simple_pair.expander
    assert min(simple.strehl) > min(together.strehl)
    moves = simple.spacing_change_mm
    assert moves[0] < -0.1 and abs(moves[1]) < 0.02 and moves[2] > 0.1


def test_space_and_pulse_limits_hold():
    space = find_beam_expanders(
        replace(ASKED, free_space_mm=100.0, designs=3), small_expander_catalog()
    )
    assert space.designs
    assert all(max(d.space_and_pulse.free_between_mm) >= 100.0 for d in space.designs)
    pulse = find_beam_expanders(
        replace(ASKED, largest_gdd_fs2=300.0, designs=3), small_expander_catalog()
    )
    assert pulse.designs and all(d.space_and_pulse.gdd_fs2 <= 300.0 for d in pulse.designs)
    none = find_beam_expanders(
        replace(ASKED, free_space_mm=230.0, longest_mm=235.0), small_expander_catalog()
    )
    assert not none.designs and "THE FREE SPACE IS IN THE WAY" in " ".join(none.covered)
    outside = find_beam_expanders(
        replace(ASKED, free_space_mm=500.0, free_space_at="behind", most_lenses=2),
        small_expander_catalog(),
    )
    assert outside.designs and "the light is parallel: any space" in " ".join(outside.covered)


def test_a_reducer_is_the_expander_turned_round(result):
    reducer = find_beam_expanders(
        replace(ASKED, beam_in_mm=12.0, ratio=None, beam_out_mm=4.0, most_lenses=2),
        small_expander_catalog(),
    )
    lengths = [design.measures.length_mm for design in result.designs if design.lens_count == 2]
    assert reducer.designs[0].expander.ratio == pytest.approx(1.0 / 3.0, rel=0.01)
    assert min(abs(reducer.designs[0].measures.length_mm - length) for length in lengths) < 0.5


def test_it_says_what_it_compared_with_and_what_stood_in_the_way(result, tmp_path):
    assert result.simple_pair is not None and result.simple_pair.lens_count == 2
    assert any("simple lenses (" + result.simple_pair.name in each for each in result.covered)
    assert any("Thorlabs' GBE03-B" in note for note in result.comparison_notes)
    lines = result.table().splitlines()
    assert len(lines) == len(result.designs) + 2
    json.dumps(result.to_plain())
    plain = result.to_plain()["designs"][0]
    assert "focal_length_mm" not in plain and plain["expander"]["kind"] == "no focus"
    assert plain["in_words"].startswith("It makes the beam 3 times as wide")
    written = result.save_projects(tmp_path)
    assert len(written) == len(result.designs) + 1
    none = find_beam_expanders(
        replace(ASKED, ratio=20.0, longest_mm=30.0), small_expander_catalog()
    )
    assert not none.designs and "NO DESIGN" in none.covered[-1]


def test_a_stopped_search_answers_with_what_it_has():
    calls = []

    def stop() -> bool:
        calls.append(None)
        return len(calls) > 2

    stopped = find_beam_expanders(ASKED, small_expander_catalog(), stop=stop)
    assert stopped.stopped and any("STOPPED" in sentence for sentence in stopped.covered)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"ratio": None}, "Give the beam diameter"),
        ({"beam_out_mm": 10.0}, "not 10 mm"),
        ({"ratio": 1.0}, "needs no beam expander"),
        ({"ratio": 100.0}, "ratio must be"),
        ({"most_lenses": 4}, "from 2 to 3"),
        ({"focus": "maybe"}, "maybe"),
        ({"longest_mm": -1.0}, "greatest length"),
        ({"lens_width_factor": 0.5}, "as wide as the light"),
        ({"largest_diameter_mm": 5.0}, "wider beam needs"),
        ({"free_space_mm": 300.0, "longest_mm": 200.0}, "free space"),
    ],
)
def test_what_makes_no_sense_is_refused_with_the_reason(change, message):
    with pytest.raises(ValueError, match=message):
        checked_expander(replace(ASKED, **change))


def test_a_request_goes_to_the_worker_and_back_unchanged():
    for request in (ASKED, checked_expander(ASKED)):
        plain = json.loads(json.dumps(asdict(request)))
        assert request_from_plain(plain, ExpanderRequest) == request
    assert checked_expander(replace(ASKED, focus=True)).focus == "allowed"
    assert checked_expander(ASKED).beam_out_mm == 12.0


def test_bench_finds_and_opens_a_design():
    bench = Bench(empty=True)
    bench._catalog = small_expander_catalog()
    found = bench.find_beam_expander(4.0, ratio=3.0, most_lenses=2, designs=1, as_built=False)
    bench.open_found_design(found.designs[0])
    assert len(bench.state().elements) == 2
    assert isinstance(bench.state().fields[0], BeamField)
    # Lit out to 1.5 times its 1/e^2 width
    assert math.isclose(bench.state().fields[0].diameter_mm, 6.0)
    assert math.isclose(bench.state().gaussian_fill_factor, 4.0 / 6.0)


def test_a_part_to_leave_out_must_be_in_the_catalogue():
    with pytest.raises(ValueError, match="cannot be left out: NOSUCH"):
        find_beam_expanders(
            ExpanderRequest(4.0, (980.0,), ratio=3.0, leave_out=("NOSUCH",)),
            small_expander_catalog(),
        )


def test_the_builds_are_judged_at_every_wavelength():
    wavelengths_nm = (920.0, 950.0, 980.0, 1010.0, 1040.0)
    asked = replace(
        ASKED,
        wavelengths_nm=wavelengths_nm,
        as_built=True,
        as_built_builds=10,
        adjustments=False,
        most_lenses=2,
        designs=1,
    )
    best = find_beam_expanders(asked, small_expander_catalog()).designs[0]
    assert best.measures.as_built.wavelengths_nm == list(wavelengths_nm)


def test_the_bought_expanders_of_the_ratio_and_the_wavelengths_are_named():
    asked = checked_expander(replace(ASKED, ratio=5.0, beam_out_mm=None, wavelengths_nm=(780.0,)))
    assert "GBE05-B" in _bought_expander_note(asked)
    assert "GBE05-A" not in _bought_expander_note(asked)  # its coating ends below 780 nm
    assert "No beam expander" in _bought_expander_note(replace(asked, ratio=7.0))
