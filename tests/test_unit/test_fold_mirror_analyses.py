"""Every read-only agent tool and every plot, with and without fold mirrors (#157).

A mirror bends nothing: it can only clip. So with mirrors too large to clip any light, every
result must be that of the same design without them, except for what the mirrors add on
purpose: the sentence about the image being turned over (an odd number of them), and the note
on losses and dispersion. The mirrors sit in front of, between and behind the lenses.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import re

import numpy as np
import pytest
from PIL import Image

from raycrafter.control.tool_names import READ_ONLY_TOOL_NAMES
from raycrafter.control.tools import DesignTools
from raycrafter.core import fold_mirrors, polychromatic
from raycrafter.core import mtf as mtf_module
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState
from raycrafter.report.figures import PLOT_KINDS

# Not compared: they list the design itself, or are about files and the catalogue.
NOT_COMPARED = {
    "get_design",
    "search_lenses",
    "get_lens",
    "get_parts_list",  # lists elements by index, which a mirror shifts
    "list_user_parts",
    "list_designs",
    "compare_designs",
    "get_plot",
    "get_image_simulation",  # compared as a plot
    "get_tolerances",  # lists lenses by element index, which a mirror shifts
    "run_tolerance_analysis",  # minutes long; it runs on c.wavefront, compared here
    "evaluate_errors",  # needs errors to evaluate
    "write_tolerance_report",  # needs a path
}
# Plots that draw the mirror itself.
DRAWS_THE_MIRRORS = {"ray_diagram", "teaching"}
MIRROR_ANCHORS = [{"name": "itself", "offset_mm": 0.0}]  # the one an element with no depth has
BIG_MM = 400.0  # a mirror this wide clips none of the light of these designs


def design(kind: str) -> OpticalState:
    """One of a few designs with no mirror: lenses at 100 mm (and 420 mm), image after them."""
    model = OpticalModel()
    model.state.elements = []
    model.add_lens("ACT508-200-A")
    state = model.state
    state.elements[0].z = 100.0
    state.source_gap_locked = False
    state.source_z = 20.0
    state.image_z = 310.0
    state.fields = [BeamField(diameter_mm=8.0), BeamField(diameter_mm=8.0, angle_deg=3.0)]
    state.selected_field_index = 1
    if kind == "two_lenses":
        model.insert_elements([model.make_lens("AC254-100-A", 420.0)])
        state.image_z = 900.0
    if kind == "stop":
        model.set_stop(0)
        state.fields_fill_stop = True
    if kind == "object":
        state.source_z = 10.0
        state.image_z = 900.0
        state.elements[0].z = 400.0
        state.fields = [
            ObjectPoint(numerical_aperture=0.05),
            ObjectPoint(height_y_mm=3.0, numerical_aperture=0.05),
        ]
    if kind in ("beam", "object"):  # so that the detector and back aperture results exist
        model.set_detector(shape="rectangle", width_mm=3.0, height_mm=2.0)
        model.set_back_aperture(0)
    return state


def with_mirrors(state: OpticalState, *places: tuple[float, float]) -> OpticalState:
    """A copy with a mirror too big to clip at each z, turning by the given angle."""
    folded = copy.deepcopy(state)
    for z, turn_deg in places:
        folded.elements.append(fold_mirrors.make_mirror(z, diameter_mm=BIG_MM, turn_deg=turn_deg))
    folded.elements.sort(key=lambda element: element.z)
    return folded


def tools_for(state: OpticalState) -> DesignTools:
    model = OpticalModel()
    model.state = state
    return DesignTools(model)


def without_additions(value):
    """A tool's result without what mirrors add on purpose or change by their place in the list
    of elements (every number after one: element and surface numbers, and names with them)."""
    if isinstance(value, str):
        return re.sub(r"\(element \d+\)", "(element N)", value)
    if isinstance(value, dict):
        value = {
            key: [e for e in each if e != MIRROR_ANCHORS] if key == "anchors" else each
            for key, each in value.items()
        }
        return {
            key: without_additions(each)
            for key, each in value.items()
            if key not in ("image_orientation", "element_index", "surface_number")
            and not key.startswith("element_indices")
        }
    if isinstance(value, list):
        return [
            without_additions(each)
            for each in value
            if not (isinstance(each, str) and "fold mirror" in each.lower())
        ]
    return value


def differences(left, right, path: str = "") -> list[str]:
    """Where two results differ (numbers to 1e-6 of their size)."""
    if isinstance(left, dict) and isinstance(right, dict):
        found = []
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                found.append(f"{path}.{key}: only in one")
            else:
                found += differences(left[key], right[key], f"{path}.{key}")
        return found
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return [f"{path}: {len(left)} against {len(right)} entries"]
        return [
            d
            for n, (a, b) in enumerate(zip(left, right))
            for d in differences(a, b, f"{path}[{n}]")
        ]
    if isinstance(left, float) and isinstance(right, float):
        close = math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-8)
        return [] if close else [f"{path}: {left} against {right}"]
    return [] if left == right else [f"{path}: {str(left)[:80]!r} against {str(right)[:80]!r}"]


def same_picture(left: bytes, right: bytes) -> bool:
    """Whether two PNGs show the same: rounding in the last digit may move an edge by a pixel."""
    if not (isinstance(left, bytes) and isinstance(right, bytes)):
        return left == right  # a refusal, which must be the same
    first, second = (
        np.asarray(Image.open(io.BytesIO(png)).convert("L"), int) for png in (left, right)
    )
    if first.shape != second.shape:
        return False
    return np.count_nonzero(abs(first - second) > 40) <= 2e-4 * first.size


def run(tools: DesignTools, name: str, *arguments):
    """A tool's result as plain JSON, or the error it raised."""
    try:
        result = getattr(tools, name)(*arguments)
    except Exception as error:  # a refusal is a result too
        return f"{type(error).__name__}: {error}"
    return result if isinstance(result, bytes) else json.loads(json.dumps(result))


CASES = {
    "beam, mirror in front": ("beam", [(50.0, 90.0)]),
    "beam, mirror behind": ("beam", [(200.0, 0.0)]),
    "beam, mirror behind, turned 37": ("beam", [(250.0, 37.0)]),
    "two lenses, mirror between": ("two_lenses", [(250.0, 90.0)]),
    "stop filled, mirror in front": ("stop", [(50.0, 0.0)]),
    "stop filled, mirror behind": ("stop", [(200.0, 90.0)]),
    "object points, mirror between lens and image": ("object", [(600.0, 90.0)]),
}
# Two mirrors (no turning over, so the plots carry no extra sentence) in front and behind.
PLOT_CASES = {
    "beam": ("beam", [(50.0, 90.0), (200.0, 0.0)]),
    "object points": ("object", [(100.0, 0.0), (600.0, 90.0)]),
    "stop filled": ("stop", [(50.0, 0.0), (200.0, 90.0)]),
}


@pytest.mark.parametrize("name", CASES)
def test_every_tool_gives_the_same_with_a_mirror_that_clips_nothing(name):
    kind, places = CASES[name]
    plain = design(kind)
    folded = with_mirrors(plain, *places)
    plain_tools, folded_tools = tools_for(plain), tools_for(folded)
    wrong = []
    for tool in READ_ONLY_TOOL_NAMES:
        if tool in NOT_COMPARED:
            continue
        found = differences(
            without_additions(run(plain_tools, tool)), without_additions(run(folded_tools, tool))
        )
        wrong += [f"{tool}{each}" for each in found]
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("name", PLOT_CASES)
def test_every_plot_is_the_same_with_mirrors_that_clip_nothing(name):
    kind, places = PLOT_CASES[name]
    plain = design(kind)
    plain_tools, folded_tools = tools_for(plain), tools_for(with_mirrors(plain, *places))
    different = [
        plot
        for plot in PLOT_KINDS
        if plot not in DRAWS_THE_MIRRORS
        and not same_picture(
            run(plain_tools, "get_plot", plot), run(folded_tools, "get_plot", plot)
        )
    ]
    if not same_picture(
        *(
            base64.b64decode(run(tools, "get_image_simulation")["png_base64"])
            for tools in (plain_tools, folded_tools)
        )
    ):
        different.append("get_image_simulation")
    assert not different


def test_the_comparison_notices_a_difference():
    plain = design("beam")
    clipping = copy.deepcopy(plain)
    clipping.elements.append(fold_mirrors.make_mirror(200.0, diameter_mm=5.0))
    assert differences(run(tools_for(plain), "get_psf"), run(tools_for(clipping), "get_psf"))


# ------------------------------------------------------------- one fault at a time


def beam_bench(mirrors=(), beam=None, image_z=307.2) -> OpticalState:
    """The ACT508-200-A at z = 100 mm with a beam and the mirrors given as (z, settings)."""
    state = design("beam")
    state.fields = [beam or BeamField(diameter_mm=8.0)]
    state.selected_field_index = 0
    state.image_z = image_z
    for z, settings in mirrors:
        state.elements.append(fold_mirrors.make_mirror(z, **settings))
    state.elements.sort(key=lambda element: element.z)
    return state


def passing_area_mm2(mirror, beam_radius_mm: float) -> float:
    """The area (mm2) of a collimated beam on the axis that gets through a mirror in front of
    the lens, by brute force: a grid of rays through ``launch_rays`` and ``trace_rays`` with the
    face tested by hand (``test_fold_mirrors.expected_passes``)."""
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import (
        launch_rays,
    )
    from tests.test_unit.test_fold_mirrors import expected_passes

    state = beam_bench([], BeamField(diameter_mm=2.0 * beam_radius_mm))
    optic = build_optic(state)
    step = 0.1
    grid = np.arange(-1.0 + step / 2.0, 1.0, step / beam_radius_mm)
    pupil_x, pupil_y = (each.ravel() for each in np.meshgrid(grid, grid))
    inside = pupil_x**2 + pupil_y**2 <= 1.0
    rays = launch_rays(state, state.fields[0], optic, pupil_x[inside], pupil_y[inside])
    x, y = (np.asarray(getattr(rays, name), dtype=float) for name in "xy")
    direction = np.stack([rays.L, rays.M, rays.N])
    # The rays start at the start of the axis (z = 0), parallel to it.
    passes = expected_passes(mirror, x, y, np.zeros_like(x), direction)
    return float(passes.sum()) * step**2


@pytest.mark.parametrize("turn_deg", [0.0, 37.0, 90.0, 200.0])
def test_f_number_of_a_beam_a_mirror_clips_does_not_depend_on_the_turn(turn_deg):
    """A round 14 mm mirror at 45 degrees passes an ellipse of 14 by 9.9 mm of a 24 mm beam."""
    from raycrafter.core import analysis

    mirror = fold_mirrors.make_mirror(50.0, shape="round", diameter_mm=14.0, turn_deg=turn_deg)
    state = beam_bench([(50.0, {"shape": "round", "diameter_mm": 14.0, "turn_deg": turn_deg})])
    state.fields = [BeamField(diameter_mm=24.0)]
    result = analysis.compute_f_number(state)
    # The circle of the same area as the part that gets through.
    equal_area_diameter = 2.0 * math.sqrt(passing_area_mm2(mirror, 12.0) / math.pi)
    assert equal_area_diameter == pytest.approx(
        math.sqrt(14.0 * 14.0 * math.cos(math.pi / 4)), rel=0.01
    )
    assert result.beam_is_clipped
    assert result.transmitted_beam_diameter == pytest.approx(equal_area_diameter, rel=0.015)
    assert result.f_number == pytest.approx(200.0 / equal_area_diameter, rel=0.015)


@pytest.mark.parametrize("turn_deg", [0.0, 90.0])
def test_a_slit_that_clips_in_one_direction_only_is_found_to_clip_the_beam(turn_deg):
    from raycrafter.core import analysis

    slit = {"shape": "rectangle", "width_mm": 2.0, "length_mm": 100.0, "turn_deg": turn_deg}
    result = analysis.compute_f_number(beam_bench([(280.0, slit)], BeamField(diameter_mm=20.0)))
    assert result.beam_is_clipped
    assert result.transmitted_beam_diameter < 19.0


def test_a_clipped_beams_mtf_swaps_tangential_and_sagittal_with_the_turn():
    """Turning the mirror by 90 degrees swaps the curves, and each is that of the pupil that
    gets through along its axis: the MTF is RayCrafter's own (#174), as the colour MTF is."""
    curves = {}
    for turn in (0.0, 90.0):
        state = beam_bench(
            [(50.0, {"shape": "round", "diameter_mm": 14.0, "turn_deg": turn})],
            BeamField(diameter_mm=24.0),
        )
        curves[turn] = mtf_module.compute_mtf(state)
        own = polychromatic.compute_polychromatic_mtf(state)
        for name in ("tangential", "sagittal", "limit_tangential", "limit_sagittal"):
            np.testing.assert_allclose(getattr(curves[turn], name), getattr(own, name), atol=1e-9)
    first, second = curves[0.0], curves[90.0]
    np.testing.assert_allclose(first.tangential, second.sagittal, atol=0.01)
    np.testing.assert_allclose(first.sagittal, second.tangential, atol=0.01)
    np.testing.assert_allclose(first.limit_tangential, second.limit_sagittal, atol=0.01)
    assert not np.allclose(first.tangential, first.sagittal, atol=0.05)  # the pupil is uneven


@pytest.mark.parametrize(
    "mirrors",
    [
        [(50.0, {"diameter_mm": 14.0})],
        [(200.0, {"diameter_mm": 14.0, "shape": "round"})],
        [(280.0, {"shape": "rectangle", "width_mm": 8.0, "length_mm": 100.0})],
    ],
)
def test_image_simulation_shades_where_a_mirror_clips_any_light(mirrors):
    """Refused until #392. How much light each place has: ``test_image_shadows``."""
    from raycrafter.core import image_simulation

    state = beam_bench(mirrors, BeamField(diameter_mm=20.0))
    plan = image_simulation.prepare_image_simulation(state, pixels=60)
    assert not plan.result.unavailable_reason
    assert [type(shadow).__name__ for shadow in plan.traced.shadows] == ["MirrorOutline"]
    assert image_simulation.render_image(plan).image.max() > 0.5


def test_image_simulation_with_a_mirror_that_clips_nothing_is_that_without_it():
    """Also where the field overfills the lens, which fills the aperture and used to try
    making the mirror the stop, and with no stop, which put the pivot on the mirror."""
    from raycrafter.core import image_simulation

    for beam in (BeamField(diameter_mm=20.0), BeamField(diameter_mm=30.0)):
        plain = image_simulation.compute_image_simulation(beam_bench([], beam), pixels=60)
        for z in (5.0, 50.0, 200.0):
            folded = image_simulation.compute_image_simulation(
                beam_bench([(z, {"diameter_mm": BIG_MM})], beam), pixels=60
            )
            assert not folded.unavailable_reason
            assert folded.notes == plain.notes
            np.testing.assert_allclose(folded.image, plain.image, atol=1e-9)


def test_the_picture_of_a_beam_clipped_in_x_only_would_be_wrong_by_rotation():
    """The old way (one radius turned round) showed full light where the mirror passes none:
    here the light of beams tilted in x and in y is not the same."""
    from raycrafter.core.field_launch import (
        launch_beam,
        pupil_points,
    )
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import (
        trace_rays,
    )

    state = beam_bench(
        [(280.0, {"shape": "rectangle", "width_mm": 8.0, "length_mm": 100.0})],
        BeamField(diameter_mm=20.0),
    )
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", 10)
    shares = {}
    for axis, (angle_x, angle_y) in {"x": (4.0, 0.0), "y": (0.0, 4.0)}.items():
        beam = BeamField(diameter_mm=20.0, angle_deg=angle_y, angle_x_deg=angle_x)
        rays = trace_rays(optic, launch_beam(state, beam, optic, pupil_x, pupil_y))
        shares[axis] = float((np.asarray(rays.i) > 0).mean())
    assert shares["x"] == 0.0 and shares["y"] > 0.9


@pytest.mark.parametrize("distance_mm", [0.3, 1.5, 5.0])
def test_psf_strehl_and_colour_mtf_do_not_need_the_mirror_to_be_far_behind_the_lens(distance_mm):
    """A mirror just in front of a slightly defocused image plane: the light is straight
    behind the lens, so the spot shrinks to an image as it does without the mirror."""
    from raycrafter.core import polychromatic, wavefront_results

    image_z = 307.2087 + 0.5
    plain = beam_bench([], BeamField(diameter_mm=5.0), image_z)
    folded = beam_bench([(image_z - distance_mm, {"diameter_mm": 100.0})], plain.fields[0], image_z)
    for state in (plain, folded):
        assert not wavefront_results.compute_psf(state).unavailable_reason
        assert not polychromatic.compute_polychromatic_mtf(state).unavailable_reason
    assert wavefront_results.compute_psf(folded).strehl == pytest.approx(
        wavefront_results.compute_psf(plain).strehl, abs=1e-6
    )


# ------------------------------------------------------- focal links and focusing


def relay_with_mirrors(*mirror_zs: float) -> OpticalModel:
    """A 4f relay of two ideal lenses (scan lens at 100, tube lens at 475 mm), the source
    plane on the first's F and the image plane on the second's F', with mirrors that clip
    nothing at the given z."""
    from tests.test_unit.test_focal_links import relay

    model = relay()
    for z in mirror_zs:
        model.insert_element(model.make_mirror(z, diameter_mm=BIG_MM))
    return model


def test_focal_links_look_through_mirrors_between_and_behind_the_lenses():
    from raycrafter.core.focal_links import focal_links, gap_notes

    plain = focal_links(relay_with_mirrors().state)
    for mirror_zs in ((250.0,), (250.0, 300.0), (600.0,)):
        state = relay_with_mirrors(*mirror_zs).state
        links = focal_links(state)
        assert [(link.plane, link.side, round(link.offset_mm, 6)) for link in links] == [
            (link.plane, link.side, round(link.offset_mm, 6)) for link in plain
        ]
        # The label of the image plane is on the gap in front of it, whatever is there.
        notes = gap_notes(state, point_out_near=False)
        assert sorted(note.text for note in notes.values()) == ["= F", "= F′"]
        image_gap_index = len(state.elements) - 1
        assert notes[image_gap_index].text == "= F′"


def test_put_back_on_focus_works_with_a_mirror_in_the_way():
    from raycrafter.core.focal_links import IMAGE, REAR, focal_links

    model = relay_with_mirrors(250.0, 600.0)
    plain = relay_with_mirrors()
    focus_z = model.state.image_z
    model.state.image_z += 5.0
    link = next(each for each in focal_links(model.state) if each.plane == IMAGE)
    assert not link.is_on and link.gap_index is not None
    model.put_back_on_focus([(IMAGE, None, REAR)])
    assert model.state.image_z == pytest.approx(focus_z)
    assert plain.state.image_z == pytest.approx(focus_z)


def test_autofocus_refuses_a_focus_in_front_of_a_mirror_but_analyses_see_it():
    from raycrafter.core import analysis, availability, focusing

    plain = beam_bench([], BeamField(diameter_mm=5.0), 310.0)
    folded = beam_bench([(309.0, {"diameter_mm": 100.0})], BeamField(diameter_mm=5.0), 310.0)
    focus = focusing.focus_z(plain)
    assert 307.0 < focus < 307.5  # 1.8 mm in front of the mirror
    with pytest.raises(ValueError, match="in front of a fold mirror"):
        focusing.focus_z(folded)
    spot = analysis.trace_spot(folded)
    assert focusing.real_focus_z(folded, spot) == pytest.approx(focus)
    assert availability.through_focus_reason(folded, spot) == ""


def test_the_teaching_overlays_measure_from_the_lenses():
    from raycrafter.core.overlays import compute_annotations

    plain = compute_annotations(beam_bench([], BeamField(diameter_mm=8.0)))
    for z in (50.0, 200.0):
        folded = compute_annotations(beam_bench([(z, {"diameter_mm": BIG_MM})]))
        for kind in ("efl", "ffd", "bfl", "working_distance"):
            assert folded.length(kind).label == plain.length(kind).label
            assert folded.length(kind).start_z_mm == pytest.approx(plain.length(kind).start_z_mm)
            assert folded.length(kind).end_z_mm == pytest.approx(plain.length(kind).end_z_mm)
        assert [plane.virtual for plane in folded.planes] == [p.virtual for p in plain.planes]


def test_the_open_aperture_sizes_are_the_same_with_a_mirror_that_clips_nothing():
    from raycrafter.core import analysis

    def with_iris(mirror_z=None):
        state = beam_bench([] if mirror_z is None else [(mirror_z, {"diameter_mm": BIG_MM})])
        model = OpticalModel()
        model.state = state
        model.insert_element(model.make_aperture(150.0))
        return state

    plain = analysis.trace_fast(with_iris()).aperture_open_diameters_mm
    for z in (50.0, 200.0):
        folded = analysis.trace_fast(with_iris(z)).aperture_open_diameters_mm
        assert sorted(folded.values()) == pytest.approx(sorted(plain.values()))
        assert list(plain.values())[0] > 0.0


# ------------------------------------------------- orientation, losses and dispersion


@pytest.mark.parametrize("count, turned", [(0, False), (1, True), (2, False), (3, True)])
def test_the_image_is_said_to_be_mirrored_after_an_odd_number_of_mirrors(count, turned):
    from raycrafter.core.fold_path import image_orientation_text

    state = beam_bench([(150.0 + 20.0 * n, {"diameter_mm": BIG_MM}) for n in range(count)])
    text = image_orientation_text(state)
    assert bool(text) is turned
    tools = tools_for(state)
    for name in ("get_psf", "get_footprint", "get_detector", "get_distortion", "get_back_aperture"):
        result = run(tools, name)
        assert isinstance(result, dict), (name, result)
        assert result.get("image_orientation", "") == text, name


def test_the_plots_and_the_picture_carry_the_sentence_only_for_an_odd_number():
    from raycrafter.core.fold_path import ORIENTED_PLOTS
    from raycrafter.report import figures

    for count, expected in ((1, True), (2, False)):
        state = beam_bench([(150.0 + 20.0 * n, {"diameter_mm": BIG_MM}) for n in range(count)])
        for kind in ("spot_diagram", "psf"):
            assert kind in ORIENTED_PLOTS
            texts = [t.get_text() for t in figures.draw_named_plot(state, kind).texts]
            assert any("mirrored" in text for text in texts) is expected, (kind, count)


def test_transmission_and_dispersion_say_mirrors_are_perfect_only_with_a_mirror():
    from raycrafter.core.dispersion import compute_dispersion
    from raycrafter.core.transmission import compute_transmission

    plain = beam_bench([])
    folded = beam_bench([(200.0, {"diameter_mm": BIG_MM})])
    for compute, word in (
        (compute_transmission, "lose no light"),
        (compute_dispersion, "no dispersion"),
    ):
        assert not any("mirror" in note for note in compute(plain).notes)
        assert sum(word in note for note in compute(folded).notes) == 1
    assert compute_transmission(folded).total == pytest.approx(compute_transmission(plain).total)
    assert compute_dispersion(folded).gdd_fs2 == pytest.approx(compute_dispersion(plain).gdd_fs2)
