"""The Newtonian telescope instrument at prime focus (#369, ``raycrafter.core.newtonian``).

Physics: the diagonal's size against a hand calculation, the paraboloid's spot on the axis and
its coma off it against the third-order values, the light the obstruction stops against its
area, and the fully illuminated field lit to its edge. Then the rules: the stop and the image
it brings, rebuilding on each input, refusals, and a project file.
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import instruments, newtonian
from raycrafter.core.analysis import trace_fast, transmitted
from raycrafter.core.detector import pupil_points
from raycrafter.core.element_drawing import obstruction_lines_mm
from raycrafter.core.folded_drawing import folded_drawing
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_rays,
    trace_reference_rays,
)
from raycrafter.core.state import BeamField, PlacedMirror, PlacedObstruction
from raycrafter.report import build_report_html

NEWTONIAN = newtonian.KIND.name
WAVELENGTH_NM = 550.0
# The default telescope: 200 mm f/5, L = D / 2 + 50 = 150 mm, d = 12.7 mm.
DIAMETER_MM, FOCAL_RATIO, FOCAL_LENGTH_MM, TO_FOCUS_MM, FIELD_MM = 200.0, 5.0, 1000.0, 150.0, 12.7


def telescope(**inputs) -> OpticalModel:
    """An empty bench with a Newtonian on it (obstruction 0, primary 1, diagonal 2)."""
    model = OpticalModel(empty=True)
    model.add_instrument(NEWTONIAN, inputs)
    for field in model.state.fields:
        field.wavelength_nm = WAVELENGTH_NM
    return model


def parts(model: OpticalModel) -> tuple[PlacedObstruction, PlacedMirror, PlacedMirror]:
    shadow, primary, diagonal = model.state.elements
    assert isinstance(shadow, PlacedObstruction)
    assert isinstance(primary, PlacedMirror) and isinstance(diagonal, PlacedMirror)
    return shadow, primary, diagonal


def shown(model: OpticalModel) -> dict[str, float]:
    return {result.name: result.value for result in instruments.instrument_results(model.state, 0)}


def beam(angle_x_deg: float = 0.0, angle_y_deg: float = 0.0) -> BeamField:
    return BeamField(
        diameter_mm=10.0,
        angle_deg=angle_y_deg,
        angle_x_deg=angle_x_deg,
        wavelength_nm=WAVELENGTH_NM,
    )


def lit_share(model: OpticalModel, angle_x_deg: float, angle_y_deg: float) -> float:
    """The share of a beam filling the primary that reaches the image, from rays spread evenly
    over the pupil."""
    state = model.state
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points(20000)
    launched, _ = launch_fields_reporting(
        state, [beam(angle_x_deg, angle_y_deg)], optic, pupil_x, pupil_y
    )
    return float(transmitted(trace_rays(optic, join_rays(launched))).mean())


def lost_at_diagonal(model: OpticalModel, angle_x_deg: float, angle_y_deg: float) -> float:
    """The share of the light the diagonal's outline stops: the light that reaches the image
    with a diagonal far too big to stop any, less that with the diagonal as built."""
    unlimited = copy.deepcopy(model)
    unlimited.state.elements[2].diameter_mm = 3 * DIAMETER_MM
    return lit_share(unlimited, angle_x_deg, angle_y_deg) - lit_share(
        model, angle_x_deg, angle_y_deg
    )


# ------------------------------------------------------------------ the diagonal by hand


def test_the_cones_width_by_hand():
    """d + (D - d) L / f: the ray from the rim of the primary (100 mm up, 1000 mm from the
    focus) to the top of the field (6.35 mm up) is 6.35 + 93.65 x 150 / 1000 = 20.3975 mm up
    150 mm in front of the focus."""
    width_mm = newtonian.cone_width_mm(DIAMETER_MM, FOCAL_LENGTH_MM, FIELD_MM, TO_FOCUS_MM)
    assert width_mm == pytest.approx(2 * 20.3975, abs=1e-12)
    # A point field: the cone to the focus, D L / f.
    assert newtonian.cone_width_mm(300.0, 1200.0, 0.0, 200.0) == pytest.approx(50.0)
    # A field as wide as the primary: a cylinder of light, d wide everywhere.
    assert newtonian.cone_width_mm(100.0, 500.0, 100.0, 120.0) == pytest.approx(100.0)


# By hand, D = 200 mm, d = 12.7 mm and L = 150 mm. The rim is F = f - 200^2 / (16 f) from the
# focus (997.5 mm at f/5, 595.833 mm at f/3); w = 12.7 + 187.3 x 150 / F, b = 187.3 / (2 F);
# the minor axis w / (1 - b^2) offset, w / (1 - b) centred.
F5, F3 = 997.5, 600.0 - 200.0**2 / 9600.0
W5, B5 = 12.7 + 187.3 * 150 / F5, 187.3 / (2 * F5)
W3, B3 = 12.7 + 187.3 * 150 / F3, 187.3 / (2 * F3)
HAND_DIAGONALS = [
    # (N, offset, minor axis mm)
    (5.0, "on", W5 / (1 - B5**2)),  # 41.23 mm
    (5.0, "off", W5 / (1 - B5)),  # 45.10 mm
    (3.0, "on", W3 / (1 - B3**2)),  # 61.37 mm
    (3.0, "off", W3 / (1 - B3)),  # 71.01 mm
]


@pytest.mark.parametrize(("focal_ratio", "offset", "minor_mm"), HAND_DIAGONALS)
def test_the_200_mm_examples(focal_ratio, offset, minor_mm):
    """200 mm, 1.25 inch eyepieces, L = 150 mm, the default d of half an inch. At f/5: 41.23 mm
    offset, 45.10 mm centred; at f/3: 61.37 and 71.01 mm. Worked by hand; no published
    calculator was used."""
    results = shown(telescope(focal_ratio=focal_ratio, offset=offset))
    assert results["minor_axis_mm"] == pytest.approx(minor_mm, rel=1e-12)
    assert results["diagonal_to_focus_mm"] == TO_FOCUS_MM


def test_the_minor_axis_holds_the_cones_section_on_the_face():
    """The section of the cone by the 45 degree face, seen along the axis: points y, z with
    y^2 + z^2 = (h + b y)^2, sampled round. Its furthest point from the axis is h / (1 - b)
    (the centred minor axis / 2); from the section's centre h b / (1 - b^2) it is
    h / (1 - b^2) (the offset one)."""
    half_mm, slope = W5 / 2, B5
    angle = np.linspace(0.0, 2 * np.pi, 100001)
    # On the ray at angle a from the axis, r = h + b r sin(a): r = h / (1 - b sin(a)).
    radius = half_mm / (1 - slope * np.sin(angle))
    y, z = radius * np.sin(angle), radius * np.cos(angle)
    inputs = {**newtonian.KIND.default_inputs(), "illuminated_field_mm": FIELD_MM}
    centred = newtonian.minor_axis_mm({**inputs, "offset": "off"}) / 2
    assert np.hypot(y, z).max() == pytest.approx(centred, rel=1e-9)
    offset = newtonian.minor_axis_mm(inputs) / 2
    centre = newtonian.offset_across_mm(inputs)
    assert np.hypot(y - centre, z).max() == pytest.approx(offset, rel=1e-9)


def test_the_offset_centres_the_cone_on_the_diagonal_by_hand():
    """h = 20.43271 mm (half the cone's width), b = (200 - 12.7) / 1995 = 0.0938847:
    h b / (1 - b^2) = 1.918327 / 0.991186 = 1.935387 mm across the axis, away from the
    focuser, and as far towards the primary; along the 45 degree face, sqrt(2) times that."""
    model = telescope()
    shadow, _primary, diagonal = parts(model)
    assert shown(model)["offset_across_mm"] == pytest.approx(1.935378, abs=1e-6)
    assert diagonal.offset_mm == pytest.approx(math.sqrt(2) * 1.935378, abs=1e-6)
    # The diagonal turns the light up (+y): its centre, and so its shadow, moves down.
    assert (shadow.centre_x_mm, shadow.centre_y_mm) == (0.0, pytest.approx(-1.935378, abs=1e-6))
    # A point field: the rule of thumb w / (4 N) with w = D L / F, to within 1 / (1 - b^2) and
    # F / f (b = D / (2 F)).
    point_field = shown(telescope(illuminated_field_mm=0.0))
    width_mm, slope = DIAMETER_MM * TO_FOCUS_MM / F5, DIAMETER_MM / (2 * F5)
    rule_of_thumb_mm = width_mm / (4 * FOCAL_RATIO)
    assert point_field["offset_across_mm"] == pytest.approx(
        rule_of_thumb_mm * (FOCAL_LENGTH_MM / F5) / (1 - slope**2)
    )
    off = telescope(offset="off")
    assert shown(off)["offset_across_mm"] == 0.0
    assert parts(off)[2].offset_mm == 0.0 and parts(off)[0].centre_y_mm == 0.0


def test_the_elements_are_where_the_unfolded_path_puts_them():
    """Shadow, then f - L to the primary, f - L to the diagonal, L to the focus."""
    model = telescope()
    shadow, primary, diagonal = parts(model)
    to_diagonal_mm = FOCAL_LENGTH_MM - TO_FOCUS_MM
    assert primary.z - shadow.z == pytest.approx(to_diagonal_mm)
    assert diagonal.z - primary.z == pytest.approx(to_diagonal_mm)
    assert model.state.image_z - diagonal.z == pytest.approx(TO_FOCUS_MM)
    assert primary.radius_mm == 2 * FOCAL_LENGTH_MM and primary.conic == -1.0
    assert primary.diameter_mm == DIAMETER_MM and primary.is_stop
    assert model.state.fields_fill_stop
    assert diagonal.incidence_deg == 45.0 and diagonal.half_length_mm == pytest.approx(
        math.sqrt(2) * diagonal.half_width_mm
    )
    assert shadow.diameter_mm == diagonal.diameter_mm  # the diagonal seen along the axis
    assert (shadow.vane_count, shadow.vane_width_mm) == (4, 1.0)


def test_the_folded_and_3d_views_leave_the_diagonals_shadow_out():
    """#513: in space the shadow is where the diagonal is, which is drawn; the straight side view
    keeps it. An obstruction that shades no mirror is drawn in all of them."""
    model = telescope()
    shadow = parts(model)[0]

    def drawn() -> tuple[bool, bool]:
        folded = folded_drawing(model.state, trace_fast(model.state).paths).elements[0]
        names = [item.name for item in model.build_scene().objects]
        return bool(folded.lines or folded.thin_lines), shadow.name in names

    assert obstruction_lines_mm(model.state, shadow).body is not None
    assert drawn() == (False, False)
    shadow.z += 5.0  # no longer where the diagonal is
    assert drawn() == (True, True)


# ------------------------------------------------------------------ the optics


def test_on_the_axis_the_spot_is_a_point_and_the_focus_is_f():
    summary = DesignTools(telescope()).get_summary()
    assert summary["effective_focal_length_mm"] == pytest.approx(FOCAL_LENGTH_MM, abs=1e-6)
    assert summary["f_number"] == pytest.approx(FOCAL_RATIO, abs=1e-6)
    assert summary["spots"][0]["rms_radius_um"] < 1e-3


@pytest.mark.parametrize("angle_deg", [0.25, 0.35])
def test_off_the_axis_the_coma_is_the_paraboloids(angle_deg):
    """Stop at the primary, object at infinity: sagittal coma theta f / (16 N^2), tangential
    three times that (third order; 0.35 % more tangential at f/5 is higher-order coma). Inside
    the fully illuminated field the diagonal and its shadow change nothing."""
    model = telescope()
    state = model.state
    optic = build_optic(state)
    pupil_x = np.array([0.0, 0.0, 0.0, 1.0, -1.0])
    pupil_y = np.array([0.0, 1.0, -1.0, 0.0, 0.0])
    launched, _ = launch_fields_reporting(state, [beam(0.0, angle_deg)], optic, pupil_x, pupil_y)
    # The chief ray meets the shadow: trace these rays as references, as Zemax does.
    rays = trace_reference_rays(optic, join_rays(launched))
    image_y_mm = np.asarray(rays.y, dtype=float)
    chief_mm = image_y_mm[0]
    tangential_um = 1e3 * (image_y_mm[1:3].mean() - chief_mm)
    sagittal_um = 1e3 * (image_y_mm[3:5].mean() - chief_mm)
    third_order_um = 1e3 * math.radians(angle_deg) * FOCAL_LENGTH_MM / (16 * FOCAL_RATIO**2)
    assert sagittal_um == pytest.approx(third_order_um, rel=2e-4)
    assert tangential_um == pytest.approx(3 * third_order_um, rel=5e-3)
    assert abs(chief_mm) == pytest.approx(
        FOCAL_LENGTH_MM * math.tan(math.radians(angle_deg)), rel=1e-6
    )


def test_the_obstruction_stops_its_share_of_the_area():
    """With no vanes the shadow stops (minor / D)^2 of the light; the vanes stop more."""
    model = telescope()
    ratio = shown(model)["obstruction_percent"] / 100
    assert ratio == pytest.approx(W5 / (1 - B5**2) / DIAMETER_MM)
    model.state.elements[0].vane_count = 0
    assert lit_share(model, 0.0, 0.0) == pytest.approx(1 - ratio**2, abs=2e-3)
    with_vanes = lit_share(telescope(), 0.0, 0.0)
    # Four vanes of 1 mm from the shadow's rim to the primary's: about 4 x 1 x 77 mm.
    vane_area_share = 4 * 1.0 * (DIAMETER_MM * (1 - ratio)) / 2 / (math.pi * 100.0**2)
    assert 1 - ratio**2 - with_vanes == pytest.approx(vane_area_share, abs=2e-3)


@pytest.mark.parametrize("direction", [(1, 0), (-1, 0), (0, 1), (0, -1)])
def test_the_fully_illuminated_field_is_fully_lit_to_its_edge(direction):
    """Within d / 2 of the axis the diagonal stops no light (under 0.1 % at the very edge, its
    size being exact); well beyond, it does."""
    model = telescope()
    edge_deg = math.degrees(math.atan(FIELD_MM / 2 / FOCAL_LENGTH_MM))
    for fraction in (0.0, 0.5, 1.0):
        angle_x, angle_y = (fraction * edge_deg * each for each in direction)
        assert lost_at_diagonal(model, angle_x, angle_y) < 1e-3
    angle_x, angle_y = (5 * edge_deg * each for each in direction)
    assert lost_at_diagonal(model, angle_x, angle_y) > 0.01


# Round the edge of the field, and on the axis.
EDGE_DIRECTIONS = [(0.0, 0.0)] + [
    (math.cos(angle), math.sin(angle)) for angle in np.radians(np.arange(0, 360, 45))
]


def worst_loss_at_field_edge(model: OpticalModel) -> float:
    """The most light the diagonal stops anywhere on the edge of the fully illuminated field."""
    inputs = model.state.instruments[1].inputs
    focal = newtonian.focal_length_mm(inputs)
    edge_deg = math.degrees(math.atan(float(inputs["illuminated_field_mm"]) / 2 / focal))
    return max(
        lost_at_diagonal(model, edge_deg * across, edge_deg * up) for across, up in EDGE_DIRECTIONS
    )


@pytest.mark.parametrize("focal_ratio", [3.0, 4.0, 5.0])
@pytest.mark.parametrize("offset", ["on", "off"])
def test_an_exact_diagonal_is_just_big_enough(focal_ratio, offset):
    """At its exact size the diagonal stops no light at the edge of the field, to the rays'
    sampling and the paraboloid's coma there (which bend a few rays at most 0.1 mm), and one
    3 % smaller does."""
    model = telescope(offset=offset, focal_ratio=focal_ratio)
    assert worst_loss_at_field_edge(model) < 1e-3
    model.state.elements[2].diameter_mm *= 0.97
    assert worst_loss_at_field_edge(model) > 1e-3


def test_without_the_offset_an_exact_diagonal_must_be_larger():
    """The offset one, centred, stops light at the edge of the field on the focuser's side."""
    offset = telescope()
    centred = telescope(offset="off")
    assert parts(centred)[2].diameter_mm > parts(offset)[2].diameter_mm
    parts(centred)[2].diameter_mm = parts(offset)[2].diameter_mm
    assert worst_loss_at_field_edge(centred) > 0.01


@pytest.mark.parametrize("focal_ratio", [3.0, 4.0, 5.0, 6.0, 8.0])
@pytest.mark.parametrize("offset", ["on", "off"])
def test_the_stock_default_never_vignettes_its_field(focal_ratio, offset):
    """To the rays' sampling and the paraboloid's coma at the field's edge (both under 1e-3)."""
    assert worst_loss_at_field_edge(telescope(offset=offset, focal_ratio=focal_ratio)) < 1e-3


# ------------------------------------------------------------------ the rules


def test_auto_l_is_the_tube_radius_and_focuser_height():
    assert shown(telescope(primary_diameter_mm=300.0))["diagonal_to_focus_mm"] == 200.0
    assert shown(telescope(diagonal_to_focus_mm=180.0))["diagonal_to_focus_mm"] == 180.0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"illuminated_field_mm": 30.0}, "field stops up to 27"),
        ({"diagonal_to_focus_mm": 90.0}, "more than half the primary diameter"),
        ({"focal_ratio": 2.0, "primary_diameter_mm": 25.0}, "less than the focal length"),
    ],
)
def test_inputs_that_make_no_telescope_are_refused(changes, message):
    model = telescope()
    before = copy.deepcopy(model.state)
    with pytest.raises(ValueError, match=message):
        model.set_instrument_inputs(0, changes)
    assert model.state == before


@pytest.mark.parametrize(
    "changes",
    [
        {"primary_diameter_mm": 250.0},
        {"focal_ratio": 4.0},
        {"barrel": "2 inch", "illuminated_field_mm": 40.0},
        {"illuminated_field_mm": 0.0},
        {"diagonal_to_focus_mm": 175.0},
        {"offset": "off"},
    ],
)
def test_every_input_change_rebuilds_it_with_the_image_at_its_focus(changes):
    model = telescope()
    model.set_instrument_inputs(1, changes)
    inputs = model.state.instruments[1].inputs
    assert all(inputs[name] == value for name, value in changes.items())
    shadow, primary, diagonal = parts(model)
    focal = newtonian.focal_length_mm(inputs)
    to_focus = newtonian.diagonal_to_focus_mm(inputs)
    assert primary.radius_mm == pytest.approx(2 * focal)
    assert diagonal.z - primary.z == pytest.approx(focal - to_focus)
    assert diagonal.diameter_mm == shadow.diameter_mm == newtonian.minor_axis_mm(inputs)
    assert (shadow.vane_count, shadow.vane_width_mm) == (4, 1.0)
    assert diagonal.offset_mm == pytest.approx(newtonian.offset_mm(inputs))
    assert model.state.image_z - diagonal.z == pytest.approx(to_focus)
    assert primary.is_stop
    model.autofocus()
    assert model.state.image_z - diagonal.z == pytest.approx(to_focus, abs=1e-3)


def test_a_rebuild_keeps_the_image_as_far_off_focus_as_it_was():
    model = telescope()
    model.state.image_z += 2.0  # defocused by hand
    model.set_instrument_inputs(0, {"focal_ratio": 6.0})
    diagonal = parts(model)[2]
    assert model.state.image_z - diagonal.z == pytest.approx(TO_FOCUS_MM + 2.0)


def test_a_bench_with_a_stop_keeps_it():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0, z=50.0))
    model.set_stop(0)
    model.add_instrument(NEWTONIAN, {})
    assert [element.is_stop for element in model.state.elements] == [True, False, False, False]


def test_the_recipe_and_its_elements_survive_a_project_file(tmp_path):
    model = telescope(focal_ratio=4.5, offset="off")
    path = tmp_path / "newtonian.raycrafter"
    model.save_project(path)
    reopened = OpticalModel(empty=True)
    reopened.load_project(path)
    assert reopened.state.instruments == model.state.instruments
    assert reopened.state.elements == model.state.elements
    assert reopened.state.image_z == model.state.image_z
    reopened.set_instrument_inputs(0, {"focal_ratio": 5.0})  # still live
    assert parts(reopened)[1].radius_mm == pytest.approx(2000.0)


def test_the_report_line_and_results():
    state = telescope().state
    line = instruments.describe(state, 1)
    assert line.startswith(
        "Newtonian telescope: Primary diameter = 200 mm, Focal ratio = 5, Eyepiece size = 1.25 inch"
    )
    assert "Secondary to focus = auto" in line and "diagonal = 41.23 mm" in line
    results = shown(telescope())
    assert results["illuminated_field_arcmin"] == pytest.approx(
        math.degrees(FIELD_MM / FOCAL_LENGTH_MM) * 60
    )
    assert results["focal_length_mm"] == FOCAL_LENGTH_MM and results["focal_ratio"] == FOCAL_RATIO


def test_the_report_has_its_chip():
    html = build_report_html(telescope())
    assert "Newtonian telescope: Primary diameter = 200 mm, Focal ratio = 5" in html


def test_scripts_build_and_change_one():
    bench = Bench(empty=True)
    kinds = [kind["kind"] for kind in bench.instrument_kinds()]
    assert NEWTONIAN in kinds
    built = bench.add_instrument(NEWTONIAN, primary_diameter_mm=150.0, focal_ratio=6.0)
    assert built.results["focal_length_mm"] == pytest.approx(900.0)
    changed = bench.set_instrument_inputs(0)
    rim_to_focus_mm = 900.0 - 150.0**2 / (16 * 900.0)
    width_mm = newtonian.cone_width_mm(150.0, rim_to_focus_mm, 12.7, 125.0)
    slope = (150.0 - 12.7) / (2 * rim_to_focus_mm)
    assert changed.results["minor_axis_mm"] == pytest.approx(width_mm / (1 - slope**2))


def test_the_dialogs_summary_says_what_the_inputs_make():
    inputs = newtonian.KIND.default_inputs()
    text = newtonian.summary(inputs)
    assert "Focal length 1000 mm, f/5" in text
    assert "Secondary 41.2 mm minor axis (21 % of D), offset 1.9 mm" in text
    assert "Plate scale 206 arcsec/mm; resolves 0.58 arcsec" in text
    assert "Useful magnification 29\u00d7 to 400\u00d7" in text
    assert "offset" not in newtonian.summary({**inputs, "offset": "off"})
    with pytest.raises(ValueError, match="less than the focal length"):
        newtonian.summary({**inputs, "diagonal_to_focus_mm": 2000.0})


def test_a_file_with_the_retired_inputs_opens(tmp_path):
    """#444: the diagonal's stock size and the spider were inputs; such files still open, with
    their elements as saved."""
    model = telescope()
    path = tmp_path / "newtonian.raycrafter"
    model.save_project(path)
    data = json.loads(path.read_text())
    data["instruments"][0]["inputs"] |= {
        "diagonal": "stock",
        "vane_count": 3.0,
        "vane_width_mm": 2.0,
    }
    path.write_text(json.dumps(data))
    reopened = OpticalModel(empty=True)
    reopened.load_project(path)
    assert reopened.state.instruments == model.state.instruments
    assert reopened.state.elements == model.state.elements
