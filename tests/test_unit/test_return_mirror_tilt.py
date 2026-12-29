"""The tilt of the mirror that sends the light back, as a build error and a tolerance (#588).

The physics is checked twice without RayCrafter's unfolding: against the same surfaces traced as they
stand in space, in and out, with a mirror really tilted (``traced_in_space``, written here from
Snell's law), and against 2 t f, how far the way back is shifted by a mirror in a lens's focus.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from optiland.rays import RealRays

from raycrafter.control.tools import DesignTools
from raycrafter.core import return_pass
from raycrafter.core.optic_builder import build_optic, glass
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.project_file import load_project, save_project
from raycrafter.core.state import OpticalState
from raycrafter.core.tolerance_analyses import evaluate_errors, run_tolerance_analysis
from raycrafter.core.tolerance_terms import error_terms
from raycrafter.core.tolerances import (
    lens_tolerances,
    return_mirror_tolerances,
    tolerance_set_summary,
)
from raycrafter.report.tolerance_report import build_tolerance_report
from tests.return_pass_benches import double_pass_bench, tools_for_empty_bench

WAVELENGTH_UM = 0.85
MIRROR = 3  # of ``double_pass_bench``
KEY = "return_mirror_tilt_deg"


def lens_and_mirror(gap_mm: float = 60.0) -> DesignTools:
    """An achromat and a flat mirror behind it, the light sent back through the lens."""
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0)
    tools.set_gap(0, gap_mm)
    tools.send_light_back(1)
    return tools


def some_rays() -> tuple[np.ndarray, np.ndarray]:
    """Points on the plane z = 0 and directions, all skew."""
    points = np.array([[0.0, 0.0, 0.0], [2.0, -1.0, 0.0], [-3.0, 2.5, 0.0], [0.5, 4.0, 0.0]])
    slopes = np.array([[0.0, 0.0], [0.004, 0.002], [-0.003, 0.006], [0.002, -0.005]])
    directions = np.column_stack([slopes, np.sqrt(1.0 - np.sum(slopes**2, axis=1))])
    return points, directions


def traced_unfolded(state: OpticalState) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``some_rays`` through RayCrafter's system: points on the image plane, directions there and
    optical paths."""
    points, directions = some_rays()
    optic = build_optic(state)
    z = -state.image_z + float(list(optic.surfaces)[-1].geometry.cs.z)
    ones = np.ones(len(points))
    rays = RealRays(
        points[:, 0], points[:, 1], z * ones, *directions.T.copy(), ones, WAVELENGTH_UM * ones
    )
    optic.surfaces.trace(rays)
    landed = np.column_stack([rays.x, rays.y])
    return landed, np.column_stack([rays.L, rays.M, rays.N]), np.asarray(rays.opd)


def traced_in_space(
    state: OpticalState, tilt_x_deg: float, tilt_y_deg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same for ``lens_and_mirror`` as it stands in space: the lens's spheres from the front, the
    tilted mirror, the same spheres from behind and the image plane at the lens's side. The light
    comes out along -z; directions are given with z turned round, as unfolded."""
    lens = state.elements[0]
    spheres, z, index_before = [], lens.z, 1.0  # (vertex z, radius, index in front, index behind)
    for surface in lens.surfaces_in_use():
        name = surface.material_after
        index_behind = 1.0 if name == "air" else float(np.ravel(glass(name).n(WAVELENGTH_UM))[0])
        spheres.append((z, surface.radius, index_before, index_behind))
        z, index_before = z + surface.thickness_after, index_behind
    point, direction = some_rays()
    path = np.zeros(len(point))

    def through(sphere, comes_back: bool) -> None:
        nonlocal point, direction, path
        vertex_z, radius, before, behind = sphere
        before, behind = (behind, before) if comes_back else (before, behind)
        centre = np.array([0.0, 0.0, vertex_z + radius])
        along = np.sum((point - centre) * direction, axis=1)
        inside = along**2 - np.sum((point - centre) ** 2, axis=1) + radius**2
        distances = np.stack([-along - np.sqrt(inside), -along + np.sqrt(inside)])
        crossing_z = point[:, 2] + distances * direction[:, 2]
        nearest = np.argmin(np.abs(crossing_z - vertex_z), axis=0)
        distance = np.take_along_axis(distances, nearest[None], axis=0)[0]
        point = point + distance[:, None] * direction
        path = path + before * distance
        normal = (point - centre) / radius
        normal *= np.sign(np.sum(normal * direction, axis=1))[:, None]  # along the light
        cosine = np.sum(normal * direction, axis=1)
        ratio = before / behind
        bent = np.sqrt(1.0 - ratio**2 * (1.0 - cosine**2)) - ratio * cosine
        direction = ratio * direction + bent[:, None] * normal

    def to_plane(vertex_z: float, normal: np.ndarray) -> None:
        nonlocal point, path
        distance = (vertex_z * normal[2] - point @ normal) / (direction @ normal)
        point = point + distance[:, None] * direction
        path = path + distance

    for sphere in spheres:
        through(sphere, comes_back=False)
    # The mirror's normal, turned about x and then about y by the right-hand rule
    tilt_x, tilt_y = math.radians(tilt_x_deg), math.radians(tilt_y_deg)
    normal = np.array(
        [
            math.cos(tilt_x) * math.sin(tilt_y),
            -math.sin(tilt_x),
            math.cos(tilt_x) * math.cos(tilt_y),
        ]
    )
    mirror_z = state.elements[1].z
    to_plane(mirror_z, normal)
    direction = direction - 2.0 * (direction @ normal)[:, None] * normal
    for sphere in reversed(spheres):
        through(sphere, comes_back=True)
    to_plane(2.0 * mirror_z - state.image_z, np.array([0.0, 0.0, 1.0]))
    return point[:, :2], direction * np.array([1.0, 1.0, -1.0]), path


@pytest.mark.parametrize(
    "tilts_deg", [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (-0.4, 0.0), (0.6, -0.3)]
)
def test_a_tilted_mirror_sends_the_light_where_it_goes_in_space(tilts_deg):
    state = lens_and_mirror().model.state
    build = perturbed(state, {1: ElementErrors(tilt_x_deg=tilts_deg[0], tilt_y_deg=tilts_deg[1])})
    landed, directions, paths = traced_unfolded(build)
    in_space = traced_in_space(state, *tilts_deg)
    np.testing.assert_allclose(landed, in_space[0], atol=1e-10)
    np.testing.assert_allclose(directions, in_space[1], atol=1e-12)
    # Paths against the first ray's, as a wavefront is
    np.testing.assert_allclose(paths - paths[0], in_space[2] - in_space[2][0], atol=1e-10)


def test_how_the_mirror_is_drawn_about_the_axis_changes_nothing():
    """``turn_deg`` turns only the outline of a mirror square to the axis."""
    state = lens_and_mirror().model.state
    errors = {1: ElementErrors(tilt_x_deg=0.6, tilt_y_deg=-0.3)}
    as_placed = traced_unfolded(perturbed(state, errors))
    state.elements[1].turn_deg = 37.0
    turned = traced_unfolded(perturbed(state, errors))
    np.testing.assert_allclose(turned[0], as_placed[0], atol=1e-11)


@pytest.mark.parametrize(("error", "axis", "sign"), [("tilt_x_deg", 1, 1), ("tilt_y_deg", 0, -1)])
def test_a_mirror_in_the_focus_shifts_the_way_back_by_twice_its_tilt(error, axis, sign):
    """The ray along the axis comes back parallel to it, 2 t f to the side."""
    tools = tools_for_empty_bench()
    tools.add_paraxial_lens(focal_length_mm=100.0, diameter_mm=25.0)
    tools.add_mirror(incidence_deg=0.0)
    tools.set_gap(0, 100.0)
    tools.send_light_back(1)
    tilt_deg = 10.0 / 60.0
    build = perturbed(tools.model.state, {1: ElementErrors(**{error: tilt_deg})})
    landed, directions, _paths = traced_unfolded(build)
    shift_mm = sign * 100.0 * math.tan(2.0 * math.radians(tilt_deg))  # 0.58 mm
    assert landed[0, axis] == pytest.approx(shift_mm, abs=1e-9)
    assert landed[0, 1 - axis] == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(directions[0], [0.0, 0.0, 1.0], atol=1e-12)


def test_the_parts_met_again_stay_where_they_are():
    state = double_pass_bench().model.state
    build = perturbed(state, {MIRROR: ElementErrors(tilt_x_deg=0.5, decentre_y_mm=0.3)})
    assert [e.z for e in build.elements] == [e.z for e in state.elements]
    assert build.image_z == state.image_z
    assert list(build.misalignments) == [state.elements[MIRROR].element_id]
    assert return_pass.difference(build) is None


def test_a_flat_mirror_that_sends_nothing_back_is_tilted_the_same():
    tools = double_pass_bench()
    tools.release_return_pass()
    build = perturbed(tools.model.state, {MIRROR: ElementErrors(tilt_x_deg=0.5)})
    assert list(build.misalignments) == [tools.model.state.elements[MIRROR].element_id]


# ------------------------------------------------------------------------------ the tolerance


def mirror_terms(state: OpticalState) -> list[tuple[str, float]]:
    return [(t.error, t.tolerance) for t in error_terms(state, []) if t.element_index == MIRROR]


def test_the_default_is_ten_arcminutes_about_x_and_y():
    state = double_pass_bench().model.state
    expected = [("tilt_x_deg", 10.0 / 60.0), ("tilt_y_deg", 10.0 / 60.0)]
    assert mirror_terms(state) == expected
    row = tolerance_set_summary(state)["return_mirror"]
    assert (row["element"], row["tilt_deg"], row["decentre_mm"]) == (MIRROR, 10.0 / 60.0, 0.0)
    assert "10′" in row["basis"]["tilt_deg"]


def test_it_is_edited_as_the_designs_or_as_the_mirrors():
    tools = double_pass_bench()
    assert tools.set_tolerances(return_mirror_tilt_deg=0.05)["return_mirror"]["tilt_deg"] == 0.05
    lens_tilt_deg = lens_tolerances(tools.model.state, 1).tilt_deg
    assert tools.set_element_tolerances(MIRROR, tilt_deg=0.2)["return_mirror"]["tilt_deg"] == 0.2
    assert lens_tolerances(tools.model.state, 1).tilt_deg == lens_tilt_deg
    with pytest.raises(ValueError, match="its tilt"):
        tools.set_element_tolerances(MIRROR, decentre_mm=0.1)
    with pytest.raises(ValueError, match="at least 0"):
        tools.set_tolerances(return_mirror_tilt_deg=-0.1)
    tools.set_element_tolerances(MIRROR, reset=True)
    assert return_mirror_tolerances(tools.model.state).tilt_deg == 10.0 / 60.0
    tools.set_tolerances(return_mirror_tilt_deg=0.0)
    assert mirror_terms(tools.model.state) == []
    tools.set_tolerances(return_mirror_tilt_deg=0.1, included_tolerances=["decentre_mm"])
    assert mirror_terms(tools.model.state) == []


def test_without_a_return_pass_the_mirror_has_the_tolerances_of_any_other():
    tools = double_pass_bench()
    tools.release_return_pass()
    assert "return_mirror" not in tools.get_tolerances()
    errors = [error for error, _tolerance in mirror_terms(tools.model.state)]
    moved = ["decentre_x_mm", "decentre_y_mm", "decentre_z_mm", "tilt_x_deg", "tilt_y_deg"]
    assert sorted(errors) == sorted([*moved, "gap_mm"])  # square to the axis: no turn
    tools.set_element_tolerances(MIRROR, tilt_deg=0.1)
    assert ("tilt_x_deg", 0.1) in mirror_terms(tools.model.state)


def test_it_is_saved_only_with_a_return_pass_or_when_it_is_not_the_default(tmp_path):
    path = tmp_path / "bench.raycrafter"
    tools = double_pass_bench()
    save_project(tools.model.state, path)
    assert KEY in path.read_text(encoding="utf-8")
    tools.release_return_pass()
    save_project(tools.model.state, path)
    assert KEY not in path.read_text(encoding="utf-8")
    assert load_project(path).tolerances.return_mirror_tilt_deg == 10.0 / 60.0
    tools.set_tolerances(return_mirror_tilt_deg=0.03)
    save_project(tools.model.state, path)
    assert load_project(path).tolerances.return_mirror_tilt_deg == 0.03


def test_the_analysis_and_its_report_have_it():
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-100-A")
    tools.autofocus()
    focus_mm = tools.model.state.image_z - tools.model.state.elements[0].back_z
    tools.add_mirror(incidence_deg=0.0)
    tools.set_gap(0, focus_mm)
    tools.add_paraxial_lens(focal_length_mm=100.0, diameter_mm=25.0)
    tools.send_light_back(1)
    tools.set_field(0, diameter_mm=5.0)
    tools.autofocus()
    tools.set_tolerances(included_tolerances=["tilt_deg"])
    result = run_tolerance_analysis(tools.model.state, monte_carlo=False)
    assert {(r.term.element_index, r.term.error) for r in result.sensitivity} >= {
        (1, "tilt_x_deg"),
        (1, "tilt_y_deg"),
    }
    assert not any("not included" in note for note in result.notes)
    page = build_tolerance_report(result, state=tools.model.state)
    assert "Flat mirror: tilt x" in page
    assert "<td>Flat mirror</td>" in page
    # A mirror in the focus shifts the beam that comes out; the lens behind brings it back to its focus
    assert (
        evaluate_errors(tools.model.state, {1: ElementErrors(tilt_x_deg=0.1)})[
            "axis_image_shift_um"
        ]
        < 5.0
    )


@pytest.mark.parametrize("mount", ["thorlabs_parts", "custom_machined"])
def test_the_lenses_mount_leaves_the_return_mirrors_tilt(mount):
    """#259: how the lenses are held says nothing about the mirror's own mount."""
    tools = double_pass_bench()
    tools.set_tolerances(mount=mount)
    assert tools.get_tolerances()["return_mirror"]["tilt_deg"] * 60.0 == pytest.approx(10.0)
    tools.set_tolerances(return_mirror_tilt_deg=0.05)
    result = tools.set_tolerances(mount=mount)
    assert result["mount"] == mount and result["return_mirror"]["tilt_deg"] == 0.05
