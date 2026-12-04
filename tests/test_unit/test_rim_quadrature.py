"""The lit part of a lattice cut by a rim, as triangles (#261), against shapes with known areas
and integrals."""

import numpy as np
import pytest

from raycrafter.core.rim_quadrature import lit_triangles


def _disc_lattice(samples_across: int, centre_x: float = 0.0):
    """A square lattice over [-1, 1]^2 with the points inside the unit disc (centred at
    ``centre_x``) lit, and a ``locate`` that finds its edge exactly along a side."""
    line = np.linspace(-1.0, 1.0, samples_across)
    columns, rows = np.meshgrid(line, line)
    lit = (columns - centre_x) ** 2 + rows**2 <= 1.0

    def locate(lit_point: np.ndarray, unlit_point: np.ndarray) -> np.ndarray:
        start = np.column_stack(
            [line[lit_point[:, 1].astype(int)], line[lit_point[:, 0].astype(int)]]
        )
        end = np.column_stack(
            [line[unlit_point[:, 1].astype(int)], line[unlit_point[:, 0].astype(int)]]
        )
        along = end - start
        offset = start - np.array([centre_x, 0.0])
        # |offset + t along|^2 = 1, the root in (0, 1].
        a = np.sum(along**2, axis=1)
        b = 2.0 * np.sum(offset * along, axis=1)
        c = np.sum(offset**2, axis=1) - 1.0
        return (-b + np.sqrt(b**2 - 4.0 * a * c)) / (2.0 * a)

    return lit, locate, line


def _integral(lit_part, line: np.ndarray, samples_across: int, function) -> float:
    """The integral of ``function(x, y)`` over the lit part, as ``PupilWave.nodes`` takes it: each
    triangle's area times the function at the mean of its corners."""
    size = samples_across
    step = line[1] - line[0]
    lattice_x = np.tile(line, size)  # point number = row * size + column
    lattice_y = np.repeat(line, size)
    start, end = lit_part.edge_from, lit_part.edge_to
    along = lit_part.edge_fraction[:, None]
    at = start + along * (end - start)
    edge_x = np.interp(at[:, 1], np.arange(size), line)
    edge_y = np.interp(at[:, 0], np.arange(size), line)
    x = np.concatenate([lattice_x, edge_x])[lit_part.triangles].mean(axis=1)
    y = np.concatenate([lattice_y, edge_y])[lit_part.triangles].mean(axis=1)
    return float(np.sum(lit_part.areas * function(x, y)) * step**2)


def test_a_lattice_with_all_its_points_lit_is_whole():
    lit = np.ones((9, 9), dtype=bool)

    lit_part = lit_triangles(lit, lambda lit_point, unlit_point: np.empty(0))

    assert lit_part.areas.sum() == pytest.approx(8 * 8)  # cells
    assert len(lit_part.edge_fraction) == 0


def test_a_lattice_with_no_light_has_no_triangles():
    lit_part = lit_triangles(np.zeros((9, 9), dtype=bool), lambda a, b: np.empty(0))

    assert lit_part.areas.size == 0


@pytest.mark.parametrize("centre_x", [0.0, 0.07])
def test_the_area_of_a_disc_is_pi_to_a_few_parts_in_a_thousand(centre_x):
    # The lattice stops at the disc's top and bottom (a tangent, which a ring of points beyond it
    # would continue), so the sliver beyond the lattice edge is what is missing.
    samples_across = 33
    lit, locate, line = _disc_lattice(samples_across, centre_x)

    lit_part = lit_triangles(lit, locate)

    step = line[1] - line[0]
    assert lit_part.areas.sum() * step**2 == pytest.approx(
        np.pi, rel=2e-3 if centre_x == 0.0 else 6e-3
    )


def test_the_edge_samples_lie_on_the_edge():
    samples_across = 17
    lit, locate, line = _disc_lattice(samples_across)

    lit_part = lit_triangles(lit, locate)

    at = lit_part.edge_from + lit_part.edge_fraction[:, None] * (
        lit_part.edge_to - lit_part.edge_from
    )
    x = np.interp(at[:, 1], np.arange(samples_across), line)
    y = np.interp(at[:, 0], np.arange(samples_across), line)
    np.testing.assert_allclose(np.hypot(x, y), 1.0, atol=1e-12)


def test_a_steep_integrand_converges_towards_the_exact_value_at_the_edge():
    # The integral of r^8 over the unit disc is 2 pi / 10. The rays of a wavefront's rim are
    # where it is steepest: counting a grid's points whole (the staircase) moves this by a
    # share of a cell of the rim, which does not shrink steadily with the grid.
    exact = 2.0 * np.pi / 10.0
    errors = []
    staircase_errors = []
    for samples_across in (17, 33, 65, 129):
        lit, locate, line = _disc_lattice(samples_across)
        lit_part = lit_triangles(lit, locate)
        errors.append(
            abs(
                _integral(lit_part, line, samples_across, lambda x, y: (x**2 + y**2) ** 4) / exact
                - 1
            )
        )
        columns, rows = np.meshgrid(line, line)
        staircase = np.sum(((columns**2 + rows**2) ** 4)[lit]) * (line[1] - line[0]) ** 2
        staircase_errors.append(abs(staircase / exact - 1))

    assert errors[-1] < 2e-3
    assert errors[2] < 0.5 * errors[1]  # second order: a halved step cuts the error by four
    assert errors[-1] < 0.25 * staircase_errors[-1]
