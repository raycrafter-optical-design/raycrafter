"""The search downhill within limits (#593), on problems whose answers are known."""

import numpy as np
import pytest

from raycrafter.core.gap_descent import Limits, Place, descend

NO_LIMIT = Limits(np.array([-1.0]), 1e4)


def lowest(place_of, start, shortest, longest):
    """The place descend gets to, and how many it looked at."""
    seen = []

    def look(at):
        place = place_of(at)
        seen.append((place.height, tuple(at)))
        return place

    descend(look, np.array(start), np.array(shortest), np.array(longest))
    return np.array(min(seen)[1]), len(seen)


def test_a_straight_problem_takes_one_step():
    matrix = np.array([[1.0, 2.0], [0.0, 1.0], [1.0, 0.0]])
    wanted = np.array([3.0, 4.0])
    end, looks = lowest(
        lambda at: Place(matrix @ (at - wanted), (NO_LIMIT,)), [1.0, 1.0], [0.0, 0.0], [9.0, 9.0]
    )
    assert end == pytest.approx(wanted, abs=1e-5) and looks <= 10


def test_it_ends_on_the_edge_of_its_range():
    end, _looks = lowest(
        lambda at: Place(at - np.array([-5.0, 3.0]), (NO_LIMIT,)),
        [4.0, 9.0],
        [1.0, 1.0],
        [9.0, 9.0],
    )
    assert end == pytest.approx([1.0, 3.0], abs=1e-6)


def test_it_slides_along_a_limit_that_bends():
    """The nearest place to (10, 0) outside a circle about it is reached along the circle: here the
    point of the circle about the origin, radius 5, that is nearest to (3, 9), from (5, 0)."""
    target = np.array([3.0, 9.0])
    end, looks = lowest(
        lambda at: Place(at - target, (Limits(np.array([np.hypot(*at) - 5.0]), 1e6),)),
        [5.0, 0.0],
        [-9.0, -9.0],
        [9.0, 9.0],
    )
    assert end == pytest.approx(5.0 * target / np.hypot(*target), abs=1e-3)
    assert looks < 200


def test_the_first_group_of_limits_counts_most():
    """x >= 6 comes before x <= 2, whatever the residuals want."""

    def place(at):
        return Place(
            at, (Limits(np.array([6.0 - at[0]]), 1e8), Limits(np.array([at[0] - 2.0]), 1e4))
        )

    end, _looks = lowest(place, [3.0], [0.0], [9.0])
    assert end == pytest.approx([6.0], abs=1e-5)


def test_limits_that_add_up_share_what_must_be_missed():
    """x >= 6 and 3 x <= 6 miss least together at x = 2, where the worst of them would be least at
    3."""

    def place(add_up):
        def at_gaps(at):
            values = np.array([6.0 - at[0], 3.0 * at[0] - 6.0])
            return Place(np.zeros(1), (Limits(values, 1e4, add_up=add_up),))

        return at_gaps

    assert lowest(place(True), [5.0], [0.0], [9.0])[0] == pytest.approx([2.0], abs=1e-4)
    assert lowest(place(False), [5.0], [0.0], [9.0])[0] == pytest.approx([3.0], abs=1e-4)


def test_it_turns_back_from_where_there_is_nothing():
    calls = []

    def look(at):
        calls.append(float(at[0]))
        return None if at[0] > 5.0 else Place(at - 9.0, (NO_LIMIT,))

    descend(look, np.array([1.0]), np.array([0.0]), np.array([20.0]))
    assert max(at for at in calls if at <= 5.0) == pytest.approx(5.0, abs=0.05)
