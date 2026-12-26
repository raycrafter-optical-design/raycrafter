"""What the optimiser's form starts with (#593): the likeliest task, and the gaps by name."""

import pytest

from raycrafter.core import gaps
from raycrafter.core.design_form import (
    design_now,
    gap_choices,
    likeliest_task,
    starting_magnification,
)
from raycrafter.core.design_request import (
    COLLIMATE_SOURCE,
    EXPAND,
    FOCUS_TO_SPOT,
    RELAY,
    TASKS,
    DesignRequest,
    checked_request,
)
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState
from tests.return_pass_benches import double_pass_bench

BEAM = BeamField(diameter_mm=4.0)
POINT = ObjectPoint(numerical_aperture=0.05)


def bench(*lenses: tuple[float, float], light=BEAM, image_z: float) -> OpticalState:
    """Ideal lenses, each given by its focal length and place (mm), from a source at 0."""
    return OpticalState(
        elements=[make_paraxial_lens(focal_mm, z) for focal_mm, z in lenses],
        fields=[light],
        source_z=0.0,
        image_z=image_z,
        source_gap_locked=False,
    )


@pytest.mark.parametrize(
    ("state", "task"),
    [
        (bench((50.0, 100.0), (150.0, 300.0), image_z=400.0), EXPAND),
        # Lenses 10 mm too far apart, with the image plane at the far focus that this gives.
        (bench((50.0, 100.0), (150.0, 310.0), image_z=2710.0), EXPAND),
        # Far from adjusted, and no focus on the image plane.
        (bench((50.0, 100.0), (150.0, 250.0), image_z=300.0), EXPAND),
        (bench((50.0, 100.0), image_z=150.0), FOCUS_TO_SPOT),
        (bench((50.0, 100.0), image_z=110.0), FOCUS_TO_SPOT),
        (bench((100.0, 100.0), (50.0, 150.0), image_z=175.0), FOCUS_TO_SPOT),
        (bench((50.0, 50.0), (100.0, 200.0), light=POINT, image_z=300.0), RELAY),
        (bench((50.0, 80.0), (100.0, 200.0), light=POINT, image_z=250.0), RELAY),
        (bench((50.0, 50.0), light=POINT, image_z=100.0), COLLIMATE_SOURCE),
    ],
)
def test_the_likeliest_task(state, task):
    assert likeliest_task(state) == task


def test_what_the_bench_does_now_has_its_magnification_and_length():
    expander = bench((50.0, 100.0), (150.0, 300.0), image_z=400.0)
    now = design_now(expander, EXPAND)
    assert now.magnification == pytest.approx(3.0) and now.length_mm == pytest.approx(200.0)
    relay = bench((50.0, 50.0), (100.0, 200.0), light=POINT, image_z=300.0)
    now = design_now(relay, RELAY)
    assert now.magnification == pytest.approx(2.0) and now.length_mm == pytest.approx(300.0)
    assert now.targets == ()


@pytest.mark.parametrize(
    ("state", "task", "expected"),
    [
        (bench((50.0, 100.0), (150.0, 300.0), image_z=400.0), EXPAND, 3.0),
        # f = 150 mm, the light from a point 1 or 20 mm too near to it: the beam of 3 times 4 mm is
        # 6 mm / sqrt(2) RMS, which over 150^2 / 1 mm is 0.19 mrad, and over 150^2 / 20 mm 3.8 mrad.
        (bench((50.0, 100.0), (150.0, 299.0), image_z=400.0), EXPAND, 3.0),
        (bench((50.0, 100.0), (150.0, 280.0), image_z=400.0), EXPAND, None),
        (bench((50.0, 50.0), (100.0, 200.0), light=POINT, image_z=300.0), RELAY, 2.0),
        (bench((50.0, 50.0), (100.0, 200.0), light=POINT, image_z=270.0), RELAY, None),
        (bench((50.0, 100.0), image_z=150.0), FOCUS_TO_SPOT, None),  # it has none
    ],
)
def test_the_magnification_starts_from_the_bench_only_if_it_is_adjusted(state, task, expected):
    start = starting_magnification(design_now(state, task))
    assert start == (None if expected is None else pytest.approx(expected, rel=0.03))


def test_gaps_are_named_by_the_parts_and_say_why_they_cannot_move():
    state = bench((50.0, 100.0), (150.0, 300.0), (80.0, 350.0), image_z=430.0)
    state.elements[0].label = "Scan lens"
    state.elements[1].locked_to_next = True
    choices = gap_choices(state, FOCUS_TO_SPOT)
    names = [element.name for element in state.elements]
    assert [choice.name for choice in choices] == [
        "Source plane → Scan lens",
        f"Scan lens → {names[1]}",
        f"{names[1]} → {names[2]}",
        f"{names[2]} → image plane",
    ]
    assert [choice.index for choice in choices] == [gaps.SOURCE_GAP_INDEX, 0, 1, 2]
    assert choices[1].length_mm == pytest.approx(200.0)
    assert [choice.problem is None for choice in choices] == [True, True, False, True]
    assert "locked" in choices[2].problem
    # A beam is the same wherever it starts, so its way to the first lens is not ticked.
    assert [choice.suggested for choice in choices] == [False, True, False, True]
    assert "autofocus" in gap_choices(state, EXPAND)[3].problem
    state.fields = [POINT]
    assert gap_choices(state, RELAY)[0].suggested
    assert gap_choices(state, RELAY)[0].name == "Object → Scan lens"


def test_what_the_form_offers_is_what_a_request_may_have():
    for state in (
        bench((50.0, 100.0), (150.0, 300.0), image_z=400.0),
        double_pass_bench().model.state,
    ):
        for task in TASKS:
            for choice in gap_choices(state, task):
                asked = DesignRequest(task, (choice.index, 0))
                if choice.problem is None and choice.index != 0:
                    try:
                        checked_request(state, asked)
                    except ValueError as error:
                        assert "Only" in str(error)  # the task, not the gap


def test_a_gap_met_twice_is_listed_once():
    state = double_pass_bench().model.state
    indices = [choice.index for choice in gap_choices(state, FOCUS_TO_SPOT)]
    assert len(indices) < len(state.elements) + 1 and len(set(indices)) == len(indices)
