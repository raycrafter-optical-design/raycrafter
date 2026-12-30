"""Quality against number of lenses (#593): which design stands for each number, and what is said."""

from types import SimpleNamespace

from raycrafter.core.collection_results import LIGHT_RULE
from raycrafter.core.lens_counts import lens_count_advice, lens_count_table, quality_by_lens_count


def design(name: str, strehl: float, error: float = 0.005, length_mm: float = 100.0, built=True):
    parts = [SimpleNamespace(vendor="V", part_number=part) for part in name.split("+")]
    as_built = SimpleNamespace(median_error=error) if built else None
    return SimpleNamespace(
        name=name,
        parts=parts,
        score=(1 if built else 0, strehl),
        measures=SimpleNamespace(
            as_built=as_built,
            strehl=[0.99, strehl + 0.01],
            transmission=[0.97, 0.95],
            length_mm=length_mm,
        ),
        space_and_pulse=SimpleNamespace(gdd_fs2=1200.0),
    )


def advice(*designs, beside=(), searched=(1, 2, 3)) -> str:
    return lens_count_advice(quality_by_lens_count(designs, beside, searched))


def test_a_lens_that_adds_little_is_not_worth_it():
    text = advice(design("a", 0.45), design("a+b", 0.90), design("a+b+c", 0.93))
    assert "0.45 as built; adding a second is needed, as it increases this to 0.90." in text
    assert "Adding a third is not worthwhile, as it only increases this from 0.90 to 0.93." in text
    assert text.endswith("Best design with fewer lenses: a+b.")


def test_a_third_lens_is_compared_with_what_was_chosen_before():
    text = advice(design("a", 0.70), design("a+b", 0.73), design("a+b+c", 0.77))
    assert "second is not worthwhile, as it only increases this to 0.73" in text
    assert "third is worthwhile, as it increases this from 0.70 to 0.77" in text
    assert text.endswith("Best design: a+b+c.")
    assert "Adding a third gains nothing." in advice(design("a+b", 0.9), design("a+b+c", 0.8))


def test_a_lens_that_adds_very_much_is_needed_even_if_it_is_not_enough():
    assert "adding a second is needed, as it increases this to 0.74" in advice(
        design("a", 0.07), design("a+b", 0.74)
    )


def test_a_gain_that_so_few_builds_cannot_tell_goes_to_fewer_lenses():
    text = advice(design("a+b", 0.80, error=0.04), design("a+b+c", 0.87, error=0.04))
    assert "too close to call" in text and "fewer lenses: a+b." in text


def test_of_designs_as_good_the_shortest_stands_for_its_number():
    longer, shorter = design("a+b", 0.900, length_mm=200.0), design("c+c", 0.895, length_mm=90.0)
    rows = quality_by_lens_count([longer, shorter], [], [2, 3])
    assert rows[1].name == "c+c" and rows[1].different_parts == 1 and rows[1].compared == 2
    assert rows[1].light_passed == 0.95 and rows[1].gdd_fs2 == 1200.0


def test_a_design_that_is_listed_stands_before_another_as_good():
    longer, shorter = design("a+b", 0.900, length_mm=200.0), design("c+c", 0.895, length_mm=90.0)
    rows = quality_by_lens_count([longer, shorter], [], [2, 3], listed=[longer])
    assert (rows[1].name, rows[1].position) == ("a+b", 1)


def test_what_was_not_searched_is_said_to_be_so():
    single = design("a", 0.5)
    rows = quality_by_lens_count([design("a+b", 0.9)], [(single, "the best single achromat")], [2])
    assert [row.searched for row in rows] == [False, True, False]
    assert rows[0].note == "not searched: this is the best single achromat"
    assert rows[2].strehl is None and rows[2].note == "not searched"
    text = lens_count_advice(rows)
    assert "Three lenses: not searched." in text
    assert "(One lens not searched: this is the best single achromat.)" in text
    table = lens_count_table(rows).splitlines()
    assert len(table) == 4 and table[3].endswith("not searched")
    impossible = quality_by_lens_count([design("a+b", 0.9)], [], [2], {1: "cannot expand a beam"})
    assert impossible[0].note == "cannot expand a beam"


def test_without_builds_they_are_compared_on_paper():
    text = advice(design("a+b", 0.80, built=False), design("a+b+c", 0.95, built=False))
    assert (
        "0.81 on paper; adding a third is worthwhile, as it increases this to 0.96" in text
        and "as built" not in text
    )
    assert lens_count_advice([]) == ""


def test_a_search_ended_early_does_not_say_that_there_is_no_design():
    rows = quality_by_lens_count([design("a+b", 0.9)], [], [2, 3], ended=True)
    assert "ended before" in rows[2].note and "none was found" not in rows[2].note


def onto_detector(share: float, *lenses: str):
    return SimpleNamespace(
        lenses=lenses,
        name=" + ".join(lenses),
        score=share,
        ranking=share,
        suppliers=("V",) * len(lenses),
        length_mm=100.0,
    )


def light_advice(*shares: float, most: int = 5) -> str:
    designs = [onto_detector(each, *"abcde"[: 2 + n]) for n, each in enumerate(shares)]
    counts = range(2, 2 + len(shares))
    rows = quality_by_lens_count(designs, [], counts, counts=counts, rule=LIGHT_RULE)
    return lens_count_advice(rows, LIGHT_RULE, most)


def test_onto_a_detector_a_lens_is_judged_by_points_of_light():
    text = light_advice(0.60, 0.70, 0.71)
    assert text.startswith(
        "Two lenses capture up to about 60 % of the light; adding a third is worthwhile, as it "
        "increases this to 70 %. Adding a fourth makes little difference (71 %)."
    )
    assert text.endswith("fewer lenses: a + b + c.")
    assert "it only increases this to 63 %" in light_advice(0.600, 0.628)


def test_a_gain_that_two_searches_may_differ_by_is_about_the_same():
    """Two searches of one scene with four lenses gave 92 and 90 %; a Strehl ratio moves less."""
    for other in (0.90, 0.92, 0.94):
        assert "Adding a third makes little difference" in light_advice(0.92, other)
    assert "only increases this to 93 %" in light_advice(0.90, 0.926)
    assert "gains nothing" in light_advice(0.92, 0.89)
    text = advice(design("a", 0.847), design("a+b", 0.857))
    assert "Adding a second makes little difference (0.86)." in text


def test_a_further_lens_is_suggested_only_if_the_last_was_worth_it_and_more_are_possible():
    assert "Further lenses may gain more." in light_advice(0.60, 0.70)
    assert "Further" not in light_advice(0.60, 0.61)
    assert "Further" not in light_advice(0.60, 0.70, most=3)
