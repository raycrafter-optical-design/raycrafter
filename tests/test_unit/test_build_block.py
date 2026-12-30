"""How far parts may be off when they are built: one block and the same numbers everywhere (#611)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from raycrafter.core.build_limits import (
    LENS,
    LENS_ALONG,
    OBJECTIVE_LIMITS,
    SCANNER_LIMITS,
    TILT,
    BuildLimits,
    limit_rows,
    limits_of,
)
from raycrafter.core.collection_bench_form import build_rows
from raycrafter.core.collection_build_errors import BuildErrors, errors_of
from raycrafter.core.mount_presets import (
    CUSTOM_MACHINED,
    MOUNT,
    MOUNT_PRESETS,
    OWN_MOUNT,
    THORLABS_PARTS,
)
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.placement import make_objective
from raycrafter.core.state import OpticalState
from raycrafter.core.tolerance_set import (
    DEFAULT_OBJECTIVE_DECENTRE_MM,
    ToleranceSet,
    tolerances_from_file,
    tolerances_to_file,
)
from raycrafter.core.tolerances import lens_tolerances, set_tolerances


def test_every_place_starts_with_the_same_numbers():
    limits, errors, defaults = BuildLimits(), BuildErrors(), ToleranceSet()
    lenses = (THORLABS_PARTS.decentre_mm, THORLABS_PARTS.gap_mm, THORLABS_PARTS.tilt_deg * 60.0)
    assert (limits.lens_mm, limits.lens_along_mm, limits.tilt_arcmin) == pytest.approx(lenses)
    assert (errors.lens_mm, errors.lens_along_mm, errors.tilt_arcmin) == pytest.approx(lenses)
    assert (defaults.decentre_mm, defaults.gap_mm, defaults.tilt_deg * 60.0) == pytest.approx(
        lenses
    )
    assert SCANNER_LIMITS.lens_mm == limits.lens_mm
    objective = DEFAULT_OBJECTIVE_DECENTRE_MM
    assert objective == 1.0
    assert (
        OBJECTIVE_LIMITS.source_mm == errors.objective_mm == defaults.objective_decentre_mm == 1.0
    )


@pytest.mark.parametrize("rows", [limit_rows(), build_rows()])
def test_the_kind_of_mount_is_asked_with_its_numbers_and_own_ones_only_if_wanted(rows):
    (mounted,) = next(row for row in rows if row.name == "Lenses held in").boxes
    assert [key for key, _words in mounted.choices] == [*MOUNT_PRESETS, OWN_MOUNT]
    assert "0.15 mm" in mounted.choices[0][1] and "0.05 mm" in mounted.choices[1][1]
    hidden = [row for row in rows if row.shown and not row.shown({MOUNT: mounted.start})]
    assert [row.name for row in hidden] == ["Lenses off by", "Lenses tilted by"]
    assert all(row.shown({MOUNT: OWN_MOUNT}) for row in hidden)


def test_the_mount_gives_the_numbers():
    typed = {LENS: 0.3, LENS_ALONG: 0.2, TILT: 4.0}
    machined = limits_of({**typed, MOUNT: CUSTOM_MACHINED.key}, "Beam")
    assert (machined.lens_mm, machined.lens_along_mm, machined.tilt_arcmin) == (0.05, 0.1, 3.0)
    for values in ({**typed, MOUNT: OWN_MOUNT}, typed):  # the last: saved before it was asked
        own = limits_of(values, "Beam")
        assert (own.lens_mm, own.lens_along_mm, own.tilt_arcmin) == (0.3, 0.2, 4.0)
    errors = errors_of({"build_lens_mm": 0.3, MOUNT: CUSTOM_MACHINED.key})
    assert (errors.lens_mm, errors.tilt_arcmin) == (0.05, 3.0)
    assert errors_of({"build_lens_mm": 0.3}).lens_mm == 0.3


def test_an_objective_has_a_mount_of_its_own():
    state = OpticalState(
        elements=[make_objective(AplanaticObjective(focal_length_mm=10.0, numerical_aperture=0.8))]
    )
    found = lens_tolerances(state, 0)
    assert found.decentre_mm == 1.0 and "own mount" in found.basis["decentre_mm"]
    set_tolerances(state, objective_decentre_mm=0.2)
    assert lens_tolerances(state, 0).decentre_mm == 0.2


def test_the_file_keeps_it_where_it_was_changed():
    plain = tolerances_to_file(ToleranceSet(), [])
    assert "objective_decentre_mm" not in plain
    assert tolerances_from_file(plain, [], "here").objective_decentre_mm == 1.0
    changed = tolerances_to_file(replace(ToleranceSet(), objective_decentre_mm=0.3), [])
    assert tolerances_from_file(changed, [], "here").objective_decentre_mm == 0.3
