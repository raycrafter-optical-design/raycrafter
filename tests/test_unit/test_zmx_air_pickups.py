"""A material picked up from a surface in air is air, not Zemax's placeholder glass (#585)."""

from pathlib import Path

import pytest

from raycrafter import Bench
from raycrafter.core.zmx_errors import read_zmx_text, without_air_pickups

ACHROMAT = Path(__file__).parents[1] / "data" / "zemax" / "achromat.zmx"
PLACEHOLDER = "1.5 40 0 0 0 0 0 0"


def _with_glass_line(text: str, surface: int, glass_line: str) -> str:
    """The text with a ``GLAS`` line on a surface that has none."""
    start = text.index(f"SURF {surface}\n")
    end = text.find("SURF ", start + 5)
    block = text[start:] if end < 0 else text[start:end]
    assert "GLAS" not in block
    return text.replace(block, block.rstrip("\n") + f"\n  GLAS {glass_line}\n", 1)


def _surfaces_in_air(text: str) -> list[int]:
    blocks = text.split("SURF ")[1:]
    return [number for number, block in enumerate(blocks) if "GLAS" not in block]


def test_a_material_picked_up_from_air_is_air(tmp_path):
    text = read_zmx_text(ACHROMAT)
    in_air = _surfaces_in_air(text)
    behind_the_lens = [number for number in in_air if number > 1][0]
    path = tmp_path / "picked_up.zmx"
    path.write_text(
        _with_glass_line(text, behind_the_lens, f"___BLANK 2 {in_air[0]} {PLACEHOLDER}"),
        encoding="utf-16",
    )
    plain, picked_up = Bench(empty=True), Bench(empty=True)

    plain.load_zmx(str(ACHROMAT))
    picked_up.load_zmx(str(path))

    assert picked_up.state().elements[0].surfaces == plain.state().elements[0].surfaces
    assert picked_up.spots()[0].rms_radius == pytest.approx(plain.spots()[0].rms_radius)


def test_a_chain_of_pickups_is_followed_and_a_glass_is_kept():
    text = (
        "SURF 0\nSURF 1\n  GLAS ___BLANK 1 0 1.52 64 0\n"
        f"SURF 2\n  GLAS ___BLANK 2 0 {PLACEHOLDER}\n"
        f"SURF 3\n  GLAS ___BLANK 2 2 {PLACEHOLDER}\n"
        "SURF 4\n  GLAS ___BLANK 2 1 1.52 64 0\n"
        "SURF 5\n  GLAS N-BK7 2 1 0 0\n"
        f"SURF 6\n  GLAS ___BLANK 2 6 {PLACEHOLDER}\n"
    )

    kept = without_air_pickups(text)

    assert "SURF 2\nSURF 3\nSURF 4\n" in kept  # air, and air picked up from it
    assert "GLAS ___BLANK 2 1 1.52 64" in kept and "GLAS N-BK7 2 1" in kept
    assert "SURF 6\n  GLAS ___BLANK 2 6" in kept  # of itself: not known to be air
