"""The short tags a drawing of the bench puts by its mirrors.

A **scanner** is called what a microscopist calls it: by the name the user gave it, else "X galvo",
"Y galvo" or "resonant" (from the catalogue), or "X scanner" for a scanning mirror that is no
catalogue part. X and Y are the design's own axes, whichever section is drawn: an X scanner sweeps
the light along x. The part number is left to the parts list and the window's hover tag. The two
mirrors of a close-coupled pair share one tag, "X and Y galvos", as two would cover each other.

A **fold mirror** gets no tag where the drawing shows which way it turns the light: it is then
seen edge on, at its angle. Only one that turns the light out of the plane drawn, seen face on,
says so ("turns light away from you"), and an off-axis parabola says what it is.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from raycrafter.core import scanners
from raycrafter.core.section_view import Y_SECTION, drawn_element
from raycrafter.core.state import OpticalState, PlacedMirror

PAIR_MAX_GAP_MM = 40.0  # two scanners closer than this, with nothing between them, are one pair
ALONG_AXIS_DEG = 1.0  # a scan this near x or y is called an x or a y scan
OUT_OF_PLANE_COSINE = 0.1  # a turn leaning more than this out of the drawing's plane is told
RETURN_MIRROR = "return mirror"
PARABOLIC_MIRROR = "parabolic mirror"


@dataclass(frozen=True)
class MirrorTag:
    """One tag: the elements it names (their places on the bench) and its text."""

    indices: tuple[int, ...]
    text: str


def scan_axis(mirror: PlacedMirror) -> str:
    """The axis a scanning mirror sweeps the light along, "X" or "Y"; "" if it is neither."""
    along_x, along_y = scanners.scan_direction(mirror)
    limit = math.cos(math.radians(ALONG_AXIS_DEG))
    if abs(along_x) >= limit:
        return "X"
    return "Y" if abs(along_y) >= limit else ""


def scanner_kind(mirror: PlacedMirror) -> str:
    """What a scanning mirror is: "galvo" or "resonant" for a catalogue part, else "scanner"."""
    entry = scanners.part_entry(mirror)
    return "scanner" if entry is None else entry.kind


def given_name(mirror: PlacedMirror) -> str:
    """The name the user gave a scanning mirror; "" if it has none, or only the part number that
    placing it gave it ("GVS002 fast")."""
    assert mirror.scan is not None
    label = mirror.label or ""
    part = mirror.scan.part
    return "" if part is not None and label.startswith(part.part_number) else label


def scanner_name(mirror: PlacedMirror) -> str:
    """What a drawing calls a scanning mirror: its given name, "X galvo", "resonant", ..."""
    name, kind = given_name(mirror), scanner_kind(mirror)
    if name or kind == "resonant":
        return name or kind
    return f"{scan_axis(mirror)} {kind}".strip()


def scanner_pair_name(first: PlacedMirror, second: PlacedMirror) -> str:
    """What a drawing calls two scanners close together: "X and Y galvos", or both names."""
    first_name, second_name = scanner_name(first), scanner_name(second)
    kind = scanner_kind(first)
    named = given_name(first) or given_name(second)
    if named or kind == "resonant" or scanner_kind(second) != kind:
        return f"{first_name} and {second_name}"
    axes = list(dict.fromkeys(axis for axis in (scan_axis(first), scan_axis(second)) if axis))
    return f"{' and '.join(axes)} {kind}s".strip()


def turn_text(drawn: PlacedMirror) -> str:
    """Which way a mirror turns the light out of the plane drawn, "" if it stays in it. ``drawn`` is
    the mirror as the section draws it, where +x runs away from the viewer (``section_view``)."""
    away = math.cos(math.radians(drawn.turn_deg))
    if abs(away) <= OUT_OF_PLANE_COSINE:
        return ""
    return "turns light away from you" if away > 0.0 else "turns light towards you"


def fold_tag_text(drawn: PlacedMirror, turns_shown: bool = False) -> str:
    """The tag of a mirror that does not scan, "" for none (module docstring): "mirror, light
    back" for a curved one or a flat one at normal incidence."""
    if not drawn.is_off_axis and (drawn.is_curved or drawn.is_normal_incidence):
        return "mirror, light back"
    turn = "" if turns_shown else turn_text(drawn)
    if drawn.is_off_axis:
        return f"{PARABOLIC_MIRROR}, {turn}" if turn else PARABOLIC_MIRROR
    return turn


def mirror_tags(
    state: OpticalState, section: str = Y_SECTION, turns_shown: bool = False
) -> list[MirrorTag]:
    """The tags of the mirrors on the bench as ``section`` is drawn, in the order of the light.

    Parameters
    ----------
    state : OpticalState
        The design itself, not a copy turned for drawing.
    section : str
        The section drawn (``section_view``).
    turns_shown : bool
        True if another picture beside this one shows the turns out of its plane.
    """
    sent_back = {rule.mirror_id for rule in state.return_passes}
    tags: list[MirrorTag] = []
    tagged_already: set[int] = set()
    for index, element in enumerate(state.elements):
        if not isinstance(element, PlacedMirror) or index in tagged_already:
            continue
        if element.scan is None:
            drawn = drawn_element(element, section)
            assert isinstance(drawn, PlacedMirror)
            text = fold_tag_text(drawn, turns_shown)
            text = RETURN_MIRROR if element.element_id in sent_back else text
            if text:
                tags.append(MirrorTag((index,), text))
            continue
        after = state.elements[index + 1] if index + 1 < len(state.elements) else None
        if (
            isinstance(after, PlacedMirror)
            and after.scan is not None
            and after.z - element.z <= PAIR_MAX_GAP_MM
        ):
            tagged_already.add(index + 1)
            tags.append(MirrorTag((index, index + 1), scanner_pair_name(element, after)))
        else:
            tags.append(MirrorTag((index,), scanner_name(element)))
    return tags
