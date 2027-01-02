"""What a picture of a bench that scans shows: the scan, in the section it is in.

A scanner turning the light to +x or -x sweeps it in the x-z plane, which is seen from above; one
turning it to +y or -y in the y-z plane, seen from the side (``section_view``). A page or a report
therefore draws a view for each section something scans in (``scan_views``), the one from above
first. Each shows the ends of that section's scan and its middle, the other scanners at rest, each
position in a colour of its own: not every scan position, which would hide one another.

In the window the user turns the view; ``opening_section`` says which section a design just opened
is first seen in.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass, replace

from raycrafter.core import scanners
from raycrafter.core.field_colours import field_colours, scan_colours
from raycrafter.core.section_view import X_SECTION, Y_SECTION
from raycrafter.core.state import BeamField, ColourRule, OpticalState, PlacedMirror

VIEW_TITLES = {
    X_SECTION: "From above: the X scan",
    Y_SECTION: "From the side: the Y scan",
}


@dataclass(frozen=True)
class ScanView:
    """One view of a bench that scans.

    Attributes
    ----------
    section : str
        ``X_SECTION`` or ``Y_SECTION``.
    title : str
        What is seen, in plain words.
    state : OpticalState
        The design with only the scan positions drawn as its fields, for drawing only.
    field_indices : tuple of int
        Which of the design's fields those are.
    colours : tuple of str
        Each one's colour.
    angles_deg : tuple of float
        Each one's scan angle (optical, degrees) of the scanner that sweeps this section.
    """

    section: str
    title: str
    state: OpticalState
    field_indices: tuple[int, ...]
    colours: tuple[str, ...]
    angles_deg: tuple[float, ...]


def scan_section(state: OpticalState, number: int) -> str:
    """The section the scanner ``number`` (among ``scanners.scanning_mirrors``) sweeps the light
    in, or the nearer one."""
    along_x, along_y = scanners.scan_direction(scanners.scanning_mirrors(state)[number])
    return X_SECTION if abs(along_x) > abs(along_y) else Y_SECTION


def _direction_sign(state: OpticalState, number: int, section: str) -> float:
    """-1.0 if a positive angle of the scanner ``number`` moves the beam down the section's axis, as
    ``field_names.axis_signs``, but also where the scanners are not called x and y: the view is."""
    along = scanners.scan_direction(scanners.scanning_mirrors(state)[number])
    return -1.0 if along[0 if section == X_SECTION else 1] < 0.0 else 1.0


def swept_sections(state: OpticalState) -> dict[str, int]:
    """Each section that something scans in, from above first, and the number of the scanner that
    sweeps the furthest in it. Empty with no scanner."""
    widest: dict[str, int] = {}
    mirrors = scanners.scanning_mirrors(state)
    for number, mirror in enumerate(mirrors):
        section = scan_section(state, number)
        reigning = widest.get(section)
        if reigning is None or _reach_deg(mirror) > _reach_deg(mirrors[reigning]):
            widest[section] = number
    return {each: widest[each] for each in (X_SECTION, Y_SECTION) if each in widest}


def _reach_deg(mirror: PlacedMirror) -> float:
    assert mirror.scan is not None
    return mirror.scan.max_angle_deg


def opening_section(state: OpticalState) -> str:
    """The section a design just opened is first seen in: from above if all its scanning is
    in x, else from the side."""
    return X_SECTION if set(swept_sections(state)) == {X_SECTION} else Y_SECTION


def drawn_field_indices(state: OpticalState, number: int) -> list[int]:
    """The fields that show the sweep of the scanner ``number``: its ends and its middle, the other
    scanners as near rest as the scan pattern has them, for each beam of the design."""
    chosen: list[int] = []
    beams: dict[tuple, list[int]] = {}  # a beam's settings, and its scan positions
    for index, light in enumerate(state.fields):
        if isinstance(light, BeamField) and light.scan_angles_deg:
            beam = astuple(replace(light, scan_angles_deg=(), colour=None))
            beams.setdefault(beam, []).append(index)

    def angle(index: int) -> float:
        return state.fields[index].scan_angles_deg[number]

    def off_rest(index: int) -> float:
        angles = state.fields[index].scan_angles_deg
        return sum(abs(each) for other, each in enumerate(angles) if other != number)

    for indices in beams.values():
        least = min(off_rest(index) for index in indices)
        swept = sorted((i for i in indices if off_rest(i) <= least + 1e-9), key=angle)
        chosen += [swept[0], min(swept, key=lambda index: abs(angle(index))), swept[-1]]
    return sorted(set(chosen), key=lambda index: (angle(index), index))


def scan_views(state: OpticalState) -> list[ScanView]:
    """The views that show a design's scan, from above first; empty with no scanner."""
    views = []
    for section, number in swept_sections(state).items():
        indices = drawn_field_indices(state, number)
        if not indices:
            continue
        sign = _direction_sign(state, number, section)
        if sign < 0.0:
            indices = indices[::-1]  # from the lowest angle shown
        own_colours = state.colour_rule == ColourRule.CUSTOM
        colours = field_colours(state) if own_colours else scan_colours(state, number)
        views.append(
            ScanView(
                section=section,
                title=VIEW_TITLES[section],
                state=replace(
                    state,
                    fields=[state.fields[index] for index in indices],
                    selected_field_index=0,
                ),
                field_indices=tuple(indices),
                colours=tuple(colours[index] for index in indices),
                angles_deg=tuple(
                    sign * state.fields[index].scan_angles_deg[number] + 0.0 for index in indices
                ),
            )
        )
    return views
