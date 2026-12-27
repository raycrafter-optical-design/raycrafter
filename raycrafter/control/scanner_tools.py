"""The agent tools for catalogue scanners (#451): list them, place one on the bench, and choose
the design's fast axis.

``DesignTools`` (``raycrafter.control.tools``) inherits it. The rules are those of
``raycrafter.core.scanner_parts``; a refused request raises its ``ValueError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.control.analysis_tools import json_number
from raycrafter.control.medium_tools import says_where_medium_ends
from raycrafter.core import scanner_parts
from raycrafter.core.element_drawing import TURN_DIRECTIONS, mirror_turn_text
from raycrafter.core.model import OpticalModel
from raycrafter.lenscatalog import scanners as scanner_catalogue
from raycrafter.lenscatalog.scanners import ScannerEntry

# Where a scanner's first mirror sends the light, in the words of the window's "Orientation"
# drop-down (in the axes in front of it; +y is up in the side view) -> the unit's rotation.
LIGHT_DIRECTIONS_DEG = {name: angle_deg for angle_deg, name in TURN_DIRECTIONS}


class ScannerTools:
    """Listing and placing catalogue scanners, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

    def list_scanners(self, maker: str | None = None) -> dict:
        """The catalogue scanners ``add_scanner`` can place: galvos, close-coupled galvo pairs
        and resonant scanners (#451).

        ``maker`` keeps only the parts whose maker contains this text (case ignored). Each has
        ``part_number``, ``maker``, ``description``, ``kind`` ("galvo" or "resonant"),
        ``is_pair`` (two close-coupled mirrors: the first, smaller one is the fast one, the
        second the slow one), ``mirrors`` (in the order the light meets them: ``width_mm`` and
        ``length_mm`` of the face's outline, ``max_optical_angle_deg`` each way, ``pivot_depth_mm``)
        and, where the maker gives one, ``rated_beam_diameter_mm``; a pair has
        ``face_spacing_mm``, a resonant scanner ``resonant_frequency_hz`` (information only).
        """
        entries = list(scanner_catalogue.load_scanners().values())
        if maker is not None:
            entries = [entry for entry in entries if maker.lower() in entry.maker.lower()]
        return {"scanners": [_scanner_summary(entry) for entry in entries]}

    @says_where_medium_ends
    def add_scanner(
        self,
        part_number: str,
        light_to: str | None = None,
        mirror_index: int | None = None,
    ) -> dict:
        """Put a catalogue scanner just behind the last element; see insert_scanner.

        Refused while the gap to the image plane is locked. The result includes
        ``new_element_indices``, one per mirror.
        """
        _check_part(part_number)
        new_indices = self.model.add_scanner(part_number, _rotation_deg(light_to), mirror_index)
        return {**self.get_design(), "new_element_indices": new_indices}

    @says_where_medium_ends
    def insert_scanner(
        self,
        part_number: str,
        z_mm: float,
        light_to: str | None = None,
        mirror_index: int | None = None,
    ) -> dict:
        """Put a catalogue scanner on the bench with the first mirror's face at ``z_mm``.

        ``part_number`` is one of ``list_scanners``. A scanner is a scanning mirror (a flat fold
        mirror with a scan, see ``set_mirror_scan``) whose face is the part's real outline and
        whose largest scan angle is the part's own, so the design stays a straight line
        (``add_mirror``). A close-coupled pair is two mirrors in a locked assembly named after the
        part, "<part> fast" then "<part> slow"; ``mirror_index`` (0 or 1) places only that mirror
        of a pair, as a single scanner. ``light_to`` ("+y", "-y", "+x" or "-x", the window's
        "Orientation") is where the first mirror sends the light, in the axes in front of it
        (+y is up in the side view); the whole unit turns with it. A single galvo scans in the
        plane it turns the light in. By default a single scanner sends the light to "+y" (so it
        scans in the side view's plane) and a pair to "+x" (not turned). Placing a scanner in
        front of every lens and curved mirror makes the beams as wide as it passes, as the
        window does; set them back with ``set_all_fields`` if needed. The scan starts at 5
        degrees optical each way with 3 angles, never beyond the part's maximum; change it with
        ``set_mirror_scan``. The part's plates, a pair's second turn and its gap are fixed
        hardware: they are not set by hand. The beam must be a beam (not object points).

        It goes where it fits, in front of or between the lenses, and nothing is moved. The
        result includes ``new_element_indices``.
        """
        _check_part(part_number)
        new_indices = self.model.insert_scanner(
            part_number, z_mm, _rotation_deg(light_to), mirror_index=mirror_index
        )
        return {**self.get_design(), "new_element_indices": new_indices}

    def set_fast_scanner(self, element: int | str | None = None) -> dict:
        """Choose which scanning mirror is the design's fast axis: the one sweeps and plots
        "against scan angle" turn (``get_design``'s ``fast_scanner``). ``element`` is its index
        or id; leave it out (null) to go back to the automatic choice: a resonant scanner, the
        first mirror of a close-coupled pair, a much smaller galvo, else the first on the path.
        Only a scanning mirror can be chosen. It changes no optics."""
        index = None if element is None else self._element_index(element)
        self.model.set_fast_scanner(index)
        return self.get_design()


def _rotation_deg(light_to: str | None) -> float | None:
    """The unit's rotation (degrees) for ``light_to``; None keeps the part's default."""
    if light_to is None:
        return None
    try:
        return LIGHT_DIRECTIONS_DEG[str(light_to).strip()]
    except KeyError:
        raise ValueError(
            f"light_to is one of {', '.join(LIGHT_DIRECTIONS_DEG)}, not {light_to!r}"
        ) from None


def _check_part(part_number: str) -> None:
    """ValueError (as every refused request) if the catalogue has no such scanner."""
    try:
        scanner_catalogue.find_scanner(part_number)
    except KeyError as error:
        raise ValueError(f"{error.args[0]}; use list_scanners to see them") from error


def _scanner_summary(entry: ScannerEntry) -> dict:
    """What matters when choosing a scanner, in plain JSON types."""
    mirrors = []
    for mirror in entry.mirrors:
        outline = mirror.outline
        if outline.kind == "ellipse":
            width_mm, length_mm = outline.width_mm, outline.length_mm
        else:  # the polygon's extent along u (across the tilt) and v (along it)
            across = [vertex[0] for vertex in outline.vertices_mm]
            along = [vertex[1] for vertex in outline.vertices_mm]
            width_mm, length_mm = max(across) - min(across), max(along) - min(along)
        mirrors.append(
            {
                "shape": outline.kind,
                "width_mm": json_number(width_mm),
                "length_mm": json_number(length_mm),
                "max_optical_angle_deg": json_number(mirror.max_optical_angle_deg),
                "pivot_depth_mm": json_number(mirror.pivot_depth_mm),
            }
        )
    summary: dict = {
        "part_number": entry.part_number,
        "maker": entry.maker,
        "description": entry.description,
        "kind": entry.kind,
        "is_pair": entry.is_pair,
        "mirrors": mirrors,
        "rated_beam_diameter_mm": None
        if entry.max_beam_diameter_mm is None
        else json_number(entry.max_beam_diameter_mm),
        "default_light_to": mirror_turn_text(scanner_parts.default_rotation_deg(entry)),
        "notes": list(entry.notes),
    }
    if entry.face_spacing_mm is not None:
        summary["face_spacing_mm"] = json_number(entry.face_spacing_mm)
    if entry.resonant_frequency_hz is not None:
        summary["resonant_frequency_hz"] = json_number(entry.resonant_frequency_hz)
    return summary
