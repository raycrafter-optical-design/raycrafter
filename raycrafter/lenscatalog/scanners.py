"""Scanner catalogue: real galvo and resonant scanners, with their mirrors measured (#451).

The packaged file ``data/scanners.json.gz`` is made by ``scripts/make_catalogs.py --scanners``
from ``scripts/data/scanners.json``, which holds the datasheet figures and what
``scripts/measure_scanners.py`` measured in the vendors' STEP files (the outlines, thicknesses
and pivot depths of the mirrors, and the spacing and turns of a pair). No housing, STEP file or
drawing is shipped: ``sources`` only names them.

Each entry is one part: a single galvo mirror, a close-coupled pair of galvos or a resonant
scanner. A mirror's axes are its own, tied to the shaft it turns on: ``u`` runs along the shaft
(the line the mirror turns about) and ``v`` across it, in the face, counter-clockwise seen from
the front, with ``u x v`` the outward normal. The origin is on the face above the shaft where
the beam's axis meets it at rest.

Angles. ``max_optical_angle_deg`` is the optical angle to each side of centre (the light's,
twice the mirror's turn). Datasheets give other things: a mechanical angle (half the optical),
a peak-to-peak range (twice the angle to each side). ``optical_angle_each_side_deg`` converts;
each entry keeps the datasheet's own figure and words in ``datasheet_angle``, with a
``status`` saying whether it was read from the datasheet or is a guess to check.

Not included, for want of a mirror shape (no STEP file, and the datasheets give only the
range of apertures a part suits): ScannerMAX Saturn 15B, Compact 506 and ARC. Thorlabs GRS8-AG
(resonant) is not included either: its mirror could not be told from the rest of its CAD.

Example
-------
>>> from raycrafter.lenscatalog import scanners
>>> pair = scanners.find_scanner("GVS002")
>>> len(pair.mirrors)
2
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from raycrafter.lenscatalog.catalog import read_packaged_catalog

CATALOG_FILE_NAME = "scanners.json.gz"
ANGLE_CONVENTIONS = (
    "mechanical_each_side",
    "optical_each_side",
    "optical_peak_to_peak",
    "mechanical_peak_to_peak",
)


def optical_angle_each_side_deg(value_deg: float, convention: str) -> float:
    """A datasheet's scan angle as the optical angle to each side of centre (degrees).

    ``convention`` says what the figure is: ``"mechanical_each_side"`` (the mirror turns
    +/- this; optical is twice that), ``"optical_each_side"``, ``"optical_peak_to_peak"`` (the
    whole range; half of it each side) or ``"mechanical_peak_to_peak"``.

    Example
    -------
    >>> optical_angle_each_side_deg(27.5, "mechanical_each_side")
    55.0
    >>> optical_angle_each_side_deg(24.0, "optical_peak_to_peak")
    12.0
    """
    factors = {
        "mechanical_each_side": 2.0,
        "optical_each_side": 1.0,
        "optical_peak_to_peak": 0.5,
        "mechanical_peak_to_peak": 1.0,
    }
    if convention not in factors:
        raise ValueError(f"Unknown angle convention {convention!r}; use one of {ANGLE_CONVENTIONS}")
    return value_deg * factors[convention]


@dataclass(frozen=True)
class MirrorOutline:
    """The outline of a mirror's reflecting face, in the face's own u and v axes (mm).

    Attributes
    ----------
    kind : str
        ``"polygon"`` (``vertices_mm``) or ``"ellipse"`` (``width_mm`` and ``length_mm``).
    vertices_mm : tuple of (float, float)
        A polygon's corners, counter-clockwise seen from the front; empty for an ellipse.
    width_mm, length_mm : float
        An ellipse's size across the tilt (u) and along it (v); 0 for a polygon.
    convex : bool
        Whether the outline is convex (an ellipse always is).
    """

    kind: str
    vertices_mm: tuple[tuple[float, float], ...] = ()
    width_mm: float = 0.0
    length_mm: float = 0.0
    convex: bool = True


@dataclass(frozen=True)
class ScannerMirror:
    """One mirror of a scanner.

    Attributes
    ----------
    outline : MirrorOutline
        The reflecting face.
    thickness_mm, pivot_depth_mm : float
        The plate's thickness and how far behind the face the shaft's axis is.
    max_optical_angle_deg : float
        The most the light can be turned to each side (twice the mirror's own turn).
    turn_deg : float
        The direction the light turns towards, relative to the unit: 0 for the first (or only)
        mirror; for the second of a pair 90 or 270 (the unit's handedness), in the axes
        carried through the first fold (see ``measure_scanners.py``).
    travel_sign : int
        +1 or -1: whether the light runs along +v or -v of the mirror's axes as it crosses the
        face (the component of its direction in the face). Measured for a pair (-1 for its
        first mirror, +1 for its second: the mirrors' shafts and motors lie on opposite sides
        of the beam); a single mirror takes -1, as a pair's first. ``core.scanner_parts`` needs
        it to turn the outline into a bench mirror's axes.
    clear_aperture_mm : (float, float) or None
        The ellipse of the face that its maker states as good, along the shaft (u) and across
        it (v), full widths; None where the datasheet gives none. Information only: the bench
        lets light through the whole face.
    """

    outline: MirrorOutline
    thickness_mm: float
    pivot_depth_mm: float
    max_optical_angle_deg: float
    turn_deg: float
    travel_sign: int
    clear_aperture_mm: tuple[float, float] | None = None


@dataclass(frozen=True)
class ScannerEntry:
    """A scanner part from a vendor's catalogue.

    Attributes
    ----------
    maker, part_number, description : str
        As the vendor names them.
    kind : str
        ``"galvo"`` or ``"resonant"``.
    mirrors : tuple of ScannerMirror
        One or two, in beam order (the light meets the first first).
    pivot_spacing_mm : float or None
        For a pair, the distance between the two shafts along the beam at rest (mm).
    face_spacing_mm : float or None
        For a pair, the distance along the beam between the two points where its axis meets
        the faces (mm): the spacing of the two mirrors on the bench. It is shorter than the
        pivot spacing by the pivot depths' share along the beam.
    resonant_frequency_hz : float or None
        A resonant scanner's frequency (information only: its sinusoidal motion is not modelled).
    datasheet_angle : dict
        The datasheet's own angle: ``value``, ``convention``, ``status`` and ``text``.
    max_beam_diameter_mm : float or None
        The beam the vendor rates the part for (mm); None where none is stated (the CRS
        scanners). Information only: the bench uses what the part passes unclipped at the scan
        range set, worked out by trace (``core.scanner_parts.passing_beam_mm``; Rob 261221).
        ``beam_rating`` keeps where it came from: ``value_mm``, ``status`` and ``text``.
    sources : dict
        ``step_file`` and ``drawing`` (names in the vendors' folder). No web links: they go stale
        and would need maintaining (Rob, 261221).
    notes : tuple of str
        What is missing or uncertain.
    """

    maker: str
    part_number: str
    description: str
    kind: str
    mirrors: tuple[ScannerMirror, ...]
    pivot_spacing_mm: float | None
    face_spacing_mm: float | None
    resonant_frequency_hz: float | None
    datasheet_angle: dict
    max_beam_diameter_mm: float | None
    beam_rating: dict
    sources: dict
    notes: tuple[str, ...]

    @property
    def is_pair(self) -> bool:
        """Whether the part is two close-coupled mirrors."""
        return len(self.mirrors) == 2


def _mirror_from_record(record: dict) -> ScannerMirror:
    """A ``ScannerMirror`` from its packaged record."""
    outline = record["outline"]
    clear_mm = record.get("clear_aperture_mm")
    return ScannerMirror(
        outline=MirrorOutline(
            kind=outline["kind"],
            vertices_mm=tuple((float(u), float(v)) for u, v in outline.get("vertices_mm", ())),
            width_mm=float(outline.get("width_mm", 0.0)),
            length_mm=float(outline.get("length_mm", 0.0)),
            convex=bool(outline["convex"]),
        ),
        thickness_mm=float(record["thickness_mm"]),
        pivot_depth_mm=float(record["pivot_depth_mm"]),
        max_optical_angle_deg=float(record["max_optical_angle_deg"]),
        turn_deg=float(record["turn_deg"]),
        travel_sign=int(record["travel_sign"]),
        clear_aperture_mm=None if clear_mm is None else (float(clear_mm[0]), float(clear_mm[1])),
    )


@functools.cache
def load_scanners() -> dict[str, ScannerEntry]:
    """Every packaged scanner, by part number, read the first time it is asked for.

    Everything is frozen, so callers share the one set.
    """
    packaged = read_packaged_catalog(CATALOG_FILE_NAME)
    entries = {}
    for record in packaged["scanners"]:
        entries[record["part_number"]] = ScannerEntry(
            maker=record["maker"],
            part_number=record["part_number"],
            description=record["description"],
            kind=record["kind"],
            mirrors=tuple(_mirror_from_record(mirror) for mirror in record["mirrors"]),
            pivot_spacing_mm=record.get("pivot_spacing_mm"),
            face_spacing_mm=record.get("face_spacing_mm"),
            resonant_frequency_hz=record.get("resonant_frequency_hz"),
            datasheet_angle=record["datasheet_angle"],
            max_beam_diameter_mm=record["beam_rating"]["value_mm"],
            beam_rating=record["beam_rating"],
            sources=record["sources"],
            notes=tuple(record["notes"]),
        )
    return entries


def find_scanner(part_number: str) -> ScannerEntry:
    """The scanner with this part number (matched ignoring case); ``KeyError`` if none."""
    for name, entry in load_scanners().items():
        if name.lower() == part_number.lower():
            return entry
    raise KeyError(f"No scanner {part_number!r}; the catalogue has {sorted(load_scanners())}")
