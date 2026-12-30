"""The mechanical outlines of black boxes, so the bench can show what the part looks like, and of
the Cousa from its published lenses (``lenscatalog.cousa``), which are drawn inside its housing.

A black box's optics are two flat surfaces and a fit (``lenscatalog.whitebox``); this is only
its picture: the profile of the real housing, from the maker's drawing or
STEP file, turned about the axis.
It takes no part in tracing. A box with no outline here is drawn as a plain tapered body.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core.state import PlacedLens
from raycrafter.lenscatalog import cousa

WOBBLE_MM = 0.12  # how far an ink line strays from true, to look drawn by hand
STEP_MM = 1.5  # spacing of the points along a wobbled line
BOW = 0.07  # how far a circular edge bows towards the front, as a share of its radius


@dataclass(frozen=True)
class Section:
    """A length of the housing: from and to (mm behind the rear end), its radius at each end
    (mm), what is on it ("", "knurl" or "scale"), and whether it is a painted band."""

    start_mm: float
    end_mm: float
    start_radius_mm: float
    end_radius_mm: float
    marking: str = ""
    band: bool = False


# Pacific Optica Cousa, from the maker's dimensioned drawing: 78.64 mm from the end of the M32
# thread to the front face. The front face is taken to be the box's output end; that puts the
# back aperture plane 13 mm inside the rear end, as the drawing has it.
_COUSA = (
    Section(0.0, 5.0, 16.0, 16.0, "knurl"),  # M32 thread
    Section(5.0, 25.2, 21.75, 21.75),
    Section(25.2, 39.2, 25.0, 25.0),
    Section(39.2, 49.4, 31.0, 31.0, "scale"),  # correction collar
    Section(49.4, 56.4, 32.5, 32.5, "knurl"),
    Section(56.4, 70.4, 31.5, 31.5),
    Section(70.4, 78.64, 28.9, 20.65),  # 45 degree chamfer to the front face
)

# How far behind the rear end the two halves of its housing meet, at the front of the collar: what is
# in front of it moves with the collar (``core.correction_collar``).
_COUSA_JOINT_MM = 49.4

# Three Thorlabs scan lenses, from their STEP files (radii to 0.1 mm), thread first. The end away
# from the thread is the box's output end; the optical body is then exactly the STEP body (with
# the LSM04-BB's thread, without the others'). Colours from the maker's photographs.
_LSM54_850 = (
    Section(0.0, 3.9, 12.5, 12.5, "knurl"),  # thread
    Section(3.9, 4.7, 11.7, 11.7),
    Section(4.7, 7.5, 15.0, 15.0),
    Section(7.5, 17.0, 15.0, 20.5),
    Section(17.0, 33.2, 20.5, 20.5),
    Section(33.2, 34.2, 20.5, 21.5),
    Section(34.2, 37.7, 21.5, 21.5),
    Section(37.7, 47.7, 21.5, 21.5, band=True),  # the red ring with the name on it
    Section(47.7, 51.7, 21.5, 21.5),
    Section(51.7, 52.7, 21.5, 20.5),
)

# Its STEP file gives the same housing as the LSM54-850's. Parallel light enters at the thread, in
# the drawing and in both of the maker's Zemax files.
_LSM54_1050 = _LSM54_850

_LSM04_BB = (
    Section(0.0, 4.5, 12.5, 12.5, "knurl"),
    Section(4.5, 34.8, 17.0, 17.0),
    Section(34.8, 36.2, 16.6, 16.6),
    Section(36.2, 42.0, 17.0, 17.0),
    Section(42.0, 43.0, 17.0, 14.9),
)

_SL50_2P2 = (
    Section(0.0, 2.6, 15.3, 15.3, "knurl"),
    Section(2.6, 3.0, 14.8, 14.8),
    Section(3.0, 48.0, 17.5, 17.5),
    Section(48.0, 53.9, 17.5, 17.5),
)

# From its STEP file: a plain tube, exactly as long as the box's body, and an SM2 thread that
# sticks out of the infinity (objective) side. The file does not say which side that is: Rob
# confirmed it, 261224.
_TL200_2P2 = (
    Section(0.0, 3.05, 25.8, 25.8, "knurl"),
    Section(3.05, 41.61, 27.9, 27.9),
)

# From its STEP file, whose length is the box's body: small end towards the scan mirror.
_FTH100_1064 = (
    Section(0.0, 5.0, 26.0, 26.0),
    Section(5.0, 19.3, 26.0, 36.0),
    Section(19.3, 29.0, 36.0, 36.0),
    Section(29.0, 33.9, 41.7, 41.7),
    Section(33.9, 39.6, 42.5, 42.5, "knurl"),  # M85 thread
    Section(39.6, 41.5, 41.7, 41.7),
    Section(41.5, 43.5, 45.0, 45.0, "knurl"),
    # The red ring with the name on it. It really ends at 48.7 mm, before a slim knurled edge,
    # which is left out: the drawing ends with the ring (Rob, 261224).
    Section(43.5, 50.7, 44.5, 44.5, band=True),
)

# Thorlabs' GBE02-B beam expander, from its STEP file: one housing, mm behind the end of its input
# thread, drawn in two parts, one with each group of lenses (``lenscatalog.whitebox``). The first runs
# on under the second, as the engraved scale does in the real part, so that no gap opens between
# them when the focus is changed.
_GBE02_INPUT = (
    Section(0.0, 1.8, 13.1, 13.1, "knurl"),  # thread
    Section(1.8, 3.0, 12.5, 12.5),
    Section(3.0, 10.7, 15.25, 15.25),  # its face is the input mounting plane
    Section(10.7, 11.95, 14.1, 14.1),
    Section(11.95, 28.35, 15.15, 15.15, "knurl"),  # focus ring
    Section(28.35, 35.2, 14.1, 14.1, "scale"),
)
_GBE02_OUTPUT = (
    Section(34.6, 49.0, 15.25, 15.25),
    Section(49.0, 49.65, 12.5, 12.5),  # the face at 49.0 is the output mounting plane
    Section(49.65, 52.0, 13.1, 13.1, "knurl"),  # thread
)

# Where a box's output plane is within its housing (mm behind the rear end), for one that is not at
# the housing's end: from the vendor's Zemax file.
_OUTPUT_PLANE_MM = {
    "Thorlabs GBE02-B input group": 11.9,
    "Thorlabs GBE02-B output group": 49.14,
}

# Part number -> its sections and the name of its colour (``palette.SHELL_TINTS``).
_SHELLS = {
    "Pacific Optica Cousa": (_COUSA, "blue"),
    "Thorlabs LSM54-850": (_LSM54_850, "silver"),
    "Thorlabs LSM54-1050": (_LSM54_1050, "silver"),
    "Thorlabs LSM04-BB": (_LSM04_BB, "silver"),
    "Thorlabs SL50-2P2": (_SL50_2P2, "graphite"),
    "Thorlabs TL200-2P2": (_TL200_2P2, "graphite"),
    "Thorlabs FTH100-1064": (_FTH100_1064, "graphite"),
    "Thorlabs GBE02-B input group": (_GBE02_INPUT, "graphite"),
    "Thorlabs GBE02-B output group": (_GBE02_OUTPUT, "graphite"),
}


@dataclass(frozen=True)
class BoxShell:
    """A housing placed on the axis, as (z, y) polylines in mm.

    Attributes
    ----------
    silhouette : tuple of numpy.ndarray
        The closed outline.
    details : list of tuple of numpy.ndarray
        Edges between sections, and the knurling and scale marks.
    front_z, back_z : float
        Its extent along z.
    radius_mm : float
        Its largest radius.
    bands : list of tuple of numpy.ndarray
        Painted rings, as closed polygons.
    tint : str
        The name of its colour.
    is_cut_open : bool
        True if its lenses are known and are drawn inside it: no knurling or scale over them.
    """

    silhouette: tuple[np.ndarray, np.ndarray]
    details: list[tuple[np.ndarray, np.ndarray]]
    front_z: float
    back_z: float
    radius_mm: float
    bands: list[tuple[np.ndarray, np.ndarray]]
    tint: str
    is_cut_open: bool = False


def _sections_and_tint(lens: PlacedLens) -> tuple[tuple[Section, ...], str] | None:
    """The sections of a lens's housing and the name of its colour, or None without an outline."""
    if not cousa.is_cousa(lens.part_number):
        return _SHELLS.get(lens.black_box or "")
    # The outline is of the collar at its usual setting: longer or shorter at the joint by as much
    # as the lenses are.
    published_mm = sum(surface.thickness for surface in cousa.PRESCRIPTION[:-1])
    longer_mm = lens.thickness - published_mm
    sections = []
    for section in _COUSA:
        start_mm, end_mm = (
            each + (longer_mm if each > _COUSA_JOINT_MM - 1e-9 else 0.0)
            for each in (section.start_mm, section.end_mm)
        )
        sections.append(replace(section, start_mm=start_mm, end_mm=end_mm))
    return tuple(sections), "blue"


def box_shell(lens: PlacedLens) -> BoxShell | None:
    """The housing of a black box, or of the Cousa from its published lenses, where it stands (turned
    round with it); None for any other lens or a box with no outline here."""
    outline = _sections_and_tint(lens)
    if outline is None:
        return None
    sections, tint = outline
    length = sections[-1].end_mm
    output_plane_mm = _OUTPUT_PLANE_MM.get(lens.black_box or "", length)
    output_z = lens.z if lens.flipped else lens.z + lens.thickness
    direction = -1.0 if lens.flipped else 1.0  # which way along z the front of the part is

    def place(behind_rear_mm: np.ndarray) -> np.ndarray:
        return output_z + direction * (np.asarray(behind_rear_mm) - output_plane_mm)

    # A housing that ends with a painted ring ends in the ring's curve, whose middle is at the
    # true end: a flat end would leave a sliver of housing beyond the ring at the top and bottom.
    ends_in_curve = sections[-1].band
    if ends_in_curve:
        rim_mm = length - BOW * sections[-1].end_radius_mm
        sections = (*sections[:-1], replace(sections[-1], end_mm=rim_mm))

    top = [
        (z, radius)
        for section in sections
        for z, radius in (
            (section.start_mm, section.start_radius_mm),
            (section.end_mm, section.end_radius_mm),
        )
    ]
    bottom = [(z, -radius) for z, radius in reversed(top)]
    if ends_in_curve:
        rim_z, rim_y = _bowed_edge(*top[-1])
        front = (rim_z[::-1], rim_y[::-1])  # from the top down
        pieces = [_inked(top), front, _inked([*bottom, top[0]])]
        z, y = (np.concatenate(each) for each in zip(*pieces))
    else:
        z, y = _inked([*top, *bottom, top[0]])
    silhouette = (place(z), y)

    is_cut_open = not lens.is_black_box
    details = []
    for before, after in () if is_cut_open else zip(sections, sections[1:]):
        radius = min(before.end_radius_mm, after.start_radius_mm)
        details.append(_bowed_edge(after.start_mm, radius))
    for section in () if is_cut_open else sections:
        details += _markings(section)
    ends = place(np.array([sections[0].start_mm, length]))
    return BoxShell(
        silhouette,
        [(place(z), y) for z, y in details],
        float(ends.min()),
        float(ends.max()),
        max(max(s.start_radius_mm, s.end_radius_mm) for s in sections),
        [(place(z), y) for z, y in (_band(s) for s in sections if s.band)],
        tint,
        is_cut_open,
    )


def _band(section: Section) -> tuple[np.ndarray, np.ndarray]:
    """A painted ring: the area between its two bowed edges."""
    front = _bowed_edge(section.start_mm, section.start_radius_mm)
    back = _bowed_edge(section.end_mm, section.end_radius_mm)
    return np.concatenate([front[0], back[0][::-1]]), np.concatenate([front[1], back[1][::-1]])


def _inked(corners: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """The polyline through the corners, straying a little, the same way every time."""
    z_pieces, y_pieces = [], []
    travelled = 0.0
    for (z0, y0), (z1, y1) in zip(corners, corners[1:]):
        distance = float(np.hypot(z1 - z0, y1 - y0))
        if distance == 0.0:
            continue
        share = np.linspace(0.0, 1.0, max(2, int(distance / STEP_MM) + 1))
        along = travelled + share * distance
        # Two incommensurate waves look irregular; the taper keeps the corners joined.
        wobble = WOBBLE_MM * np.sin(np.pi * share) ** 0.5
        wobble = wobble * (0.7 * np.sin(0.83 * along) + 0.3 * np.sin(2.9 * along))
        z_pieces.append(z0 + share * (z1 - z0) - wobble * (y1 - y0) / distance)
        y_pieces.append(y0 + share * (y1 - y0) + wobble * (z1 - z0) / distance)
        travelled += distance
    return np.concatenate(z_pieces), np.concatenate(y_pieces)


def _bowed_edge(z_mm: float, radius_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """A circular edge seen very slightly from behind: a shallow arc, which says "round"."""
    angle = np.linspace(-np.pi / 2, np.pi / 2, 31)
    return z_mm + BOW * radius_mm * np.cos(angle), radius_mm * np.sin(angle)


def _markings(section: Section) -> list[tuple[np.ndarray, np.ndarray]]:
    """Knurling or scale marks, spaced evenly round the barrel, so crowding towards its edges."""
    radius = section.start_radius_mm
    start, end = section.start_mm, section.end_mm
    if section.marking == "knurl":
        angles = np.radians(np.arange(-80, 81, 8))
        inset = 0.15 * (end - start)
        spans = [(start + inset, end - inset)] * len(angles)
    elif section.marking == "scale":
        angles = np.radians(np.arange(-75, 76, 10))
        length = end - start
        spans = [
            (start, start + length * (0.45 if number % 3 == 0 else 0.25))
            for number in range(len(angles))
        ]
    else:
        return []
    lines = []
    for angle, (from_mm, to_mm) in zip(angles, spans):
        bow = BOW * radius * np.cos(angle)
        y = radius * np.sin(angle)
        lines.append((np.array([from_mm + bow, to_mm + bow]), np.array([y, y])))
    return lines
