"""What a Zemax file says about its surfaces, read before they are grouped into lenses.

Holds the details Optiland does not read (``SurfaceExtras``), the aperture and grouping
records that ``zmx_import`` fills in (``ClearAperture``, ``AirAperture``, ``SurfaceGrouping``)
and where the file's surfaces sit on the bench. ``zmx_import_apertures`` and
``zmx_import_fields`` use these records too, which is why they live here and not in
``zmx_import``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core.prescription import LensSurface, lens_surface_from_geometry
from raycrafter.core.state import PlacedLens, PlacedMirror
from raycrafter.core.zmx_obstructions import SHAPES as OBSCURATION_KEYWORDS
from raycrafter.core.zmx_obstructions import (
    SPIDER,
    ZmxObscuration,
    read_obscuration,
    turned_obscuration,
)
from raycrafter.core.zmx_unfold import ZmxImportError

FIRST_SURFACE_Z = 100.0  # mm; a Zemax file has no axis start, so its surface 1 is put here


def first_surface_z(surfaces: list) -> float:
    """The z of surface 1 on the bench: FIRST_SURFACE_Z, or further on if a finite object
    would otherwise be in front of the start of the axis."""
    object_distance_mm = float(surfaces[0].thickness)
    if not math.isfinite(object_distance_mm):
        return FIRST_SURFACE_Z
    return max(FIRST_SURFACE_Z, object_distance_mm)


def surface_z_values(surfaces: list) -> list[float]:
    """The z of every surface's vertex on the bench: surface 1 is at ``first_surface_z``.

    The object is at ``-inf`` if it is at infinity.
    """
    start_z = first_surface_z(surfaces)
    z_values = [start_z - float(surfaces[0].thickness)]
    if len(surfaces) > 1:
        z_values.append(start_z)
    for number in range(1, len(surfaces) - 1):
        z_values.append(z_values[number] + float(surfaces[number].thickness))
    return z_values


# ------------------------------------------------------- what Optiland does not read
#
# The glass line (GLAS) is read here too: RayCrafter takes each glass by the name the file gives
# it (``zmx_import_catalogue``).
#
# Optiland workaround (Optiland 0.6.3 and 0.7.0): its Zemax reader drops surface comments (COMM,
# https://github.com/optiland/optiland/issues/1249). It reads square apertures (SQAP) and every
# surface's semi-diameter (DIAM) from 0.7.0, but RayCrafter reads them here too: it needs what
# Optiland does not keep (whether a semi-diameter is fixed, an aperture's decentre on a lens
# matched to the catalogue) and decides itself where a fixed semi-diameter blocks rays
# (``floating_aperture``, #223). See optiland_fix.md.


@dataclass
class SurfaceExtras:
    """What the file says about one surface beyond what Optiland reads (all optional).

    Attributes
    ----------
    comment : str
        The surface's comment (COMM), e.g. "fold mirror".
    semi_diameter_mm : float or None
        The semi-diameter (DIAM). On its own Zemax does not block rays outside it.
    fixed_semi_diameter : bool
        True if the DIAM line's second word is 1 (the semi-diameter is fixed, not automatic).
        On a lens face with no aperture line, Zemax then holds a floating aperture of that
        radius, which blocks rays (``floating_aperture``, #223).
    fixed_mechanical_semi_diameter_mm : float or None
        The mechanical semi-diameter (MEMA), if the file marks it as fixed (its second word is
        1): the outside size of the glass, which blocks no rays (#145). None for one Zemax
        worked out by itself, which says nothing of the glass
        (``zmx_import_lenses.outside_diameter_mm``).
    square_half_widths_mm : tuple of float or None
        Half-widths in x and y of a rectangular aperture (SQAP), which does block rays.
    model_glass : tuple of float or None
        Index, Abbe number and partial dispersion offset of a model glass (``___BLANK``).
    glass_name : str
        The name of the catalogue glass after the surface, as the file spells it (``GLAS``);
        empty for air, a mirror and a model glass.
    marks_source_plane : bool
        True if the comment carries ``SOURCE_PLANE_MARKER``: the source plane is at the surface
        (``marked_source_plane``). The marker is taken out of ``comment``.
    marks_medium : bool
        True if the comment carries ``zmx_import_surfaces.MEDIUM_MARKER``: the glass behind the surface is
        a medium. The marker is taken out of ``comment``.
    named_material : str
        The material the comment names (``MATERIAL_MARKER``): the model glass after the surface
        is ``zmx_export``'s fit of it; empty if none. The marker is taken out of ``comment``.
    unsupported_aperture : str
        What the surface has that RayCrafter cannot import and Optiland does not read, in
        words ("an obscuration", "an elliptical aperture"); empty if nothing. An obscuration
        on a flat surface in air becomes an obstruction (#374, ``obscuration``); anywhere else
        it is not imported.
    obscuration : ZmxObscuration or None
        The surface's obscuration (``OBSC``, ``ELOB`` or ``SQOB``) or spider (``SPID``),
        decentred by ``OBDC``.
    """

    comment: str = ""
    marks_source_plane: bool = False
    marks_medium: bool = False
    named_material: str = ""
    unsupported_aperture: str = ""
    model_glass: tuple[float, float, float] | None = None
    glass_name: str = ""
    semi_diameter_mm: float | None = None
    fixed_semi_diameter: bool = False
    fixed_mechanical_semi_diameter_mm: float | None = None
    square_half_widths_mm: tuple[float, float] | None = None
    obscuration: ZmxObscuration | None = None


# The comment (COMM) of every surface where a medium starts: the glass written after it is a
# medium, not the glass of a lens. ``zmx_media`` writes it, ``read_surface_extras`` reads it.
MEDIUM_MARKER = "RayCrafter medium"
# The comment of the flat surface ``zmx_export`` puts at the source plane of beams that fill a stop
# behind it (#548): the importer puts the source plane back there.
SOURCE_PLANE_MARKER = "RayCrafter source plane"
# The comment of a surface whose glass is a model glass fitted to a material of RayCrafter's own
# data (water, diamond ...), or to a catalogue glass used outside its formula's limits
# (``zmx_glass_range``): the text after it is the material's name (#241).
MATERIAL_MARKER = "RayCrafter material "
_MATERIAL_MARKED = re.compile(re.escape(MATERIAL_MARKER) + r"(\S+)")
MODEL_GLASS = "___BLANK"  # the name a ZMX file gives a model glass
# What a GLAS line names that is not a glass of a catalogue.
NOT_CATALOGUE_GLASS = (MODEL_GLASS, "MODEL", "MIRROR", "-")
# Aperture keywords that Optiland does not read and RayCrafter has no element for.
UNSUPPORTED_APERTURES = {
    "OBSC": "a circular obscuration",
    "SQOB": "a rectangular obscuration",
    "ELOB": "an elliptical obscuration",
    "ELAP": "an elliptical aperture",
    SPIDER: "a spider",
}

_SURFACE_START = re.compile(r"^SURF\s+\d+", re.MULTILINE)


def read_surface_extras(
    text: str, surface_count: int, spider_turns_deg: dict[int, float] | None = None
) -> list[SurfaceExtras]:
    """Comment, semi-diameter and square aperture of every surface, from the file text.

    ``text`` is what Optiland read: with folds, the unfolded text, so that its surfaces are
    Optiland's. Returns ``surface_count`` empty entries if the text cannot be matched to
    Optiland's surfaces (a different count), so that the import goes on without these details.
    ``spider_turns_deg`` gives, by surface number in ``text``, the turn of a spider whose
    coordinate breaks about z were taken out (``zmx_unfold``, #418): its obscuration is read
    turned (``zmx_obstructions.turned_obscuration``).
    """
    starts = [match.start() for match in _SURFACE_START.finditer(text)]
    blocks = [text[start:end] for start, end in zip(starts, starts[1:] + [len(text)])]
    if len(blocks) != surface_count:
        return [SurfaceExtras() for _ in range(surface_count)]

    extras: list[SurfaceExtras] = []
    for block in blocks:
        surface = SurfaceExtras()
        for line in block.splitlines()[1:]:
            words = line.split()
            if not words:
                continue
            if words[0] == "COMM":
                surface.comment = line.strip()[len("COMM") :].strip()
                if SOURCE_PLANE_MARKER in surface.comment:
                    surface.marks_source_plane = True
                    surface.comment = surface.comment.replace(SOURCE_PLANE_MARKER, "").strip(" -;")
                if MEDIUM_MARKER in surface.comment:
                    surface.marks_medium = True
                    surface.comment = surface.comment.replace(MEDIUM_MARKER, "").strip(" -;")
                named = _MATERIAL_MARKED.search(surface.comment)
                if named is not None:
                    surface.named_material = named.group(1)
                    surface.comment = surface.comment.replace(named.group(0), "").strip(" -;")
            if words[0] in UNSUPPORTED_APERTURES and not surface.unsupported_aperture:
                surface.unsupported_aperture = UNSUPPORTED_APERTURES[words[0]]
            try:
                if words[0] == "DIAM" and len(words) > 1:
                    surface.semi_diameter_mm = float(words[1])
                    surface.fixed_semi_diameter = len(words) > 2 and float(words[2]) == 1.0
                elif words[0] == "MEMA" and len(words) > 2 and float(words[2]) == 1.0:
                    surface.fixed_mechanical_semi_diameter_mm = float(words[1])
                elif words[0] in (*OBSCURATION_KEYWORDS, SPIDER, "OBDC"):
                    surface.obscuration = read_obscuration(words, surface.obscuration)
                elif words[0] == "SQAP" and len(words) > 2:
                    surface.square_half_widths_mm = (float(words[1]), float(words[2]))
                elif words[:2] == ["GLAS", MODEL_GLASS] and len(words) > 5:
                    # GLAS ___BLANK 1 0 nd Vd dPgF ..., perhaps with decimal commas.
                    numbers = [float(word.replace(",", ".")) for word in words[4:7]]
                    partial_offset = numbers[2] if len(numbers) > 2 else 0.0
                    surface.model_glass = (numbers[0], numbers[1], partial_offset)
                elif words[0] == "GLAS" and len(words) > 1 and words[1] not in NOT_CATALOGUE_GLASS:
                    surface.glass_name = words[1]
            except ValueError as error:
                raise ZmxImportError(
                    f"The file has a value that is not a number: {line.strip()!r}"
                ) from error
        turn_deg = (spider_turns_deg or {}).get(len(extras))
        if turn_deg is not None and surface.obscuration is not None:
            surface.obscuration = turned_obscuration(surface.obscuration, turn_deg)
        extras.append(surface)
    return extras


def marked_source_plane(extras: list[SurfaceExtras]) -> int | None:
    """The number of the first surface marked as the source plane (``SOURCE_PLANE_MARKER``,
    #548), or None. Only RayCrafter's own files have one."""
    return next((number for number, each in enumerate(extras) if each.marks_source_plane), None)


@dataclass
class ClearAperture:
    """A surface's aperture from the file: round, or rectangular (SQAP).

    Attributes
    ----------
    semi_aperture_mm : float
        Radius of the round aperture, or of the largest circle inside the rectangle.
    square_half_widths_mm : tuple of float or None
        For a rectangular aperture, its half-widths in x and y.
    inner_radius_mm : float
        For an annular aperture (CLAP with a minimum radius), the radius of its blocked
        centre; 0 for an ordinary one.
    is_off_centre : bool
        True if the file centres the aperture off the axis (OBDC).
    """

    semi_aperture_mm: float
    square_half_widths_mm: tuple[float, float] | None = None
    inner_radius_mm: float = 0.0
    is_off_centre: bool = False

    @property
    def rectangle_mm(self) -> tuple[float, float] | None:
        """The full width and height of a rectangular aperture; None for a round one."""
        if self.square_half_widths_mm is None:
            return None
        half_x, half_y = self.square_half_widths_mm
        return 2.0 * half_x, 2.0 * half_y

    def describe(self) -> str:
        """E.g. "a 38 mm round aperture" or "a 35 x 48 mm rectangular aperture"."""
        if self.square_half_widths_mm is None:
            return f"a {2 * self.semi_aperture_mm:g} mm round aperture"
        half_x, half_y = self.square_half_widths_mm
        return f"a {2 * half_x:g} x {2 * half_y:g} mm rectangular aperture"


@dataclass
class AirAperture:
    """An aperture on a surface with air on both sides, to become an aperture element.

    ``surface_number`` is the surface's number in what Optiland read; ``file_number`` is its
    number in the file, which is what the user is told. ``aperture`` is None if the surface
    has only something RayCrafter cannot import (``unsupported``, e.g. an obscuration).
    """

    surface_number: int
    file_number: int
    comment: str
    aperture: ClearAperture | None
    unsupported: str = ""
    obscuration: ZmxObscuration | None = None  # becomes an obstruction (``zmx_obstructions``)


@dataclass
class MediumFace:
    """A flat surface with a medium behind it, to become an aperture element that holds it (#189),
    or an obstruction if the file gives it an obscuration (#374).

    It is the wall of a chamber, or a dummy surface inside a medium: no lens of its own, but
    where the medium of a gap begins, or ends in air (``medium`` is then air). ``zmx_media`` says
    when a surface is one. Sizes as for ``AirAperture``; ``aperture`` is the file's aperture on
    the surface (None if it has none),
    ``semi_diameter_mm`` its drawn size (DIAM). ``continues`` is True if the medium is in front of
    it too: with no aperture or obscuration it is then a dummy, which becomes nothing.
    """

    surface_number: int
    file_number: int
    comment: str
    medium: str
    aperture: ClearAperture | None = None
    semi_diameter_mm: float | None = None
    unsupported: str = ""
    obscuration: ZmxObscuration | None = None  # makes it an obstruction (``zmx_obstructions``)
    continues: bool = False

    @property
    def is_dummy(self) -> bool:
        """True if the surface changes nothing: one medium on both sides, and no aperture."""
        nothing_there = self.aperture is None and self.obscuration is None
        return self.continues and nothing_there and not self.unsupported


@dataclass
class SurfaceGrouping:
    """The file's surfaces turned into lenses, plus what could not be turned into anything.

    Attributes
    ----------
    lenses : list of PlacedLens
        Placed from FIRST_SURFACE_Z onwards.
    lens_surface_numbers : list of list of int
        For each lens, the numbers of the file surfaces it is made of.
    lens_surface_has_file_aperture : list of list of bool
        For each lens, for each of its surfaces, True if the file gives that surface an
        aperture (a floating one from a fixed DIAM included, #223). Zemax blocks no rays at a
        surface without one, whatever size it is drawn.
    air_apertures : list of AirAperture
        Apertures on surfaces in air, in the file's order. The stop's is taken out when it
        is made the stop aperture; ``zmx_import_apertures`` turns the others into elements.
    medium_faces : list of MediumFace
        The flat surfaces behind which a medium begins and that no lens holds; they become
        apertures in the same way (``zmx_import_apertures.apertures_from_air``).
    curved_mirrors : list of PlacedMirror
        The curved mirrors (#380, ``zmx_curved_mirror``), each one surface.
    curved_mirror_surface_numbers : list of int
        For each curved mirror, the number of its surface.
    unsized_mirrors : list of tuple
        The curved mirrors the file gives no aperture, with their surface numbers (Optiland's
        and the file's) and semi-diameter, for ``zmx_curved_mirror.size_curved_mirrors``.
    image_z : float
        z of the image plane.
    face_obscurations : list of tuple
        The obscurations and spiders on a lens's outer face, a paraxial lens or a curved mirror
        (#396), each with the side of the surface its obstruction stands on (-1 in front, +1
        behind): ``zmx_import`` makes them obstructions at the surface's vertex.
    diode_window_pairs : list of tuple
        Each catalogue lens and its laser diode's window (front one, back one, part number;
        ``diode_windows.join_imported_windows``, #144): ``zmx_import`` makes each an assembly.
    unmatched_count : int
        How many lenses are no catalogue part and keep a name of their own ("Imported lens 1").
    """

    lenses: list[PlacedLens] = field(default_factory=list)
    lens_surface_numbers: list[list[int]] = field(default_factory=list)
    lens_surface_has_file_aperture: list[list[bool]] = field(default_factory=list)
    air_apertures: list[AirAperture] = field(default_factory=list)
    medium_faces: list[MediumFace] = field(default_factory=list)
    curved_mirrors: list[PlacedMirror] = field(default_factory=list)
    curved_mirror_surface_numbers: list[int] = field(default_factory=list)
    unsized_mirrors: list[tuple[PlacedMirror, int, int, float | None]] = field(default_factory=list)
    face_obscurations: list[tuple[AirAperture, int]] = field(default_factory=list)
    diode_window_pairs: list[tuple[PlacedLens, PlacedLens, str]] = field(default_factory=list)
    image_z: float = 0.0
    unmatched_count: int = 0

    def first_element(self) -> tuple[float, int] | None:
        """The z (mm) and surface number of the front of the first lens or curved mirror (the
        elements the beam is described at); None if there are neither."""
        fronts = [
            (lens.z, numbers[0]) for lens, numbers in zip(self.lenses, self.lens_surface_numbers)
        ]
        fronts += [
            (mirror.z, number)
            for mirror, number in zip(self.curved_mirrors, self.curved_mirror_surface_numbers)
        ]
        return min(fronts, key=lambda front: front[1]) if fronts else None

    def add(
        self,
        lens: PlacedLens,
        surface_numbers: list[int],
        apertures: list[ClearAperture | None],
    ) -> None:
        """Append one lens, the file surfaces it came from and their apertures."""
        self.lenses.append(lens)
        self.lens_surface_numbers.append(surface_numbers)
        self.lens_surface_has_file_aperture.append([aperture is not None for aperture in apertures])


def take_face_obscuration(
    grouping: SurfaceGrouping,
    surface_extras: list[SurfaceExtras],
    surface_number: int,
    file_numbers: list[int],
    side: int,
) -> None:
    """If the file gives this lens face or mirror an obscuration or a spider, keep it in
    ``grouping.face_obscurations`` (to become an obstruction beside the surface, on ``side``,
    #396) and take it out of the surface's extras, so that no note says it was left out."""
    extras = surface_extras[surface_number]
    obscuration = extras.obscuration
    if obscuration is None or not obscuration.keyword:
        return
    face = AirAperture(
        surface_number, file_numbers[surface_number], extras.comment, None, "", obscuration
    )
    grouping.face_obscurations.append((face, side))
    surface_extras[surface_number] = replace(extras, unsupported_aperture="", obscuration=None)


def surface_shape(surface, surface_number: int) -> LensSurface:
    """The shape of a file's surface, as a ``LensSurface`` with nothing behind it.

    A paraxial surface gives a plane.

    Raises
    ------
    ZmxImportError
        For a surface RayCrafter cannot represent.
    """
    surface_type = getattr(surface, "surface_type", "standard")
    if surface_type not in ("standard", "even_asphere", "paraxial"):
        raise ZmxImportError(
            f"Surface {surface_number} is of type '{surface_type}', which RayCrafter does not "
            "support."
        )
    if getattr(surface.interaction_model, "is_reflective", False):
        raise ZmxImportError(f"Surface {surface_number} is a mirror; RayCrafter has no mirrors.")
    cs = surface.geometry.cs
    if any(abs(float(getattr(cs, name, 0.0))) > 1e-9 for name in ("x", "y", "rx", "ry", "rz")):
        raise ZmxImportError(
            f"Surface {surface_number} is tilted or decentred; RayCrafter has one straight axis."
        )
    if surface_type == "paraxial":
        return LensSurface(np.inf, 0.0, "air")
    try:
        return lens_surface_from_geometry(surface.geometry, 0.0, "air")
    except ValueError as error:
        raise ZmxImportError(f"Surface {surface_number}: {error}.") from error


def image_surface_aperture(
    surfaces: list, surface_extras: list[SurfaceExtras], file_numbers: list[int]
) -> AirAperture | None:
    """The aperture the file gives its image surface (the last), or None if it has none."""
    number = len(surfaces) - 1
    extras = surface_extras[number]
    aperture = clear_aperture(surfaces[number], extras)
    if aperture is None and not extras.unsupported_aperture:
        return None
    return AirAperture(
        number, file_numbers[number], extras.comment, aperture, extras.unsupported_aperture
    )


def clear_aperture(surface, extras: SurfaceExtras) -> ClearAperture | None:
    """The surface's aperture in the file (round from Optiland, or SQAP), or None."""
    aperture = surface.aperture
    r_max = getattr(aperture, "r_max", None) if aperture is not None else None
    if r_max is not None:
        return ClearAperture(
            float(r_max),
            inner_radius_mm=float(getattr(aperture, "r_min", 0.0) or 0.0),
            is_off_centre=bool(
                getattr(aperture, "offset_x", 0.0) or getattr(aperture, "offset_y", 0.0)
            ),
        )
    if extras.square_half_widths_mm is not None:
        # A surface has one aperture, so an OBDC beside SQAP decentres the rectangle
        # (``read_surface_extras`` keeps it as an obscuration with no keyword).
        decentre = extras.obscuration
        return ClearAperture(
            min(extras.square_half_widths_mm),
            extras.square_half_widths_mm,
            is_off_centre=bool(decentre and (decentre.centre_x_mm or decentre.centre_y_mm)),
        )
    return None


def floating_aperture(surface, extras: SurfaceExtras) -> ClearAperture | None:
    """The floating aperture Zemax holds on a lens face or curved mirror, or None (#223, #272).

    A surface with a fixed semi-diameter (a ``DIAM`` line whose second word is 1) and no
    aperture line of its own has, in Zemax, a floating aperture whose maximum radius is that
    semi-diameter: its prescription says so, and it blocks rays beyond it. This was seen on
    every glass face of a patent lens file (US005899585) that has no ``FLAP`` lines, and on no
    face of the Zemax-saved files, which write ``FLAP``. A curved mirror has one too (evaluation
    ``mirror_fixed_diam_no_aperture``, #272: Zemax lists it and stops the same rays as with a
    ``CLAP``). It is not seen on a stop, a paraxial surface or a surface in air with air on both
    sides, so only lens faces and curved mirrors are given one (the caller's choice), and not
    the stop (whose size is the system's aperture).
    """
    if not extras.fixed_semi_diameter or not extras.semi_diameter_mm:
        return None
    if getattr(surface, "is_stop", False):
        return None
    return ClearAperture(float(extras.semi_diameter_mm))
