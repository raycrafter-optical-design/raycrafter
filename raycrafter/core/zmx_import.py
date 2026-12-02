"""Load a Zemax .zmx file as a RayCrafter bench: lenses, fields and image plane.

RayCrafter works with whole lenses, while a Zemax file is a list of surfaces. The file is
read by Optiland, then its surfaces are grouped into lenses: a lens is a run of surfaces
with glass between them, ending at the first surface followed by air. A paraxial surface
becomes a paraxial lens. Each glass lens is looked up in the catalogue, so a lens saved by
RayCrafter (or a vendor lens from any Zemax file) comes back with its part number,
orientation and catalogue data; a lens that is not found keeps its prescription and is
named "Imported lens N". Glass that runs right up to the image surface (an image inside a
medium) is given a flat back face at the image plane, as RayCrafter's image is in air.

Fold mirrors: a flat mirror between two coordinate breaks with the same tilt becomes a
``PlacedMirror`` among the lenses, in path order. ``zmx_unfold`` takes the folds out of the
file's text first, so Optiland reads a straight system (its surfaces are the text's) and the
design stays a straight path, as RayCrafter traces it. The mirror's outline comes from its
aperture in the file (``zmx_unfold``); with none, it is round and just large enough for the
file's own rays.
Surfaces Zemax is set to ignore are left out the same way (``zmx_unfold``).
Surface numbers in messages are always the file's, whatever Optiland's are.

Some things a Zemax file can describe have no place in RayCrafter yet. Tilts, decentres,
mirrors that are not simple folds (see ``zmx_unfold``) and surfaces other than spheres,
conics and even aspheres without an r^2 term make the import fail with ``ZmxImportError``;
so does a surface tilted or decentred by SCBD, which Optiland does not read.
Others are simplified, and each simplification is reported in ``ZmxImport.notes`` so the user
can be told (such as an aspheric image surface, made flat), as is a file with several
configurations (only one is imported). A spherical image surface is imported as it is.

Because the import is lossy, the file's exact bytes are kept with the design
(``OpticalState.imported_from``) and saved in its project file, so it can be imported again.

Fields: Zemax gives all fields one entrance pupil and object, and pairs every field angle
with every wavelength. Fields given as image heights are turned into angles. Each field
angle becomes a RayCrafter field at the primary wavelength, and each other wavelength an on-
axis field. When there are several angles, the fields are coloured by angle, as Zemax does.
When the stop is in air in front of the first lens (a scan mirror, say), the source plane,
where the beams are defined, is put at the stop: each beam's chief ray passes through its
centre, so it reaches the first lens off axis. Otherwise the source plane is at the first
lens and the beams are centred on it, as RayCrafter's own fields are. Either way the gap
from the source plane is locked, so moving the first lens carries the beams with it.

Stop: where the file's stop is a surface of a lens, that lens is the aperture stop (and the
surface its own stop, if it is not the front one). A stop in air behind the front of the
first lens becomes an aperture that is the stop (``_stop_in_air``). The fields fill the stop
only where the file's aperture is the stop's size (FLOA); with an entrance pupil diameter the
beam is the pupil. A stop in front of the first lens is not made an element.

Clear apertures: Zemax blocks rays only at surfaces with an aperture (CLAP, FLAP, SQAP);
a semi-diameter (DIAM) only sets the drawn size. RayCrafter blocks rays at every lens rim.
A lens with no aperture in the file keeps its catalogue or drawn size, which is usually the
real one, and the user is told if that blocks rays Zemax lets through. Apertures on surfaces
in air, other than the stop's, are not imported and are reported.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from optiland.fileio import load_zemax_file
from optiland.optic import Optic

from raycrafter.core.analysis import trace_spot
from raycrafter.core.gaps import MIN_IMAGE_GAP_MM
from raycrafter.core.image_surface import FLAT_IMAGE, SMALLEST_IMAGE_RADIUS_MM, ImageShape
from raycrafter.core.optic_builder import is_diverging
from raycrafter.core.prescription import (
    LensSurface,
    flipped_prescription,
    lens_surface_from_geometry,
    model_glass_name,
    prescription_from_zmx_text,
)
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    AnyField,
    BeamField,
    ColourRule,
    ImportedSource,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    raycrafter_version,
)
from raycrafter.core.zmx_folds import (
    MirrorFace,
    in_path_order,
    mirror_faces,
    placed_mirrors,
    radius_on_face,
)
from raycrafter.core.zmx_toroid import ImageToroid, take_out_image_toroid
from raycrafter.core.zmx_unfold import (
    UnfoldedZmx,
    ZmxImportError,
    needs_unfolding,
    refuse_surface_tilts,
    unfold_zmx_text,
)
from raycrafter.lenscatalog.catalog import LensCatalog

FIRST_SURFACE_Z = 100.0  # mm; a Zemax file has no axis start, so its surface 1 is put here
DEFAULT_SEMI_APERTURE_MM = 12.7  # used for a lens whose file gives no size at all
DEFAULT_BEAM_DIAMETER_MM = 10.0  # used when the file's aperture is not an entrance pupil
RADIUS_TOLERANCE = 1e-6  # relative; radii match the catalogue when this close
ASPHERE_TOLERANCE = 1e-6  # as above, for conic constants and aspheric coefficients
THICKNESS_TOLERANCE_MM = 1e-3
SEMI_APERTURE_TOLERANCE_MM = 0.01
STOP_MARGIN_MM = 1e-4  # a stop sized to the file's rays is at least this much wider than they
RAY_CHECK_RINGS = 6  # hexapolar rings per field and wavelength when checking apertures


@dataclass
class ZmxImport:
    """The result of loading a .zmx file.

    Attributes
    ----------
    state : OpticalState
        The bench described by the file.
    notes : list of str
        Plain-language notes on anything that was simplified or left out.
    """

    state: OpticalState
    notes: list[str] = field(default_factory=list)


def load_zmx(file_path: str, catalog: LensCatalog) -> ZmxImport:
    """Read a .zmx file and turn it into a bench.

    A file with fold mirrors is unfolded first (``zmx_unfold``): Optiland reads the straight
    text, and each fold becomes a fold mirror among the lenses.

    Parameters
    ----------
    file_path : str
        The Zemax file.
    catalog : LensCatalog
        Lenses found here keep their part number and vendor.

    Returns
    -------
    ZmxImport
        The bench and any notes about what was simplified.

    Raises
    ------
    ZmxImportError
        If the file cannot be read or uses surfaces RayCrafter does not support.
    """
    try:
        content = Path(file_path).read_bytes()
    except OSError as error:
        raise ZmxImportError(f"The file could not be read: {error}") from error
    text = _decode(content)
    unfolded = unfold_zmx_text(text) if needs_unfolding(text) else None
    if unfolded is None:
        refuse_surface_tilts(text)
    folds = unfolded.folds if unfolded else []
    straight_text = unfolded.text if unfolded else text
    straight_text, image_toroid = take_out_image_toroid(straight_text)

    # Optiland warns about catalogue and glass details that do not matter here, also later
    # on, when it first looks up a glass's refractive index.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        as_written = unfolded is None and image_toroid is None
        optic = _read_optic(file_path) if as_written else _read_optic_of_text(straight_text)

        surfaces = optic.surfaces.surfaces
        file_numbers = _file_surface_numbers(unfolded, len(surfaces))
        surface_extras = _read_surface_extras(straight_text, len(surfaces))
        notes: list[str] = _configuration_notes(text)
        if unfolded is not None:
            notes += _ignored_surface_notes(unfolded.ignored_surface_numbers)
        grouping = _lenses_from_surfaces(surfaces, surface_extras, catalog, notes, file_numbers)
        shape = _image_shape(surfaces[-1], image_toroid, grouping, notes)
        surface_z = _surface_z_values(surfaces)
        faces = mirror_faces(folds, surface_z)

        ray_extent = _traced_ray_extent(optic, faces)
        fields_fill_stop = _mark_stop(optic, grouping, notes, file_numbers)
        air_stop = _stop_in_air(optic, grouping, surface_extras, ray_extent, notes, file_numbers)
        if air_stop is not None:
            fields_fill_stop = air_stop.fields_fill_it
        # The beam is defined at the stop or the first lens; with none, just on axis.
        first_lens_z = grouping.lenses[0].z if grouping.lenses else grouping.image_z
        first_lens_surface = grouping.lens_surface_numbers[0][0] if grouping.lenses else None
        fields, source_z = _fields_from_optic(
            optic,
            first_lens_z,
            first_lens_surface,
            notes,
            file_numbers,
            fields_fill_stop,
        )
        # Several angles are told apart by colour; with one, the wavelengths are.
        several_angles = len({beam.angle_deg for beam in fields if isinstance(beam, BeamField)}) > 1
        if not grouping.lenses:
            source_z = AXIS_START_Z

        _note_lenses_that_block_more_than_zemax(grouping, ray_extent, notes)
        _note_apertures_in_air(grouping.air_apertures, ray_extent, notes)

        for lens in grouping.lenses:
            if not lens.is_paraxial and lens.part_number.startswith("Imported"):
                lens.is_negative = is_diverging(lens)

    reach_mm = None if ray_extent is None else ray_extent.fold_radius_mm
    mirrors = placed_mirrors(folds, faces, reach_mm, notes)
    elements: list[AnyElement] = list(grouping.lenses)
    first_surfaces = [numbers[0] for numbers in grouping.lens_surface_numbers]
    if air_stop is not None:
        elements.append(air_stop.aperture)
        first_surfaces.append(air_stop.surface_number)
    state = OpticalState(
        elements=in_path_order(elements, first_surfaces, folds, mirrors),
        image_z=grouping.image_z,
        image_tangential_radius_mm=shape.tangential_radius_mm,
        image_sagittal_radius_mm=shape.sagittal_radius_mm,
        fields=fields,
        source_z=source_z,
        colour_rule=ColourRule.ANGLE if several_angles else ColourRule.WAVELENGTH,
        fields_fill_stop=fields_fill_stop,
    )
    if air_stop is not None:
        _settle_stop_in_air(state, air_stop, notes)
    # The file itself (as it was, folds and all), and the bench as imported, are kept with the
    # design (ImportedSource).
    state.imported_from = ImportedSource.from_bytes(
        file_format="zmx",
        file_name=Path(file_path).name,
        content=content,
        imported_by=raycrafter_version(),
        imported_design=state,
        notes=notes,
    )
    return ZmxImport(state, notes)


# ----------------------------------------------------------------- reading the file


def _decode(content: bytes) -> str:
    """The file's text. Zemax writes UTF-16 with a byte-order mark; older files and
    RayCrafter's are UTF-8."""
    is_utf16 = content[:2] in (b"\xff\xfe", b"\xfe\xff")
    return content.decode("utf-16" if is_utf16 else "utf-8", errors="replace")


def _configuration_notes(text: str) -> list[str]:
    """A note if the file has several configurations (MNUM): only one is imported."""
    for line in text.splitlines():
        words = line.split()
        if words and words[0] == "MNUM" and len(words) > 1:
            try:
                count = int(words[1])
            except ValueError:
                return []
            if count > 1:
                active = words[2] if len(words) > 2 else "1"
                return [
                    f"The file has {count} configurations. Only configuration {active}, "
                    "the one its surfaces are saved in, was imported."
                ]
    return []


def _ignored_surface_notes(numbers: list[int]) -> list[str]:
    """A note naming the surfaces left out because Zemax is set to ignore them."""
    if not numbers:
        return []
    listed = ", ".join(str(number) for number in numbers)
    return [f"Left out the surfaces Zemax is set to ignore: {listed}."]


def _image_shape(
    image_surface, toroid: ImageToroid | None, grouping: SurfaceGrouping, notes: list[str]
) -> ImageShape:
    """The shape of the file's image surface, as RayCrafter keeps it.

    A spherical or toroidal image is imported (#191); unfolding has already turned its signs
    into the path's where there are fold mirrors. Otherwise a curved image is made flat, with a
    note. ``toroid`` is what ``zmx_toroid`` took out of a toroidal image; ``image_surface``
    then has its tangential curve alone.
    """
    geometry = image_surface.geometry
    tangential_mm = _flat_as_inf(float(getattr(geometry, "radius", math.inf)))
    sagittal_mm = tangential_mm if toroid is None else _flat_as_inf(toroid.sagittal_radius_mm)
    conic = float(getattr(geometry, "k", 0.0) or 0.0)
    coefficients = getattr(geometry, "coefficients", None)
    aspheric = coefficients is not None and any(float(value) != 0.0 for value in coefficients)
    aspheric = aspheric or (toroid is not None and toroid.has_other_terms)
    shape = ImageShape(tangential_mm, sagittal_mm)
    if shape.is_flat and not aspheric:
        return FLAT_IMAGE
    if aspheric or conic != 0.0:
        why = "it is neither a sphere nor a plain toroid"
    elif grouping.image_in_glass:
        why = "it is inside glass"
    elif min(abs(tangential_mm), abs(sagittal_mm)) < SMALLEST_IMAGE_RADIUS_MM:
        why = f"a radius of it is under {SMALLEST_IMAGE_RADIUS_MM:g} mm"
    else:
        return shape
    notes.append(
        f"The file's image surface is curved and was made flat, as {why}. Spots and other "
        "results away from the axis differ from Zemax's."
    )
    return FLAT_IMAGE


def _flat_as_inf(radius_mm: float) -> float:
    """A radius from a file, where 0 and either infinity mean flat."""
    return math.inf if radius_mm == 0.0 or math.isinf(radius_mm) else radius_mm


def _file_surface_numbers(unfolded: UnfoldedZmx | None, surface_count: int) -> list[int]:
    """The file's number of each surface Optiland read (the same numbers if nothing was
    taken out)."""
    if unfolded is None:
        return list(range(surface_count))
    if len(unfolded.file_surface_numbers) != surface_count:
        raise ZmxImportError(
            "Optiland read a different number of surfaces from the file than expected after "
            f"unfolding it ({surface_count}, not {len(unfolded.file_surface_numbers)})."
        )
    return unfolded.file_surface_numbers


def _read_optic_of_text(text: str) -> Optic:
    """The text as an Optiland system (it can only read a file, so a temporary one is made
    and always deleted)."""
    handle, temporary_path = tempfile.mkstemp(suffix=".zmx")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(text)
        return _read_optic(temporary_path)
    finally:
        os.unlink(temporary_path)


def _read_optic(file_path: str) -> Optic:
    """The file as an Optiland system, with the size of a floating stop put right.

    Optiland workaround (Optiland 0.6.3): where the system aperture is the stop's size
    (FLOA), the reader takes the stop's semi-diameter (DIAM) as its diameter, so the stop
    comes out half as wide. Fixed on Optiland main, not yet released; see optiland_fix.md.

    Raises
    ------
    ZmxImportError
        If Optiland cannot read the file.
    """
    try:
        optic = load_zemax_file(file_path)
    except Exception as error:  # Optiland raises many kinds of error for a bad file
        raise ZmxImportError(f"Optiland could not read the file: {error}") from error
    if optic.aperture is not None and optic.aperture.ap_type == "float_by_stop_size":
        optic.set_aperture("float_by_stop_size", 2.0 * float(optic.aperture.value))
    return optic


# ------------------------------------------------------- what Optiland does not read
#
# The glass line (GLAS) is read here too: Optiland makes a model glass of any name it does
# not know, and does not say which glass the file named.
#
# Optiland workaround (Optiland 0.6.3): its Zemax reader ignores square apertures (SQAP) and
# surface comments (COMM), and keeps the semi-diameter (DIAM) only for the stop. RayCrafter
# needs all three, so they are read from the file text here. Fixed on Optiland main, not yet
# released: https://github.com/optiland/optiland/issues/931 (SQAP) and
# https://github.com/optiland/optiland/issues/928 (DIAM); see optiland_fix.md. Once a release
# reads them, this section and its callers should use Optiland instead.


@dataclass
class SurfaceExtras:
    """What the file says about one surface beyond what Optiland reads (all optional).

    Attributes
    ----------
    comment : str
        The surface's comment (COMM), e.g. "fold mirror".
    semi_diameter_mm : float or None
        The drawn semi-diameter (DIAM). Zemax does not block rays outside it.
    square_half_widths_mm : tuple of float or None
        Half-widths in x and y of a rectangular aperture (SQAP), which does block rays.
    model_glass : tuple of float or None
        Index, Abbe number and partial dispersion offset of a model glass (``___BLANK``).
    """

    comment: str = ""
    model_glass: tuple[float, float, float] | None = None
    semi_diameter_mm: float | None = None
    square_half_widths_mm: tuple[float, float] | None = None


MODEL_GLASS = "___BLANK"  # the name a ZMX file gives a model glass

_SURFACE_START = re.compile(r"^SURF\s+\d+", re.MULTILINE)


def _read_surface_extras(text: str, surface_count: int) -> list[SurfaceExtras]:
    """Comment, semi-diameter and square aperture of every surface, from the file text.

    ``text`` is what Optiland read: with folds, the unfolded text, so that its surfaces are
    Optiland's. Returns ``surface_count`` empty entries if the text cannot be matched to
    Optiland's surfaces (a different count), so that the import goes on without these details.
    """
    starts = [match.start() for match in _SURFACE_START.finditer(text)]
    blocks = [text[start:end] for start, end in zip(starts, starts[1:] + [len(text)])]
    if len(blocks) != surface_count:
        return [SurfaceExtras() for _ in range(surface_count)]

    extras = []
    for block in blocks:
        surface = SurfaceExtras()
        for line in block.splitlines()[1:]:
            words = line.split()
            if not words:
                continue
            if words[0] == "COMM":
                surface.comment = line.strip()[len("COMM") :].strip()
            try:
                if words[0] == "DIAM" and len(words) > 1:
                    surface.semi_diameter_mm = float(words[1])
                elif words[0] == "SQAP" and len(words) > 2:
                    surface.square_half_widths_mm = (float(words[1]), float(words[2]))
                elif words[:2] == ["GLAS", MODEL_GLASS] and len(words) > 5:
                    # GLAS ___BLANK 1 0 nd Vd dPgF ..., perhaps with decimal commas.
                    numbers = [float(word.replace(",", ".")) for word in words[4:7]]
                    partial_offset = numbers[2] if len(numbers) > 2 else 0.0
                    surface.model_glass = (numbers[0], numbers[1], partial_offset)
            except ValueError as error:
                raise ZmxImportError(
                    f"The file has a value that is not a number: {line.strip()!r}"
                ) from error
        extras.append(surface)
    return extras


# --------------------------------------------------------------------------- lenses


@dataclass
class ClearAperture:
    """A surface's aperture from the file: round, or rectangular (SQAP).

    Attributes
    ----------
    semi_aperture_mm : float
        Radius of the round aperture, or of the largest circle inside the rectangle.
    square_half_widths_mm : tuple of float or None
        For a rectangular aperture, its half-widths in x and y.
    """

    semi_aperture_mm: float
    square_half_widths_mm: tuple[float, float] | None = None

    def describe(self) -> str:
        """E.g. "a 38 mm round aperture" or "a 35 x 48 mm rectangular aperture"."""
        if self.square_half_widths_mm is None:
            return f"a {2 * self.semi_aperture_mm:g} mm round aperture"
        half_x, half_y = self.square_half_widths_mm
        return f"a {2 * half_x:g} x {2 * half_y:g} mm rectangular aperture"


@dataclass
class AirAperture:
    """An aperture on a surface with air on both sides, which RayCrafter cannot model.

    ``surface_number`` is the surface's number in what Optiland read; ``file_number`` is its
    number in the file, which is what the user is told.
    """

    surface_number: int
    file_number: int
    comment: str
    aperture: ClearAperture


@dataclass
class SurfaceGrouping:
    """The file's surfaces turned into lenses, plus what could not be turned into anything.

    Attributes
    ----------
    lenses : list of PlacedLens
        Placed from FIRST_SURFACE_Z onwards.
    lens_surface_numbers : list of list of int
        For each lens, the numbers of the file surfaces it is made of.
    lens_has_file_aperture : list of bool
        For each lens, True if the file gives one of its surfaces an aperture. Otherwise
        Zemax blocks no rays at the lens, whatever size it is drawn.
    air_apertures : list of AirAperture
        Apertures on surfaces in air, which were left out.
    image_z : float
        z of the image plane.
    """

    lenses: list[PlacedLens] = field(default_factory=list)
    lens_surface_numbers: list[list[int]] = field(default_factory=list)
    lens_has_file_aperture: list[bool] = field(default_factory=list)
    air_apertures: list[AirAperture] = field(default_factory=list)
    image_z: float = 0.0
    image_in_glass: bool = False

    def add(
        self,
        lens: PlacedLens,
        surface_numbers: list[int],
        apertures: list[ClearAperture | None],
    ) -> None:
        """Append one lens, the file surfaces it came from and their apertures."""
        self.lenses.append(lens)
        self.lens_surface_numbers.append(surface_numbers)
        self.lens_has_file_aperture.append(any(aperture is not None for aperture in apertures))


def _lenses_from_surfaces(
    surfaces: list,
    surface_extras: list[SurfaceExtras],
    catalog: LensCatalog,
    notes: list[str],
    file_numbers: list[int],
) -> SurfaceGrouping:
    """Group the file's surfaces (object first, image last) into lenses.

    ``file_numbers`` gives each surface's number in the file, for what the user is told.
    """
    grouping = SurfaceGrouping()
    current_surfaces: list[LensSurface] = []  # the lens being collected
    current_numbers: list[int] = []  # its file surface numbers
    current_apertures: list[ClearAperture | None] = []  # None where the file gives none
    lens_front_z = 0.0
    z = FIRST_SURFACE_Z  # the vertex z of the surface being read
    unmatched_count = 0

    def finish_lens() -> None:
        """Make a lens of the surfaces collected, and start afresh."""
        nonlocal unmatched_count
        matched = _match_catalogue(current_surfaces, current_apertures, lens_front_z, catalog)
        if matched is None:
            unmatched_count += 1
            matched = _imported_lens(
                list(current_surfaces),
                current_apertures,
                [surface_extras[number] for number in current_numbers],
                lens_front_z,
                unmatched_count,
                notes,
            )
        grouping.add(matched, list(current_numbers), current_apertures)
        for collected in (current_surfaces, current_numbers, current_apertures):
            collected.clear()

    for surface_number, surface in enumerate(surfaces[1:-1], start=1):
        file_number = file_numbers[surface_number]
        shape = _surface_shape(surface, file_number)
        thickness = float(surface.thickness)
        extras = surface_extras[surface_number]
        aperture = _clear_aperture(surface, extras)
        material = _material_name(surface, extras, file_number, notes)

        if getattr(surface, "surface_type", "") == "paraxial":
            if current_surfaces:
                raise ZmxImportError(f"Surface {file_number} is a paraxial surface inside glass.")
            paraxial_lens = _paraxial_lens(surface, z, aperture, [extras], notes)
            grouping.add(paraxial_lens, [surface_number], [aperture])
        elif material != "air":
            if not current_surfaces:
                lens_front_z = z
            current_surfaces.append(
                replace(shape, thickness_after=thickness, material_after=material)
            )
            current_numbers.append(surface_number)
            current_apertures.append(aperture)
        elif current_surfaces:
            # Air after glass: this surface is the back of the lens being collected.
            current_surfaces.append(shape)
            current_numbers.append(surface_number)
            current_apertures.append(aperture)
            finish_lens()
        else:
            # Air on both sides: a dummy surface, a stop or a baffle. Only its thickness and
            # any aperture matter.
            if not shape.is_flat:
                notes.append(f"Surface {file_number} is curved but has air on both sides; ignored.")
            if aperture is not None:
                grouping.air_apertures.append(
                    AirAperture(surface_number, file_number, extras.comment, aperture)
                )
        z += thickness

    if current_surfaces:  # the image is inside the glass
        grouping.image_in_glass = True
        notes.append(
            f"The image is inside the glass behind surface {file_numbers[current_numbers[-1]]}. "
            "RayCrafter cannot put the image inside glass yet, so the glass was given a flat "
            "back face at the image plane: rays meet the image where they do in Zemax. Moving "
            "the image plane away from the glass puts it in air."
        )
        current_surfaces.append(LensSurface(np.inf, 0.0, "air"))
        current_numbers.append(len(surfaces) - 1)  # that face is at the file's image surface
        current_apertures.append(None)
        finish_lens()
    if unmatched_count:
        notes.append(
            f'{unmatched_count} lens(es) are not in the catalogue and were named "Imported lens N".'
        )
    grouping.image_z = z
    return grouping


def _surface_shape(surface, surface_number: int) -> LensSurface:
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


def _material_name(surface, extras: SurfaceExtras, surface_number: int, notes: list[str]) -> str:
    """The glass after a surface, or "air".

    Air is any material with a refractive index of 1. A glass with a catalogue name keeps
    it. A model glass (index and Abbe number only) is named by its numbers
    (``model_glass_name``), and the user is told what that leaves out.

    Raises
    ------
    ZmxImportError
        For a glass with neither: one Optiland does not know by its name, or a model glass
        whose numbers describe no glass.
    """
    material = surface.material_post
    index = float(np.asarray(material.n(0.555)).ravel()[0])
    if abs(index - 1.0) < 1e-6:
        return "air"
    if extras.model_glass is not None:
        index_d, abbe_d, partial_offset = extras.model_glass
        try:
            model_name = model_glass_name(index_d, abbe_d)
        except ValueError as error:
            raise ZmxImportError(f"The glass after surface {surface_number}: {error}.") from error
        ignored = (
            f" Its partial dispersion offset ({partial_offset:g}) is not used."
            if partial_offset
            else ""
        )
        note = (
            f"The file has a model glass (index {index_d:g}, Abbe number {abbe_d:g}). Its "
            f"index at other wavelengths is estimated from those two numbers, and may differ "
            f"a little from Zemax's.{ignored}"
        )
        if note not in notes:
            notes.append(note)
        return model_name
    name = getattr(material, "name", None)
    if not isinstance(name, str) or not name:
        raise ZmxImportError(
            f"The glass after surface {surface_number} has no catalogue name (an unknown glass?)."
        )
    return name


def _clear_aperture(surface, extras: SurfaceExtras) -> ClearAperture | None:
    """The surface's aperture in the file (round from Optiland, or SQAP), or None."""
    aperture = surface.aperture
    r_max = getattr(aperture, "r_max", None) if aperture is not None else None
    if r_max is not None:
        return ClearAperture(float(r_max))
    if extras.square_half_widths_mm is not None:
        return ClearAperture(min(extras.square_half_widths_mm), extras.square_half_widths_mm)
    return None


def _drawn_semi_aperture(extras: list[SurfaceExtras]) -> float:
    """The largest semi-diameter (DIAM) of a lens's surfaces, or the default if none is given."""
    semi_diameters = [
        surface.semi_diameter_mm for surface in extras if surface.semi_diameter_mm is not None
    ]
    return max(semi_diameters, default=0.0) or DEFAULT_SEMI_APERTURE_MM


def _note_rectangular(
    lens_name: str, apertures: list[ClearAperture | None], notes: list[str]
) -> None:
    """Tell the user when a rectangular aperture was replaced by the circle inside it."""
    rectangular = [
        aperture for aperture in apertures if aperture and aperture.square_half_widths_mm
    ]
    if rectangular:
        notes.append(
            f"{lens_name} has {rectangular[0].describe()}; RayCrafter apertures are round, "
            f"so the {2 * rectangular[0].semi_aperture_mm:g} mm circle inside it was used."
        )


def _paraxial_lens(
    surface,
    z: float,
    aperture: ClearAperture | None,
    extras: list[SurfaceExtras],
    notes: list[str],
) -> PlacedLens:
    """A paraxial lens at ``z``, sized by its aperture or else by its drawn semi-diameter."""
    focal_length_mm = float(surface.interaction_model.f)
    name = f"Paraxial f={focal_length_mm:+g} mm"
    _note_rectangular(name, [aperture], notes)
    return PlacedLens(
        part_number=name,
        surfaces=[],
        semi_aperture=aperture.semi_aperture_mm if aperture else _drawn_semi_aperture(extras),
        z=z,
        is_negative=focal_length_mm < 0,
        paraxial_focal_length_mm=focal_length_mm,
    )


def _imported_lens(
    surfaces: list[LensSurface],
    apertures: list[ClearAperture | None],
    extras: list[SurfaceExtras],
    front_z: float,
    lens_number: int,
    notes: list[str],
) -> PlacedLens:
    """A lens that is not in the catalogue, with the file's prescription and aperture."""
    name = f"Imported lens {lens_number}"
    known_apertures = [aperture.semi_aperture_mm for aperture in apertures if aperture]
    _note_rectangular(name, apertures, notes)
    return PlacedLens(
        part_number=name,
        surfaces=surfaces,
        semi_aperture=min(known_apertures) if known_apertures else _drawn_semi_aperture(extras),
        z=front_z,
    )


# ------------------------------------------------------------------ catalogue matching


def _match_catalogue(
    surfaces: list[LensSurface],
    apertures: list[ClearAperture | None],
    front_z: float,
    catalog: LensCatalog,
) -> PlacedLens | None:
    """The catalogue lens with this prescription, in either orientation, or None.

    Only entries with the same curvatures (read cheaply from their ZMX text) are parsed and
    compared in full, since parsing every entry with Optiland would take seconds. The clear
    apertures must match too, surface by surface, where the file gives them.
    """
    curvature_key = _curvature_key([surface.radius for surface in surfaces])
    known_apertures = [aperture.semi_aperture_mm for aperture in apertures if aperture]
    for part_number, entry in catalog.items():
        if _catalogue_curvature_key(entry.zmx_text) != curvature_key:
            continue
        widest_mm = entry.semi_aperture + SEMI_APERTURE_TOLERANCE_MM
        if any(aperture > widest_mm for aperture in known_apertures):
            continue  # no surface of the entry is this wide: not worth parsing it
        catalogue_surfaces = prescription_from_zmx_text(entry.zmx_text, entry.per_surface_apertures)
        for flipped in (False, True):
            oriented = flipped_prescription(catalogue_surfaces) if flipped else catalogue_surfaces
            if _same_prescription(oriented, surfaces) and _same_apertures(
                oriented, apertures, entry.semi_aperture
            ):
                return PlacedLens(
                    part_number=part_number,
                    surfaces=catalogue_surfaces,
                    semi_aperture=entry.semi_aperture,
                    z=front_z,
                    flipped=flipped,
                    is_negative=entry.is_negative,
                    vendor=entry.vendor,
                    mount_type=entry.mount_type,
                )
    return None


def _same_apertures(
    expected: list[LensSurface], found: list[ClearAperture | None], lens_semi_aperture_mm: float
) -> bool:
    """True if every aperture the file gives is that of the catalogue surface it is on."""
    for surface, aperture in zip(expected, found):
        if aperture is None:
            continue
        own_mm = surface.semi_aperture_mm
        expected_mm = lens_semi_aperture_mm if own_mm is None else own_mm
        if abs(aperture.semi_aperture_mm - expected_mm) > SEMI_APERTURE_TOLERANCE_MM:
            return False
    return True


def _curvature_key(radii: list[float]) -> tuple[float, ...]:
    """Sorted magnitudes of the non-zero curvatures (1/mm), rounded so tiny errors match."""
    curvatures = [abs(1.0 / radius) for radius in radii if np.isfinite(radius) and radius != 0]
    return tuple(sorted(round(curvature, 7) for curvature in curvatures))


_CURV_PATTERN = re.compile(r"^\s*CURV\s+(\S+)", re.MULTILINE)


@lru_cache(maxsize=None)
def _catalogue_curvature_key(zmx_text: str) -> tuple[float, ...]:
    """The curvature key of a catalogue ZMX text, from its CURV lines (cached per text)."""
    curvatures = [float(value) for value in _CURV_PATTERN.findall(zmx_text)]
    return _curvature_key([1.0 / curvature for curvature in curvatures if curvature != 0.0])


def _same_prescription(expected: list[LensSurface], found: list[LensSurface]) -> bool:
    """True if two prescriptions have the same shapes, glass thicknesses and glasses."""
    if len(expected) != len(found):
        return False
    for index, (one, other) in enumerate(zip(expected, found)):
        if np.isinf(one.radius) != np.isinf(other.radius):
            return False
        if np.isfinite(one.radius) and not np.isclose(
            one.radius, other.radius, rtol=RADIUS_TOLERANCE
        ):
            return False
        if not _same_asphere(one, other):
            return False
        if one.material_after.upper() != other.material_after.upper():
            return False
        is_last = index == len(expected) - 1  # its thickness is the gap after the lens
        if (
            not is_last
            and abs(one.thickness_after - other.thickness_after) > THICKNESS_TOLERANCE_MM
        ):
            return False
    return True


def _same_asphere(one: LensSurface, other: LensSurface) -> bool:
    """True if two surfaces have the same conic constant and aspheric coefficients."""
    if len(one.aspheric_coefficients) != len(other.aspheric_coefficients):
        return False
    if not np.isclose(one.conic, other.conic, rtol=ASPHERE_TOLERANCE, atol=ASPHERE_TOLERANCE):
        return False
    # The coefficients can be tiny (1e-20), so they are only compared relative to themselves.
    return all(
        np.isclose(first, second, rtol=ASPHERE_TOLERANCE, atol=0.0)
        for first, second in zip(one.aspheric_coefficients, other.aspheric_coefficients)
    )


# ------------------------------------------------------------- apertures and rays


def _surface_z_values(surfaces: list) -> list[float]:
    """The z of every surface's vertex on the bench: surface 1 is at FIRST_SURFACE_Z.

    The object is at ``-inf`` if it is at infinity.
    """
    z_values = [FIRST_SURFACE_Z - float(surfaces[0].thickness)]
    if len(surfaces) > 1:
        z_values.append(FIRST_SURFACE_Z)
    for number in range(1, len(surfaces) - 1):
        z_values.append(z_values[number] + float(surfaces[number].thickness))
    return z_values


@dataclass
class RayExtent:
    """How far from the axis the file's own rays reach at each surface (mm).

    Only rays that arrive at a surface count there; a ray blocked further up is left out.
    Each array has one entry per surface of the file (as Optiland read it).

    ``fold_radius_mm`` has one entry per fold mirror: the largest distance from the face's
    centre, on the face, of a ray that reaches it.
    """

    radius: np.ndarray
    abs_x: np.ndarray
    abs_y: np.ndarray
    fold_radius_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))


def _traced_ray_extent(optic, mirror_faces: Sequence[MirrorFace] = ()) -> RayExtent | None:
    """Trace every field and wavelength of the file in Optiland, and record the ray extent.

    This is the file's own system, so the rays go where Zemax sends them (except that
    Optiland does not block rays at rectangular apertures, or at fold mirrors, which it has
    not been given). Returns None if Optiland cannot trace the system, in which case apertures
    are not checked.

    A fold mirror lies between two surfaces of the unfolded system, so where the rays meet its
    face is worked out from where they meet the surface after it and the direction they leave
    the one before.
    """
    surface_count = len(optic.surfaces.surfaces)
    extent = RayExtent(*(np.zeros(surface_count) for _ in range(3)))
    extent.fold_radius_mm = np.zeros(len(mirror_faces))
    max_field = float(optic.fields.max_field) or 1.0  # Optiland's fields are relative to it
    try:
        vertex_z = [
            float(np.asarray(surface.geometry.cs.position_in_gcs).ravel()[2])
            for surface in optic.surfaces.surfaces
        ]
        for field_point in optic.fields.fields:
            for wavelength in optic.wavelengths.wavelengths:
                optic.trace(
                    float(field_point.x) / max_field,
                    float(field_point.y) / max_field,
                    float(wavelength.value),
                    RAY_CHECK_RINGS,
                    "hexapolar",
                )
                x = np.asarray(optic.surfaces.x, dtype=float)
                y = np.asarray(optic.surfaces.y, dtype=float)
                intensity = np.asarray(optic.surfaces.intensity, dtype=float)
                # A ray arrives at a surface if it got through the one before.
                arrived = np.ones_like(intensity, dtype=bool)
                arrived[1:] = intensity[:-1] > 0
                extent.radius = np.maximum(
                    extent.radius, _largest_arriving(np.hypot(np.abs(x), np.abs(y)), arrived)
                )
                extent.abs_x = np.maximum(extent.abs_x, _largest_arriving(np.abs(x), arrived))
                extent.abs_y = np.maximum(extent.abs_y, _largest_arriving(np.abs(y), arrived))
                for number, face in enumerate(mirror_faces):
                    radius = radius_on_face(optic, face, vertex_z, x, y, arrived)
                    extent.fold_radius_mm[number] = max(extent.fold_radius_mm[number], radius)
    except Exception:  # Optiland cannot trace every system it can read
        return None
    return extent


def _largest_arriving(values: np.ndarray, arrived: np.ndarray) -> np.ndarray:
    """Per surface (row), the largest value among the rays that arrived there."""
    return np.nanmax(np.where(arrived, values, 0.0), axis=1)


def _note_lenses_that_block_more_than_zemax(
    grouping: SurfaceGrouping, ray_extent: RayExtent | None, notes: list[str]
) -> None:
    """Tell the user where RayCrafter blocks rays that Zemax lets through.

    Zemax blocks rays only at surfaces with an aperture; a lens with none in the file is
    just drawn at its semi-diameter. RayCrafter blocks rays at every lens rim, and keeps the
    lens's size as it is: its catalogue size, or the size the file draws it. That size is
    often the real one (e.g. an objective's back aperture), so it is not enlarged to match
    Zemax; the difference is reported instead.
    """
    for lens, numbers, file_has_aperture in zip(
        grouping.lenses, grouping.lens_surface_numbers, grouping.lens_has_file_aperture
    ):
        if file_has_aperture:
            continue  # Zemax blocks rays at the file's aperture too
        if ray_extent is not None:
            widest_ray_mm = float(max(ray_extent.radius[number] for number in numbers))
            if widest_ray_mm <= lens.semi_aperture:
                continue  # no difference from Zemax
            effect = (
                f"some of the file's rays reach {widest_ray_mm:.1f} mm from the axis there, "
                "so RayCrafter blocks rays that Zemax lets through"
            )
        else:
            effect = "this may block rays that Zemax lets through"
        is_catalogue_lens = lens.vendor is not None
        size = "its catalogue size" if is_catalogue_lens else "the size the file draws it"
        notes.append(
            f"{lens.part_number} has no aperture in the file, so Zemax blocks no rays there. "
            f"RayCrafter blocks rays outside {size} ({2 * lens.semi_aperture:g} mm across); "
            f"{effect}."
        )


def _note_apertures_in_air(
    air_apertures: list[AirAperture], ray_extent: RayExtent | None, notes: list[str]
) -> None:
    """Tell the user about each aperture in air that was left out, and whether it matters."""
    for air_aperture in air_apertures:
        number, aperture = air_aperture.surface_number, air_aperture.aperture
        if ray_extent is None:
            effect = "whether it blocks any of the file's rays was not checked"
        elif _blocks_rays(aperture, ray_extent, number):
            effect = "it blocks some of the file's rays, which RayCrafter lets through"
        else:
            effect = "none of the file's rays reach its edge"
        label = f' ("{air_aperture.comment}")' if air_aperture.comment else ""
        notes.append(
            f"Surface {air_aperture.file_number}{label} has {aperture.describe()} in air. RayCrafter does not "
            f"import that yet, so it was left out; {effect}."
        )


def _blocks_rays(aperture: ClearAperture, ray_extent: RayExtent, surface_number: int) -> bool:
    """True if some traced ray reaches the surface outside the aperture."""
    if aperture.square_half_widths_mm is None:
        return bool(ray_extent.radius[surface_number] > aperture.semi_aperture_mm)
    half_x, half_y = aperture.square_half_widths_mm
    return bool(
        ray_extent.abs_x[surface_number] > half_x or ray_extent.abs_y[surface_number] > half_y
    )


# --------------------------------------------------------------------------- fields


def _mark_stop(optic, grouping: SurfaceGrouping, notes: list[str], file_numbers: list[int]) -> bool:
    """Make the lens that holds the file's stop the aperture stop; True if the fields fill it.

    The stop is a surface of a lens (a design's own stop, if it is not the lens's front
    surface). The fields fill it only where the file's aperture is the stop's size (Zemax's
    "float by stop size"): there the stop sets the beam, as in RayCrafter. With an entrance
    pupil diameter the stop may be wider than the beam, so it is marked but not filled.

    A stop in air is not on any lens (see ``_stop_in_air``).
    """
    stop_number = int(optic.surfaces.stop_index)
    for lens, numbers in zip(grouping.lenses, grouping.lens_surface_numbers):
        if stop_number not in numbers:
            continue
        lens.is_stop = True
        position = numbers.index(stop_number)
        if position > 0 and not lens.is_paraxial:
            # The file's surfaces run front to back; a flipped catalogue lens is stored the other way.
            stored = len(lens.surfaces) - 1 - position if lens.flipped else position
            lens.surfaces[stored] = replace(lens.surfaces[stored], is_own_stop=True)
        return _is_floating_stop(optic)
    return False


def _is_floating_stop(optic) -> bool:
    """True if the file's aperture is the stop's size (Zemax's "float by stop size")."""
    return optic.aperture is not None and optic.aperture.ap_type == "float_by_stop_size"


@dataclass
class AirStop:
    """The file's stop on a surface in air, made an aperture.

    ``surface_number`` is its number in what Optiland read, ``file_number`` in the file.
    """

    aperture: PlacedAperture
    surface_number: int
    file_number: int
    size_source: str  # where the diameter came from, for the user
    fields_fill_it: bool


def _stop_in_air(
    optic,
    grouping: SurfaceGrouping,
    surface_extras: list[SurfaceExtras],
    ray_extent: RayExtent | None,
    notes: list[str],
    file_numbers: list[int],
) -> AirStop | None:
    """The file's stop as an aperture, if it is in air behind the front of the first lens.

    In front of the first lens a stop is instead where the source plane goes (see
    ``_fields_from_optic``). The aperture's diameter is that of a round aperture the file
    puts there; else, for a floating stop, its size, which the fields then fill; else the
    drawn semi-diameter (DIAM) or the reach of the file's rays, whichever is larger, rounded
    up so that nothing is blocked that Zemax lets through. With none of these, no aperture
    is made and the user is told.
    """
    number = int(optic.surfaces.stop_index)
    on_a_lens = any(number in numbers for numbers in grouping.lens_surface_numbers)
    if on_a_lens or not grouping.lenses or number <= grouping.lens_surface_numbers[0][0]:
        return None
    file_number = file_numbers[number]
    own = next((air for air in grouping.air_apertures if air.surface_number == number), None)
    if own is not None:
        grouping.air_apertures.remove(own)  # it is imported after all
        diameter_mm = 2.0 * own.aperture.semi_aperture_mm
        source = "the file's aperture there"
        if own.aperture.square_half_widths_mm is not None:
            source = f"the circle inside {own.aperture.describe()}"
    elif _is_floating_stop(optic):
        diameter_mm = float(optic.aperture.value)
        source = "the stop's size in the file"
    else:
        radius_mm = surface_extras[number].semi_diameter_mm or 0.0
        if ray_extent is not None:
            radius_mm = max(radius_mm, float(ray_extent.radius[number]))
        diameter_mm = math.ceil((2.0 * radius_mm + STOP_MARGIN_MM) * 100.0) / 100.0
        source = (
            "the file sets no aperture there, so this is its semi-diameter, rounded up to "
            "block none of the file's rays; a wider beam would be clipped here"
        )
        if radius_mm <= 0.0:
            diameter_mm = 0.0
    if not diameter_mm > 0.0:
        notes.append(
            f"The stop (surface {file_number}) is in air and the file gives it no size, so no "
            "element was made the aperture stop."
        )
        return None
    z = _surface_z_values(optic.surfaces.surfaces)[number]
    aperture = PlacedAperture(z=z, diameter_mm=diameter_mm, is_stop=True)
    return AirStop(aperture, number, file_number, source, _is_floating_stop(optic))


def _settle_stop_in_air(state: OpticalState, air_stop: AirStop, notes: list[str]) -> None:
    """Keep the stop's aperture only if it suits the imported beams, make room between it
    and the image plane, and tell the user.

    With an entrance pupil diameter the beams are centred on the first lens, not aimed
    through a stop behind it, so tilted ones may miss an aperture that in Zemax they would
    pass. It is then left out.
    """
    aperture = air_stop.aperture
    where = f"The stop (surface {air_stop.file_number}) is in air"
    if not air_stop.fields_fill_it and _blocks_the_fields(state, aperture):
        state.elements.remove(aperture)
        notes.append(
            f"{where}. It was not made an aperture, as it would block rays of these beams, "
            "which are not aimed through it."
        )
        return
    notes.append(
        f"{where} and was imported as an aperture, the stop, {aperture.diameter_mm:g} mm "
        f"across ({air_stop.size_source})."
    )
    nearest_image_z = aperture.z + MIN_IMAGE_GAP_MM
    if state.elements[-1] is aperture and state.image_z < nearest_image_z:
        notes.append(
            f"The image plane was moved back {nearest_image_z - state.image_z:g} mm, to be "
            f"{MIN_IMAGE_GAP_MM:g} mm behind that aperture."
        )
        state.image_z = nearest_image_z


def _blocks_the_fields(state: OpticalState, aperture: PlacedAperture) -> bool:
    """True if fewer rays of some field get through with this aperture than without it."""
    without = replace(state, elements=[each for each in state.elements if each is not aperture])
    return any(
        trace_spot(state, light).pattern_rays_through
        < trace_spot(without, light).pattern_rays_through
        for light in state.fields
    )


def _field_angles_deg(optic, notes: list[str]) -> list[float]:
    """The beam angle (degrees, towards y) of each of the file's fields, in the file's order.

    Fields given as image heights, paraxial or real, are turned into the angle at which
    Optiland's chief ray for that height leaves the object. Fields given in any other way
    are replaced by one on axis, and the user is told.
    """
    values = [float(field_point.y) for field_point in optic.fields.fields] or [0.0]
    definition = type(optic.fields.field_definition).__name__
    if definition == "AngleField":
        return values
    if "ImageHeight" in definition:
        angles = _chief_ray_angles_deg(optic, values)
        if angles is not None:
            converted = ", ".join(
                f"{height:g} mm is {angle:.3f} deg"
                for height, angle in dict(zip(values, angles)).items()
                if height != 0.0
            )
            if converted:
                notes.append(
                    f"The file gives its fields as image heights, which were turned into beam "
                    f"angles: {converted}."
                )
            return angles
    notes.append("The file's fields are not angles; one on-axis field was used instead.")
    return [0.0]


def _chief_ray_angles_deg(optic, heights_mm: list[float]) -> list[float] | None:
    """The angle at which the chief ray of each image height (y) leaves the object; None if
    Optiland cannot work one out."""
    max_field = float(optic.fields.max_field) or 1.0  # Optiland's fields are relative to it
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)
    angles = []
    try:
        for height_mm in heights_mm:
            optic.trace_generic(0.0, height_mm / max_field, 0.0, 0.0, wavelength_um)
            direction_y = float(np.asarray(optic.surfaces.M)[0][0])  # leaving the object
            direction_z = float(np.asarray(optic.surfaces.N)[0][0])
            angles.append(round(float(np.degrees(np.arctan2(direction_y, direction_z))), 9))
    except Exception:  # Optiland cannot aim every system it can read
        return None
    return angles if np.isfinite(angles).all() else None


def _fields_from_optic(
    optic,
    first_lens_z: float,
    first_lens_surface: int | None,
    notes: list[str],
    file_numbers: list[int],
    fields_fill_stop: bool = False,
) -> tuple[list[AnyField], float]:
    """RayCrafter fields from the file's aperture, object, stop, field angles and wavelengths.

    Each beam is described at the source plane (see ``BeamField``), which is put at the stop
    if the stop is in air in front of the first lens, and otherwise at the first lens:

    - the beam's width there is the entrance pupil diameter, and its vergence that of light
      from the object;
    - at the stop the chief ray of every beam crosses the axis, so the offset is zero; the
      beam then meets the first lens off axis, as in Zemax.

    Parameters
    ----------
    optic : optiland.optic.Optic
        The system read from the file.
    first_lens_z : float
        z (mm) of the first lens's front vertex on the bench.
    first_lens_surface : int or None
        The file surface number of the first lens's front surface (None with no lenses).
    notes : list of str
        Notes for the user are appended here.
    file_numbers : list of int
        The file's number of each surface, for what the user is told.
    fields_fill_stop : bool
        True if the bench's fields fill the stop, which aims them through it wherever it is.

    Returns
    -------
    tuple of (list of BeamField, float)
        The fields, and the z (mm) of the source plane on the bench.
    """
    surfaces = optic.surfaces.surfaces
    object_distance_mm = float(surfaces[0].thickness)
    object_z = FIRST_SURFACE_Z - object_distance_mm  # -inf for an object at infinity
    stop_number = int(optic.surfaces.stop_index)
    stop_z = FIRST_SURFACE_Z + sum(float(surface.thickness) for surface in surfaces[1:stop_number])
    stop_is_in_front = first_lens_surface is not None and stop_number < first_lens_surface
    source_z = stop_z if stop_is_in_front else first_lens_z
    aperture = optic.aperture
    if aperture is not None and aperture.ap_type == "EPD":
        diameter_mm = float(aperture.value)
    else:
        diameter_mm = DEFAULT_BEAM_DIAMETER_MM
        notes.append(
            f"The file's aperture is not an entrance pupil diameter; the beam was set to "
            f"{DEFAULT_BEAM_DIAMETER_MM:g} mm."
        )

    object_to_source_mm = source_z - object_z
    if np.isinf(object_to_source_mm) or object_to_source_mm == 0.0:
        vergence = 0.0
    else:
        vergence = -1000.0 / object_to_source_mm

    angles = _field_angles_deg(optic, notes)
    if any(float(field_point.x) != 0.0 for field_point in optic.fields.fields):
        notes.append("Field x coordinates were dropped: RayCrafter beams tilt in y only.")
    angles = list(dict.fromkeys(angles))  # each angle once, in the file's order
    if (
        first_lens_surface is not None
        and stop_number > first_lens_surface
        and any(angles)
        and not fields_fill_stop
    ):
        notes.append(
            f"The stop (surface {file_numbers[stop_number]}) is not in front of the first lens, so each "
            "beam was centred on the first lens rather than aimed through the stop."
        )

    def beam(angle_deg: float, wavelength_um: float) -> BeamField:
        return BeamField(
            diameter_mm=diameter_mm,
            angle_deg=angle_deg,
            vergence_dioptres=vergence,
            offset_mm=0.0,
            wavelength_nm=round(wavelength_um * 1000.0, 3),
        )

    wavelengths_um = [float(wavelength.value) for wavelength in optic.wavelengths.wavelengths]
    primary_um = float(optic.wavelengths.primary_wavelength.value)
    fields: list[AnyField] = [beam(angle, primary_um) for angle in angles]
    fields += [beam(0.0, wavelength) for wavelength in wavelengths_um if wavelength != primary_um]
    if len(angles) > 1 and len(wavelengths_um) > 1:
        notes.append(
            "Each field angle was loaded at the primary wavelength, and each other wavelength "
            "as an on-axis field."
        )
    return fields, source_z
