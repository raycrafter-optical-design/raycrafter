"""The lenses of a Zemax import that are not in the catalogue: paraxial ones and glass ones.

Sizes. Zemax blocks rays only at a surface with an aperture in the file (CLAP, FLAP, SQAP, or
the floating aperture of a fixed DIAM on a lens face, ``zmx_import_surfaces.floating_aperture``, #223);
a semi-diameter (DIAM) alone only sets the drawn size. RayCrafter blocks rays at every surface.

- A glass lens keeps the file's aperture on each surface that has one as that surface's own
  ``LensSurface.semi_aperture_mm``. A surface with none gets None: the lens's size.
- The lens's size (``PlacedLens.semi_aperture``) is the widest of its surfaces, as that class
  says: the largest of the file's apertures and of the drawn semi-diameters (DIAM) of the
  surfaces that have no aperture. So a surface with no aperture blocks no more than the lens
  is drawn wide, and never narrower than the aperture of another surface of the lens (the
  one-size rule, the smallest aperture, blocked more than Zemax there). With no aperture and
  no DIAM in the file the size is ``DEFAULT_SEMI_APERTURE_MM``.
- A glass lens's openings are round, or one rectangle for all its faces (``PlacedLens.rectangle_mm``,
  #416). A lens the file clips by a rectangle (SQAP) on any face is that rectangular lens
  (``file_rectangle``): the rectangle inside all of its faces' rectangles, centred on the axis,
  on every face. The user is told where that differs from the file: faces with other
  rectangles, a face with a round aperture or none (Zemax clips it by that, or not at all), a
  rectangle centred off the axis (OBDC). Its size is then half the rectangle's height, and its
  faces have no size of their own.
- A paraxial lens's opening is round: a rectangle becomes the circle inside it. A round aperture
  that is annular or off centre becomes its outer circle. The user is told of each.
  Obscurations and elliptical apertures on a lens surface are not imported, also with a note.
- The outside size of a round lens's glass (``PlacedLens.outside_diameter_mm``, #145) is the
  file's mechanical semi-diameter (MEMA), where the file says somebody set it
  (``outside_diameter_mm``). It stops no light, here as in Zemax.
"""

from __future__ import annotations

from dataclasses import replace

from raycrafter.core.cylinders import QUARTER_TURN_DEG
from raycrafter.core.prescription import LensSurface, glass_elements, surfaces_in_air
from raycrafter.core.state import PlacedLens
from raycrafter.core.zmx_import_surfaces import ClearAperture, SurfaceExtras
from raycrafter.lenscatalog.outside_sizes import SIZE_TOLERANCE_MM

DEFAULT_SEMI_APERTURE_MM = 12.7  # used for a lens whose file gives no size at all


def drawn_semi_aperture(extras: list[SurfaceExtras]) -> float:
    """The largest semi-diameter (DIAM) of a lens's surfaces, or the default if none is given."""
    semi_diameters = [
        surface.semi_diameter_mm for surface in extras if surface.semi_diameter_mm is not None
    ]
    return max(semi_diameters, default=0.0) or DEFAULT_SEMI_APERTURE_MM


def note_rectangular(
    lens_name: str, apertures: list[ClearAperture | None], notes: list[str]
) -> None:
    """Tell the user when a rectangular aperture was replaced by the circle inside it."""
    rectangular = [
        aperture for aperture in apertures if aperture and aperture.square_half_widths_mm
    ]
    if rectangular:
        notes.append(
            f"{lens_name} has {rectangular[0].describe()}; a paraxial lens's opening is round, "
            f"so the {2 * rectangular[0].semi_aperture_mm:g} mm circle inside it was used."
        )


def paraxial_lens_from_file(
    surface,
    z: float,
    aperture: ClearAperture | None,
    extras: list[SurfaceExtras],
    notes: list[str],
) -> PlacedLens:
    """A paraxial lens at ``z``, sized by its aperture or else by its drawn semi-diameter."""
    focal_length_mm = float(surface.interaction_model.f)
    name = f"Paraxial f={focal_length_mm:+g} mm"
    note_rectangular(name, [aperture], notes)
    return PlacedLens(
        part_number=name,
        surfaces=[],
        semi_aperture=aperture.semi_aperture_mm if aperture else drawn_semi_aperture(extras),
        z=z,
        is_negative=focal_length_mm < 0,
        paraxial_focal_length_mm=focal_length_mm,
    )


def imported_lens(
    surfaces: list[LensSurface],
    apertures: list[ClearAperture | None],
    extras: list[SurfaceExtras],
    file_numbers: list[int],
    front_z: float,
    lens_number: int,
    notes: list[str],
    rotation_deg: float = 0.0,
) -> PlacedLens:
    """A lens that is not in the catalogue, with the file's prescription and apertures.

    ``apertures`` and ``extras`` have one entry per surface, ``file_numbers`` gives the
    surfaces' numbers in the file (for the notes). ``rotation_deg`` is the lens's turn about
    the axis (0, or 90 for a cylinder with its power in x, ``zmx_cylinders.cylinder_turn_deg``),
    which a rectangle in the file's x and y is read in. See the module docstring for the sizes.
    """
    name = f"Imported lens {lens_number}"
    _note_what_is_not_imported(name, apertures, extras, file_numbers, notes)
    lens = PlacedLens(part_number=name, surfaces=list(surfaces), semi_aperture=0.0, z=front_z)
    lens.rotation_deg = rotation_deg

    rectangle = file_rectangle(apertures, name, file_numbers, notes)
    if rectangle is not None:
        width_mm, height_mm = _turned(rectangle, rotation_deg)
        lens.rectangle_mm = (width_mm, height_mm)
        lens.semi_aperture = height_mm / 2.0
        return lens

    own_sizes_mm = [aperture.semi_aperture_mm if aperture else None for aperture in apertures]
    lens.surfaces = [
        replace(surface, semi_aperture_mm=size_mm)
        for surface, size_mm in zip(surfaces, own_sizes_mm)
    ]
    lens.semi_aperture = lens_semi_aperture(apertures, extras)
    lens.outside_diameter_mm = outside_diameter_mm(lens, extras, notes)
    return lens


def outside_diameter_mm(
    lens: PlacedLens, extras: list[SurfaceExtras], notes: list[str]
) -> float | None:
    """The outside diameter (mm) of a round lens's glass, if the file states one (#145).

    A mechanical semi-diameter (MEMA) counts only if it is marked as fixed: somebody, or
    ``zmx_export.write_outside_sizes``, set it. Zemax works out every other one by itself, from
    the clear sizes of the face and of its neighbours, and vendors' real sizes left unmarked
    cannot be told from those. One fixed face is enough, as Zemax makes the others of
    its glass follow it; of several the largest counts, as for ``PlacedLens.semi_aperture``.

    None, so that the lens keeps one size, if no face has a fixed one, if it is no larger than
    the clear size, or if the faces cannot be curved out to it without meeting (the user is told).
    """
    in_air = {number for number, _z in surfaces_in_air(lens.surfaces)}
    fixed_mm = [
        surface.fixed_mechanical_semi_diameter_mm
        for number, surface in enumerate(extras)
        if number not in in_air and surface.fixed_mechanical_semi_diameter_mm is not None
    ]
    outside_mm = max(fixed_mm, default=0.0)
    if outside_mm <= lens.semi_aperture + SIZE_TOLERANCE_MM:
        return None
    whole = replace(lens, outside_diameter_mm=2.0 * outside_mm).whole_glass()
    reaches = all(
        surface.reach_mm >= outside_mm
        for number, surface in enumerate(whole.surfaces)
        if number not in in_air
    )
    pieces = glass_elements(whole.surfaces, outside_mm)
    if not reaches or any(piece.thinnest_mm() < 0.0 for piece in pieces):
        notes.append(
            f"{lens.part_number} has a mechanical diameter of {2.0 * outside_mm:g} mm in the "
            "file, which its faces do not reach; it is drawn at its clear size."
        )
        return None
    return 2.0 * outside_mm


def _turned(rectangle_mm: tuple[float, float], rotation_deg: float) -> tuple[float, float]:
    """A rectangle in the file's x and y as the lens's own width and height: swapped for a lens
    turned a quarter turn, whose own y lies along the file's x."""
    width_mm, height_mm = rectangle_mm
    return (height_mm, width_mm) if rotation_deg == QUARTER_TURN_DEG else (width_mm, height_mm)


def own_rectangle_mm(
    apertures: list[ClearAperture | None], rotation_deg: float
) -> tuple[float, float] | None:
    """The rectangle a lens's faces are clipped to in the file, as its own width and height
    (``imported_lens`` reads it so), for matching it to a catalogue part; None if round."""
    rectangle = file_rectangle(apertures, "", [0] * len(apertures), [])  # notes come later
    return None if rectangle is None else _turned(rectangle, rotation_deg)


def file_rectangle(
    apertures: list[ClearAperture | None],
    lens_name: str,
    file_numbers: list[int],
    notes: list[str],
) -> tuple[float, float] | None:
    """The width and height (mm, along the file's x and y) of the rectangle a lens is clipped
    to, or None if the file gives none of its faces a rectangle (SQAP).

    RayCrafter clips every face of a lens to one rectangle, centred on the axis. Where the
    file's faces have different rectangles it is the one inside them all; the user is told
    where the file differs (module docstring). ``apertures`` has one entry per face,
    ``file_numbers`` their numbers in the file.
    """
    rectangles = [
        (aperture.square_half_widths_mm, number, aperture.is_off_centre)
        for aperture, number in zip(apertures, file_numbers)
        if aperture is not None and aperture.square_half_widths_mm is not None
    ]
    if not rectangles:
        return None
    half_width_mm = min(half_widths[0] for half_widths, _number, _off in rectangles)
    half_height_mm = min(half_widths[1] for half_widths, _number, _off in rectangles)
    size = f"{2 * half_width_mm:g} x {2 * half_height_mm:g} mm"

    if len({half_widths for half_widths, _number, _off in rectangles}) > 1:
        notes.append(
            f"{lens_name} has rectangular apertures of different sizes on surfaces "
            f"{_numbers_text([number for _sizes, number, _off in rectangles])}; RayCrafter clips "
            f"every face of a lens to one rectangle, so the {size} rectangle inside them all "
            "was used."
        )
    off_centre = [number for _sizes, number, is_off in rectangles if is_off]
    if off_centre:
        notes.append(
            f"{lens_name} has a rectangular aperture centred off the axis on surface "
            f"{_numbers_text(off_centre)}; RayCrafter's lenses are centred, so a {size} "
            "rectangle on the axis was used."
        )
    others = [
        (aperture, number)
        for aperture, number in zip(apertures, file_numbers)
        if aperture is None or aperture.square_half_widths_mm is None
    ]
    if others:
        what = "; ".join(
            f"surface {number} has "
            + ("no aperture in the file" if aperture is None else aperture.describe())
            for aperture, number in others
        )
        notes.append(
            f"{lens_name} is rectangular, but {what}; RayCrafter clips every face of a lens to "
            f"its {size} rectangle, which may block rays that Zemax lets through there, or let "
            "through rays it blocks."
        )
    return 2.0 * half_width_mm, 2.0 * half_height_mm


def _numbers_text(numbers: list[int]) -> str:
    """E.g. "2", "2 and 3" or "2, 3 and 5"."""
    words = [str(number) for number in numbers]
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def lens_semi_aperture(apertures: list[ClearAperture | None], extras: list[SurfaceExtras]) -> float:
    """The size of a lens (mm, semi-diameter): the widest of the file's apertures and of the
    drawn sizes of the surfaces with none (``DEFAULT_SEMI_APERTURE_MM`` if the file gives no size)."""
    own_sizes_mm = [aperture.semi_aperture_mm if aperture else None for aperture in apertures]
    drawn_mm = [
        surface.semi_diameter_mm
        for surface, size_mm in zip(extras, own_sizes_mm)
        if size_mm is None and surface.semi_diameter_mm
    ]
    sizes_mm = [size_mm for size_mm in own_sizes_mm if size_mm is not None] + drawn_mm
    return max(sizes_mm, default=DEFAULT_SEMI_APERTURE_MM)


def _note_what_is_not_imported(
    lens_name: str,
    apertures: list[ClearAperture | None],
    extras: list[SurfaceExtras],
    file_numbers: list[int],
    notes: list[str],
) -> None:
    """Tell the user which blocking in the file RayCrafter's round openings cannot hold."""
    for aperture, surface_extras, file_number in zip(apertures, extras, file_numbers):
        where = f"Surface {file_number} of {lens_name}"
        if aperture is not None and aperture.inner_radius_mm > 0.0:
            notes.append(
                f"{where} has an annular aperture; RayCrafter has no obscuration, so its outer "
                f"{2 * aperture.semi_aperture_mm:g} mm circle was used and the middle "
                f"{2 * aperture.inner_radius_mm:g} mm the file blocks is open."
            )
        if aperture is not None and aperture.is_off_centre and not aperture.square_half_widths_mm:
            notes.append(
                f"{where} has an aperture centred off the axis; RayCrafter's are centred, "
                f"so a {2 * aperture.semi_aperture_mm:g} mm circle on the axis was used."
            )
        if surface_extras.unsupported_aperture:
            notes.append(
                f"{where} has {surface_extras.unsupported_aperture}, which RayCrafter cannot "
                "import; it was left out."
            )
