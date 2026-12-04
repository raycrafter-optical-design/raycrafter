"""The lenses of a Zemax import that are not in the catalogue: paraxial ones and glass ones.

Sizes. Zemax blocks rays only at a surface with an aperture in the file (CLAP, FLAP, SQAP, or
the floating aperture of a fixed DIAM on a lens face, ``zmx_import.floating_aperture``, #223);
a semi-diameter (DIAM) alone only sets the drawn size. RayCrafter blocks rays at every surface.

- A glass lens keeps the file's aperture on each surface that has one as that surface's own
  ``LensSurface.semi_aperture_mm``. A surface with none gets None: the lens's size.
- The lens's size (``PlacedLens.semi_aperture``) is the widest of its surfaces, as that class
  says: the largest of the file's apertures and of the drawn semi-diameters (DIAM) of the
  surfaces that have no aperture. So a surface with no aperture blocks no more than the lens
  is drawn wide, and never narrower than the aperture of another surface of the lens (the
  one-size rule, the smallest aperture, blocked more than Zemax there). With no aperture and
  no DIAM in the file the size is ``DEFAULT_SEMI_APERTURE_MM``.
- RayCrafter's apertures are round openings: a rectangular (SQAP) one becomes the circle inside
  it, and an annular or off-centre one its outer circle; the user is told of each. Obscurations
  and elliptical apertures on a lens surface are not imported, also with a note.
"""

from __future__ import annotations

from dataclasses import replace

from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import PlacedLens
from raycrafter.core.zmx_import_surfaces import ClearAperture, SurfaceExtras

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
            f"{lens_name} has {rectangular[0].describe()}; RayCrafter apertures are round, "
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
) -> PlacedLens:
    """A lens that is not in the catalogue, with the file's prescription and apertures.

    ``apertures`` and ``extras`` have one entry per surface, ``file_numbers`` gives the
    surfaces' numbers in the file (for the notes). See the module docstring for the sizes.
    """
    name = f"Imported lens {lens_number}"
    note_rectangular(name, apertures, notes)
    _note_what_is_not_imported(name, apertures, extras, file_numbers, notes)

    own_sizes_mm = [aperture.semi_aperture_mm if aperture else None for aperture in apertures]
    surfaces_with_own_size = [
        replace(surface, semi_aperture_mm=size_mm)
        for surface, size_mm in zip(surfaces, own_sizes_mm)
    ]
    return PlacedLens(
        part_number=name,
        surfaces=surfaces_with_own_size,
        semi_aperture=lens_semi_aperture(apertures, extras),
        z=front_z,
    )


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
        if aperture is not None and aperture.is_off_centre:
            notes.append(
                f"{where} has an aperture centred off the axis; RayCrafter's are centred, "
                f"so a {2 * aperture.semi_aperture_mm:g} mm circle on the axis was used."
            )
        if surface_extras.unsupported_aperture:
            notes.append(
                f"{where} has {surface_extras.unsupported_aperture}, which RayCrafter cannot "
                "import; it was left out."
            )
