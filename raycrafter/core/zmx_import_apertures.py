"""What the file's own rays do at its apertures, and what the user is told about them.

Traces every field and wavelength of the file in Optiland (``RayExtent``), and reports where
RayCrafter blocks rays that Zemax lets through, and the apertures in air that were left out.

Clear apertures: Zemax blocks rays only at surfaces with an aperture (CLAP, FLAP, SQAP);
a semi-diameter (DIAM) only sets the drawn size. RayCrafter blocks rays at every lens rim.
A lens with no aperture in the file keeps its catalogue or drawn size, which is usually the
real one, and the user is told if that blocks rays Zemax lets through. Apertures on surfaces
in air, other than the stop's, are not imported and are reported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from raycrafter.core.zmx_folds import MirrorFace, radius_on_face
from raycrafter.core.zmx_import_surfaces import AirAperture, ClearAperture, SurfaceGrouping

RAY_CHECK_RINGS = 6  # hexapolar rings per field and wavelength when checking apertures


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


def traced_ray_extent(optic, mirror_faces: Sequence[MirrorFace] = ()) -> RayExtent | None:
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


def note_lenses_that_block_more_than_zemax(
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


def note_apertures_in_air(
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
