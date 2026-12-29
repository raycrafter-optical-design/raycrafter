"""Media and windows in Zemax files (#189, #181).

Zemax holds the medium of a gap as the glass of the surface in front of it: the glass of
surface 0 is the medium the object is in, and a lens's back surface names what follows it.
RayCrafter keeps the medium of each gap with the element in front of it (``media``).

Writing (``zmx_export``)
------------------------
Optiland writes a surface's glass by name, which Zemax can only read where it has the glass
itself. Each medium Zemax may not have under that name, and every material of RayCrafter's own
data, is therefore written as a model glass, ``GLAS ___BLANK 1 0 nd Vd dPgF ...``
(``named_model_glasses``). Zemax finds its index at any wavelength from those three numbers
(``model_glass``), which is not RayCrafter's own data. The three numbers are fitted
(``model_glass_for``, #241) so that Zemax's index is RayCrafter's at the design's wavelengths
(to 1e-6 for up to three, 1e-4 for more); the index elsewhere (F to C, and between the
wavelengths) is within a few 1e-5 to 1e-4. The file says so (``zmx_left_out``), and the
surface's comment names the material (``MATERIAL_MARKER``) so that the import reads it back as
water, not as a model glass that looks like it. A custom medium is already a model glass. A
catalogue glass keeps its name, and ``zmx_export.glass_catalogues`` lists its catalogue; but
one used at a wavelength where Zemax refuses it is written, marked and read back as a medium of
our own is (``zmx_glass_range``, ``index_fit_for``). A
window is two flat
surfaces like any lens; its material is one the vendors' Zemax files name too (the catalogues
that hold it are listed in ``window_catalogues``), or a model glass. The glass written on the
image surface (the medium the image is in) is taken out: Zemax ignores it, and the medium
is that of the surface before.

A model glass followed by more glass can be a gap's medium or a layer of a cemented lens, and
the file's glass alone does not say which. So the surface where each medium starts (the
object surface if the object is in a medium; each element's last surface, an aperture's or a
paraxial lens's, whose gap holds one) gets the comment ``zmx_import_surfaces.MEDIUM_MARKER``
(``medium_surface_numbers``); an existing comment is kept, with the marker appended.

Reading (``zmx_import``)
------------------------
A glass in a gap becomes a medium (``medium_for_glass``): a model glass, which becomes the
built-in medium it was written from where its numbers are those of one, Zemax's water, or a
catalogue glass such as N-BK7, by its name (#200). Whether a glass is a medium or a lens's
(``zmx_import_media.medium_if_one``): a medium
where its surface carries the marker; without one, where it is Zemax's water or has the numbers
of a built-in medium and more glass follows, or where it runs up to the image (the chamber
file); any other glass followed by glass is a layer of a lens, as before #189. Behind a
paraxial surface (a thin lens: no glass can be inside) and the object's own glass need no
marker. What each case becomes is in ``zmx_import``'s loop over the surfaces; in short:

- behind a lens's back surface (or a window's) it is that element's ``medium_after``;
- after a flat surface with air or another medium in front and no lens of its own (a chamber's
  wall, a dummy surface in the fluid) it needs an element to hold ``medium_after``: an
  aperture at that plane (``MediumFace``). An open aperture has no surface (``media``), but a
  set one is a flat surface, so the aperture is given the file's own size there (round or
  rectangular, #23), or else the larger of the drawn semi-diameter and where the file's rays
  reach (``aperture_for_face``);
- after a curved surface with no lens of its own, up to the image, its curve needs a lens: a
  thin one of the same glass, whose flat back face in that medium bends no ray
  (``zmx_import_media.curved_front_thickness_mm``, #200);
- the object's glass is the source medium of an object point (``object_medium``);
- a flat plate of a window material, round or rectangular, with nothing else in it, becomes a
  window.

It has no Qt code.
"""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Iterable

import numpy as np
from optiland.materials import Material
from optiland.optic import Optic

from raycrafter.core.glass_catalogues import find_glass
from raycrafter.core.materials import (
    AIR,
    CALCITE_E,
    CRYSTALS,
    DIAMOND,
    IMMERSION_MEDIA,
    WATER,
    WINDOW_MATERIALS,
    check_medium,
)
from raycrafter.core.media import medium_index
from raycrafter.core.model_glass import fit_model_glass, model_glass_index
from raycrafter.core.optic_builder import _medium_behind, glass
from raycrafter.core.prescription import LensSurface, model_glass_numbers
from raycrafter.core.state import OpticalState, PlacedAperture, PlacedLens
from raycrafter.core.windows import make_window
from raycrafter.core.zmx_glass_range import refused_wavelengths_um, zemax_range_um
from raycrafter.core.zmx_import_lenses import DEFAULT_SEMI_APERTURE_MM, lens_semi_aperture
from raycrafter.core.zmx_import_surfaces import ClearAperture, MediumFace, SurfaceExtras
from raycrafter.lenscatalog.catalog import UNCOATED

D_LINE_NM, F_LINE_NM, C_LINE_NM = 587.5618, 486.1327, 656.2725
SAME_NUMBER_TOLERANCE = 1e-6  # a model glass this close to a built-in medium's n_d is it
SAME_ABBE_TOLERANCE = 1e-4  # (files of before #241, which carry no material marker)
FIT_WEIGHT = (
    100.0  # how much more the design's wavelengths count in a model glass fit than the F to C grid
)
INDEX_PROMISE = (
    1e-6  # a model glass is this close to the material's index at up to three wavelengths
)
EXACT_WAVELENGTHS = 3  # (it has three numbers)
# Weights tried, in turn, where the first fit misses the promise (#569). Large enough to be exact at
# three wavelengths for any glass; the first that is a glass, keeps the promise and keeps the bound
# below is used.
REFIT_WEIGHTS = (1e3, 3e3, 1e4, 3e4, 1e5, 1e6, 1e7, 1e8)
# The bound: a refit may be no further from the material across F to C than this, or than the first
# fit was (a far infrared design's first fit is already further). Without it an exact solve for
# 8 to 12 um is a glass of nd 2.9 and Vd 3 that is nothing like diamond in the visible.
REFIT_F_TO_C_MISS = 2e-3
FACE_SIZE_MARGIN_MM = 1e-4  # a medium face sized to the file's rays is this much wider than them
ZEMAX_WATER_NAMES = ("WATER", "H2O")  # names of water in Zemax's catalogues

# Window materials written as a model glass: Zemax's catalogues do not hold them under RayCrafter's
# name, or hold other data (diamond: Peter's formula; Borofloat: not in the vendors' files; one ray's
# index of a crystal, #592: Zemax's own names for crystals mean both rays).
WINDOW_MATERIALS_AS_MODEL_GLASS = frozenset(
    {DIAMOND, "BOROFLOAT33", CALCITE_E, *(ordinary for ordinary, _ in CRYSTALS.values())}
)

# The Zemax catalogues a file must list for each window material: those the vendors' own files for
# lenses of it name (GCAT: Thorlabs and Edmund Optics, N-BK7, fused silica, CaF2, B270 and
# sapphire), and the ones that hold the glass in Zemax's catalogue files (``glass_catalogues``:
# SILICA is in MISC, and importing the file looks the name up only in what it lists, #213).
WINDOW_GLASS_CATALOGUES = {
    "N-BK7": ("SCHOTT",),
    "N-SF1": ("SCHOTT",),  # of a beam splitter cube
    "B270": ("SCHOTT",),
    "SILICA": ("SCHOTT", "MISC", "INFRARED"),
    "CAF2": ("SCHOTT", "MISC", "INFRARED"),
    "SAPPHIRE": ("SCHOTT", "MISC", "INFRARED"),
}


# ------------------------------------------------------------------------------ writing


def _named_media() -> list[str]:
    """The media RayCrafter has its own data for (not model glasses, which carry their numbers)."""
    return [
        medium.name
        for medium in IMMERSION_MEDIA
        if medium.name != AIR and model_glass_numbers(medium.name) is None
    ]


def d_line_numbers(medium: str) -> tuple[float, float]:
    """The index at the d line and the Abbe number (n_d - 1) / (n_F - n_C) of a material.

    Parameters
    ----------
    medium : str
        A material name RayCrafter loads (``optic_builder.glass``).
    """
    index_d = medium_index(medium, D_LINE_NM)
    spread = medium_index(medium, F_LINE_NM) - medium_index(medium, C_LINE_NM)
    return index_d, (index_d - 1.0) / spread


def medium_surface_numbers(state: OpticalState, source_medium: str | None = None) -> list[int]:
    """The numbers (in the optic ``optic_builder`` builds, which the file follows) of the surfaces
    behind which a medium begins: the object surface if the object is in a medium, and the last
    surface of each element whose gap holds one.

    ``state`` is the bench without its fold mirrors (``zmx_fold_export.without_fold_mirrors``).
    ``source_medium``, if given, is the medium the object is in instead of the one ``state``
    gives (a cage cube's entry face on the source plane, ``zmx_export._put_object_in``, #549).
    """
    surfaced = [element for element in state.elements if element.surface_count]
    if not surfaced:
        return []  # the file has one flat dummy surface: nothing to say a medium starts at
    object_medium = state.medium_at_source() if source_medium is None else source_medium
    numbers = [0] if object_medium != AIR else []
    last_surface = 0
    for element in surfaced:
        last_surface += element.surface_count
        if _medium_behind(state, element) != AIR:
            numbers.append(last_surface)
    return numbers


def named_model_glasses(optic: Optic) -> dict[int, tuple[float, float, float]]:
    """The index, Abbe number (at the d line) and dPgF of each surface's glass that is written as
    a model glass although it is not one in Optiland: the media of RayCrafter's own data, the
    window materials of ``WINDOW_MATERIALS_AS_MODEL_GLASS`` and the catalogue glasses Zemax would
    refuse at one of the design's wavelengths. By the number of the surface it follows.

    The three numbers are the model glass nearest the material's own index over the design's
    wavelengths (``model_glass_for``, ``index_fit_for``), so that Zemax's index is RayCrafter's
    there (#241).
    """
    wavelengths_um = _wavelengths_um(optic)
    return {
        number: index_fit_for(name, wavelengths_um)
        if named_material(name) is None
        else model_glass_for(name, wavelengths_um)
        for number, name in named_materials(optic).items()
    }


def named_materials(optic: Optic) -> dict[int, str]:
    """The name of each surface's material that ``named_model_glasses`` writes as a model glass,
    by the number of the surface it follows.

    ``optic_builder.glass`` gives every system the same material object for a name, so a surface
    is matched to a material of our own by identity. A catalogue's glass holds its name.
    """
    names = [*_named_media(), *WINDOW_MATERIALS_AS_MODEL_GLASS]
    by_identity = {id(glass(name)): name for name in names}
    wavelengths_um = _wavelengths_um(optic)
    found: dict[int, str] = {}
    for number, surface in enumerate(optic.surfaces.surfaces):
        material = surface.material_post
        if id(material) in by_identity:
            found[number] = by_identity[id(material)]
        elif isinstance(material, Material) and written_as_index(material.name, wavelengths_um):
            found[number] = material.name
    return found


def _wavelengths_um(optic: Optic) -> list[float]:
    return [float(wavelength) for wavelength in optic.wavelengths.get_wavelengths()]


def written_as_index(material: str, wavelengths_um: list[float]) -> bool:
    """True for a catalogue glass that Zemax would refuse at one of the wavelengths (um,
    ``zmx_glass_range``), if RayCrafter has an index for it at all of them: carried far enough,
    some infrared formulas give none, and such a glass keeps its name."""
    if named_material(material) is not None or not refused_wavelengths_um(material, wavelengths_um):
        return False
    return _has_index(material, wavelengths_um) and _is_a_glass(
        index_fit_for(material, wavelengths_um)
    )


def _is_a_glass(numbers: tuple[float, float, float]) -> bool:
    """True if (nd, Vd, dPgF) is a model glass Zemax takes: finite, nd above 1, Vd above 0."""
    index_d, abbe_d, _ = numbers
    return all(math.isfinite(x) for x in numbers) and index_d > 1.0 and abbe_d > 0.0


_F_TO_C_UM = (F_LINE_NM / 1000.0, C_LINE_NM / 1000.0)


def _fit_at(
    material: str,
    wavelengths_um: list[float],
    weight: float,
    grid_um: tuple[float, float] = _F_TO_C_UM,
):
    return fit_model_glass(
        lambda wavelength: glass(material).n(wavelength), wavelengths_um, grid_um, weight
    )


def _has_index(material: str, wavelengths_um: Iterable[float]) -> bool:
    """True if the material's formula gives a number at every one of the wavelengths (um)."""
    with np.errstate(invalid="ignore"):
        index = glass(material).n(np.asarray(sorted(wavelengths_um), dtype=float))
    return bool(np.all(np.isfinite(np.asarray(index, dtype=float))))


def model_glass_miss(
    material: str, numbers: tuple[float, float, float], wavelengths_um: list[float]
) -> float:
    """The largest |Zemax's index of the model glass ``numbers`` minus ``material``'s| over the
    wavelengths (um)."""
    wavelengths = np.asarray(sorted(set(wavelengths_um)), dtype=float)
    ours = np.ravel(np.asarray(glass(material).n(wavelengths), dtype=float))
    return float(np.max(np.abs(model_glass_index(*numbers, wavelengths) - ours)))


def _f_to_c_miss(material: str, numbers: tuple[float, float, float]) -> float:
    """``model_glass_miss`` over F to C (31 wavelengths)."""
    return model_glass_miss(
        material, numbers, list(np.linspace(F_LINE_NM / 1000.0, C_LINE_NM / 1000.0, 31))
    )


def model_glass_for(material: str, wavelengths_um: list[float]) -> tuple[float, float, float]:
    """The (nd, Vd, dPgF) of the model glass whose index is nearest ``material``'s (a name
    ``optic_builder.glass`` loads) at the wavelengths (um).

    The first fit weights the wavelengths ``FIT_WEIGHT`` times a point of the F to C grid
    (``fit_model_glass``): close across F to C, and usually exact enough at the wavelengths.
    Where it misses ``INDEX_PROMISE`` at one of them (water at 0.91 to 0.93 um by 7e-6, #569), the
    wavelengths are weighted more, step by step (``REFIT_WEIGHTS``), and the first fit that keeps
    the promise at every wavelength and is a model glass (nd above 1, Vd above 0) is used: an exact
    solve at three wavelengths can have a negative Vd. It must also stay within
    ``REFIT_F_TO_C_MISS`` of the material across F to C (or no further than the first fit was).
    A fit that needed no refit is returned unchanged. Where none qualifies (more than three
    wavelengths, or ones the glass cannot follow), the first fit stands, and for up to three
    wavelengths a ``UserWarning`` says by how much it misses. Where the first fit is no glass (a
    negative Vd, from a design only in the far infrared), it is the d-line numbers with no dPgF.
    """
    numbers = _fit_at(material, wavelengths_um, FIT_WEIGHT)
    if _is_a_glass(numbers):
        numbers = (float(numbers[0]), float(numbers[1]), float(numbers[2]))
    else:
        numbers = (*d_line_numbers(material), 0.0)
    miss = model_glass_miss(material, numbers, wavelengths_um)
    if miss <= INDEX_PROMISE:
        return numbers
    allowed_f_to_c = max(REFIT_F_TO_C_MISS, _f_to_c_miss(material, numbers))
    for weight in REFIT_WEIGHTS:
        refit = _fit_at(material, wavelengths_um, weight)
        if _is_a_glass(refit):
            refit = (float(refit[0]), float(refit[1]), float(refit[2]))
            if (
                model_glass_miss(material, refit, wavelengths_um) <= INDEX_PROMISE
                and _f_to_c_miss(material, refit) <= allowed_f_to_c
            ):
                return refit
    if len(set(wavelengths_um)) <= EXACT_WAVELENGTHS:
        warnings.warn(
            f"The model glass written for {material} misses its index by {miss:.1e} at "
            f"{sorted(set(wavelengths_um))} um (promised {INDEX_PROMISE:g}): no model glass "
            "follows it closer there.",
            stacklevel=2,
        )
    return numbers


def index_fit_for(material: str, wavelengths_um: list[float]) -> tuple[float, float, float]:
    """The (nd, Vd, dPgF) of the model glass written for a catalogue glass outside its formula's
    limits: the one nearest its index at the wavelengths (um) themselves.

    Unlike ``model_glass_for`` it need not be like the glass from F to C, as the file is right only
    at the design's wavelengths anyway: of the same weights, the first that keeps
    ``INDEX_PROMISE`` is used, else the nearest. Up to three wavelengths are then exact for all but
    a few glasses; for more, optical glasses are followed to 1e-5 to 3e-4, and
    ``glasses_written_as_index`` tells the user by how much.
    """
    # Some infrared formulas give no number in the visible: those are fitted over their own limits.
    grid_um = _F_TO_C_UM
    if not _has_index(material, np.linspace(*_F_TO_C_UM, 31)):
        grid_um = zemax_range_um(material) or _F_TO_C_UM
    nearest, least_miss = (math.nan, math.nan, math.nan), math.inf
    for weight in (FIT_WEIGHT, *REFIT_WEIGHTS):
        numbers = _fit_at(material, wavelengths_um, weight, grid_um)
        if not _is_a_glass(numbers):
            continue
        miss = model_glass_miss(material, numbers, wavelengths_um)
        if miss < least_miss:
            nearest = (float(numbers[0]), float(numbers[1]), float(numbers[2]))
            least_miss = miss
        if miss <= INDEX_PROMISE:
            break
    return nearest


def glasses_written_as_index(state: OpticalState) -> list[str]:
    """For each catalogue glass of the bench that a ZMX file holds only as an index, what to tell
    the user: which glass, and why."""
    wavelengths_um = sorted({light.wavelength_nm / 1000.0 for light in state.fields})
    in_lenses = [
        surface.material_after
        for lens in state.lenses
        if not lens.is_paraxial
        for surface in lens.surfaces_in_use()
    ]
    media = [state.source_medium, *(element.medium_after for element in state.elements)]
    told = []
    for material in dict.fromkeys([*in_lenses, *media]):
        if not written_as_index(material, wavelengths_um):
            continue
        low_um, high_um = zemax_range_um(material) or (0.0, math.inf)  # (it has limits: refused)
        refused = ", ".join(
            f"{value * 1000.0:g}" for value in refused_wavelengths_um(material, wavelengths_um)
        )
        miss = model_glass_miss(material, index_fit_for(material, wavelengths_um), wavelengths_um)
        told.append(
            f"the glass {material} by name: Zemax refuses it at {refused} nm (its formula is for "
            f"{low_um * 1000.0:.0f} to {high_um * 1000.0:.0f} nm), so it is written as a model glass "
            "with RayCrafter's index at the design's wavelengths"
            + (f" (to {miss:.0e})" if miss > INDEX_PROMISE else "")
        )
    return told


def window_catalogues(state: OpticalState) -> list[str]:
    """The Zemax glass catalogues the bench's windows need, each once, in bench order."""
    names: list[str] = []
    for element in state.elements:
        if isinstance(element, PlacedLens) and element.window is not None:
            names += WINDOW_GLASS_CATALOGUES.get(element.window.material, ())
    return list(dict.fromkeys(names))


def uses_named_medium(state: OpticalState) -> bool:
    """True if a gap holds a medium of RayCrafter's own data, or a window is made of a material
    that is written as a model glass: Zemax's dispersion for it is estimated from two numbers."""
    named = {*_named_media(), *WINDOW_MATERIALS_AS_MODEL_GLASS}
    in_gaps = {state.source_medium, *(element.medium_after for element in state.elements)}
    in_windows = {
        element.window.material
        for element in state.elements
        if isinstance(element, PlacedLens) and element.window is not None
    }
    return bool(named & (in_gaps | in_windows))


def has_coated_window(state: OpticalState) -> bool:
    """True if some window has a coating, which a ZMX file cannot hold."""
    return any(
        isinstance(element, PlacedLens)
        and element.window is not None
        and element.window.coating != UNCOATED
        for element in state.elements
    )


def has_coated_lens(state: OpticalState) -> bool:
    """True if the user gave some lens a coating (#316), which a ZMX file cannot hold either."""
    return any(
        element.coating is not None and element.coating.kind != UNCOATED for element in state.lenses
    )


# ------------------------------------------------------------------------------ reading


@functools.cache
def _built_in_numbers() -> dict[str, tuple[float, float]]:
    """(n_d, V_d) of each built-in medium, as ``zmx_export`` wrote them before #241."""
    return {name: d_line_numbers(name) for name in _named_media()}


def named_material(name: str) -> str | None:
    """``name`` if it is a material ``named_model_glasses`` writes as a model glass (the media of
    RayCrafter's own data and ``WINDOW_MATERIALS_AS_MODEL_GLASS``) at any wavelength, else None."""
    return name if name in (*_named_media(), *WINDOW_MATERIALS_AS_MODEL_GLASS) else None


def marked_material(name: str) -> str | None:
    """The material a file's comment names behind ``zmx_import_surfaces.MATERIAL_MARKER``: one of
    ``named_material``, or a catalogue glass (one written as its index); None if neither."""
    own = named_material(name)
    if own is not None or not name:
        return own
    entry = find_glass(name)
    return None if entry is None else entry.name


def medium_for_glass(glass_name: str) -> str | None:
    """The medium RayCrafter holds for the glass a file has in a gap; None if it cannot be one.

    Parameters
    ----------
    glass_name : str
        What ``zmx_import_catalogue.material_name`` gives: "air", a model glass's name
        (``prescription.model_glass_name``) or a catalogue glass's name.

    Returns
    -------
    str or None
        "air"; the built-in medium whose numbers a model glass has (so that what
        ``zmx_export`` writes comes back as it was) or else the model glass itself; water for
        Zemax's own; a catalogue glass itself (#200). None for a name RayCrafter has no data for.
    """
    if glass_name == AIR:
        return AIR
    if glass_name.upper() in ZEMAX_WATER_NAMES:
        return WATER
    if glass_name in _named_media():  # a fitted model glass of the file's material marker
        return glass_name
    numbers = model_glass_numbers(glass_name)
    if numbers is None:
        try:
            return check_medium(glass_name)
        except ValueError:
            return None
    index, abbe = numbers
    for name, (known_index, known_abbe) in _built_in_numbers().items():
        if (
            abs(index - known_index) < SAME_NUMBER_TOLERANCE
            and abs(abbe - known_abbe) < SAME_ABBE_TOLERANCE
        ):
            return name
    return glass_name


def is_known_medium(glass_name: str) -> bool:
    """True for Zemax's water and for a model glass with the numbers of a built-in medium
    (what ``zmx_export`` writes them as): a file's glass that is one of these, with more glass
    behind it, is a medium without a marker."""
    medium = medium_for_glass(glass_name)
    return medium is not None and medium != AIR and medium in _named_media()


def aperture_for_face(
    face: MediumFace, z_mm: float, ray_reach_mm: float | None
) -> tuple[PlacedAperture, str]:
    """The aperture at ``z_mm`` that holds a medium face's medium, and where its size comes
    from, in words.

    It has the file's own opening there, round or rectangular, where the file has one; otherwise
    the larger of the surface's drawn semi-diameter and the farthest the file's rays reach there
    (``ray_reach_mm``, None if they could not be traced), rounded up so that no ray is blocked
    that Zemax lets through; with neither, ``DEFAULT_SEMI_APERTURE_MM``. The medium must not be
    lost, so a face always has a size.
    """

    def round_aperture(semi_diameter_mm: float) -> PlacedAperture:
        return PlacedAperture(z_mm, 2.0 * semi_diameter_mm, medium_after=face.medium)

    if face.aperture is not None:
        source = "the file's aperture there"
        if face.aperture.is_off_centre:
            source += ", centred on the axis, as RayCrafter's apertures are"
        rectangle_mm = face.aperture.rectangle_mm
        if rectangle_mm is not None and min(rectangle_mm) > 0.0:  # of no size: closed, below
            return PlacedAperture(z_mm, medium_after=face.medium, rectangle_mm=rectangle_mm), source
        return round_aperture(face.aperture.semi_aperture_mm), source
    sizes_mm = [size for size in (face.semi_diameter_mm, ray_reach_mm) if size]
    if not sizes_mm:
        return round_aperture(DEFAULT_SEMI_APERTURE_MM), "a default size, as the file gives none"
    semi_diameter_mm = math.ceil((max(sizes_mm) + FACE_SIZE_MARGIN_MM) * 100.0) / 100.0
    return round_aperture(semi_diameter_mm), (
        "the file sets no aperture there, so this is its semi-diameter or the reach of the "
        "file's rays, whichever is larger, rounded up so that no ray is blocked"
    )


def window_from_plate(
    surfaces: list[LensSurface],
    apertures: list[ClearAperture | None],
    extras: list[SurfaceExtras],
    front_z: float,
) -> PlacedLens | None:
    """A window, if the surfaces are just a flat plate of a window material; else None.

    It must have two flat faces, a thickness, a glass that is one of
    ``materials.WINDOW_MATERIALS`` or a model glass, and nothing the window would lose: the
    faces must carry nothing RayCrafter cannot import, and their apertures must be centred and
    the same, as a window has one size. For a round window a face may have no aperture in the
    file, and it is then as wide as an imported lens of those surfaces would be
    (``lens_semi_aperture``). For a rectangular one (#23) both faces must have the rectangle: a
    plate with it on one face stays a lens, whose notes say what differs
    (``zmx_import_lenses.file_rectangle``).
    """
    if len(surfaces) != 2 or not all(surface.is_flat for surface in surfaces):
        return None
    front = surfaces[0]
    material = _window_material(front.material_after)
    if material is None or not front.thickness_after > 0.0:
        return None
    given = [aperture for aperture in apertures if aperture is not None]
    if any(aperture.inner_radius_mm > 0.0 or aperture.is_off_centre for aperture in given):
        return None
    if any(surface.unsupported_aperture for surface in extras):
        return None
    rectangles = [aperture.rectangle_mm for aperture in given if aperture.rectangle_mm]
    if rectangles:
        if len(rectangles) != len(surfaces) or rectangles[0] != rectangles[1]:
            return None
        width_mm, height_mm = rectangles[0]
        if not min(width_mm, height_mm) > 0.0:
            return None
        return make_window(
            thickness_mm=front.thickness_after,
            material=material,
            z=front_z,
            width_mm=width_mm,
            height_mm=height_mm,
        )
    if given and max(a.semi_aperture_mm for a in given) - min(a.semi_aperture_mm for a in given) > (
        0.01
    ):
        return None
    semi_aperture_mm = lens_semi_aperture(apertures, extras)
    return make_window(2.0 * semi_aperture_mm, front.thickness_after, material, z=front_z)


def _window_material(glass_name: str) -> str | None:
    """The name a window of this glass has (as ``materials.WINDOW_MATERIALS`` spells it, or a
    model glass's own); None if it is not a window material."""
    for material in WINDOW_MATERIALS:
        if material.name.upper() == glass_name.upper():
            return material.name
    numbers = model_glass_numbers(glass_name)
    if numbers is None:
        return None
    # A material that ``zmx_export`` wrote as a model glass (diamond) comes back by name.
    for name in sorted(WINDOW_MATERIALS_AS_MODEL_GLASS):
        known_index, known_abbe = d_line_numbers(name)
        if (
            abs(numbers[0] - known_index) < SAME_NUMBER_TOLERANCE
            and abs(numbers[1] - known_abbe) < SAME_ABBE_TOLERANCE
        ):
            return name
    return glass_name
