"""The coating the user gives a lens whose coating RayCrafter does not know (#316).

The catalogue says how most of its lenses are coated, and a window has a coating of its own
(``windows``). An imported lens, a user part, a singlet designed here or a microscope objective
from a patent has neither: it is taken as bare glass, and said to be so, until the user sets a
``LensCoating``. One coating covers all the lens's faces against air. A cemented face has none,
and a face against a medium such as water is taken to be bare, as ``transmission`` takes a
catalogue lens's there. The choices are:

- uncoated, now stated rather than assumed;
- one of the broadband coatings Thorlabs and Edmund Optics publish a reflectance for
  (``windows.WINDOW_COATINGS``);
- a single layer of magnesium fluoride (``MGF2``), a quarter wave thick at a design wavelength;
- a fixed reflectance per face (``FIXED_REFLECTANCE``), the same at every wavelength.

The single layer is worked out for each face and wavelength at normal incidence
(``thin_film_reflectance``): its thickness is fixed, so it reflects least near its design
wavelength, and less on glass of a high index.

A coating changes how much light gets through, not where the rays go. It has no Qt code.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
from optiland.materials import Material

from raycrafter.core import assemblies
from raycrafter.core.state import (
    AnyElement,
    LensCoating,
    OpticalState,
    PlacedLens,
    is_beam_splitter_cube,
)
from raycrafter.core.windows import WINDOW_COATINGS, WindowCoating, named_coating
from raycrafter.lenscatalog.catalog import (
    COATING_NOT_STATED,
    UNCOATED,
    CatalogEntry,
    LensCatalog,
)

UNKNOWN = "Unknown"  # what the user is shown, and may give, for no coating set
MGF2 = "MgF2"
FIXED_REFLECTANCE = "Fixed reflectance"
DEFAULT_DESIGN_WAVELENGTH_NM = 550.0
# Where there is index data for magnesium fluoride (Dodge 1984); beyond it, the index at the
# nearer end is used.
MGF2_RANGE_NM = (200.0, 7000.0)


@dataclass(frozen=True)
class CalculatedCoating:
    """A coating whose reflectance is worked out here, not looked up in a vendor's table.

    Attributes
    ----------
    spec : LensCoating
        The user's setting.
    coating : str
        What the user is shown, as ``WindowCoating.coating``.
    note : str
        How its reflectance was found, for the notes of a transmission.
    """

    spec: LensCoating
    coating: str
    note: str

    def face_reflectance(
        self, index_before: np.ndarray, index_after: np.ndarray, wavelengths_nm: np.ndarray
    ) -> np.ndarray:
        """The reflectance (0 to 1) of one face between two refractive indices, at each
        wavelength."""
        if self.spec.reflectance_percent is not None:
            return np.full(np.shape(wavelengths_nm), self.spec.reflectance_percent / 100.0)
        assert self.spec.design_wavelength_nm is not None  # as ``check_coating`` requires
        return thin_film_reflectance(
            index_before,
            mgf2_index(wavelengths_nm),
            index_after,
            wavelengths_nm,
            quarter_wave_thickness_nm(self.spec.design_wavelength_nm),
        )


# What ``transmission`` asks for a lens's coating: its name, and its reflectance.
CoatingSource = CatalogEntry | WindowCoating | CalculatedCoating


# --------------------------------------------------------------------- the single layer


@functools.cache
def _mgf2() -> Material:
    """Magnesium fluoride's ordinary ray (Dodge 1984): n = 1.379 at 550 nm. An evaporated
    film's is commonly given as 1.38."""
    return Material("MgF2", reference="Dodge-o")


def mgf2_index(wavelengths_nm: np.ndarray) -> np.ndarray:
    """The refractive index of a magnesium fluoride film at each wavelength (nm)."""
    within = np.clip(np.asarray(wavelengths_nm, dtype=float), *MGF2_RANGE_NM)
    return np.reshape(np.asarray(_mgf2().n(within * 1e-3), dtype=float), within.shape)


def quarter_wave_thickness_nm(design_wavelength_nm: float) -> float:
    """How thick a magnesium fluoride film is whose optical thickness is a quarter of this
    wavelength."""
    return design_wavelength_nm / (4.0 * float(mgf2_index(np.array([design_wavelength_nm]))[0]))


def thin_film_reflectance(
    index_before: np.ndarray | float,
    film_index: np.ndarray | float,
    index_after: np.ndarray | float,
    wavelengths_nm: np.ndarray | float,
    film_thickness_nm: float,
) -> np.ndarray:
    """The share of light reflected at normal incidence by a face with one thin film on it.

    This is the characteristic matrix of one film that does not absorb, written with the
    amplitudes reflected at its two sides. It is the same from either side of the face.
    """
    first = (index_before - film_index) / (index_before + film_index)
    second = (film_index - index_after) / (film_index + index_after)
    # The phase the light gains crossing the film twice.
    phase = 4.0 * np.pi * film_index * film_thickness_nm / wavelengths_nm
    both = 2.0 * first * second * np.cos(phase)
    return (first**2 + second**2 + both) / (1.0 + (first * second) ** 2 + both)


# --------------------------------------------------------------------- a lens's coating


def takes_coating(element: AnyElement) -> bool:
    """True for a lens of real glass, which can have a coating: not an ideal lens, a datasheet
    objective or a black box, nor a window, whose coating is one of its own settings."""
    return (
        isinstance(element, PlacedLens)
        and not element.is_paraxial
        and not element.is_black_box
        and element.window is None
    )


def _catalogue_coating(lens: PlacedLens, catalog: LensCatalog) -> CatalogEntry | None:
    """A lens's catalogue entry if it is in the catalogue and its coating is stated there."""
    # By part number: ``lens.name`` is the user's label where the lens has one (#301).
    entry = catalog.get(lens.part_number, lens.vendor)
    return None if entry is None or entry.coating == COATING_NOT_STATED else entry


def coating_problem(element: AnyElement, catalog: LensCatalog) -> str | None:
    """Why the user cannot set an element's coating, or None if they can."""
    if isinstance(element, PlacedLens) and element.window is not None:
        # A beam splitter cube (#592) has its own name for what it is
        what = "" if is_beam_splitter_cube(element) else " is a window"
        return f"{element.name}{what}: its coating is set with its size and material"
    if not takes_coating(element):
        return f"{element.name} is not a lens of real glass, so it has no coating to set"
    assert isinstance(element, PlacedLens)  # as takes_coating found
    entry = _catalogue_coating(element, catalog)
    if entry is not None:
        return f"The catalogue gives the coating of {element.name} ({entry.coating})"
    return None


def coating_source(lens: PlacedLens, catalog: LensCatalog) -> CoatingSource | None:
    """What says how a lens of real glass (not a window) is coated: its catalogue entry where
    that states a coating, else the user's setting, else its entry again; None if there is
    neither."""
    known = _catalogue_coating(lens, catalog)
    if known is None and lens.coating is not None:
        return _source_of(lens.coating)
    return catalog.get(lens.part_number, lens.vendor)


def _source_of(spec: LensCoating) -> WindowCoating | CalculatedCoating:
    """What answers for a coating the user set."""
    if spec.kind == UNCOATED:
        return WindowCoating(UNCOATED, UNCOATED, ())
    if spec.kind == MGF2:
        return CalculatedCoating(
            spec,
            f"MgF2, quarter wave at {spec.design_wavelength_nm:g} nm",
            "Single-layer MgF2 is worked out for each face at normal incidence, from the "
            "indices of the glass and of bulk magnesium fluoride",
        )
    if spec.kind == FIXED_REFLECTANCE:
        return CalculatedCoating(
            spec,
            f"{spec.reflectance_percent:g}% reflected per face",
            "A fixed reflectance is taken to hold at every wavelength",
        )
    return WINDOW_COATINGS[spec.kind]


def coating_text(element: AnyElement, catalog: LensCatalog) -> str | None:
    """What a lens's coating is called, from the catalogue or the user's setting; ``UNKNOWN``
    if neither says. None for an element that has none to state, and for a window."""
    if not takes_coating(element):
        return None
    assert isinstance(element, PlacedLens)  # as takes_coating found
    source = coating_source(element, catalog)
    if source is None or source.coating == COATING_NOT_STATED:
        return UNKNOWN
    return source.coating


# --------------------------------------------------------------------- setting it


def make_coating(
    kind: str,
    design_wavelength_nm: float | None = None,
    reflectance_percent: float | None = None,
) -> LensCoating | None:
    """The coating that a user, script or agent asked for; None for ``UNKNOWN``.

    Parameters
    ----------
    kind : str
        ``UNKNOWN``, ``UNCOATED``, a key or label of ``windows.WINDOW_COATINGS``, ``MGF2`` or
        ``FIXED_REFLECTANCE``, in any case.
    design_wavelength_nm : float, optional
        With ``MGF2`` only: where the film is a quarter wave thick; by default
        ``DEFAULT_DESIGN_WAVELENGTH_NM``.
    reflectance_percent : float, optional
        With ``FIXED_REFLECTANCE``, which needs it: the share each face reflects, in percent.

    Raises
    ------
    ValueError
        As ``check_coating``.
    """
    own_names = {name.casefold(): name for name in (UNKNOWN, MGF2, FIXED_REFLECTANCE)}
    kind = own_names.get(kind.strip().casefold()) or named_coating(kind)
    if kind == MGF2 and design_wavelength_nm is None:
        design_wavelength_nm = DEFAULT_DESIGN_WAVELENGTH_NM
    coating = LensCoating(kind, design_wavelength_nm, reflectance_percent)
    if kind == UNKNOWN and design_wavelength_nm is None and reflectance_percent is None:
        return None
    check_coating(coating)
    return coating


def check_coating(coating: LensCoating) -> None:
    """Refuse a coating that RayCrafter does not offer.

    Raises
    ------
    ValueError
        If the kind is not one offered, a number it needs is missing or out of range, or a
        number is given that does not go with it.
    """
    kind = coating.kind
    if kind not in (UNKNOWN, UNCOATED, MGF2, FIXED_REFLECTANCE, *WINDOW_COATINGS):
        raise ValueError(f"{kind} is not a lens coating RayCrafter offers")
    wavelength_nm, reflectance = coating.design_wavelength_nm, coating.reflectance_percent
    if kind != MGF2 and wavelength_nm is not None:
        raise ValueError(f"A design wavelength goes only with the coating {MGF2}")
    if kind != FIXED_REFLECTANCE and reflectance is not None:
        raise ValueError(f"A reflectance goes only with the coating {FIXED_REFLECTANCE!r}")
    shortest_nm, longest_nm = MGF2_RANGE_NM
    if kind == MGF2 and not (
        wavelength_nm is not None and shortest_nm <= wavelength_nm <= longest_nm
    ):
        raise ValueError(
            f"{MGF2} needs a design wavelength from {shortest_nm:g} to {longest_nm:g} nm"
        )
    if kind == FIXED_REFLECTANCE and not (reflectance is not None and 0.0 <= reflectance <= 100.0):
        raise ValueError("A fixed reflectance needs a value from 0 to 100 % per face")


def set_lens_coating(
    state: OpticalState,
    element_index: int,
    coating: LensCoating | None,
    catalog: LensCatalog,
    whole_assembly: bool = False,
) -> None:
    """Give a lens a coating on its faces against air; None makes it unknown again.

    With ``whole_assembly``, every lens of the element's assembly whose coating can be set gets
    it, and the others (ideal lenses, windows, lenses whose coating the catalogue states) stay
    as they are.

    Raises
    ------
    ValueError
        If the coating is not one offered (``check_coating``), or cannot be set
        (``coating_problem``): of this element, or of any in the assembly. Nothing is changed
        then.
    """
    if coating is not None:
        check_coating(coating)
        if coating.kind == UNKNOWN:
            coating = None
    indices = settable_indices(state, element_index, catalog, whole_assembly)
    if not indices:
        if whole_assembly:
            raise ValueError("This assembly has no lens whose coating can be set")
        raise ValueError(coating_problem(state.elements[element_index], catalog))
    for index in indices:
        lens = state.elements[index]
        assert isinstance(lens, PlacedLens)  # as coating_problem found
        lens.coating = coating


def settable_indices(
    state: OpticalState, element_index: int, catalog: LensCatalog, whole_assembly: bool = False
) -> list[int]:
    """The lenses whose coating can be set, out of this element or its whole assembly."""
    members = (
        assemblies.assembly_indices(state, element_index) if whole_assembly else [element_index]
    )
    return [index for index in members if coating_problem(state.elements[index], catalog) is None]


def keep_coating(old: AnyElement, new: AnyElement) -> None:
    """Give an element that is built again (an instrument's) the coating the user had set on
    the one it takes the place of, if both are lenses that can have one."""
    if takes_coating(old) and takes_coating(new):
        assert isinstance(old, PlacedLens) and isinstance(new, PlacedLens)
        new.coating = old.coating
