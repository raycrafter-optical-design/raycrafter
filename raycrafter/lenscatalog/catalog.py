"""Lens catalogue entries, and reading the catalogues shipped with RayCrafter.

A catalogue is a gzipped JSON file in ``raycrafter/lenscatalog/data``, one per vendor, made
by ``scripts/make_catalogs.py``. It has a ``source`` block describing where it came from and
a ``lenses`` dictionary keyed by part number. Each lens record includes its focal length
(``efl_mm``), clear diameter, coating, tags and the full Zemax prescription as text
(``zmx``). Vendor-specific rules (what the coating codes mean, which RayCrafter category
each vendor family belongs to) live in one module per vendor, e.g.
``raycrafter.lenscatalog.thorlabs``; ``raycrafter.lenscatalog.vendors`` lists them and loads
them all together as a ``LensCatalog``.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from importlib import resources

# The categories lenses are grouped into in the lens picker, in the order it lists them.
# Every vendor module maps its own product families onto these names.
SPHERICAL_LENSES = "Spherical lenses"
ACHROMATS = "Achromats"
AIR_SPACED_DOUBLETS = "Air-spaced doublets"
ACHROMATIC_TRIPLETS = "Achromatic triplets"
MATCHED_ACHROMATIC_PAIRS = "Matched achromatic pairs"
ASPHERES = "Aspheres"
CYLINDRICAL_LENSES = "Cylindrical lenses"  # power in one section only (#365)
BALL_LENSES = "Ball lenses"  # balls and half-balls
ROD_LENSES = "Rod and drum lenses"
MICROSCOPE_OBJECTIVES = "Microscope objectives"
EYEPIECES = "Eyepieces"
COMA_CORRECTORS = "Coma correctors"  # placed behind a telescope's paraboloid (#397)
CAMERA_LENSES = "Camera lenses"
SCAN_LENSES = "Scan lenses"
TUBE_LENSES = "Tube lenses"
# Mirrors, not lenses: placed as a mirror
MIRRORS = "Mirrors"  # curved, used on axis (#534)
OFF_AXIS_PARABOLAS = "Off-axis parabolas"  # (#481)
CATEGORY_ORDER = [
    SPHERICAL_LENSES,
    ACHROMATS,
    AIR_SPACED_DOUBLETS,
    ACHROMATIC_TRIPLETS,
    MATCHED_ACHROMATIC_PAIRS,
    ASPHERES,
    CYLINDRICAL_LENSES,
    BALL_LENSES,
    ROD_LENSES,
    MICROSCOPE_OBJECTIVES,
    EYEPIECES,
    COMA_CORRECTORS,
    CAMERA_LENSES,
    SCAN_LENSES,
    TUBE_LENSES,
    MIRRORS,
    OFF_AXIS_PARABOLAS,
]
# Complete designs rather than single parts. Hardly any two share a diameter, so the lens
# picker lists them without diameter groups.
DESIGN_CATEGORIES = {
    MICROSCOPE_OBJECTIVES,
    EYEPIECES,
    COMA_CORRECTORS,
    CAMERA_LENSES,
    SCAN_LENSES,
    TUBE_LENSES,
}

DISCONTINUED = "Discontinued"  # what is written beside a lens its maker no longer sells
UNCOATED = "Uncoated"  # the coating name of a lens with no anti-reflection coating
COATING_NOT_STATED = "Not stated"  # the vendor's file does not say what coating, if any

# How far a design can be trusted, for a complete design that is not a vendor's lens file (the
# fidelity tiers of the 2p_tissue_phantom project, issue 1). A design's ``provenance`` is one of these
# keys, or empty if it has none (a singlet or doublet from a vendor's catalogue has no tier).
PROVENANCE_MEANINGS = {
    "datasheet-only": (
        "Only the datasheet's numbers (focal length, NA, immersion, pupil, working distance), "
        "no lenses: the datasheet objective, an aplanatic virtual objective."
    ),
    "patent-pre-2010": (
        "A prescription transcribed from a patent filed before 2010: older patents often print "
        "inexact data, so check it against the stated focal length and NA."
    ),
    "patent-post-2010": (
        "A prescription transcribed from a patent filed in 2010 or later, which more often gives "
        "a complete working example."
    ),
    "full-prescription": (
        "The maker's own complete prescription (surfaces, glasses and apertures), not a "
        "reconstruction."
    ),
    "generic": "A classical eyepiece form, from published prescription data.",
    "published-design": (
        "A prescription transcribed from a published design, not a patent or a maker's file: "
        "check it against the stated f-ratio."
    ),
    "measured": "A pupil aberration map measured on the real objective (phase retrieval).",
    "black-box": (
        "Only what a vendor's black-box file gives (no prescription); a surrogate is "
        "fitted to reproduce its rays and wavefront."
    ),
}

# What a coating reflects at one surface: ((shortest, longest wavelength in nm),
# reflectance from 0 to 1), one pair for each band the vendor gives a value for.
ReflectanceBands = tuple[tuple[tuple[float, float], float], ...]


@dataclass(frozen=True)
class OffAxisData:
    """What an off-axis parabola's catalogue entry says beyond a lens's (#481).

    Attributes
    ----------
    parent_focal_length_mm : float
        The focal length of the parent paraboloid. The entry's ``focal_length`` is the reflected
        focal length 2 f_p / (1 + cos theta), measured from the face to the focus.
    off_axis_deg : float
        The angle between the parent's axis and the light it sends to its focus (90 for all the
        parts catalogued so far).
    sources : tuple of str
        The vendor's files it was read from (names only, no web links).
    """

    parent_focal_length_mm: float
    off_axis_deg: float
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class OnAxisMirrorData:
    """What the catalogue entry of a curved mirror used on axis says beyond a lens's (#534).

    Attributes
    ----------
    radius_mm : float
        The radius of curvature at the vertex, positive for a concave mirror (as
        ``PlacedMirror.radius_mm``). The entry's ``focal_length`` is half of it.
    conic : float
        The conic constant: 0 a sphere, -1 a paraboloid.
    sources : tuple of str
        What it was read from (no web links).
    """

    radius_mm: float
    conic: float
    sources: tuple[str, ...] = ()


@dataclass
class CatalogEntry:
    """One selectable lens, with the data needed to list it and to place it on the bench.

    Attributes
    ----------
    part_number : str
        The vendor's part number.
    zmx_text : str
        The lens prescription as the text of a Zemax .zmx file.
    semi_aperture : float
        Half the clear diameter, in mm; of a rectangular lens (``rectangle_mm``), half its
        height.
    focal_length : float
        Effective focal length in mm; negative for a diverging lens. Of a cylindrical lens,
        that of its power section.
    category : str
        One of CATEGORY_ORDER.
    family : str
        The vendor's product family, e.g. "Plano-convex lenses".
    coating : str
        Human-readable coating name, e.g. "A: 350-700 nm", or UNCOATED.
    vendor : str
        Who makes the lens, e.g. "Thorlabs".
    mount_type : str or None
        How the lens is mounted, e.g. "Unmounted"; None if the catalogue does not say.
    coating_range_nm : (float, float) or None
        The wavelengths (nm) the anti-reflection coating is designed for, e.g. (350, 700);
        None for an uncoated lens, or if the catalogue does not give a range.
    gaps_nm : tuple of (float, float)
        Wavelengths (nm) inside ``coating_range_nm`` that the lens does not suit: for a black
        box fitted in separate bands, the gaps between them (the Cousa's two bands meet at
        780 nm, so it has none, #299); for one known at a few wavelengths only (the
        FTH100-1064), what lies between those.
    reflectance_bands : ReflectanceBands
        The reflectance assumed for one coated surface, band by band; empty for an uncoated
        lens, or if the vendor gives no value.
    description : str
        The vendor's own words for the lens; may be only the part number.
    mechanical_diameter_mm : float or None
        The outside diameter in mm, which may be more than the clear diameter; None if the
        lens file does not say.
    per_surface_apertures : bool
        True for a complete design, whose surfaces each have the clear aperture the lens file
        gives them; ``semi_aperture`` is then the widest. False (a singlet or doublet) if
        every surface has the lens's.
    short_name : str
        A short name to list the lens by; empty for one known by its part number.
    numerical_aperture : float or None
        The object-side numerical aperture (n sin theta, in the immersion medium) the source of
        a design states; None if it states none.
    working_distance_mm : float or None
        The working distance (mm, in the immersion medium) the source states; None if none.
    immersion : str
        What a design's object is meant to be in, e.g. "water (n_d 1.333, V_d 55.79)"; empty
        for air. Not part of the lens on the bench: the gap on the design's front (in front of
        it, or after it if turned round) must be filled with it; ``raycrafter.core.immersion``
        warns until it is.
    apertures_derived : bool
        True if the surfaces' clear apertures were worked out by whoever modelled the design
        (from ray traces), not given by its source.
    notes : str
        What else to know about a design: what was assumed, caveats, its licence; may be empty.
    provenance : str
        How far the design can be trusted: a key of ``PROVENANCE_MEANINGS``, e.g.
        "patent-pre-2010"; empty for a part with no tier (a vendor's lens file).
    rectangle_mm : tuple of float or None
        The clear width and height (mm) of a rectangular lens, along its own x and y (of a
        cylinder: along its axis, and across it in its power section), as its file's ``SQAP``
        gives them; None for a round lens. Worked out when the catalogue is built
        (``scripts/make_catalogs.py``).
    outside_diameter_mm : float or None
        The glass's outside diameter (mm), where it is larger than what lets light through
        (``outside_sizes``, #145): what a placed lens is drawn, spaced and exported at
        (``PlacedLens.outside_diameter_mm``). None where ``semi_aperture`` is the size for both.
    stated_clear_mm : tuple of float or None
        The clear aperture the vendor states, where it is less than what lets light through
        (Thorlabs, whose lens files pass light through the whole glass, #145): the diameter
        alone, or a rectangular lens's width and height (mm). Light outside it is not stopped
        but warned about (``core.clear_aperture``). None where light stops at the stated
        aperture (Edmund) or the vendor states none.
    off_axis : OffAxisData or None
        Set for an off-axis parabola (#481), a mirror: ``zmx_text`` is then empty, ``focal_length``
        is its reflected focal length, ``semi_aperture`` is its face's radius, and the
        ``coating`` is a name only (mirrors stay perfectly reflecting). None for any other part.
    on_axis : OnAxisMirrorData or None
        Set for a curved mirror used on axis (#534), with an empty ``zmx_text`` and a
        ``coating`` that is a name only, as above. None for any other part.
    discontinued : bool
        True if the maker no longer sells the part. It is listed as ``DISCONTINUED``, and can
        be used like any other.
    """

    part_number: str
    zmx_text: str
    semi_aperture: float
    focal_length: float
    category: str
    family: str
    coating: str
    vendor: str
    mount_type: str | None = None
    coating_range_nm: tuple[float, float] | None = None
    gaps_nm: tuple[tuple[float, float], ...] = ()
    reflectance_bands: ReflectanceBands = ()
    description: str = ""
    mechanical_diameter_mm: float | None = None
    per_surface_apertures: bool = False
    short_name: str = ""
    numerical_aperture: float | None = None
    working_distance_mm: float | None = None
    immersion: str = ""
    apertures_derived: bool = False
    notes: str = ""
    provenance: str = ""
    rectangle_mm: tuple[float, float] | None = None
    outside_diameter_mm: float | None = None
    stated_clear_mm: tuple[float, ...] | None = None
    off_axis: OffAxisData | None = None
    on_axis: OnAxisMirrorData | None = None
    discontinued: bool = False

    def __post_init__(self) -> None:
        if self.provenance and self.provenance not in PROVENANCE_MEANINGS:
            known = ", ".join(PROVENANCE_MEANINGS)
            raise ValueError(f"Unknown provenance {self.provenance!r}; use one of: {known}")

    @property
    def provenance_meaning(self) -> str:
        """What the design's provenance means, in a sentence; empty if it has none."""
        return PROVENANCE_MEANINGS.get(self.provenance, "")

    @property
    def list_name(self) -> str:
        """What the lens is listed as: its short name, or else its part number."""
        return self.short_name or self.part_number

    @property
    def clear_diameter_mm(self) -> float:
        """The clear diameter, in mm."""
        return 2.0 * self.semi_aperture

    @property
    def outer_diameter_mm(self) -> float:
        """The size the lens is listed and filtered by, in mm: its outside diameter
        (``outside_diameter_mm``), else its file's mechanical one, or the clear diameter if that
        is unknown (or larger, as in a few lens files). For a rectangular lens, its longer side
        (a lens file's mechanical size is a radius)."""
        if self.rectangle_mm is not None:
            return max(self.rectangle_mm)
        if self.outside_diameter_mm is not None:
            return self.outside_diameter_mm
        return max(self.mechanical_diameter_mm or 0.0, self.clear_diameter_mm)

    @property
    def glass_diameter_mm(self) -> float:
        """The outside diameter of the glass where it is known, else the lens's one size, in mm
        (#145): what a search's smallest diameter is compared with (``selection.search_catalog``).
        As ``outer_diameter_mm``, but a rectangular lens's is its height, as is its
        ``clear_diameter_mm``."""
        if self.rectangle_mm is not None:
            return self.rectangle_mm[1]
        return self.outer_diameter_mm

    @property
    def is_negative(self) -> bool:
        """True for a diverging lens."""
        return self.focal_length < 0

    @property
    def is_mirror(self) -> bool:
        """True for a curved mirror (#534) or an off-axis parabola (#481): placed as a mirror,
        not a lens."""
        return self.off_axis is not None or self.on_axis is not None

    def suits_wavelengths(self, wavelengths_nm: Iterable[float]) -> bool:
        """True if the lens can be used at every one of these wavelengths (nm).

        An uncoated lens suits any wavelength: it only reflects a little more light. A coated
        lens suits the wavelengths inside its coating's range; outside it, the coating can
        reflect more than bare glass. A coating with no known range suits none, so that it
        is never offered as suitable without reason. A mirror suits any wavelength: it reflects
        all of them perfectly, whatever its coating's name says.
        """
        if self.coating == UNCOATED or self.is_mirror:
            return True
        if self.coating_range_nm is None:
            return False
        shortest_nm, longest_nm = self.coating_range_nm
        return all(
            shortest_nm <= wavelength <= longest_nm
            and not any(low < wavelength < high for low, high in self.gaps_nm)
            for wavelength in wavelengths_nm
        )

    def coating_reflectance(self, wavelength_nm: float) -> float | None:
        """The reflectance (0 to 1) assumed for one coated surface at this wavelength.

        None outside every band the vendor gives a value for, and for a lens with no such
        value: the surface is then treated as uncoated.
        """
        for (shortest_nm, longest_nm), reflectance in self.reflectance_bands:
            if shortest_nm <= wavelength_nm <= longest_nm:
                return reflectance
        return None


class LensCatalog:
    """The lenses of any number of vendors, looked up by part number.

    Two vendors may use the same part number, so every lookup takes an optional vendor name.
    Without one, a part number must belong to a single vendor.

    Parameters
    ----------
    entries : iterable of CatalogEntry
        The lenses, in the order they are listed.

    Example
    -------
    >>> from raycrafter.lenscatalog import vendors
    >>> catalog = vendors.load_catalog()
    >>> catalog["LA1509-A"].vendor
    'Thorlabs'
    >>> catalog.get("no such part") is None
    True
    """

    def __init__(self, entries: Iterable[CatalogEntry]) -> None:
        self._entries = list(entries)
        self._by_part_number: dict[str, list[CatalogEntry]] = {}
        for entry in self._entries:
            self._by_part_number.setdefault(entry.part_number, []).append(entry)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, part_number: object) -> bool:
        return part_number in self._by_part_number

    def __iter__(self) -> Iterator[str]:
        """The part numbers, each once, as for a dictionary keyed by part number."""
        return iter(self._by_part_number)

    def __getitem__(self, part_number: str) -> CatalogEntry:
        """The lens with this part number; KeyError if there is none, or more than one."""
        try:
            return self.find(part_number)
        except ValueError as error:
            raise KeyError(str(error)) from error

    def values(self) -> list[CatalogEntry]:
        """Every lens of every vendor."""
        return list(self._entries)

    def items(self) -> list[tuple[str, CatalogEntry]]:
        """(part number, lens) for every lens; a number two vendors use appears twice."""
        return [(entry.part_number, entry) for entry in self._entries]

    def get(self, part_number: str, vendor: str | None = None) -> CatalogEntry | None:
        """The one lens with this part number (from this vendor, if given); else None."""
        matches = self._matches(part_number, vendor)
        return matches[0] if len(matches) == 1 else None

    def find(self, part_number: str, vendor: str | None = None) -> CatalogEntry:
        """The one lens with this part number (from this vendor, if given).

        Raises
        ------
        ValueError
            If no lens matches, or several vendors use the number and none was named.
        """
        matches = self._matches(part_number, vendor)
        if len(matches) == 1:
            return matches[0]
        if not matches:
            from_vendor = "" if vendor is None else f" from {vendor!r}"
            raise ValueError(f"Unknown part number {part_number!r}{from_vendor}")
        names = " and ".join(entry.vendor for entry in matches)
        raise ValueError(f"{names} both have a part {part_number!r}: say which vendor")

    def _matches(self, part_number: str, vendor: str | None) -> list[CatalogEntry]:
        """The lenses with this part number, narrowed to one vendor if named."""
        return [
            entry
            for entry in self._by_part_number.get(part_number, [])
            if vendor is None or entry.vendor.lower() == vendor.lower()
        ]


def find_part(
    entries: Iterable[CatalogEntry], part_number: str, vendor: str | None, what: str
) -> CatalogEntry:
    """The one of these entries with this part number (case ignored; of this vendor if given).

    ``what`` names the kind of part in the error, e.g. "mirror".

    Raises
    ------
    KeyError
        If there is none, or two vendors have it and none was named.
    """
    matches = [
        entry
        for entry in entries
        if entry.part_number.lower() == part_number.lower()
        and (vendor is None or entry.vendor.lower() == vendor.lower())
    ]
    if not matches:
        raise KeyError(f"The catalogue has no {what} {part_number!r}")
    if len(matches) > 1:
        raise KeyError(f"Several vendors have a part {part_number!r}: say which vendor")
    return matches[0]


def read_packaged_catalog(file_name: str) -> dict:
    """Load one of the gzipped catalogue JSON files shipped inside the package.

    Parameters
    ----------
    file_name : str
        Name of a file in ``raycrafter/lenscatalog/data``, e.g. ``"thorlabs.json.gz"``.

    Returns
    -------
    dict
        The parsed JSON, with ``source`` and ``lenses`` keys.
    """
    catalog_file = resources.files("raycrafter.lenscatalog").joinpath("data", file_name)
    return json.loads(gzip.decompress(catalog_file.read_bytes()).decode("utf-8"))
