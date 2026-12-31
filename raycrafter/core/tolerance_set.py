"""The tolerance set of a design: how far a real build may be off, and how it is analysed (#252).

It is part of the design (``OpticalState.tolerances``) and saved with it in the project file,
so that a tolerance analysis can be run again as it was. It changes no optics. The rules that
read and edit it, and the defaults each lens gets from its vendor, are in ``tolerances``; the
analysis that uses it is ``tolerancing``.

Each tolerance is a symmetric range, ± the value, within which the error of every build is
taken to fall (uniformly, in the Monte Carlo):

- **Mounting** (set by the holders): decentre (in x and in y), tilt (about x and about y) and
  the air gap behind each lens. One value each for every lens (``ToleranceSet.decentre_mm``
  ...), unless a lens has its own.
- **Manufacturing** (set by the vendor): focal length, centre thickness and wedge. Each lens
  takes them from its vendor's specification (``tolerances.vendor_tolerances``) unless it has
  its own.
- **Turn** (#402): how far a cylindrical or rectangular lens may be turned about the axis from
  its place (its axis set in its holder), ``DEFAULT_TURN_DEG`` unless it has its own; 0 for a
  round lens, which turning changes nothing.
- **The source** (#254): where the light comes from, placed by hand: the scanner, the input
  beam or the object. Its decentre (in x and y), tilt (about x and y) and its distance to the
  first lens, one value each for the design (``ToleranceSet.source_decentre_mm`` ...). They
  are one kind, ``SOURCE_KIND``, in ``included_tolerances``.
- **Mirrors** (#613), flat, scanning, curved or off-axis: decentre (in x, in y and along the axis),
  tilt and the gap behind, with the lenses' mounting tolerances unless a mirror has its own; the turn
  about the axis, by default the tilt; and the focal length of a curved one
  (``tolerances.mirror_tolerances``).
- **The mirror that sends the light back** (#588): its tilt (about x and about y),
  ``ToleranceSet.return_mirror_tilt_deg``, of the kind ``tilt_deg``. It means nothing for a design
  without a return pass.

A lens's or mirror's own values (``ElementTolerances``) are kept by its element id, which is not saved:
the file keeps them by element index. Only this module knows the file's form of them.

It has no Qt code and imports nothing of RayCrafter's, so ``state`` can hold it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# The defaults of the mounting tolerances: lenses in Thorlabs' SM lens tubes, which is how
# most people mount them (#259). What each rests on, and the values for custom machined holders,
# are in ``mount_presets``. The gap was 0.1 mm until #621: Rob's experience is that spacings in lens
# tubes come out no better than this.
DEFAULT_DECENTRE_MM = 0.15
DEFAULT_TILT_DEG = 10.0 / 60.0
DEFAULT_GAP_MM = 0.5
DEFAULT_MONTE_CARLO_BUILDS = 500
MAX_MONTE_CARLO_BUILDS = 20000
DEFAULT_SEED = 1
# The loss of Strehl ratio the holder spec (inverse sensitivity) allows each error (#252).
DEFAULT_STREHL_DROP = 0.02
# The defaults of the source's placement (#254): a scanner, fibre or beam placed on a post or in
# a cage to 0.1 mm; a beam aligned through two irises 200 mm apart to 0.3 mm, so 1.5 mrad (5');
# its distance along the rail measured to 0.5 mm.
DEFAULT_SOURCE_DECENTRE_MM = 0.1
# An objective screws into a turret or a cage plate of its own: off by up to a millimetre (Rob, #611)
DEFAULT_OBJECTIVE_DECENTRE_MM = 1.0
DEFAULT_SOURCE_TILT_DEG = 5.0 / 60.0
DEFAULT_SOURCE_GAP_MM = 0.5
# A cylindrical or rectangular lens's turn about the axis (#402): its axis set by eye, or against
# the flat of its holder, to 0.5 deg (30'): no vendor states it (Rob agreed, 2026-12-20).
DEFAULT_TURN_DEG = 0.5

# The tilt of the mirror that sends the light back (#588): the operator's figure for a part in a
# Thorlabs mount (#259), 10'.
DEFAULT_RETURN_MIRROR_TILT_DEG = 10.0 / 60.0

# How far off a mirror's angles (tip, tilt and turn) are left (#642, Rob): after coarse alignment only,
# and after fine alignment. Assumed: no source states them. Finer may be possible, depending on
# skill and equipment, e.g. with a wavefront sensor.
DEFAULT_MIRROR_COARSE_TILT_DEG = 10.0 / 60.0
DEFAULT_MIRROR_FINE_TILT_DEG = 3.0 / 60.0

# The kinds of tolerance, as each lens's are named (``ElementTolerances``), and the errors of
# ``perturbation.ElementErrors`` each one draws (a decentre is one in x and one in y).
TOLERANCE_NAMES = (
    "decentre_mm",
    "tilt_deg",
    "gap_mm",
    "focal_length_percent",
    "centre_thickness_mm",
    "wedge_deg",
    "turn_deg",
)
MOUNTING_TOLERANCE_NAMES = ("decentre_mm", "tilt_deg", "gap_mm")
# The kind of tolerance of the source's placing, in ``ToleranceSet.included_tolerances``; its
# three tolerances draw the errors of the lenses' mounting tolerances of the same name.
SOURCE_KIND = "source"
INCLUDED_NAMES = (*TOLERANCE_NAMES, SOURCE_KIND)
SOURCE_TOLERANCE_OF = {
    "decentre_mm": "source_decentre_mm",
    "tilt_deg": "source_tilt_deg",
    "gap_mm": "source_gap_mm",
}
ERRORS_OF_TOLERANCE = {
    "decentre_mm": ("decentre_x_mm", "decentre_y_mm"),
    "tilt_deg": ("tilt_x_deg", "tilt_y_deg"),
    "gap_mm": ("gap_mm",),
    "focal_length_percent": ("focal_length_percent",),
    "centre_thickness_mm": ("centre_thickness_mm",),
    "wedge_deg": ("wedge_x_deg", "wedge_y_deg"),
    "turn_deg": ("turn_deg",),
}
# A mirror's decentre is also one along the axis (#613): the light leaves the axis then, as it does
# not at a lens, whose place along the axis is in the gap errors.
MIRROR_ERRORS_OF_TOLERANCE = {
    **ERRORS_OF_TOLERANCE,
    "decentre_mm": ("decentre_x_mm", "decentre_y_mm", "decentre_z_mm"),
}


@dataclass
class ElementTolerances:
    """One lens's or mirror's own tolerances (± each); None where it takes the default.

    Attributes
    ----------
    decentre_mm : float or None
        Across the axis, in x and in y each.
    tilt_deg : float or None
        About its centre, about x and about y each.
    gap_mm : float or None
        Of the air gap behind it.
    focal_length_percent : float or None
        Of its focal length.
    centre_thickness_mm : float or None
        Of its first glass.
    wedge_deg : float or None
        Of its back surface against its front (centring), about x and about y each.
    turn_deg : float or None
        About the axis (a cylindrical or rectangular lens's, #402, or a mirror's, #613).
    """

    decentre_mm: float | None = None
    tilt_deg: float | None = None
    gap_mm: float | None = None
    focal_length_percent: float | None = None
    centre_thickness_mm: float | None = None
    wedge_deg: float | None = None
    turn_deg: float | None = None

    @property
    def is_empty(self) -> bool:
        """True if the lens takes every default."""
        return all(getattr(self, name) is None for name in TOLERANCE_NAMES)


@dataclass
class ToleranceSet:
    """A design's tolerances and how its tolerance analysis is run (see the module docstring).

    Attributes
    ----------
    decentre_mm, tilt_deg, gap_mm : float
        The mounting tolerances of every lens and mirror without its own.
    element_tolerances : dict
        By element id, the lenses' and mirrors' own tolerances (``ElementTolerances``).
    compensator_gaps : list of str
        The element ids of the elements whose gap behind is set at assembly (shimmed) for the
        best image, as well as the image plane, which is always refocused.
    auto_pick_gap : bool
        If True, and no gap is chosen, the analysis picks the gap that best takes up the
        focal-length errors (``tolerancing``) and shims it.
    source_decentre_mm, source_tilt_deg : float
        How far the source may be off the axis (in x and in y) and turned (about x and y).
    source_gap_mm : float
        How far its distance to the first lens may be off.
    objective_decentre_mm : float
        How far an objective may be off the axis, in x and in y each, in place of ``decentre_mm``.
    assemblies_as_one : bool
        True if every assembly of lenses is off as one body, by ``decentre_mm`` and ``tilt_deg``, and
        its lenses by less against each other (``assembly_errors``); False: each lens on its own.
    return_mirror_tilt_deg : float
        How far the mirror that sends the light back may be turned, about x and about y each.
    mirror_coarse_tilt_deg, mirror_fine_tilt_deg : float
        How far the angles (tip, tilt and turn) of every mirror without its own are left off, after
        coarse alignment only and after fine alignment. The analysis uses the first throughout, and
        simulates its builds again with the second (#642).
    included_tolerances : list of str
        The kinds of tolerance (``INCLUDED_NAMES``: ``TOLERANCE_NAMES`` and ``SOURCE_KIND``) the
        analysis draws errors from.
    monte_carlo_builds : int
        How many builds the Monte Carlo simulates; 0 for none (the build is then only estimated).
    seed : int
        Of its random numbers: the same seed gives the same builds.
    wavelengths_nm : list of float
        The wavelengths whose worst Strehl ratio is the criterion; empty for the wavelength of
        the field the analysis's field grid is made from.
    strehl_drop : float
        The loss of Strehl ratio each error may cause in the holder spec (inverse sensitivity).
    """

    decentre_mm: float = DEFAULT_DECENTRE_MM
    tilt_deg: float = DEFAULT_TILT_DEG
    gap_mm: float = DEFAULT_GAP_MM
    element_tolerances: dict[str, ElementTolerances] = field(default_factory=dict)
    compensator_gaps: list[str] = field(default_factory=list)
    auto_pick_gap: bool = True
    included_tolerances: list[str] = field(default_factory=lambda: list(INCLUDED_NAMES))
    monte_carlo_builds: int = DEFAULT_MONTE_CARLO_BUILDS
    seed: int = DEFAULT_SEED
    wavelengths_nm: list[float] = field(default_factory=list)
    strehl_drop: float = DEFAULT_STREHL_DROP
    source_decentre_mm: float = DEFAULT_SOURCE_DECENTRE_MM
    source_tilt_deg: float = DEFAULT_SOURCE_TILT_DEG
    source_gap_mm: float = DEFAULT_SOURCE_GAP_MM
    return_mirror_tilt_deg: float = DEFAULT_RETURN_MIRROR_TILT_DEG
    objective_decentre_mm: float = DEFAULT_OBJECTIVE_DECENTRE_MM
    assemblies_as_one: bool = False
    mirror_coarse_tilt_deg: float = DEFAULT_MIRROR_COARSE_TILT_DEG
    mirror_fine_tilt_deg: float = DEFAULT_MIRROR_FINE_TILT_DEG


def tolerance_set_from_dict(data: dict) -> ToleranceSet:
    """Rebuild a ``ToleranceSet`` from ``dataclasses.asdict`` output (``state.state_from_dict``)."""
    own = {
        element_id: ElementTolerances(**values)
        for element_id, values in data["element_tolerances"].items()
    }
    return ToleranceSet(**{**data, "element_tolerances": own})


# ---------------------------------------------------------------- the project file's form
# Keys of the file's "tolerances" object, named here apart from the attribute names.
FILE_KEYS = [
    "decentre_mm",
    "tilt_deg",
    "gap_mm",
    "elements",
    "compensator_gaps",
    "auto_pick_gap",
    "included",
    "monte_carlo_builds",
    "seed",
    "wavelengths_nm",
    "strehl_drop",
]
# The source's tolerances (#254).
SOURCE_FILE_KEYS = ["source_decentre_mm", "source_tilt_deg", "source_gap_mm"]
# Written only when it says something, so that other designs' files are as they were (#588).
RETURN_MIRROR_FILE_KEY = "return_mirror_tilt_deg"
OBJECTIVE_FILE_KEY = "objective_decentre_mm"  # likewise (#611)
ASSEMBLIES_FILE_KEY = "assemblies_as_one"  # likewise (#611)
MIRROR_FILE_DEFAULTS = {  # likewise (#642)
    "mirror_coarse_tilt_deg": DEFAULT_MIRROR_COARSE_TILT_DEG,
    "mirror_fine_tilt_deg": DEFAULT_MIRROR_FINE_TILT_DEG,
}
OPTIONAL_FILE_KEYS = (
    RETURN_MIRROR_FILE_KEY,
    OBJECTIVE_FILE_KEY,
    ASSEMBLIES_FILE_KEY,
    *MIRROR_FILE_DEFAULTS,
)
ELEMENT_FILE_KEYS = ["element", *TOLERANCE_NAMES]
OPTIONAL_ELEMENT_FILE_KEYS = ("turn_deg",)  # added in #402


def tolerances_to_file(
    tolerances: ToleranceSet, element_ids: list[str], has_return_pass: bool = False
) -> dict:
    """The tolerance set as the project file holds it, elements by index (``element_ids`` are
    those of the design's elements in order). Entries of elements no longer on the bench are
    left out; the return mirror's tilt is written if the design has a return pass or it is not
    the default."""
    numbers = {element_id: number for number, element_id in enumerate(element_ids)}
    own = [
        {
            "element": numbers[element_id],
            **{name: getattr(values, name) for name in TOLERANCE_NAMES},
        }
        for element_id, values in tolerances.element_tolerances.items()
        if element_id in numbers and not values.is_empty
    ]
    mirror_tilt_deg = tolerances.return_mirror_tilt_deg
    says_something = has_return_pass or mirror_tilt_deg != DEFAULT_RETURN_MIRROR_TILT_DEG
    return {
        "decentre_mm": tolerances.decentre_mm,
        "tilt_deg": tolerances.tilt_deg,
        "gap_mm": tolerances.gap_mm,
        "elements": sorted(own, key=lambda entry: entry["element"]),
        "compensator_gaps": sorted(
            numbers[element_id]
            for element_id in tolerances.compensator_gaps
            if element_id in numbers
        ),
        "auto_pick_gap": tolerances.auto_pick_gap,
        "included": list(tolerances.included_tolerances),
        "monte_carlo_builds": tolerances.monte_carlo_builds,
        "seed": tolerances.seed,
        "wavelengths_nm": list(tolerances.wavelengths_nm),
        "strehl_drop": tolerances.strehl_drop,
        **{key: getattr(tolerances, key) for key in SOURCE_FILE_KEYS},
        **({RETURN_MIRROR_FILE_KEY: mirror_tilt_deg} if says_something else {}),
        **(
            {OBJECTIVE_FILE_KEY: tolerances.objective_decentre_mm}
            if tolerances.objective_decentre_mm != DEFAULT_OBJECTIVE_DECENTRE_MM
            else {}
        ),
        **({ASSEMBLIES_FILE_KEY: True} if tolerances.assemblies_as_one else {}),
        **{
            key: getattr(tolerances, key)
            for key, default in MIRROR_FILE_DEFAULTS.items()
            if getattr(tolerances, key) != default
        },
    }


def tolerances_from_file(data: object, element_ids: list[str], where: str) -> ToleranceSet:
    """A tolerance set from the project file's form (null for all defaults).

    Raises
    ------
    ValueError
        Naming ``where`` and what is wrong, for a missing or unknown key or a bad value.
    """
    if data is None:
        return ToleranceSet()
    entries = _object(
        data,
        where,
        [*FILE_KEYS, *SOURCE_FILE_KEYS, *OPTIONAL_FILE_KEYS],
        optional=OPTIONAL_FILE_KEYS,
    )
    tolerances = ToleranceSet(
        decentre_mm=_tolerance(entries["decentre_mm"], f"{where} decentre_mm"),
        tilt_deg=_tolerance(entries["tilt_deg"], f"{where} tilt_deg"),
        gap_mm=_tolerance(entries["gap_mm"], f"{where} gap_mm"),
        auto_pick_gap=_flag(entries["auto_pick_gap"], f"{where} auto_pick_gap"),
        monte_carlo_builds=_count(entries["monte_carlo_builds"], f"{where} monte_carlo_builds"),
        seed=_whole(entries["seed"], f"{where} seed"),
        strehl_drop=_fraction(entries["strehl_drop"], f"{where} strehl_drop"),
    )
    for key in SOURCE_FILE_KEYS:
        setattr(tolerances, key, _tolerance(entries[key], f"{where} {key}"))
    if RETURN_MIRROR_FILE_KEY in entries:
        tolerances.return_mirror_tilt_deg = _tolerance(
            entries[RETURN_MIRROR_FILE_KEY], f"{where} {RETURN_MIRROR_FILE_KEY}"
        )
    if OBJECTIVE_FILE_KEY in entries:
        tolerances.objective_decentre_mm = _tolerance(
            entries[OBJECTIVE_FILE_KEY], f"{where} {OBJECTIVE_FILE_KEY}"
        )
    if ASSEMBLIES_FILE_KEY in entries:
        tolerances.assemblies_as_one = _flag(
            entries[ASSEMBLIES_FILE_KEY], f"{where} {ASSEMBLIES_FILE_KEY}"
        )
    for key in MIRROR_FILE_DEFAULTS:
        if key in entries:
            setattr(tolerances, key, _tolerance(entries[key], f"{where} {key}"))
    for number, entry in enumerate(_list(entries["elements"], f"{where} elements")):
        here = f"{where} elements {number}"
        # A file from before the turn tolerance (#402) has none: the lens takes the default
        values = {"turn_deg": None} | _object(
            entry, here, ELEMENT_FILE_KEYS, optional=OPTIONAL_ELEMENT_FILE_KEYS
        )
        element_id = element_ids[_element_number(values["element"], element_ids, here)]
        tolerances.element_tolerances[element_id] = ElementTolerances(
            **{
                name: None if values[name] is None else _tolerance(values[name], f"{here} {name}")
                for name in TOLERANCE_NAMES
            }
        )
    tolerances.compensator_gaps = [
        element_ids[_element_number(value, element_ids, f"{where} compensator_gaps")]
        for value in _list(entries["compensator_gaps"], f"{where} compensator_gaps")
    ]
    included = _list(entries["included"], f"{where} included")
    unknown = [name for name in included if name not in INCLUDED_NAMES]
    if unknown:
        raise ValueError(f"{where} included has unknown kinds {unknown}")
    if set(INCLUDED_NAMES) - set(included) == {"turn_deg"}:
        # Every kind there was before the turn (#402): it is included as they all were
        included = [*included, "turn_deg"]
    tolerances.included_tolerances = list(included)
    tolerances.wavelengths_nm = [
        _positive(value, f"{where} wavelengths_nm")
        for value in _list(entries["wavelengths_nm"], f"{where} wavelengths_nm")
    ]
    return tolerances


def _object(data: object, where: str, keys: list[str], optional: tuple[str, ...] = ()) -> dict:
    """``data`` as a dictionary with exactly these keys (those ``optional`` may be missing)."""
    if not isinstance(data, dict):
        raise ValueError(f"{where} must be an object")
    missing = [key for key in keys if key not in data and key not in optional]
    unknown = [key for key in data if key not in keys]
    if missing or unknown:
        raise ValueError(f"{where} has missing keys {missing} or unknown keys {unknown}")
    return data


def _list(data: object, where: str) -> list:
    if not isinstance(data, list):
        raise ValueError(f"{where} must be a list")
    return data


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{where} must be a number")
    return float(value)


def _tolerance(value: object, where: str) -> float:
    number = _number(value, where)
    if number < 0.0:
        raise ValueError(f"{where} must not be negative")
    return number


def _positive(value: object, where: str) -> float:
    number = _number(value, where)
    if number <= 0.0:
        raise ValueError(f"{where} must be above 0")
    return number


def _fraction(value: object, where: str) -> float:
    number = _number(value, where)
    if not 0.0 < number < 1.0:
        raise ValueError(f"{where} must be above 0 and below 1")
    return number


def _whole(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where} must be a whole number")
    return value


def _count(value: object, where: str) -> int:
    number = _whole(value, where)
    if not 0 <= number <= MAX_MONTE_CARLO_BUILDS:
        raise ValueError(f"{where} must be from 0 to {MAX_MONTE_CARLO_BUILDS}")
    return number


def _flag(value: object, where: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{where} must be true or false")
    return value


def _element_number(value: object, element_ids: list[str], where: str) -> int:
    number = _whole(value, where)
    if not 0 <= number < len(element_ids):
        raise ValueError(f"{where}: there is no element {number}")
    return number
