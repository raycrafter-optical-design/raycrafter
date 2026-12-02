"""Save and load a RayCrafter project file (``.raycrafter``): the whole design, as JSON.

A project file holds everything a ZMX file cannot: every field, open apertures, assemblies
(such as Plossl pairs), locked gaps, the part metadata of each lens and, for a design
imported from a ZMX file, the original file and the bench as it was imported (see
``ImportedSource``). The format is described, with an example, in issue #40. User parts
(``raycrafter.core.user_parts``) store their elements in the same form, through
``element_to_dict`` and ``element_from_dict``.

Every key is named here, separately from the attribute names in ``raycrafter.core.state``,
so that renaming something in the code does not change the file format. Loading is strict:
a missing or unknown key is refused and named, so that saving again cannot silently drop
data. Each lens's full prescription is stored, so a later catalogue update cannot change a
saved design.

``FORMAT_VERSION`` is raised whenever the file gains data or changes meaning. An older file
is upgraded one version at a time (``_UPGRADES``) before it is read; a newer one is refused.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from raycrafter.core import fold_mirrors, windows
from raycrafter.core.apertures import make_aperture
from raycrafter.core.beam_profile import set_beam_profile
from raycrafter.core.detector import set_detector
from raycrafter.core.field_colours import available_rules
from raycrafter.core.fields import check_rays_per_field
from raycrafter.core.named_designs import NamedDesign, add_design
from raycrafter.core.optic_builder import is_diverging
from raycrafter.core.placement import source_plane_problem
from raycrafter.core.prescription import (
    LensSurface,
    lens_thickness,
    unsupported_asphere_reason,
    without_trailing_dummies,
)
from raycrafter.core.scan_mirror import check_settings, fields_match_mirror
from raycrafter.core.state import (
    DEFAULT_RAYS_PER_FIELD,
    AnyElement,
    AnyField,
    BeamField,
    BeamProfile,
    ColourRule,
    Detector,
    ImportedSource,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    ScanMirror,
    raycrafter_version,
)

FILE_EXTENSION = ".raycrafter"
FORMAT_NAME = "raycrafter-project"
# 2: fields have a "kind", and may be object points (#29). 3: rays_per_field (#84).
# 4: colour_rule; a field's own colour is used only under the "custom" rule (#86).
# 5: "lenses" renamed to "elements", which may be apertures (#71). 6: detector (#91).
# 7: an element may be the stop, and fields_fill_stop (#83). 8: back aperture (#44).
# 9: named designs (#81). 10: scan mirror (#79). 11: beam profile (#133).
# 12: aspheric surfaces (#2). 13, 14: a surface's own clear aperture and stop (#146).
# 15: an element may be a fold mirror (#150). 16: a glass may be a model glass (#177).
# 17: an element may be a window (#185); a model glass may be given at the e line.
FORMAT_VERSION = 17
# Elements that touch may be listed out of order by this much, from rounding.
Z_ORDER_TOLERANCE_MM = 1e-9

# The keys of a design: the project's own, and the imported bench inside imported_from.
DESIGN_KEYS = [
    "elements",
    "assemblies",
    "next_assembly",
    "fields",
    "selected_field",
    "image_z_mm",
    "image_gap_locked",
    "source_z_mm",
    "source_gap_locked",
    "rays_per_field",
    "colour_rule",
    "detector",
    "fields_fill_stop",
    "scan_mirror",
    "beam_profile",
]
TOP_LEVEL_KEYS = [
    "format",
    "format_version",
    "written_by",
    *DESIGN_KEYS,
    "imported_from",
    "named_designs",
]
NAMED_DESIGN_KEYS = ["name", "note", "design"]
PART_KEYS = ["vendor", "part_number", "mount_type", "clear_diameter_mm"]
# An element has "type" and "front_z_mm", plus the keys of its type; a lens also has its
# "part". On the bench it has the keys that join it to its neighbours, which an element in a
# user part does not.
COMMON_LENS_KEYS = ["type", "part", "front_z_mm"]
GLASS_LENS_KEYS = ["flipped", "surfaces"]
PARAXIAL_LENS_KEYS = ["focal_length_mm"]
APERTURE_KEYS = ["type", "front_z_mm", "diameter_mm"]
WINDOW_KEYS = ["type", "front_z_mm", "diameter_mm", "thickness_mm", "material", "coating"]
FOLD_MIRROR_KEYS = [
    "type",
    "front_z_mm",
    "incidence_deg",
    "turn_deg",
    "shape",
    "diameter_mm",
    "width_mm",
    "length_mm",
    "label",
]
DETECTOR_SIZE_KEYS = ["diameter_mm", "width_mm", "height_mm"]
DETECTOR_KEYS = ["shape", *DETECTOR_SIZE_KEYS]
MIRROR_SIZE_KEYS = ["minor_diameter_mm", "thickness_mm", "max_scan_angle_deg"]
MIRROR_KEYS = ["enabled", *MIRROR_SIZE_KEYS, "angle_count"]
BENCH_KEYS = ["assembly", "locked_to_next", "is_stop", "is_back_aperture"]
ASSEMBLY_KEYS = ["id", "name"]
SURFACE_KEYS = [
    "radius_mm",
    "thickness_after_mm",
    "material_after",
    "conic",
    "aspheric_coefficients",  # a_1, a_2, ... of the sag's a_i h^(2i), with h and sag in mm
    "semi_aperture_mm",
    "is_own_stop",
]
# A field's keys depend on its kind: a beam, or a point of a finite object (#29).
FIELD_KEYS = {
    "beam": [
        "kind",
        "diameter_mm",
        "angle_deg",
        "vergence_dioptres",
        "offset_mm",
        "wavelength_nm",
        "colour",
    ],
    "object_point": [
        "kind",
        "height_x_mm",
        "height_y_mm",
        "numerical_aperture",
        "wavelength_nm",
        "colour",
    ],
}
SOURCE_KEYS = [
    "format",
    "file_name",
    "sha256",
    "imported_by",
    "notes",
    "imported_design",
    "content_base64",
]


class ProjectFileError(ValueError):
    """The file is not a RayCrafter project RayCrafter can read; the message says why."""


@dataclass
class Project:
    """What a project file holds: the bench, and the named designs kept with it (#81)."""

    state: OpticalState
    named_designs: list[NamedDesign] = field(default_factory=list)


# ------------------------------------------------------------------------------ saving


def save_project(
    state: OpticalState, file_path: str | Path, named_designs: Sequence[NamedDesign] = ()
) -> None:
    """Write the design, and any named designs, to a project file.

    The file is written to a temporary file in the same folder and then moved into place,
    so a failure part-way through leaves any earlier file intact. Nothing is written if the
    file could not be opened again.

    Parameters
    ----------
    state : OpticalState
        The design to save.
    file_path : str or Path
        Where to write it; conventionally ending in ``FILE_EXTENSION``.
    named_designs : sequence of NamedDesign
        The variants kept with it (``raycrafter.core.named_designs``).

    Raises
    ------
    ProjectFileError
        If the design breaks a rule that opening a file checks.
    """
    data = project_to_dict(state, named_designs)
    # allow_nan=False makes json refuse inf and NaN; flat surfaces are written as null.
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    try:  # never replace a good file with one that cannot be read back
        project_contents_from_dict(json.loads(text))
    except ProjectFileError as error:
        raise ProjectFileError(
            f"The design was not saved, as the file could not be opened again. {error}"
        ) from error
    target = Path(file_path)
    file_descriptor, temp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as temp_file:
            temp_file.write(text + "\n")
            temp_file.flush()
            os.fsync(temp_file.fileno())
        # mkstemp makes the file readable by its owner only; give it the permissions the
        # file it replaces had, or else those of a newly created file.
        os.chmod(temp_name, _permissions_for(target))
        os.replace(temp_name, target)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _permissions_for(target: Path) -> int:
    """The mode bits a saved file should have: the existing file's, or 0o666 less the umask."""
    if target.exists():
        return stat.S_IMODE(target.stat().st_mode)
    umask = os.umask(0)  # reading the umask means setting it; put it straight back
    os.umask(umask)
    return 0o666 & ~umask


def project_to_dict(state: OpticalState, named_designs: Sequence[NamedDesign] = ()) -> dict:
    """The design as the dictionary that ``save_project`` writes as JSON."""
    return {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "written_by": raycrafter_version(),
        **_design_to_dict(state),
        "imported_from": _source_to_dict(state.imported_from),
        "named_designs": [
            {"name": design.name, "note": design.note, "design": _design_to_dict(design.state)}
            for design in named_designs
        ],
    }


def _design_to_dict(state: OpticalState) -> dict:
    """The lenses, fields and image plane (everything but the file header and the source)."""
    return {
        "elements": [element_to_dict(element) for element in state.elements],
        "assemblies": [
            {"id": assembly_id, "name": name}
            for assembly_id, name in sorted(state.assembly_names.items())
        ],
        "next_assembly": state.next_assembly_id,
        "fields": [_field_to_dict(beam) for beam in state.fields],
        "selected_field": state.selected_field_index,
        "image_z_mm": state.image_z,
        "image_gap_locked": state.image_gap_locked,
        "source_z_mm": state.source_z,
        "source_gap_locked": state.source_gap_locked,
        "rays_per_field": state.rays_per_field,
        "colour_rule": str(state.colour_rule),
        "detector": _detector_to_dict(state.detector),
        "fields_fill_stop": state.fields_fill_stop,
        "scan_mirror": {key: getattr(state.scan_mirror, key) for key in MIRROR_KEYS},
        "beam_profile": str(state.beam_profile),
    }


def _detector_to_dict(detector: Detector | None) -> dict | None:
    """The detector as a dictionary ready for JSON; None if there is none."""
    if detector is None:
        return None
    return {
        "shape": str(detector.shape),
        **{key: getattr(detector, key) for key in DETECTOR_SIZE_KEYS},
    }


def element_to_dict(element: AnyElement, on_bench: bool = True) -> dict:
    """One lens, aperture or fold mirror as a dictionary ready for JSON.

    With ``on_bench`` False, for an element of a user part, the keys that join it to its
    neighbours (its assembly and lock) are left out.
    """
    if isinstance(element, PlacedAperture):
        data: dict = {
            "type": "aperture",
            "front_z_mm": element.z,
            "diameter_mm": element.diameter_mm,  # null while open
        }
    elif isinstance(element, PlacedMirror):
        data = {
            "type": "fold_mirror",
            "front_z_mm": element.z,
            "incidence_deg": element.incidence_deg,
            "turn_deg": element.turn_deg,
            "shape": str(element.shape),
            "diameter_mm": element.diameter_mm,
            "width_mm": element.width_mm,
            "length_mm": element.length_mm,
            "label": element.label,
        }
    elif element.window is not None:
        # A window is made from its spec (``windows``), so its surfaces are not stored.
        data = {
            "type": "window",
            "front_z_mm": element.z,
            "diameter_mm": 2.0 * element.semi_aperture,
            "thickness_mm": element.window.thickness_mm,
            "material": element.window.material,
            "coating": element.window.coating,
        }
    else:
        data = _lens_to_dict(element)
    if on_bench:
        data["assembly"] = element.assembly_id
        data["locked_to_next"] = element.locked_to_next
        data["is_stop"] = element.is_stop
        data["is_back_aperture"] = element.is_back_aperture
    return data


def _lens_to_dict(lens: PlacedLens) -> dict:
    """A lens without the keys that join it to its neighbours."""
    part = {
        "vendor": lens.vendor,
        "part_number": lens.part_number,
        "mount_type": lens.mount_type,
        "clear_diameter_mm": 2.0 * lens.semi_aperture,
    }
    data: dict = {
        "type": "lens" if lens.paraxial_focal_length_mm is None else "paraxial",
        "part": part,
        "front_z_mm": lens.z,
    }
    if lens.paraxial_focal_length_mm is not None:
        data["focal_length_mm"] = lens.paraxial_focal_length_mm
        return data
    data["flipped"] = lens.flipped
    # The catalogue orientation; ``flipped`` is applied when the lens is used.
    data["surfaces"] = [
        {
            "radius_mm": None if math.isinf(surface.radius) else surface.radius,
            "thickness_after_mm": surface.thickness_after,
            "material_after": surface.material_after,
            "conic": surface.conic,
            "aspheric_coefficients": list(surface.aspheric_coefficients),
            "semi_aperture_mm": surface.semi_aperture_mm,
            "is_own_stop": surface.is_own_stop,
        }
        for surface in lens.surfaces
    ]
    return data


def _field_to_dict(light: AnyField) -> dict:
    if isinstance(light, ObjectPoint):
        return {
            "kind": "object_point",
            "height_x_mm": light.height_x_mm,
            "height_y_mm": light.height_y_mm,
            "numerical_aperture": light.numerical_aperture,
            "wavelength_nm": light.wavelength_nm,
            "colour": light.colour,
        }
    return {
        "kind": "beam",
        "diameter_mm": light.diameter_mm,
        "angle_deg": light.angle_deg,
        "vergence_dioptres": light.vergence_dioptres,
        "offset_mm": light.offset_mm,
        "wavelength_nm": light.wavelength_nm,
        "colour": light.colour,
    }


def _source_to_dict(source: ImportedSource | None) -> dict | None:
    if source is None:
        return None
    return {
        "format": source.file_format,
        "file_name": source.file_name,
        "sha256": source.sha256,
        "imported_by": source.imported_by,
        "notes": list(source.notes),
        "imported_design": _design_to_dict(source.imported_design),
        "content_base64": source.content_base64,  # last, as it is long
    }


# ----------------------------------------------------------------------------- loading


def load_project(file_path: str | Path) -> OpticalState:
    """Read the bench of a project file (``read_project`` gives its named designs too).

    Raises
    ------
    ProjectFileError
        As for ``read_project``.
    """
    return read_project(file_path).state


def read_project(file_path: str | Path) -> Project:
    """Read a project file.

    Parameters
    ----------
    file_path : str or Path
        The project file.

    Returns
    -------
    Project
        The saved bench and named designs.

    Raises
    ------
    ProjectFileError
        If the file cannot be read, is not a RayCrafter project, was written by a newer
        RayCrafter, or holds missing, unknown or invalid data.
    """
    try:
        text = Path(file_path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ProjectFileError(f"The file could not be read: {error}") from error
    try:
        # parse_constant refuses Infinity and NaN, which RayCrafter never writes.
        data = json.loads(text, parse_constant=_refuse_constant)
    except json.JSONDecodeError as error:
        raise ProjectFileError(f"The file is not valid JSON: {error}") from error
    return project_contents_from_dict(data)


def project_from_dict(data: object) -> OpticalState:
    """Rebuild the bench from the dictionary that ``project_to_dict`` makes.

    Raises
    ------
    ProjectFileError
        As for ``read_project``.
    """
    return project_contents_from_dict(data).state


def project_contents_from_dict(data: object) -> Project:
    """Rebuild the bench and named designs from the dictionary ``project_to_dict`` makes.

    Raises
    ------
    ProjectFileError
        As for ``read_project``.
    """
    if not isinstance(data, dict) or data.get("format") != FORMAT_NAME:
        raise ProjectFileError("This is not a RayCrafter project file.")
    data = _upgraded(data)
    _check_keys(data, TOP_LEVEL_KEYS, "the project")
    state = _design_from_dict(data, prefix="")
    state.imported_from = _source_from_dict(data["imported_from"])
    return Project(state, _named_designs_from_list(data["named_designs"]))


def _named_designs_from_list(data: object) -> list[NamedDesign]:
    """The named designs, from the file's list of them."""
    designs: list[NamedDesign] = []
    for index, entry in enumerate(_list(data, "named_designs")):
        where = f"named design {index}"
        if not isinstance(entry, dict):
            raise ProjectFileError(f"{where} is not a JSON object.")
        _check_keys(entry, NAMED_DESIGN_KEYS, where)
        name = _text(entry["name"], f"{where} name")
        design_data = entry["design"]
        if not isinstance(design_data, dict):
            raise ProjectFileError(f"{where} design is not a JSON object.")
        _check_keys(design_data, DESIGN_KEYS, f"{where} design")
        state = _design_from_dict(design_data, prefix=f"named design {name!r}: ")
        try:
            add_design(designs, state, name, _text(entry["note"], f"{where} note"))
        except ValueError as error:
            raise ProjectFileError(f"{where}: {error}.") from error
    return designs


def _design_from_dict(data: dict, prefix: str) -> OpticalState:
    """The design in ``data`` (whose keys are already checked); ``prefix`` locates errors."""
    elements = [
        element_from_dict(element_data, f"{prefix}element {index}")
        for index, element_data in enumerate(_list(data["elements"], f"{prefix}elements"))
    ]
    front_positions = [element.z for element in elements]
    pairs = zip(front_positions, front_positions[1:])
    if any(back < front - Z_ORDER_TOLERANCE_MM for front, back in pairs):  # rounding aside
        raise ProjectFileError(f"The {prefix}elements must be listed in order along the axis.")
    assembly_names = _assembly_names_from_list(data["assemblies"], prefix)
    next_assembly_id = _integer(data["next_assembly"], f"{prefix}next_assembly")
    if any(assembly_id >= next_assembly_id for assembly_id in assembly_names):
        raise ProjectFileError(f"{prefix}next_assembly must be above every assembly id.")
    _check_locks(elements, prefix)
    _check_assemblies(elements, assembly_names, prefix)
    source_z = _number(data["source_z_mm"], f"{prefix}source_z_mm")

    fields = [
        _field_from_dict(field_data, f"{prefix}field {index}")
        for index, field_data in enumerate(_list(data["fields"], f"{prefix}fields"))
    ]
    if not fields:
        raise ProjectFileError(f"The {prefix}design has no fields; there must be at least one.")
    if len({type(light) for light in fields}) > 1:
        raise ProjectFileError(
            f"The {prefix}design mixes beams and object points; its fields must be of one kind."
        )
    selected_field = _integer(data["selected_field"], f"{prefix}selected_field")
    if not 0 <= selected_field < len(fields):
        raise ProjectFileError(
            f"{prefix}selected_field is {selected_field}, but there are {len(fields)} field(s)."
        )

    rays_per_field = _integer(data["rays_per_field"], f"{prefix}rays_per_field")
    try:
        check_rays_per_field(rays_per_field)
    except ValueError as error:
        raise ProjectFileError(f"{prefix}rays_per_field: {error}.") from error

    state = OpticalState(
        elements=elements,
        next_assembly_id=next_assembly_id,
        assembly_names=assembly_names,
        fields=fields,
        selected_field_index=selected_field,
        image_z=_number(data["image_z_mm"], f"{prefix}image_z_mm"),
        image_gap_locked=_boolean(data["image_gap_locked"], f"{prefix}image_gap_locked"),
        source_z=source_z,
        source_gap_locked=_boolean(data["source_gap_locked"], f"{prefix}source_gap_locked"),
        rays_per_field=rays_per_field,
    )
    colour_rule = _text(data["colour_rule"], f"{prefix}colour_rule")
    if colour_rule not in available_rules(state):
        allowed = ", ".join(repr(str(rule)) for rule in available_rules(state))
        raise ProjectFileError(
            f"{prefix}colour_rule is {colour_rule!r}; for these fields it must be one of {allowed}."
        )
    state.colour_rule = ColourRule(colour_rule)
    state.detector = _detector_from_dict(data["detector"], f"{prefix}detector")
    state.fields_fill_stop = _boolean(data["fields_fill_stop"], f"{prefix}fields_fill_stop")
    _read_scan_mirror(state, data["scan_mirror"], f"{prefix}scan_mirror")
    profile = _text(data["beam_profile"], f"{prefix}beam_profile")
    try:
        set_beam_profile(state, profile)
    except ValueError as error:
        raise ProjectFileError(f"{prefix}beam_profile: {error}.") from error
    _check_stop(state.elements, prefix)
    _check_back_aperture(state.elements, prefix)
    problem = source_plane_problem(state)
    if problem is not None:
        raise ProjectFileError(f"{prefix}source_z_mm is {source_z} mm. {problem}.")
    return state


def _detector_from_dict(data: object, where: str) -> Detector | None:
    """Rebuild the detector from ``_detector_to_dict`` output."""
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    _check_keys(data, DETECTOR_KEYS, where)
    sizes = {key: _number(data[key], f"{where}: {key}") for key in DETECTOR_SIZE_KEYS}
    state = OpticalState()
    try:
        return set_detector(state, shape=_text(data["shape"], f"{where}: shape"), **sizes)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _read_scan_mirror(state: OpticalState, data: object, where: str) -> None:
    """Set the design's scan mirror from the file's ``scan_mirror``."""
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    _check_keys(data, MIRROR_KEYS, where)
    sizes = {key: _number(data[key], f"{where}: {key}") for key in MIRROR_SIZE_KEYS}
    angle_count = _integer(data["angle_count"], f"{where}: angle_count")
    try:
        check_settings(angle_count=angle_count, **sizes)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error
    enabled = _boolean(data["enabled"], f"{where}: enabled")
    state.scan_mirror = ScanMirror(enabled=enabled, angle_count=angle_count, **sizes)
    if enabled and (state.fields_fill_stop or not fields_match_mirror(state)):
        raise ProjectFileError(f"{where} is enabled, but the fields are not the beams it makes.")


def _check_stop(elements: list[AnyElement], prefix: str) -> None:
    """At most one element is the stop, and an aperture that is has a set diameter.

    A fold mirror is neither the stop nor the back aperture.
    """
    for element in elements:
        if isinstance(element, PlacedMirror) and (element.is_stop or element.is_back_aperture):
            raise ProjectFileError(
                f"The {prefix}design has a fold mirror as its stop or back aperture."
            )
    stops = [element for element in elements if element.is_stop]
    if len(stops) > 1:
        raise ProjectFileError(f"The {prefix}design has {len(stops)} stops; there can be one.")
    if stops and isinstance(stops[0], PlacedAperture) and stops[0].is_open:
        raise ProjectFileError(f"The {prefix}design's stop is an open aperture; it needs a size.")


def _check_back_aperture(elements: list[AnyElement], prefix: str) -> None:
    """At most one element is the back aperture."""
    count = sum(element.is_back_aperture for element in elements)
    if count > 1:
        raise ProjectFileError(f"The {prefix}design has {count} back apertures; there can be one.")


def _assembly_names_from_list(data: object, prefix: str) -> dict[int, str]:
    """The assembly names by id, from the file's list of assemblies."""
    names = {}
    for index, assembly_data in enumerate(_list(data, f"{prefix}assemblies")):
        where = f"{prefix}assembly {index}"
        if not isinstance(assembly_data, dict):
            raise ProjectFileError(f"{where} is not a JSON object.")
        _check_keys(assembly_data, ASSEMBLY_KEYS, where)
        assembly_id = _integer(assembly_data["id"], f"{where} id")
        if assembly_id in names:
            raise ProjectFileError(f"Assembly id {assembly_id} is listed twice.")
        names[assembly_id] = _text(assembly_data["name"], f"{where} name")
    return names


def _check_locks(elements: list[AnyElement], prefix: str) -> None:
    """Refuse the last element being locked to a next one, which does not exist."""
    if elements and elements[-1].locked_to_next:
        raise ProjectFileError(
            f"The last {prefix}element has locked_to_next set, but there is no element after "
            "it (the gap to the image plane is image_gap_locked)."
        )


def _check_assemblies(
    elements: list[AnyElement], assembly_names: dict[int, str], prefix: str
) -> None:
    """Refuse assemblies that cannot be: unnamed, not neighbours, or with an unlocked gap.

    Each assembly listed must have two or more elements, in one run, with every gap between
    them locked.
    """
    for assembly_id in set(element.assembly_id for element in elements) - {None}:
        if assembly_id not in assembly_names:
            raise ProjectFileError(f"Assembly {assembly_id} is used by an element but not listed.")
    for assembly_id, name in assembly_names.items():
        members = [
            index for index, element in enumerate(elements) if element.assembly_id == assembly_id
        ]
        if len(members) < 2 or members != list(range(members[0], members[-1] + 1)):
            raise ProjectFileError(
                f"The {prefix}assembly {name!r} must be two or more neighbouring elements."
            )
        if not all(elements[index].locked_to_next for index in members[:-1]):
            raise ProjectFileError(
                f"The gaps inside the {prefix}assembly {name!r} must all be locked."
            )


def _designs_in(data: dict) -> list[dict]:
    """The designs a project holds: its own, the imported bench if there is one, and the
    named designs.

    For the upgrades, which must change them all. Anything malformed is left out.
    """
    designs = [data]
    source = data.get("imported_from")
    if isinstance(source, dict) and isinstance(source.get("imported_design"), dict):
        designs.append(source["imported_design"])
    named = data.get("named_designs")
    if isinstance(named, list):
        designs += [
            entry["design"]
            for entry in named
            if isinstance(entry, dict) and isinstance(entry.get("design"), dict)
        ]
    return designs


def _upgrade_from_version_1(data: dict) -> dict:
    """Version 1 had beams only, without a "kind": mark each one as a beam.

    Anything malformed is left as it is, for the checks that follow to name.
    """
    for design in _designs_in(data):
        if isinstance(design.get("fields"), list):
            for field_data in design["fields"]:
                if isinstance(field_data, dict):
                    field_data.setdefault("kind", "beam")
    return data


def _upgrade_from_version_2(data: dict) -> dict:
    """Version 2 always drew five rays per field."""
    for design in _designs_in(data):
        design.setdefault("rays_per_field", DEFAULT_RAYS_PER_FIELD)
    return data


def _upgrade_from_version_3(data: dict) -> dict:
    """Version 3 drew a field in its own colour if it had one, with no design-wide rule."""
    for design in _designs_in(data):
        fields = design.get("fields")
        has_own_colour = isinstance(fields, list) and any(
            isinstance(field_data, dict) and field_data.get("colour") is not None
            for field_data in fields
        )
        design.setdefault(
            "colour_rule", str(ColourRule.CUSTOM if has_own_colour else ColourRule.WAVELENGTH)
        )
    return data


def _upgrade_from_version_4(data: dict) -> dict:
    """Version 4 had lenses only, listed as "lenses"."""
    for design in _designs_in(data):
        if "lenses" in design:
            design["elements"] = design.pop("lenses")
    return data


def _upgrade_from_version_5(data: dict) -> dict:
    """Version 5 had no detector."""
    for design in _designs_in(data):
        design.setdefault("detector", None)
    return data


def _upgrade_from_version_6(data: dict) -> dict:
    """Version 6 had no aperture stop."""
    for design in _designs_in(data):
        design.setdefault("fields_fill_stop", False)
        if isinstance(design.get("elements"), list):
            for element in design["elements"]:
                if isinstance(element, dict):
                    element.setdefault("is_stop", False)
    return data


def _upgrade_from_version_7(data: dict) -> dict:
    """Version 7 had no back aperture."""
    for design in _designs_in(data):
        if isinstance(design.get("elements"), list):
            for element in design["elements"]:
                if isinstance(element, dict):
                    element.setdefault("is_back_aperture", False)
    return data


def _upgrade_from_version_8(data: dict) -> dict:
    """Version 8 had no named designs."""
    data.setdefault("named_designs", [])
    return data


def _upgrade_from_version_9(data: dict) -> dict:
    """Version 9 had no scan mirror."""
    for design in _designs_in(data):
        design.setdefault("scan_mirror", asdict(ScanMirror()))
    return data


def _upgrade_from_version_10(data: dict) -> dict:
    """Version 10 had no beam profile: every beam was uniform."""
    for design in _designs_in(data):
        design.setdefault("beam_profile", str(BeamProfile.UNIFORM))
    return data


def _upgrade_from_version_11(data: dict) -> dict:
    """Version 11 had spherical and flat surfaces only."""
    return _upgrade_surfaces(data)


def _upgrade_from_version_12(data: dict) -> dict:
    """Version 12 gave every surface of a lens the lens's clear aperture."""
    return _upgrade_surfaces(data)


def _upgrade_from_version_13(data: dict) -> dict:
    """Version 13 had no stop of a lens's own: a lens that is the stop had it at the front."""
    return _upgrade_surfaces(data)


def _upgrade_from_version_14(data: dict) -> dict:
    """Version 14 had no fold mirrors, which an older RayCrafter could not read."""
    return data


def _upgrade_from_version_15(data: dict) -> dict:
    """Version 15 had no model glasses, which an older RayCrafter could not build."""
    return data


def _upgrade_from_version_16(data: dict) -> dict:
    """Version 16 had no windows and no model glasses at the e line, which an older
    RayCrafter could not read."""
    return data


def _upgrade_surfaces(data: dict) -> dict:
    """Add whatever a design's surfaces lack (``add_missing_surface_keys``)."""
    for design in _designs_in(data):
        add_missing_surface_keys(design.get("elements"))
    return data


def add_missing_surface_keys(elements: object) -> None:
    """Give each surface of these element dictionaries what older files may lack: no conic
    constant or aspheric terms (#2), no clear aperture and no stop of its own (#146). Also
    used for user parts.

    Every key is added at each step, as development versions of RayCrafter used the numbers
    12 and 13 for files with either kind. Anything malformed is left for the checks that
    follow to name.
    """
    if not isinstance(elements, list):
        return
    for element in elements:
        if isinstance(element, dict) and isinstance(element.get("surfaces"), list):
            for surface in element["surfaces"]:
                if isinstance(surface, dict):
                    surface.setdefault("conic", 0.0)
                    surface.setdefault("aspheric_coefficients", [])
                    surface.setdefault("semi_aperture_mm", None)
                    surface.setdefault("is_own_stop", False)


# Format version -> function that turns a file of that version into the next version's layout.
_UPGRADES: dict[int, Callable[[dict], dict]] = {
    1: _upgrade_from_version_1,
    2: _upgrade_from_version_2,
    3: _upgrade_from_version_3,
    4: _upgrade_from_version_4,
    5: _upgrade_from_version_5,
    6: _upgrade_from_version_6,
    7: _upgrade_from_version_7,
    8: _upgrade_from_version_8,
    9: _upgrade_from_version_9,
    10: _upgrade_from_version_10,
    11: _upgrade_from_version_11,
    12: _upgrade_from_version_12,
    13: _upgrade_from_version_13,
    14: _upgrade_from_version_14,
    15: _upgrade_from_version_15,
    16: _upgrade_from_version_16,
}


def _upgraded(data: dict) -> dict:
    """The file's data in the current version's layout, upgrading it one step at a time."""
    version = data.get("format_version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ProjectFileError(f"The project's format_version ({version!r}) is not valid.")
    if version > FORMAT_VERSION:
        raise ProjectFileError(
            f"This project was written by a newer RayCrafter ({data.get('written_by')}, "
            f"format version {version}). Update RayCrafter to open it."
        )
    while version < FORMAT_VERSION:
        data = _UPGRADES[version](data)
        version += 1
        data["format_version"] = version
    return data


def element_from_dict(data: object, where: str, on_bench: bool = True) -> AnyElement:
    """Rebuild one element from ``element_to_dict`` output (with the same ``on_bench``).

    Raises
    ------
    ProjectFileError
        If the data is not a valid element; the message names ``where`` (e.g. "element 2").
    """
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    element_type = data.get("type")
    keys_of_type = {
        "lens": COMMON_LENS_KEYS + GLASS_LENS_KEYS,
        "paraxial": COMMON_LENS_KEYS + PARAXIAL_LENS_KEYS,
        "aperture": APERTURE_KEYS,
        "fold_mirror": FOLD_MIRROR_KEYS,
        "window": WINDOW_KEYS,
    }
    if element_type not in keys_of_type:
        expected = ", ".join(f'"{name}"' for name in keys_of_type)
        raise ProjectFileError(f"{where} has type {element_type!r}; expected one of {expected}.")
    _check_keys(data, keys_of_type[element_type] + (BENCH_KEYS if on_bench else []), where)
    element: AnyElement
    if element_type == "aperture":
        element = _aperture_from_dict(data, where)
    elif element_type == "fold_mirror":
        element = _fold_mirror_from_dict(data, where)
    elif element_type == "window":
        element = _window_from_dict(data, where)
    else:
        element = _lens_from_dict(data, where)
    if on_bench:
        assembly = data["assembly"]
        element.assembly_id = None if assembly is None else _integer(assembly, f"{where} assembly")
        element.locked_to_next = _boolean(data["locked_to_next"], f"{where} locked_to_next")
        element.is_stop = _boolean(data["is_stop"], f"{where} is_stop")
        element.is_back_aperture = _boolean(data["is_back_aperture"], f"{where} is_back_aperture")
    return element


def _aperture_from_dict(data: dict, where: str) -> PlacedAperture:
    diameter = data["diameter_mm"]
    diameter_mm = None if diameter is None else _number(diameter, f"{where} diameter_mm")
    try:
        return make_aperture(_number(data["front_z_mm"], f"{where} front_z_mm"), diameter_mm)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _window_from_dict(data: dict, where: str) -> PlacedLens:
    try:
        return windows.make_window(
            diameter_mm=_number(data["diameter_mm"], f"{where} diameter_mm"),
            thickness_mm=_number(data["thickness_mm"], f"{where} thickness_mm"),
            material=_text(data["material"], f"{where} material"),
            coating=_text(data["coating"], f"{where} coating"),
            z=_number(data["front_z_mm"], f"{where} front_z_mm"),
        )
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _fold_mirror_from_dict(data: dict, where: str) -> PlacedMirror:
    numbers = {
        key: _number(data[key], f"{where} {key}")
        for key in ("incidence_deg", "turn_deg", *fold_mirrors.SIZE_NAMES)
    }
    try:
        return fold_mirrors.make_mirror(
            _number(data["front_z_mm"], f"{where} front_z_mm"),
            shape=_text(data["shape"], f"{where} shape"),
            label=_text(data["label"], f"{where} label"),
            **numbers,
        )
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _lens_from_dict(data: dict, where: str) -> PlacedLens:
    """A glass or paraxial lens whose keys are already checked."""
    lens_type = data["type"]
    part = data["part"]
    if not isinstance(part, dict):
        raise ProjectFileError(f"The part of {where} is not a JSON object.")
    _check_keys(part, PART_KEYS, f"the part of {where}")
    clear_diameter_mm = _number(part["clear_diameter_mm"], f"{where} clear_diameter_mm")
    if clear_diameter_mm <= 0:
        raise ProjectFileError(f"{where} has a clear diameter of {clear_diameter_mm} mm.")

    lens = PlacedLens(
        part_number=_text(part["part_number"], f"{where} part_number"),
        surfaces=[],
        semi_aperture=clear_diameter_mm / 2.0,
        z=_number(data["front_z_mm"], f"{where} front_z_mm"),
        vendor=_optional_text(part["vendor"], f"{where} vendor"),
        mount_type=_optional_text(part["mount_type"], f"{where} mount_type"),
    )
    if lens_type == "paraxial":
        focal_length_mm = _number(data["focal_length_mm"], f"{where} focal_length_mm")
        if focal_length_mm == 0:
            raise ProjectFileError(f"{where} is a paraxial lens with zero focal length.")
        lens.paraxial_focal_length_mm = focal_length_mm
    else:
        surfaces = [
            _surface_from_dict(surface, f"{where} surface {number}")
            for number, surface in enumerate(_list(data["surfaces"], f"{where} surfaces"))
        ]
        lens.flipped = _boolean(data["flipped"], f"{where} flipped")
        # Files saved before #147 was fixed may hold a lens with a dummy surface at its back.
        lens.surfaces = without_trailing_dummies(surfaces)
        if len(lens.surfaces) < 2:
            raise ProjectFileError(f"{where} has {len(lens.surfaces)} surface(s); a lens needs 2.")
        if lens.flipped:  # the dummy's air was in front: keep the glass where it was
            lens.z += lens_thickness(surfaces) - lens.thickness
    # Not stored, as it follows from the prescription.
    lens.is_negative = is_diverging(lens)
    return lens


def _surface_from_dict(data: object, where: str) -> LensSurface:
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    _check_keys(data, SURFACE_KEYS, where)
    radius = data["radius_mm"]
    coefficients = tuple(
        _number(value, f"{where} aspheric_coefficients")
        for value in _list(data["aspheric_coefficients"], f"{where} aspheric_coefficients")
    )
    reason = unsupported_asphere_reason(coefficients)
    if reason is not None:
        raise ProjectFileError(f"{where} is {reason}, which RayCrafter does not support.")
    semi_aperture_mm = data["semi_aperture_mm"]
    if semi_aperture_mm is not None:
        semi_aperture_mm = _number(semi_aperture_mm, f"{where} semi_aperture_mm")
        if semi_aperture_mm <= 0:
            raise ProjectFileError(f"{where} has a semi-aperture of {semi_aperture_mm} mm.")
    return LensSurface(
        radius=math.inf if radius is None else _number(radius, f"{where} radius_mm"),
        thickness_after=_number(data["thickness_after_mm"], f"{where} thickness_after_mm"),
        material_after=_text(data["material_after"], f"{where} material_after"),
        conic=_number(data["conic"], f"{where} conic"),
        aspheric_coefficients=coefficients,
        semi_aperture_mm=semi_aperture_mm,
        is_own_stop=_boolean(data["is_own_stop"], f"{where} is_own_stop"),
    )


def _field_from_dict(data: object, where: str) -> AnyField:
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    kind = data.get("kind")
    if kind not in FIELD_KEYS:
        raise ProjectFileError(
            f"{where} has kind {kind!r}; it must be one of {', '.join(map(repr, FIELD_KEYS))}."
        )
    _check_keys(data, FIELD_KEYS[kind], where)
    if kind == "object_point":
        return _object_point_from_dict(data, where)
    diameter_mm = _number(data["diameter_mm"], f"{where} diameter_mm")
    wavelength_nm = _number(data["wavelength_nm"], f"{where} wavelength_nm")
    if diameter_mm <= 0 or wavelength_nm <= 0:
        raise ProjectFileError(f"{where} needs a positive diameter and wavelength.")
    return BeamField(
        diameter_mm=diameter_mm,
        angle_deg=_number(data["angle_deg"], f"{where} angle_deg"),
        vergence_dioptres=_number(data["vergence_dioptres"], f"{where} vergence_dioptres"),
        offset_mm=_number(data["offset_mm"], f"{where} offset_mm"),
        wavelength_nm=wavelength_nm,
        colour=_optional_text(data["colour"], f"{where} colour"),
    )


def _object_point_from_dict(data: dict, where: str) -> ObjectPoint:
    numerical_aperture = _number(data["numerical_aperture"], f"{where} numerical_aperture")
    wavelength_nm = _number(data["wavelength_nm"], f"{where} wavelength_nm")
    if not 0 < numerical_aperture < 1 or wavelength_nm <= 0:
        raise ProjectFileError(
            f"{where} needs a numerical aperture between 0 and 1 and a positive wavelength."
        )
    return ObjectPoint(
        height_x_mm=_number(data["height_x_mm"], f"{where} height_x_mm"),
        height_y_mm=_number(data["height_y_mm"], f"{where} height_y_mm"),
        numerical_aperture=numerical_aperture,
        wavelength_nm=wavelength_nm,
        colour=_optional_text(data["colour"], f"{where} colour"),
    )


def _source_from_dict(data: object) -> ImportedSource | None:
    if data is None:
        return None
    where = "imported_from"
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    _check_keys(data, SOURCE_KEYS, where)
    design_data = data["imported_design"]
    if not isinstance(design_data, dict):
        raise ProjectFileError(f"{where} imported_design is not a JSON object.")
    _check_keys(design_data, DESIGN_KEYS, f"{where} imported_design")
    source = ImportedSource(
        file_format=_text(data["format"], f"{where} format"),
        file_name=_text(data["file_name"], f"{where} file_name"),
        content_base64=_text(data["content_base64"], f"{where} content_base64"),
        sha256=_text(data["sha256"], f"{where} sha256"),
        imported_by=_text(data["imported_by"], f"{where} imported_by"),
        imported_design=_design_from_dict(design_data, prefix="imported "),
        notes=tuple(
            _text(note, f"{where} note") for note in _list(data["notes"], f"{where} notes")
        ),
    )
    # A damaged copy is refused rather than kept, as it could not be imported again.
    try:
        content = source.content()
    except ValueError as error:
        raise ProjectFileError(f"The imported file's content is damaged: {error}") from error
    if hashlib.sha256(content).hexdigest() != source.sha256:
        raise ProjectFileError(
            f"The copy of {source.file_name} in the project does not match its checksum."
        )
    return source


# -------------------------------------------------------------- checking each value


def _check_keys(data: dict, expected: list[str], where: str) -> None:
    """Refuse a missing or unknown key, naming it."""
    missing = [key for key in expected if key not in data]
    unknown = [key for key in data if key not in expected]
    problems = []
    if missing:
        problems.append("is missing " + ", ".join(missing))
    if unknown:
        problems.append("has unknown " + ", ".join(unknown))
    if problems:
        raise ProjectFileError(f"{where[0].upper()}{where[1:]} {' and '.join(problems)}.")


def _number(value: object, where: str) -> float:
    # bool is a subclass of int in Python, but true and false are not numbers in a project.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProjectFileError(f"{where} should be a number, not {value!r}.")
    return float(value)


def _integer(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProjectFileError(f"{where} should be a whole number, not {value!r}.")
    return value


def _boolean(value: object, where: str) -> bool:
    if not isinstance(value, bool):
        raise ProjectFileError(f"{where} should be true or false, not {value!r}.")
    return value


def _text(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise ProjectFileError(f"{where} should be text, not {value!r}.")
    return value


def _optional_text(value: object, where: str) -> str | None:
    return None if value is None else _text(value, where)


def _list(value: object, where: str) -> list:
    if not isinstance(value, list):
        raise ProjectFileError(f"{where} should be a list, not {value!r}.")
    return value


def _refuse_constant(name: str) -> float:
    raise ProjectFileError(f"The file contains {name}, which is not allowed in a project.")
