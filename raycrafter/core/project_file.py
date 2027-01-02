"""Save and load a RayCrafter project file (``.raycrafter``): the whole design, as JSON.

A project file holds everything a ZMX file cannot: every field, open apertures, assemblies
(such as Plossl pairs), locked gaps, the part metadata of each lens and, for a design
imported from a ZMX file, the original file and the bench as it was imported (see
``ImportedSource``). The format is described, with an example, in issue #40. User parts
(``raycrafter.core.user_parts``) store their elements in the same form, through
``element_to_dict`` and ``element_from_dict``. The elements', fields' and value checks'
code is in ``project_elements``, ``project_fields`` and ``project_values``, and re-exported here.

Every key is named here, separately from the attribute names in ``raycrafter.core.state``,
so that renaming something in the code does not change the file format. Loading is strict:
a missing or unknown key is refused and named, so that saving again cannot silently drop
data. Each lens's full prescription is stored, so a later catalogue update cannot change a
saved design.

Only files of ``FORMAT_VERSION`` are read; any other version is refused, with a message
saying why. A key added since a file was written is filled in from ``ADDED_DESIGN_KEYS``
without a new version; the version is raised only when a key is renamed, data is
restructured or a value changes meaning, at most once per release (``agent_docs/files.md``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from raycrafter.core import media, scanner_parts, scanners
from raycrafter.core.back_aperture import back_aperture_problem
from raycrafter.core.beam_profile import set_beam_profile, set_fill_factor
from raycrafter.core.black_box import check_black_box_media, check_black_box_wavelengths
from raycrafter.core.detector import set_detector
from raycrafter.core.detector_parts import CUSTOM, housing_from_plain
from raycrafter.core.field_colours import available_rules
from raycrafter.core.fields import check_rays_per_field
from raycrafter.core.image_surface import (
    checked_image_radius,
    checked_image_semi_aperture,
    checked_image_shape,
    put_image_shape,
)
from raycrafter.core.instruments import instruments_from_file, instruments_to_file
from raycrafter.core.named_designs import NamedDesign, add_design
from raycrafter.core.phantom_settings import (
    emitter_from_file,
    emitter_to_file,
    phantom_from_file,
    phantom_to_file,
    settle_opened_phantom,
)
from raycrafter.core.placement import put_source_in_front, source_plane_problem
from raycrafter.core.project_elements import element_from_dict, element_to_dict
from raycrafter.core.project_fields import (
    field_from_dict,
    field_to_dict,
    light_guide_to_dict,
    read_light_guide,
    source_polarisation_from_file,
    source_polarisation_to_file,
    source_power_from_file,
)
from raycrafter.core.project_values import (
    ProjectFileError,
    check_keys,
    read_boolean,
    read_integer,
    read_list,
    read_medium,
    read_number,
    read_text,
)
from raycrafter.core.return_pass import read_return_passes, return_passes_to_file
from raycrafter.core.state import (
    AnyElement,
    ColourRule,
    Detector,
    ImportedSource,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
    ScanPattern,
    raycrafter_version,
)
from raycrafter.core.stop import check_stop_fill_fraction
from raycrafter.core.tolerance_set import tolerances_from_file, tolerances_to_file

FILE_EXTENSION = ".raycrafter"
FORMAT_NAME = "raycrafter-project"
# Files of older versions are not read: open and save them with RayCrafter 0.0.15 first (#341).
FORMAT_VERSION = 35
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
    "image_tangential_radius_mm",
    "image_sagittal_radius_mm",
    "image_conic",
    "image_aspheric_coefficients",
    "image_semi_aperture_mm",
    "image_gap_locked",
    "source_z_mm",
    "source_gap_locked",
    "rays_per_field",
    "colour_rule",
    "colour_rule_automatic",
    "detector",
    "fields_fill_stop",
    "stop_fill_fraction",
    "beam_profile",
    "gaussian_fill_factor",
    "source_medium",
    "evaluation_plane_separate",
    "evaluation_z_mm",
    "tolerances",
    "tissue_phantom",
    "emitter",
    "source_medium_before_phantom",
    "source_gap_tissue",
    "light_guide",
    "scan_pattern",
    "fast_scanner",
    "instruments",
    "return_passes",
    "source_polarisation",
    "source_power_mw",
    "ignore_field_curvature",
]
# Design keys added without a new format version (#341): key -> its value in a file that lacks
# it. Never change a value here, even if the default for new designs changes.
ADDED_DESIGN_KEYS: dict[str, object] = {
    "scan_pattern": "lines_and_outline",
    "fast_scanner": None,  # the scanner the sweeps turn: automatic (#451)
    "instruments": [],  # live instruments (#377): none
    "return_passes": [],  # light sent back through the same lenses (#588): none
    "source_polarisation": None,  # the light's polarisation (#592): unpolarised
    "source_power_mw": None,  # the power of each beam (#592): not given
    "ignore_field_curvature": None,  # how the image is judged (#646): not chosen
    "image_conic": 0.0,  # the image surface's conic constant and aspheric terms (#195): none
    "image_aspheric_coefficients": [],
}
# Design keys that older files have and that mean nothing now (#482): the scan mirror on the source
# plane is gone, and a scanner at the front of the bench does its work. They are read and left out;
# if the mirror was on, its beams stay as ordinary beams and the project says so in its notes.
LEGACY_DESIGN_KEYS = ["scan_mirror"]
TOP_LEVEL_KEYS = [
    "format",
    "format_version",
    "written_by",
    *DESIGN_KEYS,
    "imported_from",
    "named_designs",
]
NAMED_DESIGN_KEYS = ["name", "note", "design"]
DETECTOR_SIZE_KEYS = ["diameter_mm", "width_mm", "height_mm"]
DETECTOR_KEYS = ["shape", *DETECTOR_SIZE_KEYS, "acceptance_na", "acceptance_half_angle_deg"]
# Detector keys added without a new format version (#341, as ``ADDED_DESIGN_KEYS``): key -> its
# value in a file that lacks it. Never change a value here.
ADDED_DETECTOR_KEYS: dict[str, object] = {"acceptance_half_angle_deg": None}
# The key of a named detector (#593), written only for one: a RayCrafter before it opens every
# other design, and refuses this one, whose housing it would leave out.
DETECTOR_PART_KEY = "part_number"
# Likewise written only where a custom detector has one: its housing and its name (#593)
DETECTOR_HOUSING_KEY, DETECTOR_NAME_KEY = "housing", "name"
ASSEMBLY_KEYS = ["id", "name"]
SOURCE_KEYS = [
    "format",
    "file_name",
    "sha256",
    "imported_by",
    "notes",
    "imported_design",
    "configuration",
    "content_base64",
]
# Source keys added without a new format version (as ``ADDED_DESIGN_KEYS``): key -> its value in
# a file that lacks it. Never change a value here.
ADDED_SOURCE_KEYS: dict[str, object] = {"configuration": None}  # the ZMX configuration (#524)


@dataclass
class Project:
    """What a project file holds: the bench, and the named designs kept with it (#81)."""

    state: OpticalState
    named_designs: list[NamedDesign] = field(default_factory=list)
    # What was put right as the file was read, one sentence each (e.g. a role a fold mirror
    # cannot have, ``_drop_fold_mirror_stop``)
    notes: list[str] = field(default_factory=list)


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


def _radius_or_null(radius_mm: float) -> float | None:
    """An image radius as a file holds it: null for flat."""
    return None if math.isinf(radius_mm) else radius_mm


def _design_to_dict(state: OpticalState) -> dict:
    """The lenses, fields and image plane (everything but the file header and the source)."""
    return {
        "elements": [element_to_dict(element) for element in state.elements],
        "assemblies": [
            {"id": assembly_id, "name": name}
            for assembly_id, name in sorted(state.assembly_names.items())
        ],
        "next_assembly": state.next_assembly_id,
        "fields": [field_to_dict(beam) for beam in state.fields],
        "selected_field": state.selected_field_index,
        "image_z_mm": state.image_z,
        # allow_nan=False makes json refuse inf: flat is written as null.
        "image_tangential_radius_mm": _radius_or_null(state.image_tangential_radius_mm),
        "image_sagittal_radius_mm": _radius_or_null(state.image_sagittal_radius_mm),
        "image_conic": state.image_conic,
        "image_aspheric_coefficients": list(state.image_aspheric_coefficients),
        "image_semi_aperture_mm": state.image_semi_aperture_mm,
        "image_gap_locked": state.image_gap_locked,
        "source_z_mm": state.source_z,
        "source_gap_locked": state.source_gap_locked,
        "rays_per_field": state.rays_per_field,
        "colour_rule": str(state.colour_rule),
        "colour_rule_automatic": state.colour_rule_automatic,
        "detector": _detector_to_dict(state.detector),
        "fields_fill_stop": state.fields_fill_stop,
        "stop_fill_fraction": state.stop_fill_fraction,
        "beam_profile": str(state.beam_profile),
        "gaussian_fill_factor": state.gaussian_fill_factor,
        "source_medium": state.source_medium,
        "evaluation_plane_separate": state.evaluation_plane_separate,
        "evaluation_z_mm": state.evaluation_z,
        "tolerances": tolerances_to_file(
            state.tolerances,
            [element.element_id for element in state.elements],
            has_return_pass=bool(state.return_passes),
        ),
        "tissue_phantom": phantom_to_file(state.tissue_phantom),
        "emitter": emitter_to_file(state),
        "source_medium_before_phantom": state.source_medium_before_phantom,
        "source_gap_tissue": state.source_gap_tissue,
        "light_guide": light_guide_to_dict(state.light_guide),
        "scan_pattern": str(state.scan_pattern),
        "fast_scanner": scanners.fast_scanner_index(state),  # ids are not saved
        "instruments": instruments_to_file(state),
        # Written only when there is one, so that an older RayCrafter opens every other design (and
        # refuses this one, as it would let the two passes of a lens drift apart).
        **({"return_passes": return_passes_to_file(state)} if state.return_passes else {}),
        # Likewise: an older RayCrafter would give shares of the light that are not this design's.
        **source_polarisation_to_file(state.source_polarisation),
        # Likewise written only when given, so that an older RayCrafter opens the others
        **({} if state.source_power_mw is None else {"source_power_mw": state.source_power_mw}),
        **(
            {}
            if state.ignore_field_curvature is None
            else {"ignore_field_curvature": state.ignore_field_curvature}
        ),
    }


def _detector_to_dict(detector: Detector | None) -> dict | None:
    """The detector as a dictionary ready for JSON; None if there is none."""
    if detector is None:
        return None
    return {
        "shape": str(detector.shape),
        **{key: getattr(detector, key) for key in DETECTOR_SIZE_KEYS},
        "acceptance_na": detector.acceptance_na,
        "acceptance_half_angle_deg": detector.acceptance_half_angle_deg,
        **({} if detector.part_number is None else {DETECTOR_PART_KEY: detector.part_number}),
        **({} if detector.housing is None else {DETECTOR_HOUSING_KEY: asdict(detector.housing)}),
        **({DETECTOR_NAME_KEY: detector.label} if detector.label else {}),
    }


def _source_to_dict(source: ImportedSource | None) -> dict | None:
    if source is None:
        return None
    data: dict = {
        "format": source.file_format,
        "file_name": source.file_name,
        "sha256": source.sha256,
        "imported_by": source.imported_by,
        "notes": list(source.notes),
        "imported_design": _design_to_dict(source.imported_design),
    }
    if source.configuration is not None:
        # Only when one was chosen, so that RayCrafter 0.1.7 opens ordinary imports (#524).
        data["configuration"] = source.configuration
    data["content_base64"] = source.content_base64  # last, as it is long
    return data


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
    _check_version(data)
    try:
        notes: list[str] = []
        check_keys(_with_added_keys(data, notes), TOP_LEVEL_KEYS, "the project")
        state = _design_from_dict(data, prefix="", notes=notes)
        state.imported_from = _source_from_dict(data["imported_from"])
        designs = _named_designs_from_list(data["named_designs"], notes)
        return Project(state, designs, notes)
    except ProjectFileError as error:
        written_by = data.get("written_by")
        if not isinstance(written_by, str) or written_by == raycrafter_version():
            raise
        # An unknown key, element type or value may be something a newer RayCrafter added.
        raise ProjectFileError(
            f"{error} The file was written by {written_by}; if that is newer than this "
            f"{raycrafter_version()}, update RayCrafter to open it."
        ) from error


def _named_designs_from_list(data: object, notes: list[str]) -> list[NamedDesign]:
    """The named designs, from the file's list of them; what was put right goes in ``notes``."""
    designs: list[NamedDesign] = []
    for index, entry in enumerate(read_list(data, "named_designs")):
        where = f"named design {index}"
        if not isinstance(entry, dict):
            raise ProjectFileError(f"{where} is not a JSON object.")
        check_keys(entry, NAMED_DESIGN_KEYS, where)
        name = read_text(entry["name"], f"{where} name")
        design_data = entry["design"]
        if not isinstance(design_data, dict):
            raise ProjectFileError(f"{where} design is not a JSON object.")
        check_keys(_with_added_keys(design_data, notes), DESIGN_KEYS, f"{where} design")
        state = _design_from_dict(design_data, prefix=f"named design {name!r}: ", notes=notes)
        try:
            add_design(designs, state, name, read_text(entry["note"], f"{where} note"))
        except ValueError as error:
            raise ProjectFileError(f"{where}: {error}.") from error
    return designs


def _design_from_dict(data: dict, prefix: str, notes: list[str] | None = None) -> OpticalState:
    """The design in ``data`` (whose keys are already checked); ``prefix`` locates errors.
    What is put right as it is read is said in ``notes``, if given."""
    elements = [
        element_from_dict(element_data, f"{prefix}element {index}")
        for index, element_data in enumerate(read_list(data["elements"], f"{prefix}elements"))
    ]
    front_positions = [element.z for element in elements]
    pairs = zip(front_positions, front_positions[1:])
    if any(back < front - Z_ORDER_TOLERANCE_MM for front, back in pairs):  # rounding aside
        raise ProjectFileError(f"The {prefix}elements must be listed in order along the axis.")
    assembly_names = _assembly_names_from_list(data["assemblies"], prefix)
    next_assembly_id = read_integer(data["next_assembly"], f"{prefix}next_assembly")
    if any(assembly_id >= next_assembly_id for assembly_id in assembly_names):
        raise ProjectFileError(f"{prefix}next_assembly must be above every assembly id.")
    _check_locks(elements, prefix)
    _check_assemblies(elements, assembly_names, prefix)
    source_z = read_number(data["source_z_mm"], f"{prefix}source_z_mm")

    fields = [
        field_from_dict(field_data, f"{prefix}field {index}")
        for index, field_data in enumerate(read_list(data["fields"], f"{prefix}fields"))
    ]
    if not fields:
        raise ProjectFileError(f"The {prefix}design has no fields; there must be at least one.")
    if len({type(light) for light in fields}) > 1:
        raise ProjectFileError(
            f"The {prefix}design mixes beams and object points; its fields must be of one kind."
        )
    selected_field = read_integer(data["selected_field"], f"{prefix}selected_field")
    if not 0 <= selected_field < len(fields):
        raise ProjectFileError(
            f"{prefix}selected_field is {selected_field}, but there are {len(fields)} field(s)."
        )

    rays_per_field = read_integer(data["rays_per_field"], f"{prefix}rays_per_field")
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
        image_z=read_number(data["image_z_mm"], f"{prefix}image_z_mm"),
        image_gap_locked=read_boolean(data["image_gap_locked"], f"{prefix}image_gap_locked"),
        source_z=source_z,
        source_gap_locked=read_boolean(data["source_gap_locked"], f"{prefix}source_gap_locked"),
        rays_per_field=rays_per_field,
    )
    colour_rule = read_text(data["colour_rule"], f"{prefix}colour_rule")
    if colour_rule not in available_rules(state):
        allowed = ", ".join(repr(str(rule)) for rule in available_rules(state))
        raise ProjectFileError(
            f"{prefix}colour_rule is {colour_rule!r}; for these fields it must be one of {allowed}."
        )
    state.colour_rule = ColourRule(colour_rule)
    state.colour_rule_automatic = read_boolean(
        data["colour_rule_automatic"], f"{prefix}colour_rule_automatic"
    )
    for key in ("image_tangential_radius_mm", "image_sagittal_radius_mm"):
        if data[key] is not None:
            try:
                setattr(state, key, checked_image_radius(read_number(data[key], f"{prefix}{key}")))
            except ValueError as error:
                raise ProjectFileError(f"{prefix}{key}: {error}.") from error
    _read_image_asphere(state, data, prefix)
    if data["image_semi_aperture_mm"] is not None:
        try:
            state.image_semi_aperture_mm = checked_image_semi_aperture(
                read_number(data["image_semi_aperture_mm"], f"{prefix}image_semi_aperture_mm")
            )
        except ValueError as error:
            raise ProjectFileError(f"{prefix}image_semi_aperture_mm: {error}.") from error
    state.detector = _detector_from_dict(data["detector"], f"{prefix}detector")
    state.fields_fill_stop = read_boolean(data["fields_fill_stop"], f"{prefix}fields_fill_stop")
    fraction = read_number(data["stop_fill_fraction"], f"{prefix}stop_fill_fraction")
    try:
        check_stop_fill_fraction(fraction)
    except ValueError as error:
        raise ProjectFileError(f"{prefix}stop_fill_fraction: {error}.") from error
    state.stop_fill_fraction = fraction
    profile = read_text(data["beam_profile"], f"{prefix}beam_profile")
    try:
        set_beam_profile(state, profile)
    except ValueError as error:
        raise ProjectFileError(f"{prefix}beam_profile: {error}.") from error
    fill_factor = read_number(data["gaussian_fill_factor"], f"{prefix}gaussian_fill_factor")
    try:
        set_fill_factor(state, fill_factor)
    except ValueError as error:
        raise ProjectFileError(f"{prefix}gaussian_fill_factor: {error}.") from error
    state.source_medium = read_medium(data["source_medium"], f"{prefix}source_medium")
    _read_evaluation_plane(state, data, prefix)
    try:
        state.tolerances = tolerances_from_file(
            data["tolerances"], [element.element_id for element in elements], f"{prefix}tolerances"
        )
    except ValueError as error:
        raise ProjectFileError(f"{error}.") from error
    for key, read in (("tissue_phantom", phantom_from_file), ("emitter", emitter_from_file)):
        try:
            setattr(state, key, read(data[key]))
        except ValueError as error:
            raise ProjectFileError(f"{prefix}{key}: {error}.") from error
    before = data["source_medium_before_phantom"]
    if before is not None:
        state.source_medium_before_phantom = read_medium(
            before, f"{prefix}source_medium_before_phantom"
        )
    tissue = data["source_gap_tissue"]
    if tissue is not None:
        state.source_gap_tissue = read_medium(tissue, f"{prefix}source_gap_tissue")
    read_light_guide(state, data["light_guide"], f"{prefix}light_guide")
    _read_scanners(state, data["scan_pattern"], data["fast_scanner"], prefix, notes)
    try:
        state.instruments = instruments_from_file(
            data["instruments"], state.assembly_names, notes, prefix
        )
    except ValueError as error:
        raise ProjectFileError(f"{prefix}instruments: {error}.") from error
    _drop_fold_mirror_stop(state, prefix, notes)
    _check_stop(state.elements, prefix)
    _check_back_aperture(state.elements, prefix)
    if put_source_in_front(state, state.source_z, mirrors_only=True) and notes is not None:
        notes.append(
            f"The {prefix}design had its source plane behind a mirror or scanner (#486): the "
            "gap from the source plane is no longer locked, and the plane is at the start of "
            "the axis."
        )
    problem = source_plane_problem(state)
    if problem is not None:
        raise ProjectFileError(f"{prefix}source_z_mm is {source_z} mm. {problem}.")
    for index, element in enumerate(state.elements):
        if isinstance(element, PlacedAperture) and element.is_open:
            problem = media.open_aperture_problem(state, index)
            if problem is not None:
                raise ProjectFileError(f"{prefix}element {index} is an open aperture. {problem}.")
        if isinstance(element, PlacedMirror) and element.is_curved:
            problem = media.mirror_problem(state, index)
            if problem is not None:
                raise ProjectFileError(f"{prefix}element {index} is a curved mirror. {problem}.")
    _join_fold_mirror_media(state, prefix, notes)
    state.source_polarisation = source_polarisation_from_file(
        data["source_polarisation"], f"{prefix}source_polarisation"
    )
    state.source_power_mw = source_power_from_file(
        data["source_power_mw"], f"{prefix}source_power_mw"
    )
    if data["ignore_field_curvature"] is not None:
        state.ignore_field_curvature = read_boolean(
            data["ignore_field_curvature"], f"{prefix}ignore_field_curvature"
        )
    try:
        left_out = read_return_passes(state, data["return_passes"])
    except ValueError as error:
        raise ProjectFileError(f"{prefix}return_passes: {error}.") from error
    if left_out is not None and notes is not None:
        notes.append(
            f"The {prefix}design's return pass was released, as {left_out}: what the light "
            "meets on the way back no longer follows the first pass."
        )
    try:
        media.check_numerical_apertures(state)
        # A black box with no data for a beam would stop every trace (#268).
        check_black_box_wavelengths(state.lenses, [light.wavelength_nm for light in fields])
        check_black_box_media(state)  # a box in an immersion medium stops every trace (#270)
    except ValueError as error:
        raise ProjectFileError(f"{prefix}{error}.") from error
    changed = settle_opened_phantom(state)
    if changed and notes is not None:
        notes.append(f"The {prefix}design has a tissue phantom, and {changed}.")
    return state


def _join_fold_mirror_media(state: OpticalState, prefix: str, notes: list[str] | None) -> None:
    """Earlier files could hold a flat mirror between two media (#432): the medium in front of
    it now fills the gap behind it too, with a note; an instrument's mirror is refused."""
    mismatched = [
        index
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedMirror) and media.mirror_problem(state, index) is not None
    ]
    if not mismatched:
        return
    media.join_gap_media(state)
    if problem := media.edge_mirror_problem(state):
        raise ProjectFileError(f"{prefix}{problem}.")
    if notes is None:
        return
    for index in mismatched:
        notes.append(
            f"{prefix}element {index} is a mirror that had two different media either side; a "
            "mirror reflects in one medium, so the medium in front of it is now behind it too."
        )


def _read_evaluation_plane(state: OpticalState, data: dict, prefix: str) -> None:
    """The evaluation plane (#245): whether it is separate, and the z the user gave it (any
    number: edits since may have moved it out of the way, ``evaluation_plane.evaluation_z``)."""
    separate = read_boolean(data["evaluation_plane_separate"], f"{prefix}evaluation_plane_separate")
    z_mm = data["evaluation_z_mm"]
    if z_mm is not None:
        state.evaluation_z = read_number(z_mm, f"{prefix}evaluation_z_mm")
    if separate and z_mm is None:
        raise ProjectFileError(
            f"{prefix}evaluation_plane_separate is true, but evaluation_z_mm is null."
        )
    state.evaluation_plane_separate = separate


def _read_image_asphere(state: OpticalState, data: dict, prefix: str) -> None:
    """Give the image surface, whose radii are read already, the file's conic constant and
    aspheric terms."""
    where = f"{prefix}image_aspheric_coefficients"
    coefficients = [
        read_number(each, where) for each in read_list(data["image_aspheric_coefficients"], where)
    ]
    conic = read_number(data["image_conic"], f"{prefix}image_conic")
    try:
        shape = checked_image_shape(
            state.image_tangential_radius_mm, state.image_sagittal_radius_mm, conic, coefficients
        )
    except ValueError as error:
        raise ProjectFileError(
            f"{prefix}image_conic and image_aspheric_coefficients: {error}."
        ) from error
    put_image_shape(state, shape)


def _detector_from_dict(data: object, where: str) -> Detector | None:
    """Rebuild the detector from ``_detector_to_dict`` output."""
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    seldom = {DETECTOR_PART_KEY: CUSTOM, DETECTOR_HOUSING_KEY: None, DETECTOR_NAME_KEY: ""}
    data = {**ADDED_DETECTOR_KEYS, **seldom, **data}
    check_keys(data, [*DETECTOR_KEYS, *seldom], where)
    label = read_text(data[DETECTOR_NAME_KEY], f"{where}: {DETECTOR_NAME_KEY}")
    plain_housing = data[DETECTOR_HOUSING_KEY]
    part_number = read_text(data[DETECTOR_PART_KEY], f"{where}: {DETECTOR_PART_KEY}")
    sizes: dict[str, Any] = {
        key: read_number(data[key], f"{where}: {key}") for key in DETECTOR_SIZE_KEYS
    }
    na = data["acceptance_na"]
    acceptance_na = None if na is None else read_number(na, f"{where}: acceptance_na")
    angle = data["acceptance_half_angle_deg"]
    half_angle = (
        None if angle is None else read_number(angle, f"{where}: acceptance_half_angle_deg")
    )
    state = OpticalState()
    try:
        set_detector(
            state,
            shape=read_text(data["shape"], f"{where}: shape"),
            acceptance_na=acceptance_na,
            acceptance_half_angle_deg=half_angle,
            **sizes,
        )
        housing = None if plain_housing is None else housing_from_plain(plain_housing)
        return set_detector(state, part_number=part_number, housing=housing, label=label)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _read_scanners(
    state: OpticalState, pattern: object, fast: object, prefix: str, notes: list[str] | None
) -> None:
    """Set the scan pattern and the fast scanner, and check that the fields are those the
    scanning mirrors make.

    Files from before #487 may have scanners with object points, a tissue phantom or a light
    guide, or with several wavelengths: they open with the light switched to beams of the
    first wavelength (``scanner_parts.switch_light_to_beams``), as the window would do before
    placing a scanner, and a note says so.
    """
    try:
        state.scan_pattern = ScanPattern(read_text(pattern, f"{prefix}scan_pattern"))
    except ValueError as error:
        raise ProjectFileError(f"{prefix}scan_pattern: {error}.") from error
    state.fast_scanner_id = _read_fast_scanner(state, fast, prefix)
    if not scanners.has_scanners(state):
        if any(light.scan_angles_deg for light in state.fields):
            raise ProjectFileError(f"The {prefix}fields have scan angles, but nothing scans.")
        return
    scanner_parts.resync_parts(state)
    several_wavelengths = len({light.wavelength_nm for light in state.fields}) > 1
    if not scanner_parts.light_is_beams(state) or several_wavelengths:
        scanner_parts.switch_light_to_beams(state)
        scanners.keep_first_wavelength(state)
        scanners.sync_fields(state)
        if notes is not None:
            notes.append(
                f"The {prefix}design has scanning mirrors, which now take laser beams of one "
                "wavelength only (#487): its light was made beams of the first wavelength."
            )
    try:
        scanners.check_design_may_scan(state)
    except ValueError as error:
        raise ProjectFileError(f"{prefix}elements: {error}.") from error
    if scanners.make_scan_fields(state) != state.fields:
        raise ProjectFileError(
            f"The {prefix}design has scanning mirrors, but its fields are not those they make."
        )


def _read_fast_scanner(state: OpticalState, value: object, prefix: str) -> str | None:
    """The element id of the scanning mirror at element index ``value`` (None: automatic)."""
    if value is None:
        return None
    index = int(read_number(value, f"{prefix}fast_scanner"))
    element = state.elements[index] if 0 <= index < len(state.elements) else None
    if not isinstance(element, PlacedMirror) or element.scan is None:
        raise ProjectFileError(f"{prefix}fast_scanner: element {index} is not a scanning mirror.")
    return element.element_id


def _drop_fold_mirror_stop(state: OpticalState, prefix: str, notes: list[str] | None) -> None:
    """Take the stop from a fold mirror, which cannot be it, and say so in ``notes``.

    Before #385, a curved mirror that was the stop and was made flat stayed the stop, and
    such a file was then refused. It opens now with the role dropped, and the fields no
    longer fill a stop (as ``stop.set_stop(state, None)``).
    """
    for element in state.elements:
        if isinstance(element, PlacedMirror) and element.is_stop and not element.is_curved:
            element.is_stop = False
            state.fields_fill_stop = False
            if notes is not None:
                notes.append(
                    f"The {prefix}design had the fold mirror {element.name} as its aperture "
                    "stop, which a flat mirror cannot be: it is no longer the stop."
                )


def _check_stop(elements: list[AnyElement], prefix: str) -> None:
    """At most one element is the stop, and an aperture that is has a set diameter.

    No mirror or obstruction is the back aperture (``back_aperture.back_aperture_problem``);
    a fold mirror has lost the stop already (``_drop_fold_mirror_stop``).
    """
    for element in elements:
        if isinstance(element, PlacedMirror) and element.is_back_aperture:
            if problem := back_aperture_problem(element):
                raise ProjectFileError(f"The {prefix}design's back aperture is refused. {problem}.")
        if isinstance(element, PlacedLens) and element.objective is not None and element.is_stop:
            raise ProjectFileError(
                f"The {prefix}design has a datasheet objective as its stop: its stop is its own "
                "back aperture."
            )
        if isinstance(element, PlacedObstruction) and (element.is_stop or element.is_back_aperture):
            raise ProjectFileError(
                f"The {prefix}design has an obstruction as its stop or back aperture."
            )
        if isinstance(element, PlacedCubeSection) and (element.is_stop or element.is_back_aperture):
            raise ProjectFileError(
                f"The {prefix}design has a cage cube as its stop or back aperture."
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
    for index, assembly_data in enumerate(read_list(data, f"{prefix}assemblies")):
        where = f"{prefix}assembly {index}"
        if not isinstance(assembly_data, dict):
            raise ProjectFileError(f"{where} is not a JSON object.")
        check_keys(assembly_data, ASSEMBLY_KEYS, where)
        assembly_id = read_integer(assembly_data["id"], f"{where} id")
        if assembly_id in names:
            raise ProjectFileError(f"Assembly id {assembly_id} is listed twice.")
        names[assembly_id] = read_text(assembly_data["name"], f"{where} name")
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


def _check_version(data: dict) -> None:
    """Refuse a file of any format version but this one, saying what to do."""
    version = data.get("format_version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ProjectFileError(f"The project's format_version ({version!r}) is not valid.")
    if version > FORMAT_VERSION:
        raise ProjectFileError(
            f"This project was written by a newer RayCrafter ({data.get('written_by')}, "
            f"format version {version}). Update RayCrafter to open it."
        )
    if version < FORMAT_VERSION:
        raise ProjectFileError(
            f"This project was made by an older RayCrafter ({data.get('written_by')}, format "
            f"version {version}); this version reads format {FORMAT_VERSION}. Open it and "
            "save it with RayCrafter 0.0.15 first."
        )


def _source_from_dict(data: object) -> ImportedSource | None:
    if data is None:
        return None
    where = "imported_from"
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    data = {**ADDED_SOURCE_KEYS, **data}
    check_keys(data, SOURCE_KEYS, where)
    design_data = data["imported_design"]
    if not isinstance(design_data, dict):
        raise ProjectFileError(f"{where} imported_design is not a JSON object.")
    check_keys(_with_added_keys(design_data), DESIGN_KEYS, f"{where} imported_design")
    source = ImportedSource(
        file_format=read_text(data["format"], f"{where} format"),
        file_name=read_text(data["file_name"], f"{where} file_name"),
        content_base64=read_text(data["content_base64"], f"{where} content_base64"),
        sha256=read_text(data["sha256"], f"{where} sha256"),
        imported_by=read_text(data["imported_by"], f"{where} imported_by"),
        imported_design=_design_from_dict(design_data, prefix="imported "),
        notes=tuple(
            read_text(note, f"{where} note") for note in read_list(data["notes"], f"{where} notes")
        ),
        configuration=(
            None
            if data["configuration"] is None
            else read_integer(data["configuration"], f"{where} configuration")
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


def _with_added_keys(design_data: dict, notes: list[str] | None = None) -> dict:
    """The design's data with each of ``ADDED_DESIGN_KEYS`` it lacks set to its value, and
    without its ``LEGACY_DESIGN_KEYS``; a scan mirror that was on is said in ``notes``."""
    for key, value in ADDED_DESIGN_KEYS.items():
        design_data.setdefault(key, value)
    for key in LEGACY_DESIGN_KEYS:
        legacy = design_data.pop(key, None)
        if notes is not None and isinstance(legacy, dict) and legacy.get("enabled") is True:
            notes.append(
                "The file had a scan mirror on the source plane, which RayCrafter no longer has "
                "(#482): its beams are kept as ordinary beams. A scanning mirror at the front of "
                "the bench does the same."
            )
    return design_data


def _refuse_constant(name: str) -> float:
    raise ProjectFileError(f"The file contains {name}, which is not allowed in a project.")
