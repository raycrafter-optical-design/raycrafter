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
from dataclasses import dataclass, field, replace
from pathlib import Path

from raycrafter.core import cylinders, fold_mirrors, media, obstructions, scanners, windows
from raycrafter.core.aberrated_lens import check_aberrations
from raycrafter.core.apertures import make_aperture
from raycrafter.core.beam_profile import set_beam_profile, set_fill_factor
from raycrafter.core.black_box import check_black_box_media, check_black_box_wavelengths
from raycrafter.core.detector import set_detector
from raycrafter.core.field_colours import available_rules
from raycrafter.core.fields import check_rays_per_field
from raycrafter.core.image_surface import checked_image_radius, checked_image_semi_aperture
from raycrafter.core.instruments import instruments_from_file, instruments_to_file
from raycrafter.core.light_guide import check_settings as check_light_guide
from raycrafter.core.light_guide import fields_match_guide
from raycrafter.core.materials import check_medium
from raycrafter.core.named_designs import NamedDesign, add_design
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.optic_builder import is_diverging
from raycrafter.core.phantom_settings import (
    emitter_from_file,
    emitter_to_file,
    phantom_from_file,
    phantom_to_file,
)
from raycrafter.core.placement import make_lens, make_objective, source_plane_problem
from raycrafter.core.prescription import (
    LensSurface,
    unsupported_asphere_reason,
)
from raycrafter.core.scan_mirror import check_settings, fields_match_mirror
from raycrafter.core.state import (
    AnyElement,
    AnyField,
    BeamField,
    BeamProfile,
    ColourRule,
    Detector,
    GuideRays,
    ImportedSource,
    LensAberrations,
    LightBeforeGuide,
    LightGuide,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
    ScanMirror,
    ScanPattern,
    VignettingFactors,
    raycrafter_version,
)
from raycrafter.core.stop import check_stop_fill_fraction
from raycrafter.core.tolerance_set import tolerances_from_file, tolerances_to_file
from raycrafter.lenscatalog import whitebox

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
    "scan_mirror",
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
    "instruments",
]
# Design keys added without a new format version (#341): key -> its value in a file that lacks
# it. Never change a value here, even if the default for new designs changes.
ADDED_DESIGN_KEYS: dict[str, object] = {
    "scan_pattern": "lines_and_outline",
    "instruments": [],  # live instruments (#377): none
}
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
GLASS_LENS_KEYS = ["flipped", "surfaces", "rotation_deg", "rectangle_mm"]
# Glass lens keys added without a new format version (#365, cylinders; as
# ``ADDED_DESIGN_KEYS``): key -> its value in a file that lacks it, a round lens as made. Never
# change a value here. "rectangle_mm" is [width, height] or null.
ADDED_GLASS_LENS_KEYS: dict[str, object] = {"rotation_deg": 0.0, "rectangle_mm": None}
PARAXIAL_LENS_KEYS = ["focal_length_mm"]
# A paraxial lens with aberrations (#323) also has "aberrations", an object with these keys.
ABERRATION_KEYS = ["full_field_deg", "w040_um", "w131_um", "w222_um", "w220_um", "w311_um"]
# A datasheet objective (#355): the element's "objective" holds these keys (the datasheet's
# values; null where it states none), and its field limit is null or an object with a "type"
# and the keys of that type. A new type of element, so no added-keys entry: an older RayCrafter
# refuses it by its type.
OBJECTIVE_KEYS = ["type", "front_z_mm", "objective"]
OBJECTIVE_VALUE_KEYS = [
    "focal_length_mm",
    "numerical_aperture",
    "object_index",
    "working_distance_mm",
    "pupil_diameter_mm",
    "pupil_distance_mm",
    "field_limit",
]
FIELD_LIMIT_KEYS = {
    "FrontAperture": ["type", "diameter_mm", "distance_mm"],
    "FieldFalloff": ["type", "heights_mm", "shares"],
}
APERTURE_KEYS = ["type", "front_z_mm", "diameter_mm"]
# An obstruction (#374). A new type of element, so no added-keys entry: an older RayCrafter
# refuses it by its type.
OBSTRUCTION_KEYS = [
    "type",
    "front_z_mm",
    "shape",
    "diameter_mm",
    "width_mm",
    "height_mm",
    "centre_x_mm",
    "centre_y_mm",
    "vane_count",
    "vane_width_mm",
    "vane_angle_deg",
]
WINDOW_KEYS = ["type", "front_z_mm", "diameter_mm", "thickness_mm", "material", "coating"]
BLACK_BOX_KEYS = ["type", "front_z_mm", "part_number", "flipped"]
FOLD_MIRROR_KEYS = [
    "type",
    "front_z_mm",
    "incidence_deg",
    "turn_deg",
    "shape",
    "diameter_mm",
    "width_mm",
    "length_mm",
    "radius_mm",
    "conic",
    "scan",
    "offset_mm",
    "off_axis_deg",
    "collimates",
]
# A scanning mirror's "scan" (#375): null for a mirror that stands still, else these keys.
MIRROR_SCAN_KEYS = ["max_angle_deg", "angle_count", "pivot_depth_mm"]
# Mirror keys added without a new format version (#373, a curved mirror: as
# ``ADDED_DESIGN_KEYS``): key -> its value in a file that lacks it, a flat mirror. Never change a
# value here. A curved mirror is still of type "fold_mirror", with ``radius_mm`` set (+ concave,
# ``PlacedMirror``).
ADDED_FOLD_MIRROR_KEYS: dict[str, object] = {
    "radius_mm": None,
    "conic": 0.0,
    "scan": None,
    "offset_mm": 0.0,  # a face off centre (#369)
    "off_axis_deg": 0.0,  # an off-axis parabola (#376)
    "collimates": False,  # (#376)
}
DETECTOR_SIZE_KEYS = ["diameter_mm", "width_mm", "height_mm"]
DETECTOR_KEYS = ["shape", *DETECTOR_SIZE_KEYS, "acceptance_na", "acceptance_half_angle_deg"]
# Detector keys added without a new format version (#341, as ``ADDED_DESIGN_KEYS``): key -> its
# value in a file that lacks it. Never change a value here.
ADDED_DETECTOR_KEYS: dict[str, object] = {"acceptance_half_angle_deg": None}
MIRROR_SIZE_KEYS = [
    "minor_diameter_mm",
    "thickness_mm",
    "max_scan_angle_deg",
    "laser_diameter_mm",
]
MIRROR_KEYS = ["enabled", *MIRROR_SIZE_KEYS, "angle_count", "underfilled"]
LIGHT_GUIDE_KEYS = ["diameter_mm", "numerical_aperture", "light_before", "rays"]
# Light guide keys added without a new format version (#341): key -> its value in a file that
# lacks it. Never change a value here.
ADDED_LIGHT_GUIDE_KEYS: dict[str, object] = {"rays": "points"}
LIGHT_BEFORE_KEYS = [
    "fields",
    "selected_field_index",
    "beam_profile",
    "scan_mirror_enabled",
    "source_z_mm",
    "source_gap_locked",
    "fields_fill_stop",
]
# What an element is for in its design (the stop, the back aperture): kept in a user part too,
# which hands it on only to a design that has none (``placement.insert_elements``, #308)
ROLE_KEYS = ["is_stop", "is_back_aperture"]
BENCH_KEYS = ["assembly", "locked_to_next", *ROLE_KEYS]
ASSEMBLY_KEYS = ["id", "name"]
SURFACE_KEYS = [
    "radius_mm",
    "thickness_after_mm",
    "material_after",
    "conic",
    "aspheric_coefficients",  # a_1, a_2, ... of the sag's a_i h^(2i), with h and sag in mm
    "semi_aperture_mm",
    "is_own_stop",
    "cylinder",
]
# Surface keys added without a new format version (#365; as ``ADDED_DESIGN_KEYS``): key -> its
# value in a file that lacks it, a surface of revolution. Never change a value here.
ADDED_SURFACE_KEYS: dict[str, object] = {"cylinder": False}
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
        "round_across_beam",
        "angle_x_deg",
        "offset_x_mm",
        "vignetting",
        "pivot_z_mm",
        "scan_angles_deg",
    ],
    "object_point": [
        "kind",
        "height_x_mm",
        "height_y_mm",
        "numerical_aperture",
        "wavelength_nm",
        "colour",
        "scan_angles_deg",
    ],
}
# Field keys added without a new format version (as ``ADDED_DESIGN_KEYS``). A field's
# "scan_angles_deg" (#375) lists the optical angle of each scanning mirror, in the order the
# light meets them (empty without one). Never change a value here.
ADDED_FIELD_KEYS: dict[str, object] = {"scan_angles_deg": []}
VIGNETTING_KEYS = ["decenter_x", "decenter_y", "compress_x", "compress_y", "angle_deg"]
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
        "fields": [_field_to_dict(beam) for beam in state.fields],
        "selected_field": state.selected_field_index,
        "image_z_mm": state.image_z,
        # allow_nan=False makes json refuse inf: flat is written as null.
        "image_tangential_radius_mm": _radius_or_null(state.image_tangential_radius_mm),
        "image_sagittal_radius_mm": _radius_or_null(state.image_sagittal_radius_mm),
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
        "scan_mirror": {key: getattr(state.scan_mirror, key) for key in MIRROR_KEYS},
        "beam_profile": str(state.beam_profile),
        "gaussian_fill_factor": state.gaussian_fill_factor,
        "source_medium": state.source_medium,
        "evaluation_plane_separate": state.evaluation_plane_separate,
        "evaluation_z_mm": state.evaluation_z,
        "tolerances": tolerances_to_file(
            state.tolerances, [element.element_id for element in state.elements]
        ),
        "tissue_phantom": phantom_to_file(state.tissue_phantom),
        "emitter": emitter_to_file(state.emitter),
        "source_medium_before_phantom": state.source_medium_before_phantom,
        "source_gap_tissue": state.source_gap_tissue,
        "light_guide": _light_guide_to_dict(state.light_guide),
        "scan_pattern": str(state.scan_pattern),
        "instruments": instruments_to_file(state),
    }


def _light_guide_to_dict(guide: LightGuide | None) -> dict | None:
    """The light guide as the file has it (null for none)."""
    if guide is None:
        return None
    before = guide.light_before
    return {
        "diameter_mm": guide.diameter_mm,
        "numerical_aperture": guide.numerical_aperture,
        "rays": str(guide.rays),
        "light_before": None
        if before is None
        else {
            "fields": [_field_to_dict(light) for light in before.fields],
            "selected_field_index": before.selected_field_index,
            "beam_profile": str(before.beam_profile),
            "scan_mirror_enabled": before.scan_mirror_enabled,
            "source_z_mm": before.source_z,
            "source_gap_locked": before.source_gap_locked,
            "fields_fill_stop": before.fields_fill_stop,
        },
    }


def _read_light_guide(state: OpticalState, data: object, where: str) -> None:
    """Set the design's light guide from the file's ``light_guide``: its points must be the
    fields."""
    if data is None:
        return
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    data = {**ADDED_LIGHT_GUIDE_KEYS, **data}
    _check_keys(data, LIGHT_GUIDE_KEYS, where)
    if data["rays"] not in [str(each) for each in GuideRays]:
        raise ProjectFileError(f"{where}: rays must be one of {', '.join(map(str, GuideRays))}.")
    values = {key: _number(data[key], f"{where}: {key}") for key in LIGHT_GUIDE_KEYS[:2]}
    try:
        check_light_guide(**values)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error
    before = _read_light_before(data["light_before"], f"{where} light_before")
    state.light_guide = LightGuide(**values, light_before=before, rays=GuideRays(data["rays"]))
    if not fields_match_guide(state):
        raise ProjectFileError(f"{where} is set, but the fields are not the points it makes.")


def _read_light_before(data: object, where: str) -> LightBeforeGuide | None:
    """The user's light a guide stands in for, from the file (None for null)."""
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    _check_keys(data, LIGHT_BEFORE_KEYS, where)
    fields_data = data["fields"]
    if not isinstance(fields_data, list) or not fields_data:
        raise ProjectFileError(f"{where}: fields is not a list of fields.")
    fields = tuple(
        _field_from_dict(each, f"{where} field {index}") for index, each in enumerate(fields_data)
    )
    if len({type(light) for light in fields}) != 1:
        raise ProjectFileError(f"{where}: its fields are not all of one kind.")
    selected = data["selected_field_index"]
    if not isinstance(selected, int) or not 0 <= selected < len(fields):
        raise ProjectFileError(f"{where}: selected_field_index is not one of its fields.")
    try:
        profile = BeamProfile(_text(data["beam_profile"], f"{where} beam_profile"))
    except ValueError as error:
        raise ProjectFileError(f"{where}: beam_profile {data['beam_profile']!r}.") from error
    return LightBeforeGuide(
        fields=fields,
        selected_field_index=selected,
        beam_profile=profile,
        scan_mirror_enabled=_boolean(data["scan_mirror_enabled"], f"{where} scan_mirror_enabled"),
        source_z=_number(data["source_z_mm"], f"{where} source_z_mm"),
        source_gap_locked=_boolean(data["source_gap_locked"], f"{where} source_gap_locked"),
        fields_fill_stop=_boolean(data["fields_fill_stop"], f"{where} fields_fill_stop"),
    )


def _detector_to_dict(detector: Detector | None) -> dict | None:
    """The detector as a dictionary ready for JSON; None if there is none."""
    if detector is None:
        return None
    return {
        "shape": str(detector.shape),
        **{key: getattr(detector, key) for key in DETECTOR_SIZE_KEYS},
        "acceptance_na": detector.acceptance_na,
        "acceptance_half_angle_deg": detector.acceptance_half_angle_deg,
    }


def element_to_dict(element: AnyElement, on_bench: bool = True) -> dict:
    """One lens, aperture, obstruction or mirror as a dictionary ready for JSON.

    With ``on_bench`` False, for an element of a user part, the keys that join it to its
    neighbours (its assembly and lock) are left out; its role (``ROLE_KEYS``) is kept.
    """
    if isinstance(element, PlacedAperture):
        data: dict = {
            "type": "aperture",
            "front_z_mm": element.z,
            "diameter_mm": element.diameter_mm,  # null while open
        }
    elif isinstance(element, PlacedObstruction):
        data = {
            "type": "obstruction",
            "front_z_mm": element.z,
            "shape": str(element.shape),
            "diameter_mm": element.diameter_mm,
            "width_mm": element.width_mm,
            "height_mm": element.height_mm,
            "centre_x_mm": element.centre_x_mm,
            "centre_y_mm": element.centre_y_mm,
            "vane_count": element.vane_count,
            "vane_width_mm": element.vane_width_mm,
            "vane_angle_deg": element.vane_angle_deg,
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
            "radius_mm": element.radius_mm,  # null for a flat mirror
            "conic": element.conic,
            "offset_mm": element.offset_mm,
            "off_axis_deg": element.off_axis_deg,
            "collimates": element.collimates,
            "scan": (
                None
                if element.scan is None
                else {key: getattr(element.scan, key) for key in MIRROR_SCAN_KEYS}
            ),
        }
    elif element.objective is not None:
        data = {
            "type": "objective",
            "front_z_mm": element.z,
            "objective": element.objective.to_dict(),
        }
    elif element.black_box is not None:
        # A black box is the packaged surrogate of that part number (``lenscatalog.whitebox``)
        data = {
            "type": "black_box",
            "front_z_mm": element.z,
            "part_number": element.black_box,
            "flipped": element.flipped,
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
    # What fills the gap behind it; kept in a user part too, for its inner gaps.
    data["medium_after"] = element.medium_after
    data["label"] = element.label  # the user's name for it, kept in a user part too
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
    lens_type = "lens" if lens.paraxial_focal_length_mm is None else "paraxial"
    if lens.aberrations is not None:
        lens_type = "aberrated_paraxial"
    data: dict = {"type": lens_type, "part": part, "front_z_mm": lens.z}
    if lens.paraxial_focal_length_mm is not None:
        data["focal_length_mm"] = lens.paraxial_focal_length_mm
        if lens.aberrations is not None:
            data["aberrations"] = {
                "full_field_deg": lens.aberrations.full_field_deg,
                "w040_um": lens.aberrations.w040_um,
                "w131_um": lens.aberrations.w131_um,
                "w222_um": lens.aberrations.w222_um,
                "w220_um": lens.aberrations.w220_um,
                "w311_um": lens.aberrations.w311_um,
            }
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
            "cylinder": surface.is_cylinder,
        }
        for surface in lens.surfaces
    ]
    data["rotation_deg"] = lens.rotation_deg
    data["rectangle_mm"] = None if lens.rectangle_mm is None else list(lens.rectangle_mm)
    return data


def _field_to_dict(light: AnyField) -> dict:
    """One field as the file has it."""
    scan_angles = list(light.scan_angles_deg)
    if isinstance(light, ObjectPoint):
        return {
            "kind": "object_point",
            "height_x_mm": light.height_x_mm,
            "height_y_mm": light.height_y_mm,
            "numerical_aperture": light.numerical_aperture,
            "wavelength_nm": light.wavelength_nm,
            "colour": light.colour,
            "scan_angles_deg": scan_angles,
        }
    return {
        "kind": "beam",
        "diameter_mm": light.diameter_mm,
        "angle_deg": light.angle_deg,
        "vergence_dioptres": light.vergence_dioptres,
        "offset_mm": light.offset_mm,
        "wavelength_nm": light.wavelength_nm,
        "colour": light.colour,
        "round_across_beam": light.round_across_beam,
        "angle_x_deg": light.angle_x_deg,
        "offset_x_mm": light.offset_x_mm,
        "vignetting": {key: getattr(light.vignetting, key) for key in VIGNETTING_KEYS},
        "pivot_z_mm": light.pivot_z_mm,
        "scan_angles_deg": scan_angles,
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
    _check_version(data)
    try:
        _check_keys(_with_added_keys(data), TOP_LEVEL_KEYS, "the project")
        state = _design_from_dict(data, prefix="")
        state.imported_from = _source_from_dict(data["imported_from"])
        return Project(state, _named_designs_from_list(data["named_designs"]))
    except ProjectFileError as error:
        written_by = data.get("written_by")
        if not isinstance(written_by, str) or written_by == raycrafter_version():
            raise
        # An unknown key, element type or value may be something a newer RayCrafter added.
        raise ProjectFileError(
            f"{error} The file was written by {written_by}; if that is newer than this "
            f"{raycrafter_version()}, update RayCrafter to open it."
        ) from error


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
        _check_keys(_with_added_keys(design_data), DESIGN_KEYS, f"{where} design")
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
    state.colour_rule_automatic = _boolean(
        data["colour_rule_automatic"], f"{prefix}colour_rule_automatic"
    )
    for key in ("image_tangential_radius_mm", "image_sagittal_radius_mm"):
        if data[key] is not None:
            try:
                setattr(state, key, checked_image_radius(_number(data[key], f"{prefix}{key}")))
            except ValueError as error:
                raise ProjectFileError(f"{prefix}{key}: {error}.") from error
    if data["image_semi_aperture_mm"] is not None:
        try:
            state.image_semi_aperture_mm = checked_image_semi_aperture(
                _number(data["image_semi_aperture_mm"], f"{prefix}image_semi_aperture_mm")
            )
        except ValueError as error:
            raise ProjectFileError(f"{prefix}image_semi_aperture_mm: {error}.") from error
    state.detector = _detector_from_dict(data["detector"], f"{prefix}detector")
    state.fields_fill_stop = _boolean(data["fields_fill_stop"], f"{prefix}fields_fill_stop")
    fraction = _number(data["stop_fill_fraction"], f"{prefix}stop_fill_fraction")
    try:
        check_stop_fill_fraction(fraction)
    except ValueError as error:
        raise ProjectFileError(f"{prefix}stop_fill_fraction: {error}.") from error
    state.stop_fill_fraction = fraction
    _read_scan_mirror(state, data["scan_mirror"], f"{prefix}scan_mirror")
    profile = _text(data["beam_profile"], f"{prefix}beam_profile")
    try:
        set_beam_profile(state, profile)
    except ValueError as error:
        raise ProjectFileError(f"{prefix}beam_profile: {error}.") from error
    fill_factor = _number(data["gaussian_fill_factor"], f"{prefix}gaussian_fill_factor")
    try:
        set_fill_factor(state, fill_factor)
    except ValueError as error:
        raise ProjectFileError(f"{prefix}gaussian_fill_factor: {error}.") from error
    state.source_medium = _medium(data["source_medium"], f"{prefix}source_medium")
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
        state.source_medium_before_phantom = _medium(
            before, f"{prefix}source_medium_before_phantom"
        )
    tissue = data["source_gap_tissue"]
    if tissue is not None:
        state.source_gap_tissue = _medium(tissue, f"{prefix}source_gap_tissue")
    _read_light_guide(state, data["light_guide"], f"{prefix}light_guide")
    _read_scanners(state, data["scan_pattern"], prefix)
    try:
        state.instruments = instruments_from_file(data["instruments"], state.assembly_names)
    except ValueError as error:
        raise ProjectFileError(f"{prefix}instruments: {error}.") from error
    _check_stop(state.elements, prefix)
    _check_back_aperture(state.elements, prefix)
    problem = source_plane_problem(state)
    if problem is not None:
        raise ProjectFileError(f"{prefix}source_z_mm is {source_z} mm. {problem}.")
    for index, element in enumerate(state.elements):
        if isinstance(element, PlacedAperture) and element.diameter_mm is None:
            problem = media.open_aperture_problem(state, index)
            if problem is not None:
                raise ProjectFileError(f"{prefix}element {index} is an open aperture. {problem}.")
    try:
        media.check_numerical_apertures(state)
        # A black box with no data for a beam would stop every trace (#268).
        check_black_box_wavelengths(state.lenses, [light.wavelength_nm for light in fields])
        check_black_box_media(state)  # a box in an immersion medium stops every trace (#270)
    except ValueError as error:
        raise ProjectFileError(f"{prefix}{error}.") from error
    return state


def _read_evaluation_plane(state: OpticalState, data: dict, prefix: str) -> None:
    """The evaluation plane (#245): whether it is separate, and the z the user gave it (any
    number: edits since may have moved it out of the way, ``evaluation_plane.evaluation_z``)."""
    separate = _boolean(data["evaluation_plane_separate"], f"{prefix}evaluation_plane_separate")
    z_mm = data["evaluation_z_mm"]
    if z_mm is not None:
        state.evaluation_z = _number(z_mm, f"{prefix}evaluation_z_mm")
    if separate and z_mm is None:
        raise ProjectFileError(
            f"{prefix}evaluation_plane_separate is true, but evaluation_z_mm is null."
        )
    state.evaluation_plane_separate = separate


def _detector_from_dict(data: object, where: str) -> Detector | None:
    """Rebuild the detector from ``_detector_to_dict`` output."""
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    data = {**ADDED_DETECTOR_KEYS, **data}
    _check_keys(data, DETECTOR_KEYS, where)
    sizes = {key: _number(data[key], f"{where}: {key}") for key in DETECTOR_SIZE_KEYS}
    na = data["acceptance_na"]
    acceptance_na = None if na is None else _number(na, f"{where}: acceptance_na")
    angle = data["acceptance_half_angle_deg"]
    half_angle = None if angle is None else _number(angle, f"{where}: acceptance_half_angle_deg")
    state = OpticalState()
    try:
        return set_detector(
            state,
            shape=_text(data["shape"], f"{where}: shape"),
            acceptance_na=acceptance_na,
            acceptance_half_angle_deg=half_angle,
            **sizes,
        )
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
    underfilled = _boolean(data["underfilled"], f"{where}: underfilled")
    state.scan_mirror = ScanMirror(
        enabled=enabled, angle_count=angle_count, underfilled=underfilled, **sizes
    )
    if enabled and (state.fields_fill_stop or not fields_match_mirror(state)):
        raise ProjectFileError(f"{where} is enabled, but the fields are not the beams it makes.")


def _read_scanners(state: OpticalState, pattern: object, prefix: str) -> None:
    """Set the scan pattern, and check that the fields are those the scanning mirrors make."""
    try:
        state.scan_pattern = ScanPattern(_text(pattern, f"{prefix}scan_pattern"))
    except ValueError as error:
        raise ProjectFileError(f"{prefix}scan_pattern: {error}.") from error
    if not scanners.has_scanners(state):
        if any(light.scan_angles_deg for light in state.fields):
            raise ProjectFileError(f"The {prefix}fields have scan angles, but nothing scans.")
        return
    try:
        scanners.check_design_may_scan(state)
    except ValueError as error:
        raise ProjectFileError(f"{prefix}elements: {error}.") from error
    if scanners.make_scan_fields(state) != state.fields:
        raise ProjectFileError(
            f"The {prefix}design has scanning mirrors, but its fields are not those they make."
        )


def _check_stop(elements: list[AnyElement], prefix: str) -> None:
    """At most one element is the stop, and an aperture that is has a set diameter.

    A mirror is never the back aperture, and only a curved one may be the stop.
    """
    for element in elements:
        if isinstance(element, PlacedMirror) and (
            element.is_back_aperture or (element.is_stop and not element.is_curved)
        ):
            raise ProjectFileError(
                f"The {prefix}design has a fold mirror as its stop or a mirror as its back aperture."
            )
        if isinstance(element, PlacedLens) and element.objective is not None and element.is_stop:
            raise ProjectFileError(
                f"The {prefix}design has a datasheet objective as its stop: its stop is its own "
                "back aperture."
            )
        if isinstance(element, PlacedObstruction) and (element.is_stop or element.is_back_aperture):
            raise ProjectFileError(
                f"The {prefix}design has an obstruction as its stop or back aperture."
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
        "aberrated_paraxial": COMMON_LENS_KEYS + PARAXIAL_LENS_KEYS + ["aberrations"],
        "aperture": APERTURE_KEYS,
        "obstruction": OBSTRUCTION_KEYS,
        "fold_mirror": FOLD_MIRROR_KEYS,
        "window": WINDOW_KEYS,
        "black_box": BLACK_BOX_KEYS,
        "objective": OBJECTIVE_KEYS,
    }
    if element_type not in keys_of_type:
        expected = ", ".join(f'"{name}"' for name in keys_of_type)
        raise ProjectFileError(f"{where} has type {element_type!r}; expected one of {expected}.")
    expected_keys = keys_of_type[element_type] + ["medium_after", "label"]
    if element_type == "fold_mirror":
        data = {**ADDED_FOLD_MIRROR_KEYS, **data}
    elif element_type == "lens":
        data = {**ADDED_GLASS_LENS_KEYS, **data}
    _check_keys(data, expected_keys + (BENCH_KEYS if on_bench else ROLE_KEYS), where)
    element: AnyElement
    if element_type == "aperture":
        element = _aperture_from_dict(data, where)
    elif element_type == "obstruction":
        element = _obstruction_from_dict(data, where)
    elif element_type == "fold_mirror":
        element = _fold_mirror_from_dict(data, where)
    elif element_type == "window":
        element = _window_from_dict(data, where)
    elif element_type == "black_box":
        element = _black_box_from_dict(data, where)
    elif element_type == "objective":
        element = _objective_from_dict(data, where)
    else:
        element = _lens_from_dict(data, where)
    element.medium_after = _medium(data["medium_after"], f"{where} medium_after")
    element.label = _text(data["label"], f"{where} label").strip()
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


def _obstruction_from_dict(data: dict, where: str) -> PlacedObstruction:
    numbers = {
        key: _number(data[key], f"{where} {key}")
        for key in OBSTRUCTION_KEYS
        if key not in ("type", "front_z_mm", "shape", "vane_count")
    }
    try:
        return obstructions.make_obstruction(
            _number(data["front_z_mm"], f"{where} front_z_mm"),
            shape=_text(data["shape"], f"{where} shape"),
            vane_count=_integer(data["vane_count"], f"{where} vane_count"),
            **numbers,
        )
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


def _black_box_from_dict(data: dict, where: str) -> PlacedLens:
    part_number = _text(data["part_number"], f"{where} part_number")
    entry = whitebox.load_lenses().get(part_number)
    if entry is None:
        known = ", ".join(sorted(whitebox.load_lenses()))
        raise ProjectFileError(
            f"{where} is the black box {part_number!r}, which this RayCrafter does not have "
            f"(it has {known})."
        )
    box = make_lens(entry, _number(data["front_z_mm"], f"{where} front_z_mm"))
    box.flipped = _boolean(data["flipped"], f"{where} flipped")
    return box


def _objective_from_dict(data: dict, where: str) -> PlacedLens:
    """A datasheet objective (#355); its values are checked as ``AplanaticObjective`` does."""
    values = data["objective"]
    if not isinstance(values, dict):
        raise ProjectFileError(f"The objective of {where} is not a JSON object.")
    _check_keys(values, OBJECTIVE_VALUE_KEYS, f"the objective of {where}")
    numbers = {
        key: None if values[key] is None else _number(values[key], f"{where} {key}")
        for key in OBJECTIVE_VALUE_KEYS[:-1]
    }
    limit = values["field_limit"]
    if limit is not None:
        if not isinstance(limit, dict) or limit.get("type") not in FIELD_LIMIT_KEYS:
            raise ProjectFileError(f"The field limit of {where} is not one this RayCrafter has.")
        _check_keys(limit, FIELD_LIMIT_KEYS[limit["type"]], f"the field limit of {where}")
        limit = {
            key: _number_list(value, f"{where} {key}") if isinstance(value, list) else value
            for key, value in limit.items()
        }
    try:
        objective = AplanaticObjective.from_dict({**numbers, "field_limit": limit})
        return make_objective(objective, _number(data["front_z_mm"], f"{where} front_z_mm"))
    except (ValueError, TypeError) as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _number_list(value: list, where: str) -> list[float]:
    return [_number(item, where) for item in value]


def _fold_mirror_from_dict(data: dict, where: str) -> PlacedMirror:
    numbers = {
        key: _number(data[key], f"{where} {key}")
        for key in (
            "incidence_deg",
            "turn_deg",
            "conic",
            "offset_mm",
            "off_axis_deg",
            *fold_mirrors.SIZE_NAMES,
        )
    }
    collimates = data["collimates"]
    if not isinstance(collimates, bool):
        raise ProjectFileError(f"{where} collimates: {collimates!r} is not true or false.")
    radius = data["radius_mm"]
    radius_mm = None if radius is None else _number(radius, f"{where} radius_mm")
    scan_data = data["scan"]
    try:
        scan = None
        if scan_data is not None:
            if not isinstance(scan_data, dict):
                raise ValueError("its scan is not a JSON object")
            _check_keys(scan_data, MIRROR_SCAN_KEYS, f"{where} scan")
            scan = scanners.make_scan(
                {key: _number(scan_data[key], f"{where} scan {key}") for key in MIRROR_SCAN_KEYS}
            )
        return fold_mirrors.make_mirror(
            _number(data["front_z_mm"], f"{where} front_z_mm"),
            shape=_text(data["shape"], f"{where} shape"),
            radius_mm=radius_mm,
            scan=scan,
            collimates=collimates,
            **numbers,
        )
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _lens_from_dict(data: dict, where: str) -> PlacedLens:
    """A glass or paraxial lens (with aberrations or not) whose keys are already checked."""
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
    if lens_type in ("paraxial", "aberrated_paraxial"):
        focal_length_mm = _number(data["focal_length_mm"], f"{where} focal_length_mm")
        if focal_length_mm == 0:
            raise ProjectFileError(f"{where} is a paraxial lens with zero focal length.")
        lens.paraxial_focal_length_mm = focal_length_mm
        if lens_type == "aberrated_paraxial":
            lens.aberrations = _aberrations_from_dict(data["aberrations"], where)
    else:
        surfaces = [
            _surface_from_dict(surface, f"{where} surface {number}")
            for number, surface in enumerate(_list(data["surfaces"], f"{where} surfaces"))
        ]
        lens.flipped = _boolean(data["flipped"], f"{where} flipped")
        lens.surfaces = surfaces
        if len(lens.surfaces) < 2:
            raise ProjectFileError(f"{where} has {len(lens.surfaces)} surface(s); a lens needs 2.")
        lens.rotation_deg, lens.rectangle_mm = _lens_shape_from_dict(data, where)
    # Not stored, as it follows from the prescription.
    lens.is_negative = is_diverging(lens)
    return lens


def _lens_shape_from_dict(data: dict, where: str) -> tuple[float, tuple[float, float] | None]:
    """A glass lens's turn about the axis and its rectangle, if it has one (#365)."""
    rotation_deg = _number(data["rotation_deg"], f"{where} rotation_deg")
    rectangle = data["rectangle_mm"]
    sizes = None
    if rectangle is not None:
        sizes = [_number(size, f"{where} rectangle_mm") for size in _list(rectangle, where)]
        if len(sizes) != 2:
            raise ProjectFileError(f"{where}: its rectangle_mm must be [width, height].")
    try:
        rotation_deg = cylinders.checked_rotation_deg(rotation_deg)
        if sizes is not None:
            cylinders.check_rectangle(*sizes)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error
    return rotation_deg, None if sizes is None else (sizes[0], sizes[1])


def _aberrations_from_dict(data: object, where: str) -> LensAberrations:
    """The aberrations of a paraxial lens with aberrations (#323)."""
    if not isinstance(data, dict):
        raise ProjectFileError(f"The aberrations of {where} are not a JSON object.")
    _check_keys(data, ABERRATION_KEYS, f"the aberrations of {where}")
    aberrations = LensAberrations(
        **{key: _number(data[key], f"{where} {key}") for key in ABERRATION_KEYS}
    )
    try:
        check_aberrations(aberrations)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error
    return aberrations


def _surface_from_dict(data: object, where: str) -> LensSurface:
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    data = {**ADDED_SURFACE_KEYS, **data}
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
        is_cylinder=_boolean(data["cylinder"], f"{where} cylinder"),
    )


def _field_from_dict(data: object, where: str) -> AnyField:
    """One field from the file."""
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    data = {**ADDED_FIELD_KEYS, **data}
    kind = data.get("kind")
    if kind not in FIELD_KEYS:
        raise ProjectFileError(
            f"{where} has kind {kind!r}; it must be one of {', '.join(map(repr, FIELD_KEYS))}."
        )
    _check_keys(data, FIELD_KEYS[kind], where)
    scan_angles = tuple(
        _number(angle, f"{where} scan_angles_deg")
        for angle in _list(data["scan_angles_deg"], f"{where} scan_angles_deg")
    )
    if kind == "object_point":
        return replace(_object_point_from_dict(data, where), scan_angles_deg=scan_angles)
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
        round_across_beam=_boolean(data["round_across_beam"], f"{where} round_across_beam"),
        angle_x_deg=_number(data["angle_x_deg"], f"{where} angle_x_deg"),
        offset_x_mm=_number(data["offset_x_mm"], f"{where} offset_x_mm"),
        vignetting=_vignetting_from_dict(data["vignetting"], f"{where} vignetting"),
        pivot_z_mm=(
            None
            if data["pivot_z_mm"] is None
            else _number(data["pivot_z_mm"], f"{where} pivot_z_mm")
        ),
        scan_angles_deg=scan_angles,
    )


def _vignetting_from_dict(data: object, where: str) -> VignettingFactors:
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    _check_keys(data, VIGNETTING_KEYS, where)
    return VignettingFactors(
        **{key: _number(data[key], f"{where} {key}") for key in VIGNETTING_KEYS}
    )


def _object_point_from_dict(data: dict, where: str) -> ObjectPoint:
    numerical_aperture = _number(data["numerical_aperture"], f"{where} numerical_aperture")
    wavelength_nm = _number(data["wavelength_nm"], f"{where} wavelength_nm")
    # It must also be less than the index of the medium it is in, checked with the design.
    if not 0 < numerical_aperture or wavelength_nm <= 0:
        raise ProjectFileError(f"{where} needs a positive numerical aperture and wavelength.")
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
    _check_keys(_with_added_keys(design_data), DESIGN_KEYS, f"{where} imported_design")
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


def _with_added_keys(design_data: dict) -> dict:
    """The design's data with each of ``ADDED_DESIGN_KEYS`` it lacks set to its value."""
    for key, value in ADDED_DESIGN_KEYS.items():
        design_data.setdefault(key, value)
    return design_data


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


def _medium(value: object, where: str) -> str:
    """A medium's name, one RayCrafter offers (``materials.check_medium``)."""
    name = _text(value, where)
    try:
        check_medium(name)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error
    return name


def _list(value: object, where: str) -> list:
    if not isinstance(value, list):
        raise ProjectFileError(f"{where} should be a list, not {value!r}.")
    return value


def _refuse_constant(name: str) -> float:
    raise ProjectFileError(f"The file contains {name}, which is not allowed in a project.")
