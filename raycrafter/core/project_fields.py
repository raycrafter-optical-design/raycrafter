"""The fields (beams and object points) and the light guide of a project file, as JSON.

The file keys of each kind of field are named here. Split from
``raycrafter.core.project_file`` (#389).
"""

from __future__ import annotations

from dataclasses import replace

from raycrafter.core.light_guide import check_settings as check_light_guide
from raycrafter.core.light_guide import fields_match_guide
from raycrafter.core.polarisation import make_source
from raycrafter.core.project_values import (
    ProjectFileError,
    check_keys,
    read_boolean,
    read_list,
    read_number,
    read_optional_text,
    read_text,
)
from raycrafter.core.source_power import check_power
from raycrafter.core.state import (
    AnyField,
    BeamField,
    BeamProfile,
    GuideRays,
    LightBeforeGuide,
    LightGuide,
    ObjectPoint,
    OpticalState,
    PolarisationKind,
    SourcePolarisation,
    VignettingFactors,
)

LIGHT_GUIDE_KEYS = ["diameter_mm", "numerical_aperture", "light_before", "rays"]
# Light guide keys added without a new format version (#341): key -> its value in a file that
# lacks it. Never change a value here.
ADDED_LIGHT_GUIDE_KEYS: dict[str, object] = {"rays": "points"}
LIGHT_BEFORE_KEYS = [
    "fields",
    "selected_field_index",
    "beam_profile",
    "source_z_mm",
    "source_gap_locked",
    "fields_fill_stop",
]
# Keys of ``light_before`` that older files have and that mean nothing now: the source-plane scan
# mirror they said was on is gone (#482); a file's design simply has no such mirror.
LEGACY_LIGHT_BEFORE_KEYS = ["scan_mirror_enabled"]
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


def light_guide_to_dict(guide: LightGuide | None) -> dict | None:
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
            "fields": [field_to_dict(light) for light in before.fields],
            "selected_field_index": before.selected_field_index,
            "beam_profile": str(before.beam_profile),
            "source_z_mm": before.source_z,
            "source_gap_locked": before.source_gap_locked,
            "fields_fill_stop": before.fields_fill_stop,
        },
    }


def read_light_guide(state: OpticalState, data: object, where: str) -> None:
    """Set the design's light guide from the file's ``light_guide``: its points must be the
    fields."""
    if data is None:
        return
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    data = {**ADDED_LIGHT_GUIDE_KEYS, **data}
    check_keys(data, LIGHT_GUIDE_KEYS, where)
    if data["rays"] not in [str(each) for each in GuideRays]:
        raise ProjectFileError(f"{where}: rays must be one of {', '.join(map(str, GuideRays))}.")
    values = {key: read_number(data[key], f"{where}: {key}") for key in LIGHT_GUIDE_KEYS[:2]}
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
    data = {key: value for key, value in data.items() if key not in LEGACY_LIGHT_BEFORE_KEYS}
    check_keys(data, LIGHT_BEFORE_KEYS, where)
    fields_data = data["fields"]
    if not isinstance(fields_data, list) or not fields_data:
        raise ProjectFileError(f"{where}: fields is not a list of fields.")
    fields = tuple(
        field_from_dict(each, f"{where} field {index}") for index, each in enumerate(fields_data)
    )
    if len({type(light) for light in fields}) != 1:
        raise ProjectFileError(f"{where}: its fields are not all of one kind.")
    selected = data["selected_field_index"]
    if not isinstance(selected, int) or not 0 <= selected < len(fields):
        raise ProjectFileError(f"{where}: selected_field_index is not one of its fields.")
    try:
        profile = BeamProfile(read_text(data["beam_profile"], f"{where} beam_profile"))
    except ValueError as error:
        raise ProjectFileError(f"{where}: beam_profile {data['beam_profile']!r}.") from error
    return LightBeforeGuide(
        fields=fields,
        selected_field_index=selected,
        beam_profile=profile,
        source_z=read_number(data["source_z_mm"], f"{where} source_z_mm"),
        source_gap_locked=read_boolean(data["source_gap_locked"], f"{where} source_gap_locked"),
        fields_fill_stop=read_boolean(data["fields_fill_stop"], f"{where} fields_fill_stop"),
    )


def field_to_dict(light: AnyField) -> dict:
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


def field_from_dict(data: object, where: str) -> AnyField:
    """One field from the file."""
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    data = {**ADDED_FIELD_KEYS, **data}
    kind = data.get("kind")
    if kind not in FIELD_KEYS:
        raise ProjectFileError(
            f"{where} has kind {kind!r}; it must be one of {', '.join(map(repr, FIELD_KEYS))}."
        )
    check_keys(data, FIELD_KEYS[kind], where)
    scan_angles = tuple(
        read_number(angle, f"{where} scan_angles_deg")
        for angle in read_list(data["scan_angles_deg"], f"{where} scan_angles_deg")
    )
    if kind == "object_point":
        return replace(_object_point_from_dict(data, where), scan_angles_deg=scan_angles)
    diameter_mm = read_number(data["diameter_mm"], f"{where} diameter_mm")
    wavelength_nm = read_number(data["wavelength_nm"], f"{where} wavelength_nm")
    if diameter_mm <= 0 or wavelength_nm <= 0:
        raise ProjectFileError(f"{where} needs a positive diameter and wavelength.")
    return BeamField(
        diameter_mm=diameter_mm,
        angle_deg=read_number(data["angle_deg"], f"{where} angle_deg"),
        vergence_dioptres=read_number(data["vergence_dioptres"], f"{where} vergence_dioptres"),
        offset_mm=read_number(data["offset_mm"], f"{where} offset_mm"),
        wavelength_nm=wavelength_nm,
        colour=read_optional_text(data["colour"], f"{where} colour"),
        round_across_beam=read_boolean(data["round_across_beam"], f"{where} round_across_beam"),
        angle_x_deg=read_number(data["angle_x_deg"], f"{where} angle_x_deg"),
        offset_x_mm=read_number(data["offset_x_mm"], f"{where} offset_x_mm"),
        vignetting=_vignetting_from_dict(data["vignetting"], f"{where} vignetting"),
        pivot_z_mm=(
            None
            if data["pivot_z_mm"] is None
            else read_number(data["pivot_z_mm"], f"{where} pivot_z_mm")
        ),
        scan_angles_deg=scan_angles,
    )


def _vignetting_from_dict(data: object, where: str) -> VignettingFactors:
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    check_keys(data, VIGNETTING_KEYS, where)
    return VignettingFactors(
        **{key: read_number(data[key], f"{where} {key}") for key in VIGNETTING_KEYS}
    )


def _object_point_from_dict(data: dict, where: str) -> ObjectPoint:
    numerical_aperture = read_number(data["numerical_aperture"], f"{where} numerical_aperture")
    wavelength_nm = read_number(data["wavelength_nm"], f"{where} wavelength_nm")
    # It must also be less than the index of the medium it is in, checked with the design.
    if not 0 < numerical_aperture or wavelength_nm <= 0:
        raise ProjectFileError(f"{where} needs a positive numerical aperture and wavelength.")
    return ObjectPoint(
        height_x_mm=read_number(data["height_x_mm"], f"{where} height_x_mm"),
        height_y_mm=read_number(data["height_y_mm"], f"{where} height_y_mm"),
        numerical_aperture=numerical_aperture,
        wavelength_nm=wavelength_nm,
        colour=read_optional_text(data["colour"], f"{where} colour"),
    )


# ------------------------------------------------------------------- the polarisation of the light


def source_polarisation_to_file(source: SourcePolarisation) -> dict:
    """The light's polarisation (#592) as a key of the design; nothing for unpolarised light, so
    that an older RayCrafter opens the file."""
    if source.kind == PolarisationKind.UNPOLARISED:
        return {}
    return {"source_polarisation": {"kind": str(source.kind), "angle_deg": source.angle_deg}}


def source_polarisation_from_file(data: object, where: str) -> SourcePolarisation:
    """The light's polarisation from ``source_polarisation_to_file``'s value; None is unpolarised.

    Raises
    ------
    ProjectFileError
        If it is not one RayCrafter knows.
    """
    if data is None:
        return SourcePolarisation()
    if not isinstance(data, dict):
        raise ProjectFileError(f"{where} is not a JSON object.")
    check_keys(data, ["kind", "angle_deg"], where)
    kind = read_text(data["kind"], f"{where} kind")
    angle_deg = read_number(data["angle_deg"], f"{where} angle_deg")
    try:
        return make_source(kind, angle_deg if kind == PolarisationKind.LINEAR else None)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def source_power_from_file(data: object, where: str) -> float | None:
    """The power of each beam in mW (#592); None if the file gives none.

    Raises
    ------
    ProjectFileError
        If it is not a positive number.
    """
    if data is None:
        return None
    try:
        return check_power(read_number(data, where))
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error
