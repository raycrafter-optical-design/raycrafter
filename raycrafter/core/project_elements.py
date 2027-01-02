"""The lenses, mirrors, apertures and other elements of a project file, as JSON.

``element_to_dict`` and ``element_from_dict`` are also what user parts
(``raycrafter.core.user_parts``) use. The file keys of each element type are named here. Split
from ``raycrafter.core.project_file`` (#389).
"""

from __future__ import annotations

import math
from dataclasses import asdict, replace

from raycrafter.core import (
    beam_splitter_cube,
    cage_cubes,
    cylinders,
    fold_mirrors,
    lens_coating,
    obstructions,
    plate_tilt,
    polarisation_plates,
    scanners,
    windows,
)
from raycrafter.core.aberrated_lens import check_aberrations
from raycrafter.core.apertures import make_aperture
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.optic_builder import is_diverging
from raycrafter.core.placement import make_lens, make_objective
from raycrafter.core.polarisation_parts import cube_of, part_of, plate_of
from raycrafter.core.prescription import (
    LensSurface,
    unsupported_asphere_reason,
)
from raycrafter.core.project_values import (
    ProjectFileError,
    check_keys,
    read_boolean,
    read_integer,
    read_list,
    read_medium,
    read_number,
    read_optional_text,
    read_text,
)
from raycrafter.core.state import (
    AnyElement,
    LensAberrations,
    LensCoating,
    MirrorScan,
    OapPart,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
    ScannerPart,
)
from raycrafter.lenscatalog import mirrors, whitebox
from raycrafter.lenscatalog import scanners as scanner_catalogue
from raycrafter.lenscatalog.polarisation_parts import find_polarisation_part

PART_KEYS = ["vendor", "part_number", "mount_type", "clear_diameter_mm"]
# The key of a glass lens's part written only where its glass is larger than what lets light
# through (#145): Edmund's lenses, and a few molded aspheres. A file without it holds lenses of one
# size, as all did before, and RayCrafter 0.1.7, which refuses a key it does not know, opens it.
# 0.1.8 opens both: it keeps the key and writes it back, but does not use it.
OUTSIDE_SIZE_KEY = "outside_diameter_mm"
# An element has "type" and "front_z_mm", plus the keys of its type; a lens also has its
# "part". On the bench it has the keys that join it to its neighbours, which an element in a
# user part does not.
COMMON_LENS_KEYS = ["type", "part", "front_z_mm"]
GLASS_LENS_KEYS = [
    "flipped",
    "surfaces",
    "rotation_deg",
    "rectangle_mm",
    "tilt_x_deg",
    "tilt_y_deg",
    "coating",
]
# Of the coating the user gave a lens (#316); the lens's "coating" is null if they gave none.
LENS_COATING_KEYS = ["kind", "design_wavelength_nm", "reflectance_percent"]


# Glass lens keys added without a new format version (#365, cylinders; #425, tilted plates; #316,
# coatings; as ``ADDED_DESIGN_KEYS``): key -> its value in a file that lacks it, a round lens as made. Never
# change a value here. "rectangle_mm" is [width, height] or null.
ADDED_GLASS_LENS_KEYS: dict[str, object] = {
    "rotation_deg": 0.0,
    "rectangle_mm": None,
    "tilt_x_deg": 0.0,
    "tilt_y_deg": 0.0,
    "coating": None,
}
PARAXIAL_LENS_KEYS = ["focal_length_mm"]
# Written, as true, only for an ideal lens that obeys the sine condition (#593): a RayCrafter before
# it opens every other design, and refuses this one, whose light it would trace wrongly.
SINE_CONDITION_KEY = "sine_condition"
# Beside it, as true, only for one that does so for light from either side (#605).
BOTH_WAYS_KEY = "both_ways"


# A paraxial lens with aberrations (#323) also has "aberrations", an object with these keys.
ABERRATION_KEYS = ["full_field_deg", "w040_um", "w131_um", "w222_um", "w220_um", "w311_um"]
# A datasheet objective (#355): the element's "objective" holds these keys (the datasheet's
# values; null where it states none), and its field limit is null or an object with a "type"
# and the keys of that type. A new type of element, so no added-keys entry: an older RayCrafter
# refuses it by its type.
OBJECTIVE_KEYS = ["type", "front_z_mm", "objective"]
# Written, as true, only for one turned round, whose light goes to the sample (#648): a RayCrafter
# before it opens every other design, and refuses this one, whose light it would trace wrongly.
OBJECTIVE_FLIPPED_KEY = "flipped"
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
    "Automatic": ["type"],
    "FrontAperture": ["type", "diameter_mm", "distance_mm"],
    "FieldFalloff": ["type", "heights_mm", "shares"],
}
APERTURE_KEYS = ["type", "front_z_mm", "diameter_mm", "rectangle_mm"]
# Aperture keys added without a new format version (#23): as ``ADDED_GLASS_LENS_KEYS``. The
# rectangle is [width, height]; it is written only for a rectangular aperture or window.
ADDED_APERTURE_KEYS: dict[str, object] = {"rectangle_mm": None}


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
# A cage cube's section (#450): which stretch of which of the part's channels it is.
CUBE_SECTION_KEYS = [
    "type",
    "front_z_mm",
    "part_number",
    "entry_face",
    "roll",
    "holder",
    "turned",
    "from_mm",
    "to_mm",
]
WINDOW_KEYS = [
    "type",
    "front_z_mm",
    "diameter_mm",
    "thickness_mm",
    "material",
    "coating",
    "tilt_x_deg",
    "tilt_y_deg",
    "rectangle_mm",
]
BEAM_SPLITTER_CUBE_KEYS = [
    "type",
    "front_z_mm",
    "size_mm",
    "material",
    "coating",
    "turn_deg",
    "turns",
    "turns_back",
    "kind",
    "turned_share",
    "p_transmitted",
    "s_turned",
]
# How a cube shares the light: in a file from before it was kept, half and half (no release wrote one).
ADDED_BEAM_SPLITTER_CUBE_KEYS: dict[str, object] = {
    "kind": "split",
    "turned_share": 0.5,
    "p_transmitted": 0.95,
    "s_turned": 0.995,
}
# A catalogue part is made again from its number (#592, ``raycrafter.core.polarisation_parts``).
CUBE_PART_KEYS = ["type", "front_z_mm", "part_number", "turn_deg", "turns", "turns_back"]
PLATE_PART_KEYS = ["type", "front_z_mm", "part_number", "axis_deg"]
# A wave plate or polariser (#592, ``raycrafter.core.polarisation_plates``).
POLARISATION_PLATE_KEYS = [
    "type",
    "front_z_mm",
    "kind",
    "axis_deg",
    "design_wavelength_nm",
    "extinction_ratio",
    "diameter_mm",
    "thickness_mm",
    "material",
    "coating",
]
# Window keys added without a new format version (#425, #23): as ``ADDED_GLASS_LENS_KEYS``. A
# rectangular window's "diameter_mm" is null.
ADDED_WINDOW_KEYS: dict[str, object] = {
    "tilt_x_deg": 0.0,
    "tilt_y_deg": 0.0,
    "rectangle_mm": None,
}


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
    "outline_mm",
    "oap_part",
    "tilt_deg",
]
# A scanning mirror's "scan" (#375): null for a mirror that stands still, else these keys.
MIRROR_SCAN_KEYS = ["max_angle_deg", "angle_count", "pivot_depth_mm", "part"]
# A scan's keys added without a new format version (#451, as ``ADDED_DESIGN_KEYS``): key -> its
# value in a file that lacks it. A null part is a plain scanning mirror (``MirrorScan.part``).
ADDED_MIRROR_SCAN_KEYS: dict[str, object] = {"part": None}
SCANNER_PART_KEYS = ["maker", "part_number", "mirror_index"]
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
    "outline_mm": None,  # the corners of a polygon face: null, or a list of [u, v] (#451)
    "oap_part": None,  # the catalogue mirror: null, or {vendor, part_number} (#481, #534)
    "tilt_deg": 0.0,  # of a flat mirror at incidence 0 (#588); written only when it has one
}
OAP_PART_KEYS = ["vendor", "part_number"]
# What an element is for in its design (the stop, the back aperture): kept in a user part too,
# which hands it on only to a design that has none (``placement.insert_elements``, #308)
ROLE_KEYS = ["is_stop", "is_back_aperture"]
BENCH_KEYS = ["assembly", "locked_to_next", *ROLE_KEYS]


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


def element_to_dict(element: AnyElement, on_bench: bool = True) -> dict:
    """One lens, aperture, obstruction, mirror or cage cube section as a dictionary ready for JSON.

    With ``on_bench`` False, for an element of a user part, the keys that join it to its
    neighbours (its assembly and lock) are left out; its role (``ROLE_KEYS``) is kept.
    """
    if isinstance(element, PlacedAperture):
        data: dict = {
            "type": "aperture",
            "front_z_mm": element.z,
            "diameter_mm": element.diameter_mm,  # null while open, and for a rectangle
            **_rectangle_if_set(element),
        }
    elif isinstance(element, PlacedCubeSection):
        data = {
            "type": "cube_section",
            "front_z_mm": element.z,
            "part_number": element.part_number,
            "entry_face": element.entry_face,
            "roll": element.roll,
            "holder": element.holder,
            "turned": element.turned,
            "from_mm": element.from_mm,
            "to_mm": element.to_mm,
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
            "outline_mm": (
                None if element.outline_mm is None else [list(pair) for pair in element.outline_mm]
            ),
            "scan": None if element.scan is None else _scan_to_dict(element.scan),
            "oap_part": (
                None
                if element.oap_part is None
                else {key: getattr(element.oap_part, key) for key in OAP_PART_KEYS}
            ),
            **({"tilt_deg": element.tilt_deg} if element.is_tilted else {}),
        }
    elif element.objective is not None:
        data = {
            "type": "objective",
            "front_z_mm": element.z,
            "objective": element.objective.to_dict(),
            **({OBJECTIVE_FLIPPED_KEY: True} if element.flipped else {}),
        }
    elif element.black_box is not None:
        # A black box is the packaged surrogate of that part number (``lenscatalog.whitebox``)
        data = {
            "type": "black_box",
            "front_z_mm": element.z,
            "part_number": element.black_box,
            "flipped": element.flipped,
        }
    elif element.cube is not None and part_of(element) is not None:
        data = {
            "type": "beam_splitter_cube_part",
            "front_z_mm": element.z,
            "part_number": element.part_number,
            "turn_deg": element.cube.turn_deg,
            "turns": element.cube.turns,
            "turns_back": element.cube.turns_back,
        }
    elif element.polarisation is not None and part_of(element) is not None:
        data = {
            "type": "polarisation_plate_part",
            "front_z_mm": element.z,
            "part_number": element.part_number,
            "axis_deg": element.polarisation.axis_deg,
        }
    elif element.cube is not None and element.window is not None:
        # Made again from these (``beam_splitter_cube``), as a window is from its spec
        data = {
            "type": "beam_splitter_cube",
            "front_z_mm": element.z,
            "size_mm": element.thickness,
            "material": element.window.material,
            "coating": element.window.coating,
            "turn_deg": element.cube.turn_deg,
            "turns": element.cube.turns,
            "turns_back": element.cube.turns_back,
            "kind": str(element.cube.kind),
            "turned_share": element.cube.turned_share,
            "p_transmitted": element.cube.p_transmitted,
            "s_turned": element.cube.s_turned,
        }
    elif element.polarisation is not None:
        settings = polarisation_plates.plate_settings(element)
        data = {
            "type": "polarisation_plate",
            "front_z_mm": element.z,
            **settings,
            "kind": str(settings["kind"]),
        }
    elif element.window is not None:
        # A window is made from its spec (``windows``), so its surfaces are not stored.
        data = {
            "type": "window",
            "front_z_mm": element.z,
            "diameter_mm": None if element.rectangle_mm else 2.0 * element.semi_aperture,
            "thickness_mm": element.window.thickness_mm,
            "material": element.window.material,
            "coating": element.window.coating,
            "tilt_x_deg": element.tilt_x_deg,
            "tilt_y_deg": element.tilt_y_deg,
            **_rectangle_if_set(element),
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
    part: dict[str, object] = {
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
        if lens.sine_condition:
            data[SINE_CONDITION_KEY] = True
            if lens.both_ways:
                data[BOTH_WAYS_KEY] = True
        return data
    if lens.outside_diameter_mm is not None:
        part[OUTSIDE_SIZE_KEY] = lens.outside_diameter_mm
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
    data["tilt_x_deg"] = lens.tilt_x_deg
    data["tilt_y_deg"] = lens.tilt_y_deg
    data["coating"] = None if lens.coating is None else asdict(lens.coating)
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
        "aberrated_paraxial": COMMON_LENS_KEYS + PARAXIAL_LENS_KEYS + ["aberrations"],
        "aperture": APERTURE_KEYS,
        "obstruction": OBSTRUCTION_KEYS,
        "cube_section": CUBE_SECTION_KEYS,
        "fold_mirror": FOLD_MIRROR_KEYS,
        "window": WINDOW_KEYS,
        "beam_splitter_cube": BEAM_SPLITTER_CUBE_KEYS,
        "polarisation_plate": POLARISATION_PLATE_KEYS,
        "beam_splitter_cube_part": CUBE_PART_KEYS,
        "polarisation_plate_part": PLATE_PART_KEYS,
        "black_box": BLACK_BOX_KEYS,
        "objective": OBJECTIVE_KEYS,
    }
    if not isinstance(element_type, str) or element_type not in keys_of_type:
        expected = ", ".join(f'"{name}"' for name in keys_of_type)
        raise ProjectFileError(f"{where} has type {element_type!r}; expected one of {expected}.")
    expected_keys = keys_of_type[element_type] + ["medium_after", "label"]
    if element_type == "fold_mirror":
        data = {**ADDED_FOLD_MIRROR_KEYS, **data}
    elif element_type == "lens":
        data = {**ADDED_GLASS_LENS_KEYS, **data}
    elif element_type == "paraxial" and SINE_CONDITION_KEY in data:
        expected_keys = [*expected_keys, SINE_CONDITION_KEY]
        if BOTH_WAYS_KEY in data:
            expected_keys.append(BOTH_WAYS_KEY)
    elif element_type == "objective" and OBJECTIVE_FLIPPED_KEY in data:
        expected_keys = [*expected_keys, OBJECTIVE_FLIPPED_KEY]
    elif element_type == "window":
        data = {**ADDED_WINDOW_KEYS, **data}
    elif element_type == "beam_splitter_cube":
        data = {**ADDED_BEAM_SPLITTER_CUBE_KEYS, **data}
    elif element_type == "aperture":
        data = {**ADDED_APERTURE_KEYS, **data}
    check_keys(data, expected_keys + (BENCH_KEYS if on_bench else ROLE_KEYS), where)
    element: AnyElement
    if element_type == "aperture":
        element = _aperture_from_dict(data, where)
    elif element_type == "obstruction":
        element = _obstruction_from_dict(data, where)
    elif element_type == "cube_section":
        element = _cube_section_from_dict(data, where)
    elif element_type == "fold_mirror":
        element = _fold_mirror_from_dict(data, where)
    elif element_type == "window":
        element = _window_from_dict(data, where)
    elif element_type == "beam_splitter_cube":
        element = _beam_splitter_cube_from_dict(data, where)
    elif element_type == "polarisation_plate":
        element = _polarisation_plate_from_dict(data, where)
    elif element_type in ("beam_splitter_cube_part", "polarisation_plate_part"):
        element = _polarisation_part_from_dict(data, where)
    elif element_type == "black_box":
        element = _black_box_from_dict(data, where)
    elif element_type == "objective":
        element = _objective_from_dict(data, where)
    else:
        element = _lens_from_dict(data, where)
    element.medium_after = read_medium(data["medium_after"], f"{where} medium_after")
    element.label = read_text(data["label"], f"{where} label").strip()
    if on_bench:
        assembly = data["assembly"]
        element.assembly_id = (
            None if assembly is None else read_integer(assembly, f"{where} assembly")
        )
        element.locked_to_next = read_boolean(data["locked_to_next"], f"{where} locked_to_next")
    element.is_stop = read_boolean(data["is_stop"], f"{where} is_stop")
    if element.is_stop and isinstance(element, PlacedAperture) and element.rectangle_mm is not None:
        raise ProjectFileError(f"{where} is a rectangular aperture and the stop; a stop is round.")
    element.is_back_aperture = read_boolean(data["is_back_aperture"], f"{where} is_back_aperture")
    return element


def _scan_to_dict(scan: MirrorScan) -> dict:
    """A scanning mirror's ``scan`` as a dictionary ready for JSON."""
    data = {key: getattr(scan, key) for key in MIRROR_SCAN_KEYS if key != "part"}
    data["part"] = (
        None if scan.part is None else {key: getattr(scan.part, key) for key in SCANNER_PART_KEYS}
    )
    return data


def _scan_from_dict(scan_data: object, where: str) -> MirrorScan:
    """The ``MirrorScan`` of a file's ``scan`` object; ValueError or ProjectFileError says
    what is wrong with it."""
    if not isinstance(scan_data, dict):
        raise ValueError("its scan is not a JSON object")
    scan_data = {**ADDED_MIRROR_SCAN_KEYS, **scan_data}
    check_keys(scan_data, MIRROR_SCAN_KEYS, f"{where} scan")
    numbers = ("max_angle_deg", "angle_count", "pivot_depth_mm")
    part = None
    if scan_data["part"] is not None:
        part_data = scan_data["part"]
        if not isinstance(part_data, dict):
            raise ValueError("its scan part is not a JSON object")
        check_keys(part_data, SCANNER_PART_KEYS, f"{where} scan part")
        part = ScannerPart(
            read_text(part_data["maker"], f"{where} scan part maker"),
            read_text(part_data["part_number"], f"{where} scan part part_number"),
            int(read_number(part_data["mirror_index"], f"{where} scan part mirror_index")),
        )
        try:
            entry = scanner_catalogue.find_scanner(part.part_number)
        except KeyError as error:
            raise ValueError(f"the scanner {part.part_number!r} is not in the catalogue") from error
        if not 0 <= part.mirror_index < len(entry.mirrors):
            raise ValueError(f"the {part.part_number} has no mirror {part.mirror_index}")
    scan = scanners.make_scan(
        {key: read_number(scan_data[key], f"{where} scan {key}") for key in numbers},
        replace(scanners.DEFAULT_SCAN, part=part),
    )
    return scan


def _aperture_from_dict(data: dict, where: str) -> PlacedAperture:
    diameter = data["diameter_mm"]
    diameter_mm = None if diameter is None else read_number(diameter, f"{where} diameter_mm")
    rectangle_mm = _rectangle_from_dict(data, where)
    front_z_mm = read_number(data["front_z_mm"], f"{where} front_z_mm")
    try:
        return make_aperture(front_z_mm, diameter_mm, rectangle_mm)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _obstruction_from_dict(data: dict, where: str) -> PlacedObstruction:
    numbers = {
        key: read_number(data[key], f"{where} {key}")
        for key in OBSTRUCTION_KEYS
        if key not in ("type", "front_z_mm", "shape", "vane_count")
    }
    try:
        return obstructions.make_obstruction(
            read_number(data["front_z_mm"], f"{where} front_z_mm"),
            shape=read_text(data["shape"], f"{where} shape"),
            vane_count=read_integer(data["vane_count"], f"{where} vane_count"),
            **numbers,
        )
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _cube_section_from_dict(data: dict, where: str) -> PlacedCubeSection:
    """A cage cube's section, checked against its packaged part: a file may only name a part
    and channel this RayCrafter has. Whether the section is the one its cube's inputs build is
    checked with the cube (``instruments.instruments_from_file``)."""
    section = PlacedCubeSection(
        z=read_number(data["front_z_mm"], f"{where} front_z_mm"),
        part_number=read_text(data["part_number"], f"{where} part_number"),
        entry_face=read_text(data["entry_face"], f"{where} entry_face"),
        roll=read_integer(data["roll"], f"{where} roll"),
        holder=read_text(data["holder"], f"{where} holder"),
        turned=read_boolean(data["turned"], f"{where} turned"),
        from_mm=read_number(data["from_mm"], f"{where} from_mm"),
        to_mm=read_number(data["to_mm"], f"{where} to_mm"),
    )
    problem = cage_cubes.section_problem(section)
    if problem:
        raise ProjectFileError(f"{where}: {problem}.")
    return section


def _window_from_dict(data: dict, where: str) -> PlacedLens:
    width_mm, height_mm = _rectangle_from_dict(data, where) or (None, None)
    diameter_mm = None
    if width_mm is None or data["diameter_mm"] is not None:
        diameter_mm = read_number(data["diameter_mm"], f"{where} diameter_mm")
    try:
        window = windows.make_window(
            diameter_mm=diameter_mm,
            width_mm=width_mm,
            height_mm=height_mm,
            thickness_mm=read_number(data["thickness_mm"], f"{where} thickness_mm"),
            material=read_text(data["material"], f"{where} material"),
            coating=read_text(data["coating"], f"{where} coating"),
            z=read_number(data["front_z_mm"], f"{where} front_z_mm"),
        )
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error
    window.tilt_x_deg, window.tilt_y_deg = _plate_tilt_from_dict(window, data, where)
    return window


def _beam_splitter_cube_from_dict(data: dict, where: str) -> PlacedLens:
    turn_deg = read_number(data["turn_deg"], f"{where} turn_deg")
    try:
        return beam_splitter_cube.make_cube(
            size_mm=read_number(data["size_mm"], f"{where} size_mm"),
            material=read_text(data["material"], f"{where} material"),
            coating=read_text(data["coating"], f"{where} coating"),
            turns=read_boolean(data["turns"], f"{where} turns"),
            turns_back=read_boolean(data["turns_back"], f"{where} turns_back"),
            z=read_number(data["front_z_mm"], f"{where} front_z_mm"),
            turn_deg=turn_deg,
            kind=read_text(data["kind"], f"{where} kind"),
            turned_share=read_number(data["turned_share"], f"{where} turned_share"),
            p_transmitted=read_number(data["p_transmitted"], f"{where} p_transmitted"),
            s_turned=read_number(data["s_turned"], f"{where} s_turned"),
        )
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _polarisation_plate_from_dict(data: dict, where: str) -> PlacedLens:
    in_words = ("kind", "material", "coating")
    settings: dict = {name: read_text(data[name], f"{where} {name}") for name in in_words}
    for name in POLARISATION_PLATE_KEYS[2:]:
        if name not in in_words:
            settings[name] = read_number(data[name], f"{where} {name}")
    try:
        return polarisation_plates.make_plate(
            z=read_number(data["front_z_mm"], f"{where} front_z_mm"), **settings
        )
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _polarisation_part_from_dict(data: dict, where: str) -> PlacedLens:
    """A catalogue cube, or plate, with its maker's figures as the catalogue has them now."""
    part_number = read_text(data["part_number"], f"{where} part_number")
    front_z_mm = read_number(data["front_z_mm"], f"{where} front_z_mm")
    try:
        part = find_polarisation_part(part_number)
        if "axis_deg" in data:
            return plate_of(part, read_number(data["axis_deg"], f"{where} axis_deg"), front_z_mm)
        return cube_of(
            part,
            front_z_mm,
            turn_deg=read_number(data["turn_deg"], f"{where} turn_deg"),
            turns=read_boolean(data["turns"], f"{where} turns"),
            turns_back=read_boolean(data["turns_back"], f"{where} turns_back"),
        )
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _black_box_from_dict(data: dict, where: str) -> PlacedLens:
    part_number = read_text(data["part_number"], f"{where} part_number")
    entry = whitebox.entry_with_groups(part_number)
    if entry is None:
        known = ", ".join(sorted(whitebox.load_lenses()))
        raise ProjectFileError(
            f"{where} is the black box {part_number!r}, which this RayCrafter does not have "
            f"(it has {known})."
        )
    box = make_lens(entry, read_number(data["front_z_mm"], f"{where} front_z_mm"))
    box.flipped = read_boolean(data["flipped"], f"{where} flipped")
    return box


def _objective_from_dict(data: dict, where: str) -> PlacedLens:
    """A datasheet objective (#355); its values are checked as ``AplanaticObjective`` does."""
    values = data["objective"]
    if not isinstance(values, dict):
        raise ProjectFileError(f"The objective of {where} is not a JSON object.")
    check_keys(values, OBJECTIVE_VALUE_KEYS, f"the objective of {where}")
    numbers = {
        key: None if values[key] is None else read_number(values[key], f"{where} {key}")
        for key in OBJECTIVE_VALUE_KEYS[:-1]
    }
    limit = values["field_limit"]
    if limit is not None:
        if not isinstance(limit, dict) or limit.get("type") not in FIELD_LIMIT_KEYS:
            raise ProjectFileError(f"The field limit of {where} is not one this RayCrafter has.")
        check_keys(limit, FIELD_LIMIT_KEYS[limit["type"]], f"the field limit of {where}")
        limit = {
            key: (
                [read_number(item, f"{where} {key}") for item in value]
                if isinstance(value, list)
                else value
            )
            for key, value in limit.items()
        }
    try:
        objective = AplanaticObjective.from_dict({**numbers, "field_limit": limit})
        return make_objective(
            objective,
            read_number(data["front_z_mm"], f"{where} front_z_mm"),
            to_sample=read_boolean(data.get(OBJECTIVE_FLIPPED_KEY, False), f"{where} flipped"),
        )
    except (ValueError, TypeError) as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _fold_mirror_from_dict(data: dict, where: str) -> PlacedMirror:
    numbers = {
        key: read_number(data[key], f"{where} {key}")
        for key in (
            "incidence_deg",
            "tilt_deg",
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
    radius_mm = None if radius is None else read_number(radius, f"{where} radius_mm")
    scan_data = data["scan"]
    outline_data = data["outline_mm"]
    try:
        outline = None
        if outline_data is not None:
            if not isinstance(outline_data, list) or not all(
                isinstance(pair, list) and len(pair) == 2 for pair in outline_data
            ):
                raise ValueError("its outline_mm is not a list of [u, v] pairs")
            outline = [
                [read_number(value, f"{where} outline_mm") for value in pair]
                for pair in outline_data
            ]
        scan = None if scan_data is None else _scan_from_dict(scan_data, where)
        oap_part = _oap_part_from_dict(data["oap_part"], where)
        return fold_mirrors.make_mirror(
            read_number(data["front_z_mm"], f"{where} front_z_mm"),
            shape=read_text(data["shape"], f"{where} shape"),
            radius_mm=radius_mm,
            scan=scan,
            collimates=collimates,
            outline_mm=outline,
            oap_part=oap_part,
            **numbers,
        )
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error


def _oap_part_from_dict(part_data: object, where: str) -> OapPart | None:
    """The ``OapPart`` of a mirror's ``oap_part`` (null: a mirror made by hand); ValueError
    says what is wrong, e.g. a part this RayCrafter's catalogue lacks."""
    if part_data is None:
        return None
    if not isinstance(part_data, dict):
        raise ValueError("its oap_part is not a JSON object")
    check_keys(part_data, OAP_PART_KEYS, f"{where} oap_part")
    part = OapPart(
        read_text(part_data["vendor"], f"{where} oap_part vendor"),
        read_text(part_data["part_number"], f"{where} oap_part part_number"),
    )
    try:
        mirrors.find_mirror(part.part_number, part.vendor)
    except KeyError as error:
        raise ValueError(
            f"the mirror {part.vendor} {part.part_number} is not in the catalogue"
        ) from error
    return part


def _lens_from_dict(data: dict, where: str) -> PlacedLens:
    """A glass or paraxial lens (with aberrations or not) whose keys are already checked."""
    lens_type = data["type"]
    part = data["part"]
    if not isinstance(part, dict):
        raise ProjectFileError(f"The part of {where} is not a JSON object.")
    has_outside_size = lens_type == "lens" and OUTSIDE_SIZE_KEY in part
    part_keys = [*PART_KEYS, OUTSIDE_SIZE_KEY] if has_outside_size else PART_KEYS
    check_keys(part, part_keys, f"the part of {where}")
    clear_diameter_mm = read_number(part["clear_diameter_mm"], f"{where} clear_diameter_mm")
    if clear_diameter_mm <= 0:
        raise ProjectFileError(f"{where} has a clear diameter of {clear_diameter_mm} mm.")

    lens = PlacedLens(
        part_number=read_text(part["part_number"], f"{where} part_number"),
        surfaces=[],
        semi_aperture=clear_diameter_mm / 2.0,
        z=read_number(data["front_z_mm"], f"{where} front_z_mm"),
        vendor=read_optional_text(part["vendor"], f"{where} vendor"),
        mount_type=read_optional_text(part["mount_type"], f"{where} mount_type"),
    )
    if lens_type in ("paraxial", "aberrated_paraxial"):
        focal_length_mm = read_number(data["focal_length_mm"], f"{where} focal_length_mm")
        if focal_length_mm == 0:
            raise ProjectFileError(f"{where} is a paraxial lens with zero focal length.")
        lens.paraxial_focal_length_mm = focal_length_mm
        if lens_type == "aberrated_paraxial":
            lens.aberrations = _aberrations_from_dict(data["aberrations"], where)
        if SINE_CONDITION_KEY in data:
            lens.sine_condition = read_boolean(data[SINE_CONDITION_KEY], f"{where} sine_condition")
            lens.both_ways = read_boolean(data.get(BOTH_WAYS_KEY, False), f"{where} both_ways")
    else:
        surfaces = [
            _surface_from_dict(surface, f"{where} surface {number}")
            for number, surface in enumerate(read_list(data["surfaces"], f"{where} surfaces"))
        ]
        lens.flipped = read_boolean(data["flipped"], f"{where} flipped")
        lens.surfaces = surfaces
        if len(lens.surfaces) < 2:
            raise ProjectFileError(f"{where} has {len(lens.surfaces)} surface(s); a lens needs 2.")
        lens.rotation_deg, lens.rectangle_mm = _lens_shape_from_dict(data, where)
        if has_outside_size:
            lens.outside_diameter_mm = _outside_diameter_from(part, lens, where)
        lens.tilt_x_deg, lens.tilt_y_deg = _plate_tilt_from_dict(lens, data, where)
        lens.coating = _lens_coating_from_dict(data["coating"], where)
    # Not stored, as it follows from the prescription. Building the lens to find it also finds
    # a glass that no catalogue has (a ValueError, which a reader of files does not expect).
    try:
        lens.is_negative = is_diverging(lens)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error
    return lens


def _outside_diameter_from(part: dict, lens: PlacedLens, where: str) -> float:
    """The outside diameter (mm) in a round lens's part data; no smaller than what is clear."""
    outside_mm = read_number(part[OUTSIDE_SIZE_KEY], f"{where} {OUTSIDE_SIZE_KEY}")
    if lens.rectangle_mm is not None or outside_mm < 2.0 * lens.semi_aperture:
        raise ProjectFileError(
            f"{where}: an outside diameter of {outside_mm} mm does not suit its clear size."
        )
    return outside_mm


def _rectangle_if_set(element: PlacedAperture | PlacedLens) -> dict:
    """An aperture's or window's ``rectangle_mm``, only if it is rectangular, so that RayCrafter
    0.1.7, which refuses a key it does not know, opens a design with round ones."""
    return {} if element.rectangle_mm is None else {"rectangle_mm": list(element.rectangle_mm)}


def _rectangle_from_dict(data: dict, where: str) -> tuple[float, float] | None:
    """An element's ``rectangle_mm``, [width, height] in a file; None if it is null."""
    rectangle = data["rectangle_mm"]
    if rectangle is None:
        return None
    sizes = [read_number(size, f"{where} rectangle_mm") for size in read_list(rectangle, where)]
    if len(sizes) != 2:
        raise ProjectFileError(f"{where}: its rectangle_mm must be [width, height].")
    return sizes[0], sizes[1]


def _lens_shape_from_dict(data: dict, where: str) -> tuple[float, tuple[float, float] | None]:
    """A glass lens's turn about the axis and its rectangle, if it has one (#365)."""
    rotation_deg = read_number(data["rotation_deg"], f"{where} rotation_deg")
    sizes = _rectangle_from_dict(data, where)
    try:
        rotation_deg = cylinders.checked_rotation_deg(rotation_deg)
        if sizes is not None:
            cylinders.check_rectangle(*sizes)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error
    return rotation_deg, sizes


def _plate_tilt_from_dict(lens: PlacedLens, data: dict, where: str) -> tuple[float, float]:
    """A flat plate's tilts about x and y (degrees, #425); refused for any other lens, or
    beyond what ``plate_tilt`` allows."""
    tilt_x_deg = read_number(data["tilt_x_deg"], f"{where} tilt_x_deg")
    tilt_y_deg = read_number(data["tilt_y_deg"], f"{where} tilt_y_deg")
    problem = plate_tilt.tilt_problem(lens, tilt_x_deg, tilt_y_deg)
    if problem:
        raise ProjectFileError(f"{where}: {problem}.")
    return tilt_x_deg, tilt_y_deg


def _lens_coating_from_dict(data: object, where: str) -> LensCoating | None:
    """The coating the user gave a glass lens (#316); None if they gave none."""
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ProjectFileError(f"The coating of {where} is not a JSON object.")
    check_keys(data, LENS_COATING_KEYS, f"the coating of {where}")
    numbers = {
        key: None if data[key] is None else read_number(data[key], f"{where} coating {key}")
        for key in LENS_COATING_KEYS[1:]
    }
    coating = LensCoating(read_text(data["kind"], f"{where} coating kind"), **numbers)
    try:
        lens_coating.check_coating(coating)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error
    return coating


def _aberrations_from_dict(data: object, where: str) -> LensAberrations:
    """The aberrations of a paraxial lens with aberrations (#323)."""
    if not isinstance(data, dict):
        raise ProjectFileError(f"The aberrations of {where} are not a JSON object.")
    check_keys(data, ABERRATION_KEYS, f"the aberrations of {where}")
    aberrations = LensAberrations(
        **{key: read_number(data[key], f"{where} {key}") for key in ABERRATION_KEYS}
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
    check_keys(data, SURFACE_KEYS, where)
    radius = data["radius_mm"]
    coefficients = tuple(
        read_number(value, f"{where} aspheric_coefficients")
        for value in read_list(data["aspheric_coefficients"], f"{where} aspheric_coefficients")
    )
    reason = unsupported_asphere_reason(coefficients)
    if reason is not None:
        raise ProjectFileError(f"{where} is {reason}, which RayCrafter does not support.")
    semi_aperture_mm = data["semi_aperture_mm"]
    if semi_aperture_mm is not None:
        semi_aperture_mm = read_number(semi_aperture_mm, f"{where} semi_aperture_mm")
        if semi_aperture_mm <= 0:
            raise ProjectFileError(f"{where} has a semi-aperture of {semi_aperture_mm} mm.")
    return LensSurface(
        radius=math.inf if radius is None else read_number(radius, f"{where} radius_mm"),
        thickness_after=read_number(data["thickness_after_mm"], f"{where} thickness_after_mm"),
        material_after=read_text(data["material_after"], f"{where} material_after"),
        conic=read_number(data["conic"], f"{where} conic"),
        aspheric_coefficients=coefficients,
        semi_aperture_mm=semi_aperture_mm,
        is_own_stop=read_boolean(data["is_own_stop"], f"{where} is_own_stop"),
        is_cylinder=read_boolean(data["cylinder"], f"{where} cylinder"),
    )
