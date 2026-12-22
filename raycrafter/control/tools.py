"""The operations an AI agent can perform on a lens bench.

``DesignTools`` wraps one ``OpticalModel``. Every method returns a dictionary of plain Python
values (numbers, strings, lists) so that it can be sent as JSON, and raises ``ValueError`` with
a message the agent can act on when a request makes no sense. This module does not import the
MCP library or Qt, so the same tools can later be pointed at the model inside a running GUI.

Conventions: element and field indices start at 0 and follow the order along the axis
(elements: lenses, apertures and fold mirrors) or the order in ``get_design`` (fields); distances are in mm,
angles in degrees, vergence in dioptres (1/m), wavelengths in nm.
"""

from __future__ import annotations

import math
from dataclasses import asdict

from raycrafter.control.aberrated_lens_tools import AberratedLensTools, aberration_properties
from raycrafter.control.analysis_tools import AnalysisTools, json_number
from raycrafter.control.collimation_tools import CollimationTools
from raycrafter.control.cylinder_tools import CylinderTools, cylinder_properties
from raycrafter.control.detector_tools import DetectorTools, detector_properties
from raycrafter.control.fold_mirror_tools import FoldMirrorTools
from raycrafter.control.glass_tools import GlassTools
from raycrafter.control.image_tools import ImageTools
from raycrafter.control.instrument_tools import InstrumentTools, instrument_properties
from raycrafter.control.label_tools import LabelTools
from raycrafter.control.medium_tools import MediumTools, medium_properties
from raycrafter.control.mirror_tools import (
    MirrorTools,
    light_guide_properties,
)
from raycrafter.control.named_design_tools import NamedDesignTools
from raycrafter.control.objective_tools import ObjectiveTools
from raycrafter.control.obstruction_tools import ObstructionTools
from raycrafter.control.phantom_tools import PhantomTools, phantom_properties
from raycrafter.control.plane_tools import PlaneTools, evaluation_plane_properties
from raycrafter.control.plate_tilt_tools import PlateTiltTools, tilt_properties
from raycrafter.control.polychromatic_tools import PolychromaticTools
from raycrafter.control.scanner_tools import ScannerTools
from raycrafter.control.singlet_tools import SingletTools
from raycrafter.control.stop_tools import StopTools, stop_properties
from raycrafter.control.sweep_tools import SweepTools
from raycrafter.control.tolerance_tools import ToleranceTools
from raycrafter.control.wavefront_tools import WavefrontTools
from raycrafter.control.window_tools import WindowTools, window_properties
from raycrafter.core import availability, cage_cubes, media
from raycrafter.core.beam_profile import airy_name, airy_note
from raycrafter.core.black_box_notes import black_box_warnings
from raycrafter.core.element_drawing import black_box_facing
from raycrafter.core.examples import EXAMPLES
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.immersion import immersion_warnings
from raycrafter.core.model import INITIAL_LENS_Z, LENS_GAP_MM, OpticalModel
from raycrafter.core.project_file import ProjectFileError
from raycrafter.core.scanner_parts import scanner_warnings
from raycrafter.core.scanners import check_may_set, fast_mirror, has_scanners, part_limit_deg
from raycrafter.core.spots import airy_ring
from raycrafter.core.state import (
    AnyElement,
    AnyField,
    MirrorScan,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
    state_to_dict,
)
from raycrafter.core.user_parts import UserPart
from raycrafter.core.windows import is_window
from raycrafter.core.zmx_import import ZmxImportError
from raycrafter.lenscatalog import whitebox
from raycrafter.lenscatalog.catalog import CYLINDRICAL_LENSES, CatalogEntry
from raycrafter.lenscatalog.selection import search_catalog
from raycrafter.palette import is_hex_colour
from raycrafter.report import figures

DEFAULT_SEARCH_LIMIT = 20
WAVELENGTH_COLOUR = "wavelength"  # set_field(colour=...) value meaning "colour of its wavelength"

# The DesignTools methods that are offered to agents, in the order they are listed.
READ_ONLY_TOOL_NAMES = [
    "get_design",
    "get_detector",
    "get_stop",
    "get_key_planes",
    "get_position_in_space",
    "list_media",
    "list_window_options",
    "list_instrument_kinds",
    "list_scanners",
    "search_lenses",
    "get_lens",
    "get_summary",
    "get_collimation",
    "get_transmission",
    "get_light_delivered",
    "get_dispersion",
    "get_mtf",
    "get_ray_fan",
    "get_through_focus",
    "get_field_curvature",
    "get_distortion",
    "get_focal_rays",
    "get_teaching_overlays",
    "get_footprint",
    "get_rms_vs_field",
    "get_vignetting",
    "get_psf",
    "get_light_sheet",
    "get_seidel",
    "get_wavefront_vs_field",
    "get_polychromatic_spot",
    "get_polychromatic_mtf",
    "get_focal_shift",
    "get_image_simulation",
    "get_star_field",
    "get_star_test",
    "get_eyepiece_view",
    "get_back_aperture",
    "get_footprint_diagram",
    "get_plot",
    "list_user_parts",
    "list_designs",
    "compare_designs",
    "get_tolerances",
    "get_open_tolerance_report",
    "run_tolerance_analysis",
    "evaluate_errors",
    "write_tolerance_report",
    "get_scattered_collection",
    "get_scattered_rays_at",
    "export_scattered_rays",
]
EDITING_TOOL_NAMES = [  # these change the design, so a window must redraw after them
    "add_lens",
    "insert_lens",
    "add_paraxial_lens",
    "add_aberrated_lens",
    "set_lens_aberrations",
    "set_lens_rotation",
    "set_plate_tilt",
    "add_objective",
    "set_objective",
    "add_window",
    "set_window",
    "add_aperture",
    "set_aperture",
    "add_mirror",
    "insert_mirror",
    "add_scanner",
    "insert_scanner",
    "set_mirror",
    "set_mirror_scan",
    "set_scan_pattern",
    "set_fast_scanner",
    "add_obstruction",
    "insert_obstruction",
    "set_obstruction",
    "move_element",
    "move_element_to",
    "set_gap",
    "lock_gap",
    "set_gap_medium",
    "set_source_gap",
    "set_source_medium",
    "lock_source_gap",
    "set_source_z",
    "put_source_on_focus",
    "flip_lens",
    "delete_element",
    "replace_lens",
    "make_plossl",
    "make_assembly",
    "split_assembly",
    "flip_assembly",
    "rename_assembly",
    "add_instrument",
    "set_instrument_inputs",
    "detach_instrument",
    "remove_instrument",
    "set_label",
    "save_user_part",
    "insert_user_part",
    "insert_from_file",
    "rename_user_part",
    "delete_user_part",
    "make_singlet_part",
    "make_mirror_part",
    "set_field",
    "set_finite_object",
    "add_field",
    "remove_fields",
    "set_field_wavelengths",
    "select_field",
    "set_rays_per_field",
    "set_colour_rule",
    "set_image_z",
    "set_image_radius",
    "set_image_semi_aperture",
    "set_evaluation_plane",
    "couple_evaluation_plane",
    "move_evaluation_plane_to_nearest_focus",
    "set_detector",
    "remove_detector",
    "set_stop",
    "set_back_aperture",
    "set_fields_fill_stop",
    "set_stop_fill_fraction",
    "set_light_guide",
    "set_beam_profile",
    "set_tissue_phantom",
    "clear_tissue_phantom",
    "set_emitter",
    "autofocus",
    "optimise_gap",
    "set_tolerances",
    "set_element_tolerances",
    "save_design",
    "choose_design",
    "edit_design",
    "remove_design",
    "new_design",
    "save_project",
    "load_project",
    "load_zmx",
    "reimport_original_zmx",
    "save_zmx",
    "save_step",
]
TOOL_NAMES = READ_ONLY_TOOL_NAMES + EDITING_TOOL_NAMES

# The analyses that can take seconds, or much longer when asked for many pixels or points. For
# a call over the link they are run on a copy of the design in a separate process, so that the
# window does not freeze (see ``raycrafter.control.tool_process``). Each must be read-only and
# need nothing of the model but its bench and named designs.
BACKGROUND_TOOL_NAMES = [
    "get_mtf",
    "get_ray_fan",
    "get_through_focus",
    "get_field_curvature",
    "get_distortion",
    "get_focal_rays",
    "get_teaching_overlays",
    "get_footprint",
    "get_rms_vs_field",
    "get_vignetting",
    "get_psf",
    "get_light_sheet",
    "get_wavefront_vs_field",
    "get_polychromatic_spot",
    "get_polychromatic_mtf",
    "get_focal_shift",
    "get_image_simulation",
    "get_star_field",
    "get_star_test",
    "get_eyepiece_view",
    "get_back_aperture",
    "get_footprint_diagram",
    "get_plot",
    "compare_designs",
    "run_tolerance_analysis",
    "evaluate_errors",
    "write_tolerance_report",
    "get_scattered_collection",
    "get_scattered_rays_at",
    "export_scattered_rays",
]

# Background tools that take minutes: they get a worker process of their own (as does the
# window's menu action, ``r.tolerance_process``), so that the others keep working meanwhile.
OWN_WORKER_TOOL_NAMES = [
    "run_tolerance_analysis",
    "write_tolerance_report",
    "get_scattered_collection",
]

# Calls the window's link answers that are not offered to agents: the Python API
# (``raycrafter.api.Bench``) uses them to run analyses on a copy of the window's design.
LINK_ONLY_TOOL_NAMES = ["get_state", "get_named_design_states"]


def first_sentence(text: str) -> str:
    """The first sentence of a text (all of it if it has one), e.g. a design's notes in a
    search result.

    Example
    -------
    >>> first_sentence("Match not established. Apertures derived.")
    'Match not established. (get_lens has the rest)'
    """
    sentence, separator, rest = text.partition(". ")
    return f"{sentence}. (get_lens has the rest)" if separator and rest else text


def fast_scanner_name(state: OpticalState) -> str | None:
    """The name of the design's fast scanner (``scanners.fast_mirror``), None without scanners."""
    return fast_mirror(state).name if has_scanners(state) else None


def scan_properties(scan: MirrorScan | None) -> dict | None:
    """A scanning mirror's settings for ``get_design``: its scan, ``part`` (the catalogue
    scanner it is, with ``mirror_index``; null for a plain mirror) and
    ``angle_limit_deg`` (the part's cap on ``max_angle_deg``, optical each way; null for a
    plain mirror)."""
    if scan is None:
        return None
    properties = asdict(scan)
    properties["angle_limit_deg"] = None if scan.part is None else part_limit_deg(scan.part)
    return properties


def _element_properties(element: AnyElement) -> dict:
    """An element's type ("lens", "aperture", "fold_mirror", "curved_mirror", "obstruction"
    or "cube_section") and the properties of that type."""
    if isinstance(element, PlacedCubeSection):
        # A cage cube's openings either side of its optic (#450); the cube is an instrument.
        return {
            "type": "cube_section",
            "part_number": element.part_number,
            "clear_diameter_mm": json_number(cage_cubes.section_clear_diameter_mm(element)),
        }
    if isinstance(element, PlacedObstruction):
        return {
            "type": "obstruction",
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
    if isinstance(element, PlacedAperture):
        return {
            "type": "aperture",
            "diameter_mm": element.diameter_mm,  # null while open
        }
    if isinstance(element, PlacedMirror):
        return {
            "type": "curved_mirror" if element.is_curved else "fold_mirror",
            "incidence_deg": element.incidence_deg,
            "turn_deg": element.turn_deg,
            "shape": str(element.shape),
            "diameter_mm": element.diameter_mm,
            "width_mm": element.width_mm,
            "length_mm": element.length_mm,
            "radius_mm": element.radius_mm,  # null for a flat mirror
            "conic": element.conic,
            "offset_mm": element.offset_mm,  # a flat face off centre (#369)
            "focal_length_mm": json_number(element.focal_length_mm),  # null for a flat one
            "scan": scan_properties(element.scan),  # a galvo, #375
            "off_axis_deg": element.off_axis_deg,  # an off-axis parabola, #376
            "parent_focal_length_mm": json_number(element.parent_focal_length_mm),
            "collimates": element.collimates,
            # The catalogue off-axis parabola it is (#481); null for a mirror made by hand
            "part_number": None if element.oap_part is None else element.oap_part.part_number,
            "vendor": None if element.oap_part is None else element.oap_part.vendor,
            # The corners (u, v) of a polygon face, a scanner's plate (#451); null otherwise
            "outline_mm": None
            if element.outline_mm is None
            else [list(pair) for pair in element.outline_mm],
        }
    return {
        "type": "lens",
        "part_number": element.part_number,
        "vendor": element.vendor,
        "mount_type": element.mount_type,
        "semi_aperture_mm": json_number(element.semi_aperture),
        "flipped": element.flipped,
        "paraxial_focal_length_mm": element.paraxial_focal_length_mm,
        "is_window": is_window(element),
        "is_black_box": element.is_black_box,
        "objective": None if element.objective is None else element.objective.to_dict(),
        "provenance": element.provenance or None,
        "reversed": element.is_black_box and element.flipped,
        "facing": black_box_facing(element),
        "input_stop_diameter_mm": whitebox.input_stop_diameter_mm(element.black_box),
        "window": window_properties(element),
        **cylinder_properties(element),
        **tilt_properties(element),
    }


def _field_properties(light: AnyField) -> dict:
    """A field's kind ("beam" or "object_point") and the properties of that kind."""
    if isinstance(light, ObjectPoint):
        return {
            "kind": "object_point",
            "height_x_mm": light.height_x_mm,
            "height_y_mm": light.height_y_mm,
            "numerical_aperture": light.numerical_aperture,
            "wavelength_nm": light.wavelength_nm,
            "scan_angles_deg": list(light.scan_angles_deg),
        }
    properties = {
        "kind": "beam",
        "diameter_mm": light.diameter_mm,
        "angle_deg": light.angle_deg,
        "angle_x_deg": light.angle_x_deg,
        "vergence_dioptres": light.vergence_dioptres,
        "offset_mm": light.offset_mm,
        "offset_x_mm": light.offset_x_mm,
        "wavelength_nm": light.wavelength_nm,
        "round_across_beam": light.round_across_beam,
        "scan_angles_deg": list(light.scan_angles_deg),  # one per scanning mirror (#375)
    }
    if not light.vignetting.is_default:  # Zemax's factors, from a ZMX import: read only
        properties["vignetting"] = asdict(light.vignetting)
    return properties


# The properties ``set_field`` may change on each kind of field (besides the colour).
_FIELD_PROPERTY_NAMES = {
    "beam": [
        "diameter_mm",
        "angle_deg",
        "angle_x_deg",
        "vergence_dioptres",
        "offset_mm",
        "offset_x_mm",
        "wavelength_nm",
        "round_across_beam",
    ],
    "object_point": ["height_x_mm", "height_y_mm", "numerical_aperture", "wavelength_nm"],
}


class DesignTools(
    AberratedLensTools,
    ObjectiveTools,
    AnalysisTools,
    CollimationTools,
    DetectorTools,
    FoldMirrorTools,
    ScannerTools,
    ObstructionTools,
    MirrorTools,
    GlassTools,
    NamedDesignTools,
    PlaneTools,
    StopTools,
    LabelTools,
    InstrumentTools,
    MediumTools,
    SweepTools,
    WavefrontTools,
    WindowTools,
    PolychromaticTools,
    ImageTools,
    ToleranceTools,
    PhantomTools,
    SingletTools,
    CylinderTools,
    PlateTiltTools,
):
    """What an agent can ask of one ``OpticalModel``.

    Parameters
    ----------
    model : OpticalModel
        The bench to read and edit.
    """

    def __init__(self, model: OpticalModel) -> None:
        self.model = model

    # ------------------------------------------------------------------ reading

    def get_design(self) -> dict:
        """The whole design: elements along the axis, fields, image plane, unsaved flag.

        ``detector`` is the sensor on the image plane (null if none; see ``get_detector``).
        ``stop`` says which element is the aperture stop and whether the fields fill it (see
        ``set_stop`` and ``get_stop``).

        ``project_file`` is the RayCrafter project the design was last saved to or opened
        from (null if none). ``imported_from`` names the Zemax file the design was imported
        from and says whether the bench has been changed since (null if not imported).
        ``current_design`` is the named design the bench came from (null if none; see
        ``list_designs``).

        Every tool that takes an element (``element``, ``first_element``, ...) accepts its
        ``index`` (a number) or its ``id`` (text, e.g. "e3f9a1c2"). An index changes as
        elements are added, removed or moved past each other, perhaps by the user in the
        window; the id stays with the element, and passes to a lens that replaces it. Ids
        are not saved in files, so opening or importing a design gives new ones.

        ``elements`` lists what is on the bench, left to right: lenses (``type`` "lens") and
        variable apertures (``type`` "aperture"; ``diameter_mm`` is null while it is open
        and blocks nothing, see ``set_aperture``) and flat fold mirrors (``type``
        "fold_mirror"; ``incidence_deg`` 0 is a flat mirror at normal incidence, sending the light
        back; with ``incidence_deg``, ``turn_deg``, ``shape``, ``diameter_mm``,
        ``width_mm``, ``length_mm``, ``offset_mm`` (the face's centre off the axis along the tilt,
        as a Newtonian's diagonal is) and ``label``; see ``add_mirror``, and ``folded`` below) and
        curved mirrors (``type`` "curved_mirror", the same keys with ``radius_mm``, + concave,
        ``conic`` and ``focal_length_mm``; at normal incidence, they send the light back, and the
        design goes on straight behind them as for a fold mirror; an off-axis parabola is one
        with ``off_axis_deg`` above 0, turning the path by that angle towards ``turn_deg``, its
        ``focal_length_mm`` the reflected focal length, with ``parent_focal_length_mm`` and
        ``collimates``) and obstructions (``type``
        "obstruction", with ``shape``, ``diameter_mm``, ``width_mm``, ``height_mm``,
        ``centre_x_mm``, ``centre_y_mm``, ``vane_count``, ``vane_width_mm`` and
        ``vane_angle_deg``; see ``add_obstruction``).
        Every position and gap here (``front_z_mm``, ``back_z_mm``, ``gap_after_mm``,
        ``image_z_mm``, the source) is a distance along the light path, which the design keeps
        straight: behind a fold mirror it is not a position in space (see
        ``get_position_in_space``). Each element's ``gap_after_mm`` is the air
        gap from its back vertex to the next element's front, or to the image plane behind
        the last one; ``gap_after_locked`` says whether that gap is locked (see
        ``lock_gap``). A lens's ``vendor`` and ``mount_type`` are null where unknown.
        ``surface_range`` holds the numbers of the element's first and last surface, the
        object being 0 (null for an open aperture, which has none; an exported ZMX file may
        number them higher: a surface for a stop at the source plane or at the beams' pivot,
        fold mirrors' breaks). ``source`` is the
        source plane, where every field's diameter, offset, angle and vergence are defined
        (see ``set_source_gap``). ``assembly`` is the id of the assembly the element is in
        (null if none), and ``assembly_name`` its name. ``folded`` is true if there is a fold
        mirror. ``instruments`` lists the live instruments (``add_instrument``): each one's
        ``id`` (its assembly's), ``kind``, ``name``, ``element_indices``, ``inputs`` and
        ``results``.

        A glass window (``add_window``) is a lens (``type`` "lens") with ``is_window`` true and
        its ``window`` spec (``diameter_mm``, ``thickness_mm``, ``material``,
        ``material_label``, ``coating``); ``window`` is null for any other element. Each
        element's ``medium_after`` is what fills the gap behind it (``name`` and ``label``,
        "air" unless ``set_gap_medium`` filled it), so behind the last element it is the
        medium the image is in, also given as ``image_medium``; ``source.medium`` fills the gap
        from the source plane (``set_source_medium``).

        A paraxial lens with aberrations (``add_aberrated_lens``, #323) gives them as
        ``aberrations`` (``full_field_deg``, ``terms_um``, ``terms_waves`` at ``wavelength_nm``,
        the selected field's, ``petzval_waves`` and the lens's own ``seidel_sums_mm``); null for
        every other element, a plain paraxial lens included.

        A datasheet objective (``add_objective``, #355) is a lens (``type`` "lens", ``is_paraxial``
        true) whose ``objective`` holds its datasheet values (``focal_length_mm``,
        ``numerical_aperture``, ``object_index``, ``working_distance_mm``, ``pupil_diameter_mm``,
        ``pupil_distance_mm``, ``field_limit``; null where not stated) and ``provenance`` is
        "datasheet-only"; both are null for any other element.

        A black box (``is_black_box``) whose vendor file has a stop on its input plane gives
        its diameter as ``input_stop_diameter_mm`` (null for any other element): rays beyond
        it are stopped, though ``semi_aperture_mm`` is the box's drawn size.

        ``evaluation_plane`` is where the image-plane analyses are worked out (see
        ``set_evaluation_plane``): ``separate`` (false: at the image plane), ``z_mm`` (where it
        is in use; null while not separate) and ``chosen_z_mm`` (the z it was given, kept while
        not separate; it differs from ``z_mm`` only while an edit leaves it inside a lens
        or in front of the first lens's back).

        ``tissue_phantom`` is the scattering tissue under the design (null if none; see
        ``set_tissue_phantom``; a length of null is infinite), ``tissue_top`` where its top
        is (null with no phantom): ``z_mm``, ``coverslip`` (its name, null for none) and
        ``medium``, what the light leaves the tissue into (the coverslip's glass, or with
        none the source gap's medium) and ``emitter`` where in it the light starts
        (``set_emitter``).
        """
        state = self.model.state
        gaps = self.model.air_gaps()
        wavelength_nm = state.selected_field.wavelength_nm  # a lens's aberrations in waves
        elements = [
            {
                "index": index,
                "id": element.element_id,
                "name": element.name,
                "label": element.label,
                **_element_properties(element),
                "aberrations": aberration_properties(element, wavelength_nm),
                "surface_range": list(state.surface_range(index))
                if element.surface_count
                else None,
                "is_stop": element.is_stop,
                "is_back_aperture": element.is_back_aperture,
                "front_z_mm": json_number(element.z),
                "back_z_mm": json_number(element.back_z),
                "medium_after": medium_properties(element.medium_after),
                "gap_after_mm": json_number(gaps[index].width_mm),
                "gap_after_locked": gaps[index].locked,
                "assembly": element.assembly_id,
                "assembly_name": self.model.assembly_name(index),
            }
            for index, element in enumerate(state.elements)
        ]
        fields = [
            {
                "index": index,
                **_field_properties(light),
                "selected": index == state.selected_field_index,
            }
            for index, light in enumerate(state.fields)
        ]
        source_gap = self.model.source_gap()
        return {
            "elements": elements,
            "folded": any(isinstance(element, PlacedMirror) for element in state.elements),
            "fields": fields,
            "rays_per_field": state.rays_per_field,
            "colour_rule": str(state.colour_rule),
            "colour_rule_automatic": state.colour_rule_automatic,
            "source": {
                "z_mm": json_number(state.source_z),
                "gap_to_first_lens_mm": None
                if source_gap is None
                else json_number(source_gap.width_mm),
                "gap_locked": state.source_gap_locked,
                "medium": medium_properties(state.source_medium),
            },
            "image_medium": medium_properties(state.image_medium()),
            "image_z_mm": json_number(state.image_z),
            **{
                key: None if math.isinf(getattr(state, key)) else getattr(state, key)
                for key in ("image_tangential_radius_mm", "image_sagittal_radius_mm")
            },
            "image_semi_aperture_mm": state.image_semi_aperture_mm,
            "evaluation_plane": evaluation_plane_properties(self.model),
            "detector": detector_properties(state.detector),
            "stop": stop_properties(state),
            "scan_pattern": str(state.scan_pattern),
            # The scanning mirror the sweeps turn (``scanners.fast_mirror``), by name; null
            # without scanners
            "fast_scanner": fast_scanner_name(state),
            "instruments": instrument_properties(state),
            "light_guide": light_guide_properties(self.model),
            "beam_profile": str(state.beam_profile),
            "gaussian_fill_factor": state.gaussian_fill_factor,
            **phantom_properties(state),
            "has_unsaved_changes": self.model.has_unsaved_changes(),
            "current_design": self.model.current_design(),
            "project_file": str(self.model.project_path) if self.model.project_path else None,
            "imported_from": None
            if state.imported_from is None
            else {
                "file_name": state.imported_from.file_name,
                "modified_since_import": state.modified_since_import(),
            },
        }

    def search_lenses(
        self,
        query: str = "",
        min_focal_length_mm: float | None = None,
        max_focal_length_mm: float | None = None,
        min_diameter_mm: float | None = None,
        category: str | None = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> dict:
        """Catalogue lenses matching all the given filters, nearest to the focal range first.

        ``query`` is matched (case-insensitively) against the part number, family, coating,
        vendor and description. The catalogue's off-axis parabolas (category "Off-axis
        parabolas", e.g. query "OAP") are mirrors: their ``focal_length_mm`` is the reflected
        focal length, and each result has ``mirror`` true; place one with ``add_mirror`` or
        ``insert_mirror`` (``part_number``), not ``add_lens``.
        Focal lengths are signed: a diverging lens has a negative one. A design whose source
        states its object side also has ``numerical_aperture``, ``working_distance_mm``,
        ``immersion`` and the first sentence of its ``notes`` (``get_lens`` has them all).
        """
        matches = search_catalog(
            self.model.catalog.values(),
            query,
            min_focal_length_mm,
            max_focal_length_mm,
            min_diameter_mm,
            category,
        )
        return {
            "total_matches": len(matches),
            "lenses": [
                self._lens_summary(entry, full_notes=False) for entry in matches[: max(limit, 0)]
            ],
        }

    def get_lens(self, part_number: str, vendor: str | None = None) -> dict:
        """The catalogue details of one lens. ``vendor`` is needed only if two vendors use
        the part number. A design whose source states them also has its numerical aperture,
        working distance, immersion medium (set the source medium to it) and notes."""
        return self._lens_summary(self._catalog_entry(part_number, vendor))

    def get_summary(self) -> dict:
        """First-order properties and the spot of every field at the evaluation plane.

        The spots and chief rays are those of the evaluation plane while it is separate from the
        image plane (``evaluation_plane_z_mm`` then gives its z), else of the image plane; the
        first-order properties are those of the whole design (#282).

        ``warnings`` says which fields have rays outside the beam a black box was fitted to:
        those are not traced on, so they are missing from the spots, though the lens itself
        may pass them. It also names any immersion objective whose front's gap (in front of
        it, or after it if turned round) holds another medium than its design's
        (``immersion_warnings``).

        The focal lengths and f-number are null for an afocal system, such as a beam expander,
        or one that is afocal but for a small error in its spacing.

        With a light guide, ``spots`` is empty and ``core_image`` gives the RMS radius and
        centroid of the image of its whole core.

        Each spot's airy_half_widths_um is its first dark ring's half widths (x, y): equal for a
        design of revolution, whose airy_radius_um they are; with a cylindrical lens the ring is
        an ellipse and airy_radius_um is null (#477). With Gaussian light (``set_beam_profile``)
        these are the *equivalent* Airy radius: the Airy radius of an evenly lit pupil whose
        spot is as wide (FWHM) as that of the Gaussian pupil, so larger (1.10 times at the
        default fill factor 1); airy_radius_name says which it is, "Airy radius" or
        "Equivalent Airy radius".

        With a cylindrical lens (#365) the focal lengths, magnification and f-number are
        those of the y-z section, the one the side view shows, and ``sections`` gives the
        effective and back focal lengths, magnification and f-number of the y-z (``y``) and
        x-z (``x``) sections, and whether the focal lengths differ.
        """
        state = self.model.state
        fast_trace = self.model.trace_fast()
        summary, f_number = availability.first_order(
            state, fast_trace.summary, self.model.compute_collimation()
        )
        evaluated_trace = (
            fast_trace
            if self.model.evaluation_z() is None
            else self.model.trace_at_evaluation_plane()
        )
        spot_results = []
        # A light guide's points are no fields of their own: its core image stands in (#331).
        spots = evaluated_trace.spots if state.light_guide is None else []
        for index, spot in enumerate(spots):
            ring = airy_ring(state, spot)  # an ellipse with a cylinder (#477)
            image_x, image_y = evaluated_trace.chief_ray_image_points[index]
            spot_results.append(
                {
                    "field_index": index,
                    "rms_radius_um": json_number(spot.rms_radius * 1000.0),
                    "airy_radius_um": (
                        None
                        if ring is None or not ring.is_circle
                        else json_number(ring.x_mm * 1000.0)
                    ),
                    "airy_half_widths_um": (
                        None
                        if ring is None
                        else [json_number(ring.x_mm * 1000.0), json_number(ring.y_mm * 1000.0)]
                    ),
                    "rays_transmitted": spot.pattern_rays_through,
                    "chief_ray_image_mm": [json_number(image_x), json_number(image_y)],
                }
            )
        return {
            "effective_focal_length_mm": None
            if summary is None
            else json_number(summary.effective_focal_length),
            "back_focal_length_mm": None
            if summary is None
            else json_number(summary.back_focal_length),
            "magnification": None
            if summary is None or summary.magnification is None
            else json_number(summary.magnification),
            "f_number": None if f_number is None else json_number(f_number.f_number),
            "transmitted_beam_diameter_mm": None
            if f_number is None
            else json_number(f_number.transmitted_beam_diameter),
            "beam_is_clipped": None if f_number is None else f_number.beam_is_clipped,
            "image_z_mm": json_number(state.image_z),
            "evaluation_plane_z_mm": self.model.evaluation_z(),
            "airy_radius_name": airy_name(airy_note(state)),
            "spots": spot_results,
            **self._core_image_summary(),
            **self._section_summary(),
            "warnings": black_box_warnings(self.model.evaluated_state())
            + immersion_warnings(state)
            + scanner_warnings(state),
        }

    def _core_image_summary(self) -> dict:
        """For ``get_summary`` of a design with a light guide: the image of its whole core, in
        place of its points' spots, which have no Airy radius of their own (#331)."""
        if self.model.state.light_guide is None:
            return {}
        image = self.model.compute_core_image()
        return {
            "core_image": {
                "rms_radius_um": json_number(image.rms_radius_um),
                "centroid_mm": [json_number(image.centroid_x_mm), json_number(image.centroid_y_mm)],
            },
            "note": "A light guide: its core is imaged as a whole, so there are no spots of "
            "single points (core_image).",
        }

    def get_plot(self, kind: str) -> bytes:
        """A PNG picture of one analysis: the same plot as the GUI and the HTML report.

        ``kind`` is one of ``figures.PLOT_KINDS``. MTF, ray fan and through-focus show the
        selected field.
        """
        return figures.figure_to_png_bytes(figures.draw_named_plot(self.model.state, kind))

    def get_state(self) -> dict:
        """The complete design, every surface included, as ``state_to_dict`` gives it.

        Not offered to agents (``get_design`` is the readable summary); the Python API uses
        it to copy a window's design.
        """
        return state_to_dict(self.model.state)

    # ------------------------------------------------------------------ editing lenses

    def add_lens(self, part_number: str, vendor: str | None = None) -> dict:
        """Place a catalogue lens just after the last lens (the image plane moves if needed).

        ``vendor`` is needed only if two vendors use the part number. The result includes
        ``new_element_index``. A complete design (vendor "Other") put on a bench with no
        aperture stop becomes the stop, at its own iris, and the fields are set to fill it
        (``set_fields_fill_stop`` turns that off). An immersion objective (``get_lens`` gives
        its ``immersion``) brings no medium: fill the gap on its front with it, the source gap
        (``set_source_medium``) if it faces the source, the gap after it (``set_gap_medium``)
        if turned round; ``get_summary`` warns until then.
        """
        entry = self._catalog_entry(part_number, vendor)
        self.model.add_lens(entry.part_number, entry.vendor)
        return {**self.get_design(), "new_element_index": len(self.model.state.elements) - 1}

    def insert_lens(self, part_number: str, front_z_mm: float, vendor: str | None = None) -> dict:
        """Place a catalogue lens with its front vertex as near ``front_z_mm`` as fits.

        Lenses never overlap, so the lens goes into the nearest gap it fits in. ``vendor`` is
        needed only if two vendors use the part number. The result includes
        ``new_element_index``. An immersion objective brings no medium: fill the gap on its
        front, as for ``add_lens``; ``get_summary`` warns until then.
        """
        entry = self._catalog_entry(part_number, vendor)
        new_lens = self.model.make_lens(entry.part_number, vendor=entry.vendor)
        return self._place(new_lens, front_z_mm, f"{part_number} does not fit anywhere")

    def add_paraxial_lens(
        self,
        focal_length_mm: float,
        front_z_mm: float | None = None,
        diameter_mm: float | None = None,
    ) -> dict:
        """Place an ideal, aberration-free thin lens (clear diameter 2 inches unless
        ``diameter_mm`` is given).

        With no ``front_z_mm`` it goes just after the last lens, as ``add_lens`` does. The
        result includes ``new_element_index``.
        """
        if diameter_mm is None:
            new_lens = self.model.make_paraxial_lens(focal_length_mm)
        else:
            new_lens = self.model.make_paraxial_lens(focal_length_mm, diameter_mm=diameter_mm)
        if front_z_mm is None:
            elements = self.model.state.elements
            front_z_mm = elements[-1].back_z + LENS_GAP_MM if elements else INITIAL_LENS_Z
        return self._place(new_lens, front_z_mm, "A paraxial lens does not fit anywhere")

    def add_aperture(
        self, front_z_mm: float | None = None, diameter_mm: float | None = None
    ) -> dict:
        """Put a variable aperture (an iris) on the bench.

        With no ``diameter_mm`` it is open: it follows the rays and blocks none. With one
        (0 is totally closed) it blocks the rays outside that diameter. With no
        ``front_z_mm`` it goes just after the last element; otherwise into the free position
        nearest that z. Unlike a lens, it may go into a locked gap or inside an assembly,
        which does not move anything else. The result includes ``new_element_index``. With
        beams, an aperture may stand in front of the source plane; with object points it may
        not.
        """
        if front_z_mm is None:
            self.model.add_aperture(diameter_mm)
            return {**self.get_design(), "new_element_index": len(self.model.state.elements) - 1}
        new_aperture = self.model.make_aperture(front_z_mm, diameter_mm)
        return self._place(new_aperture, front_z_mm, "An aperture does not fit anywhere")

    def set_aperture(self, element: int | str, diameter_mm: float | None = None) -> dict:
        """Set an aperture's diameter in mm (0 is totally closed), or open it (null).

        An open aperture follows the rays and blocks none of them; a set one keeps its size
        and blocks whatever falls outside it.
        """
        element_index = self._element_index(element)
        self.model.set_aperture_diameter(element_index, diameter_mm)
        return self.get_design()

    def move_element(self, element: int | str, front_z_mm: float) -> dict:
        """Move an element towards ``front_z_mm``, with those joined to it by locked gaps.

        A lens stops at its neighbours; carried past the middle of a neighbouring lens it
        changes places with it, and it passes apertures, which stay where they are. An
        aperture moves by itself to the free place nearest ``front_z_mm``, past lenses and
        into or out of locked gaps and assemblies, without moving any lens (unless a locked
        gap joins it to its neighbour on one side only: they then move together). A move that
        would leave a black box (a Whitebox part) beside an immersion medium is not made at all.
        The result includes ``moved_element_index``, the element's index afterwards.
        """
        element_index = self._element_index(element)
        new_order = self.model.move_element(element_index, front_z_mm)
        moved_element_index = element_index if new_order is None else new_order.index(element_index)
        return {**self.get_design(), "moved_element_index": moved_element_index}

    def set_gap(self, element: int | str, gap_mm: float) -> dict:
        """Set the air gap behind an element: back vertex to the next front vertex.

        Behind the last element it is the distance to the image plane. All later elements and the
        image plane shift together, so no other gap changes. A locked gap (always so inside an
        assembly) cannot be set, and surfaces may not overlap.
        """
        element_index = self._element_index(element)
        self.model.set_gap(element_index, gap_mm)
        return self.get_design()

    def lock_gap(self, element: int | str, locked: bool = True) -> dict:
        """Lock (or, with ``locked=False``, unlock) the air gap behind an element.

        A locked gap keeps its length: elements joined by locked gaps move together, and
        ``set_gap`` refuses to change it. Behind the last element it is the gap to the image
        plane, which then moves with the last element and cannot be autofocused or moved on its
        own. The gaps inside an assembly are always locked.
        """
        element_index = self._element_index(element)
        self.model.set_gap_locked(element_index, bool(locked))
        return self.get_design()

    def flip_lens(self, element: int | str) -> dict:
        """Turn a lens round. No effect on paraxial lenses or lenses in an assembly.

        Refused if the turned lens would overlap a neighbour.
        """
        element_index = self._element_index(element)
        if not isinstance(self.model.state.elements[element_index], PlacedLens):
            raise ValueError(f"Element {element_index} is not a lens, so it has no sides")
        self.model.flip_lens(element_index)
        return self.get_design()

    def delete_element(self, element: int | str) -> dict:
        """Remove a lens, aperture or fold mirror.

        A lens's assembly, if any, is dissolved. Removing an aperture or mirror leaves the lenses as
        locked, and as assembled, as they were around it. Any element of a cage cube removes the
        whole cube. Refused if it would leave a black box beside an immersion medium.
        """
        element_index = self._element_index(element)
        self.model.delete_element(element_index)
        return self.get_design()

    def replace_lens(
        self,
        element: int | str,
        part_number: str | None = None,
        paraxial_focal_length_mm: float | None = None,
        plossl_pair: str | None = None,
        vendor: str | None = None,
    ) -> dict:
        """Swap a lens for a catalogue lens (``part_number``) or a paraxial one, in place.

        Give exactly one of ``part_number`` and ``paraxial_focal_length_mm``. The new lens is
        placed so its rear principal plane is where the old lens's was, so a collimated beam
        focuses in about the same place; a locked gap in front keeps the front vertex, and
        one behind keeps the back vertex. It takes over the old lens's assembly, the lock
        behind it, and (catalogue for catalogue) whether it is flipped. It is refused if it
        would overlap a neighbour. For a lens of a Plossl pair, ``plossl_pair`` must be
        "replace_both" (two of the new part, still a Plossl pair) or "split" (split the pair,
        replace this lens only). To find lenses of the same focal length, use search_lenses.
        """
        element_index = self._element_index(element)
        if (part_number is None) == (paraxial_focal_length_mm is None):
            raise ValueError("Give exactly one of part_number and paraxial_focal_length_mm")
        if plossl_pair not in (None, "replace_both", "split"):
            raise ValueError('plossl_pair must be "replace_both", "split" or null')
        if plossl_pair == "replace_both":
            if part_number is None:
                raise ValueError("A Plossl pair can only be replaced with a catalogue lens")
            entry = self._catalog_entry(part_number, vendor)
            self.model.replace_plossl_pair(element_index, entry.part_number, entry.vendor)
            return self.get_design()
        if paraxial_focal_length_mm is not None:
            new_lens = self.model.make_paraxial_lens(paraxial_focal_length_mm)
        else:
            entry = self._catalog_entry(str(part_number), vendor)
            new_lens = self.model.make_lens(entry.part_number, vendor=entry.vendor)
        self.model.replace_lens(element_index, new_lens, split_plossl_pair=plossl_pair == "split")
        return self.get_design()

    def make_plossl(self, element: int | str) -> dict:
        """Turn one lens into a Plossl pair: two copies of it facing each other, 1 mm apart.

        The pair is centred on the optical centre of the original lens and becomes an
        assembly, "Plossl pair", at the original lens's index and the next (the first keeps
        the original's id); later elements' indices go up by one. The lens must be a real
        (not paraxial), positive lens in no assembly, with room for the pair. A locked gap
        either side keeps its length.
        """
        element_index = self._element_index(element)
        self.model.make_plossl(element_index)
        return self.get_design()

    def make_assembly(
        self, first_element: int | str, last_element: int | str, name: str | None = None
    ) -> dict:
        """Group a run of neighbouring elements into an assembly that moves and flips as one.

        The gaps between them are locked (their spacing is kept as it is now). Assemblies
        wholly inside the run are absorbed. The result includes ``assembly``, the new id.
        """
        first_element_index = self._element_index(first_element)
        last_element_index = self._element_index(last_element)
        assembly_id = self.model.make_assembly(first_element_index, last_element_index, name)
        return {**self.get_design(), "assembly": assembly_id}

    def split_assembly(self, element: int | str) -> dict:
        """Dissolve the assembly (e.g. a Plossl pair) this lens is in, unlocking its gaps."""
        element_index = self._element_index(element)
        self.model.split_assembly(element_index)
        return self.get_design()

    def flip_assembly(self, element: int | str) -> dict:
        """Turn this lens's assembly round: its lenses in reverse order, each one flipped.

        It stays in the same stretch of the axis. Element indices inside it are reversed.
        """
        element_index = self._element_index(element)
        if self.model.state.elements[element_index].assembly_id is None:
            raise ValueError("This lens is in no assembly; use flip_lens to flip it")
        self.model.flip_assembly(element_index)
        return self.get_design()

    def save_user_part(
        self,
        element: int | str,
        name: str,
        overwrite: bool = False,
        vendor: str | None = None,
        part_number: str | None = None,
    ) -> dict:
        """Save a lens, or the assembly it is in, as a user part for use in any design.

        A lens in no assembly is saved on its own, including one imported from a ZMX file;
        ``vendor`` and ``part_number`` may then record who makes it and its number (left out,
        the lens keeps what it has; the number may not be that of a catalogue lens).

        The result includes ``file`` (where it was saved). Refused if a part of that name
        exists, unless ``overwrite`` is true.
        """
        element_index = self._element_index(element)
        file_path = self.model.save_user_part(element_index, name, overwrite, vendor, part_number)
        return {"file": str(file_path), "user_parts": self.list_user_parts()["user_parts"]}

    def list_user_parts(self) -> dict:
        """The user parts that can be inserted: name, element names, length (mm) and, for a
        part saved from a live instrument, ``instrument`` (its kind; else null). ``unreadable``
        says why each part file that could not be read was refused."""
        parts, problems = self.model.user_parts_and_problems()
        return {
            "unreadable": problems,
            "user_parts": [
                {
                    "name": part.name,
                    "elements": [element.name for element in part.elements],
                    "length_mm": json_number(part.length_mm),
                    "instrument": None if part.instrument is None else part.instrument.kind,
                }
                for part in parts
            ],
        }

    def rename_user_part(self, name: str, new_name: str) -> dict:
        """Rename a user part. Assemblies already on the bench keep the old name.

        The result includes ``file`` (where it is now saved). Refused if the new name is
        blank or taken.
        """
        file_path = self.model.rename_user_part(name, new_name)
        return {"file": str(file_path), **self.list_user_parts()}

    def delete_user_part(self, name: str) -> dict:
        """Delete a user part for good: its file is removed and cannot be recovered.

        Designs that already hold its lenses keep them. Only delete a part the user has
        asked you to.
        """
        self.model.delete_user_part(name)
        return self.list_user_parts()

    def insert_user_part(self, name: str, front_z_mm: float) -> dict:
        """Place a user part with its front as near ``front_z_mm`` as fits.

        A part of several elements goes in as one assembly; one saved from a live instrument
        goes in as that instrument, with its inputs. The result includes
        ``new_element_indices``.
        """
        return self._place_part(self.model.user_part(name), front_z_mm)

    def insert_from_file(self, file_path: str, front_z_mm: float) -> dict:
        """Add the lenses of a Zemax .zmx or Optiland .json file to the design, with its front as
        near ``front_z_mm`` as fits.

        Its lenses, apertures and mirrors go in with their spacings, as one assembly named after
        the file. Its fields, source plane and image plane are left behind. The result includes
        ``new_element_indices`` and ``notes`` on anything simplified. To keep the lenses for
        other designs, follow with ``save_user_part``.
        """
        try:
            part, notes = self.model.part_from_file(file_path)
        except (ZmxImportError, OSError) as error:
            raise ValueError(f"Could not read {file_path}: {error}") from error
        return {**self._place_part(part, front_z_mm), "notes": notes}

    def _place_part(self, part: UserPart, front_z_mm: float) -> dict:
        """Put a part on the bench as near ``front_z_mm`` as it fits."""
        free_z = self.model.free_front_z(part.elements, front_z_mm)
        if free_z is None:
            raise ValueError(f"{part.name!r} does not fit anywhere on the bench")
        new_elements = part.elements_at(free_z)
        if part.instrument is None:
            new_indices = self.model.insert_elements(new_elements, assembly_name=part.name)
        else:
            new_indices = self.model.insert_instrument(
                part.instrument, new_elements, assembly_name=part.name
            )
        placed = {**self.get_design(), "new_element_indices": new_indices}
        if part.note:  # e.g. saved from an instrument RayCrafter no longer has (#453)
            placed["notes"] = [part.note]
        return placed

    # ------------------------------------------------------------------ editing fields, image

    def set_field(
        self,
        field_index: int,
        diameter_mm: float | None = None,
        angle_deg: float | None = None,
        vergence_dioptres: float | None = None,
        offset_mm: float | None = None,
        wavelength_nm: float | None = None,
        colour: str | None = None,
        height_x_mm: float | None = None,
        height_y_mm: float | None = None,
        numerical_aperture: float | None = None,
        round_across_beam: bool | None = None,
        angle_x_deg: float | None = None,
        offset_x_mm: float | None = None,
    ) -> dict:
        """Change any of a field's properties; the ones left out stay as they are.

        A beam (kind "beam") has a diameter, angle, vergence and offset, all at the source
        plane (see ``set_source_gap``), which by default is at the first lens. ``angle_deg``
        and ``offset_mm`` are in y (the side view); ``angle_x_deg`` and ``offset_x_mm`` the
        same out of it (x), as the beams of a tilted galvo from a ZMX file have (0 otherwise).
        The beam's direction is then (tan(angle_x), tan(angle), 1), as Zemax's field angles
        are; many analyses use only its angle to the axis. With
        ``round_across_beam`` true, the diameter is across the beam itself (a laser beam kept
        round by a mirror): a tilted beam is then diameter / cos(angle) tall in the source
        plane. False (default): round in the source plane, as Zemax has it. No effect while
        the fields fill the stop.

        An object point (kind "object_point", see ``set_finite_object``) has heights on the source
        plane and an object-space numerical aperture. Only a field's own kind of property
        can be set. Both have a wavelength and colour.

        ``colour`` is a hex colour such as ``"#ff8800"``, or ``"wavelength"`` for the colour
        of its wavelength. Giving one field a colour switches the design's colour rule to
        "custom" (see ``set_colour_rule``), in which the other fields keep their colours.
        """
        self._check_field_index(field_index)
        numbers = {
            "diameter_mm": diameter_mm,
            "angle_deg": angle_deg,
            "vergence_dioptres": vergence_dioptres,
            "offset_mm": offset_mm,
            "angle_x_deg": angle_x_deg,
            "offset_x_mm": offset_x_mm,
            "wavelength_nm": wavelength_nm,
            "height_x_mm": height_x_mm,
            "height_y_mm": height_y_mm,
            "numerical_aperture": numerical_aperture,
            "round_across_beam": None if round_across_beam is None else bool(round_across_beam),
        }
        light = self.model.state.fields[field_index]
        kind = _field_properties(light)["kind"]
        for name, value in numbers.items():
            if value is None:
                continue
            if name not in _FIELD_PROPERTY_NAMES[kind]:
                raise ValueError(
                    f"Field {field_index} is of kind {kind!r}, which has no {name}; "
                    "use set_finite_object to change the kind of every field"
                )
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if diameter_mm is not None and diameter_mm <= 0:
            raise ValueError("diameter_mm must be positive")
        if numerical_aperture is not None:
            # NA = n sin(theta) in the medium the object is in (``media``).
            state = self.model.state
            wavelength = light.wavelength_nm if wavelength_nm is None else wavelength_nm
            index = media.medium_index(state.medium_at_source(), wavelength)
            if not 0 < numerical_aperture < index:
                raise ValueError(
                    f"numerical_aperture must be above 0 and below {index:.4f}, the index of "
                    "the medium the object is in"
                )
        if wavelength_nm is not None and wavelength_nm <= 0:
            raise ValueError("wavelength_nm must be positive")
        if colour is not None and colour != WAVELENGTH_COLOUR and not is_hex_colour(colour):
            raise ValueError(
                f"colour must be a hex colour such as '#ff8800', or {WAVELENGTH_COLOUR!r}"
            )

        given = {name: value for name, value in numbers.items() if value is not None}
        for name, value in given.items():  # before anything changes
            check_may_set(self.model.state, name, value)
        for name, value in given.items():
            self.model.set_field_value(field_index, name, value)
        if colour is not None:
            chosen = None if colour == WAVELENGTH_COLOUR else colour
            self.model.set_field_colour(field_index, chosen)
        return self.get_design()

    def set_finite_object(self, finite: bool = True) -> dict:
        """Make every field a point of a finite object (``finite``), or a beam.

        Beams are light from an object at infinity: each field is an angle and a width. A
        finite object sits on the source plane (the object plane): each field is a point at
        a height there, sending a cone of numerical aperture ``numerical_aperture`` towards
        the first lens, as the sample of a microscope does. Each field keeps its chief-ray
        angle, wavelength and colour. If the source plane is on the first lens, it is
        unlocked and moved to that lens's front focal plane (or as far as there is room).
        """
        self.model.set_finite_object(finite)
        return self.get_design()

    def add_field(self) -> dict:
        """Add a field (a copy of the selected one) and select it."""
        self.model.add_field()
        return self.get_design()

    def remove_fields(self, field_indices: list[int]) -> dict:
        """Remove fields by index. At least one field always remains."""
        for field_index in field_indices:
            self._check_field_index(field_index)
        self.model.remove_fields(field_indices)
        return self.get_design()

    def set_field_wavelengths(self, wavelengths_nm: list[float]) -> dict:
        """Give every angle (or object point) every one of these wavelengths, in nm.

        Fields that differ only in wavelength are one position: each position becomes one field
        per wavelength given (ordered by position, then by wavelength), so every combination is
        traced. A field at a kept wavelength keeps its values; a new one is a copy of its
        position's first field. With several angles and several wavelengths the colour rule
        becomes "wavelength". Refused if none is given, one is not positive or repeats, or a black
        box or medium has no data there; nothing changes then. One undo step.
        """
        self.model.set_field_wavelengths(wavelengths_nm)
        return self.get_design()

    def select_field(self, field_index: int) -> dict:
        """Choose the field that autofocus, MTF, ray fan and through-focus analyse."""
        self._check_field_index(field_index)
        self.model.select_field(field_index)
        return self.get_design()

    def set_colour_rule(self, rule: str) -> dict:
        """Choose how all the fields are coloured.

        "auto" (the default of a new design): the rule follows the fields, by angle (by
        position for object points) while there is one wavelength and several angles, by
        wavelength otherwise. It colours by wavelength and stops following for good once the
        design has several wavelengths and several angles, and stops when you choose any other rule
        or give a field a colour; ``get_design`` says if it is on (``colour_rule_automatic``).
        "wavelength": by wavelength. "angle": by beam angle, or by position
        for object points; equal ones share a colour. "offset": by beam offset (beams
        only). "custom": each field's own colour (``set_field(colour=...)``); switching to
        it keeps the colours shown, and choosing another rule discards them.
        """
        self.model.set_colour_rule(rule)
        return self.get_design()

    def set_rays_per_field(self, ray_count: int) -> dict:
        """Set how many rays are drawn across every field: an odd number from 3 to 31.

        This changes the ray drawing only (the side view and the report's ray diagram),
        not the spot diagram or any analysis. The default is 5.
        """
        self.model.set_rays_per_field(ray_count)
        return self.get_design()

    def set_source_gap(self, gap_mm: float) -> dict:
        """Set the distance from the source plane to the first lens's front vertex.

        The source plane is where every field is defined: a light source or a
        stop. Every lens and the image plane shift together; the source plane stays put.
        Refused while the gap is locked (it is by default, at 0 mm, so the fields are
        defined at the first lens): unlock it with ``lock_source_gap(locked=False)``.
        """
        self.model.set_source_gap(gap_mm)
        return self.get_design()

    def lock_source_gap(self, locked: bool = True) -> dict:
        """Lock (or unlock) the gap from the source plane to the first lens.

        While locked, the source plane moves with the first lens, keeping its distance.
        While unlocked it stays put, so moving the first lens changes where an angled beam
        lands on it, and lenses cannot be moved in front of it.
        """
        self.model.set_source_gap_locked(bool(locked))
        return self.get_design()

    def set_source_z(self, source_z_mm: float) -> dict:
        """Move the source plane to ``source_z_mm``, between the axis start and the first lens.

        Refused while the gap from the source plane is locked.
        """
        self.model.set_source_z(source_z_mm)
        return self.get_design()

    def put_source_on_focus(self) -> dict:
        """Put the source plane (or the object plane) on
        the front focal point (F) of the first lens or assembly: each beam then leaves it
        collimated, as the start of a 4f scan relay needs, and autofocus can put the image
        plane where the beams cross. Only the source plane moves.

        Refused, changing nothing, while the gap from the source plane is locked or if F is in
        front of the start of the axis.
        """
        self.model.put_source_on_focus()
        return self.get_design()

    def set_image_z(self, image_z_mm: float) -> dict:
        """Put the image plane at ``image_z_mm`` (it must be behind the last lens).

        Refused if the gap to the image plane is locked.
        """
        if self.model.state.elements and self.model.state.image_gap_locked:
            raise ValueError("The gap to the image plane is locked: unlock it to move the image")
        minimum_z = self.model.state.last_back_z() + 1.0
        if not math.isfinite(image_z_mm):
            raise ValueError("image_z_mm must be a finite number")
        if image_z_mm < minimum_z:
            raise ValueError(
                f"The image plane must be at z >= {minimum_z:.1f} mm (behind the lenses)"
            )
        self.model.state.image_z = image_z_mm
        return self.get_design()

    def autofocus(self, criterion: str = "spot") -> dict:
        """Move the image plane to focus the selected field.

        Where the rays come together, it goes to the smallest RMS spot (criterion "spot") or
        the smallest RMS wavefront error ("wavefront"). They differ if there is spherical
        aberration, where "wavefront" often gives more contrast. With a collimated
        output: beams at one angle put it just behind the last element (and, if every beam is
        collimated along the axis and the source gap unlocked, the source plane on the first
        lens); beams at two or more angles put it at the image of the source plane, where
        they cross (a 4f system's tube lens focal plane). Otherwise there is nowhere to
        focus, which is an error, and nothing is moved.
        """
        if not self.model.state.focusing_elements:
            raise ValueError("There are no lenses to focus")
        self.model.autofocus(criterion=criterion)
        return self.get_design()

    def optimise_gap(
        self,
        element: int | str,
        goal: str,
        apply: bool = True,
        lock: bool = False,
        flip_if_better: bool = False,
        measure_after_element: int | str | None = None,
    ) -> dict:
        """Find (and by default set) the gap behind an element that best meets a goal.

        ``goal`` is "collimate" (the rays leaving the last lens, or the lens given by
        ``measure_after_element``, are parallel; merit is their RMS angle in µrad; later
        lenses and the image plane move together) or "focus" (the
        smallest RMS spot on the image plane, which stays put; merit in µm). After collimating
        the system's output the image plane goes where ``autofocus`` would put it for a
        collimated output. Real rays of the
        selected field are used. ``element`` -1 means the gap from the source plane. The
        gap must be unlocked and not the gap to the image plane (use autofocus for that).
        Gaps that clip rays are never chosen. The result's ``optimisation`` gives the gap
        and merit before and after, and ``at_bound`` (true if the best gap is at an end of
        the allowed range, so there may be no real solution). With ``apply`` false the bench
        is not changed; with ``lock`` true the gap is locked afterwards.

        ``measure_after_element`` (collimate only) names a lens behind the gap after which
        the light is measured; lenses behind it are ignored. Give the next element (0 for
        the source gap) to collimate the light leaving the next lens, e.g. to put a source at
        the first lens's focus before placing the others. By default it is the last lens.

        Each lens next to the gap is also tried turned round (a lens the wrong way round
        cannot be fixed by spacing). If that is clearly better, ``flip_element_index``,
        ``flipped_gap_mm`` and ``flipped_merit`` say so; with ``flip_if_better`` true that
        lens is then flipped and its gap applied. Lenses are never flipped otherwise.
        """
        element_index = (
            SOURCE_GAP_INDEX if element == SOURCE_GAP_INDEX else self._element_index(element)
        )
        measure_after_element_index = (
            None if measure_after_element is None else self._element_index(measure_after_element)
        )
        result = self.model.optimise_gap(element_index, goal, measure_after_element_index)
        if apply:
            flip = bool(flip_if_better) and result.flip_element_index is not None
            self.model.apply_gap_optimisation(result, lock=bool(lock), flip=flip)
        optimisation = {
            name: json_number(value) if isinstance(value, float) else value
            for name, value in asdict(result).items()
        }
        return {**self.get_design(), "optimisation": optimisation}

    # ------------------------------------------------------------------ files

    def new_design(self, discard_unsaved: bool = False, example: str | None = None) -> dict:
        """Start again with an empty bench (no lenses, one default field), or an example.

        ``example`` names a design to start from instead: "Galilean beam expander",
        "Galilean telescope", "Keplerian telescope", "4f scan system" or "Basic
        microscope" (two paraxial lenses, imaging a finite object). See
        ``raycrafter.core.examples``.
        """
        self._check_nothing_to_lose(discard_unsaved)
        if example is None:
            self.model.new_design()
        elif example in EXAMPLES:
            self.model.new_design_from_example(example)
        else:
            raise ValueError(f"There is no example {example!r}; there are {list(EXAMPLES)}")
        return self.get_design()

    def save_project(self, file_path: str | None = None, forget_import: bool = False) -> dict:
        """Save the whole design as a RayCrafter project (.raycrafter), keeping everything.

        Without ``file_path`` it saves to the project file last saved or opened. This is how
        to save a design: a Zemax file (``save_zmx``) loses fields and assemblies. With
        ``forget_import`` the project no longer keeps the Zemax file the design was imported
        from, nor the design as imported; only do this if the user asks.
        """
        try:
            saved_path = self.model.save_project(file_path, forget_import=forget_import)
        except OSError as error:
            raise ValueError(f"Could not save {file_path}: {error}") from error
        return {"saved_to": str(saved_path)}

    def load_project(self, file_path: str, discard_unsaved: bool = False) -> dict:
        """Replace the design with a saved RayCrafter project (.raycrafter). Returns the
        design, and ``notes`` on anything put right as the file was read (if any)."""
        self._check_nothing_to_lose(discard_unsaved)
        try:
            notes = self.model.load_project(file_path)
        except ProjectFileError as error:
            raise ValueError(f"Could not open {file_path}: {error}") from error
        design = self.get_design()
        if notes:
            design["notes"] = notes
        return design

    def load_zmx(self, file_path: str, discard_unsaved: bool = False) -> dict:
        """Import a Zemax .zmx file in place of the design. Returns the design and any notes.

        The imported design has no project file until ``save_project`` is called.
        """
        self._check_nothing_to_lose(discard_unsaved)
        try:
            notes = self.model.load_zmx(file_path)
        except (ZmxImportError, OSError) as error:
            raise ValueError(f"Could not load {file_path}: {error}") from error
        return {**self.get_design(), "notes": notes}

    def reimport_original_zmx(self, discard_changes: bool = False) -> dict:
        """Import the Zemax file this design came from again, with the current importer.

        Only a design imported from a .zmx file has its original (see ``imported_from`` in
        ``get_design``). Only the bench is replaced, by a fresh import of that file: the project
        file and named designs stay, and undo brings the old bench back. Returns the design and
        any notes. If the design has been changed since it was imported, this is refused (those
        changes would be lost) unless ``discard_changes`` is true.
        """
        try:
            notes = self.model.reimport_original_zmx(discard_changes)
        except ZmxImportError as error:
            raise ValueError(f"Could not re-import the original file: {error}") from error
        return {**self.get_design(), "notes": notes}

    def save_zmx(self, file_path: str) -> dict:
        """Export the design to a Zemax .zmx file.

        This does not save the design (``has_unsaved_changes`` stays true). A ZMX file cannot
        hold all of a design: ``left_out`` lists what this one lacks (other fields' widths,
        assemblies, the detector, ...), which is lost on loading it again. Tell the user, and
        use ``save_project`` to keep everything. A design that the file format cannot hold is
        refused with the reason.
        """
        try:
            left_out = self.model.save_zmx(file_path)
        except OSError as error:
            raise ValueError(f"Could not save {file_path}: {error}") from error
        return {"saved_to": file_path, "left_out": left_out}

    def save_step(self, file_path: str, ray_rings: int = 0) -> dict:
        """Export the lenses, mirrors and if asked the rays, to a STEP file for a CAD tool.

        Each glass element is an exact solid, in mm. With no mirrors z is along the optical
        axis; with them the file is in space, each lens and mirror where the folded path puts
        it (see ``get_position_in_space``). A fold mirror is a thin plate behind its face, a
        curved mirror a solid with its real curved face. Returns the file written, the number
        of glass solids (``solid_count``), of mirrors (``mirror_count``, flat and curved) and
        of rays (``ray_count``), and what was left out (paraxial lenses, apertures and the
        detector). Edge flats and chamfers are not modelled. Needs the
        optional CAD library, ``pip install "raycrafter[cad]"``. This does not save the
        design.

        With ``ray_rings`` from 1 to 6, each field's rays are added as thin solid rods: its
        central ray and that many rings of rays about it (1 ring is 7 rays, 3 are 37).
        """
        export = self.model.save_step(file_path, ray_rings)
        return {
            "saved_to": str(export.file_path),
            "solid_count": export.solid_count,
            "ray_count": export.ray_count,
            "mirror_count": export.mirror_count,
            "left_out": export.left_out,
        }

    # ------------------------------------------------------------------ helpers

    def _place(self, new_element: AnyElement, front_z_mm: float, no_room_message: str) -> dict:
        """Put an element not yet on the bench into the free position nearest ``front_z_mm``."""
        free_z = self.model.free_front_z([new_element], front_z_mm)
        if free_z is None:
            raise ValueError(f"{no_room_message} on the bench")
        new_element.z = free_z
        new_element_index = self.model.insert_element(new_element)
        return {**self.get_design(), "new_element_index": new_element_index}

    def _catalog_entry(self, part_number: str, vendor: str | None = None) -> CatalogEntry:
        """The catalogue entry for a part number, or a ValueError that suggests a search."""
        try:
            return self.model.catalog.find(part_number, vendor)
        except ValueError as error:
            raise ValueError(f"{error}; use search_lenses to find one") from error

    @staticmethod
    def _lens_summary(entry: CatalogEntry, full_notes: bool = True) -> dict:
        """The catalogue facts about a lens that matter when choosing one.

        A design whose source states its object side (the patent objectives, #318) also has
        ``numerical_aperture``, ``working_distance_mm``, ``immersion`` (the medium for the gap
        on its front), ``apertures_derived`` and ``notes`` (only their first sentence
        unless ``full_notes``); other lenses do not. A design with a ``provenance`` (patent
        objectives, black boxes) says it. A rectangular lens has ``rectangle_mm`` (width,
        height), and a cylindrical one ``cylindrical`` (#365). An off-axis parabola (#481), a
        mirror, has ``mirror`` true, its ``reflected_focal_length_mm`` (the ``focal_length_mm``),
        ``parent_focal_length_mm``, ``off_axis_deg`` and ``sources``; place it with ``add_mirror``.
        """
        summary: dict = {
            "part_number": entry.part_number,
            "vendor": entry.vendor,
            "description": entry.description,
            "mount_type": entry.mount_type,
            "focal_length_mm": json_number(entry.focal_length),
            "clear_diameter_mm": json_number(entry.clear_diameter_mm),
            "category": entry.category,
            "family": entry.family,
            "coating": entry.coating,
        }
        stated = {
            "numerical_aperture": entry.numerical_aperture,
            "working_distance_mm": entry.working_distance_mm,
            "immersion": entry.immersion,
            "apertures_derived": entry.apertures_derived,
            "provenance": entry.provenance,
            "notes": entry.notes if full_notes else first_sentence(entry.notes),
        }
        summary.update({key: value for key, value in stated.items() if value})
        if entry.rectangle_mm is not None:
            # A rectangular lens: its clear diameter above is its height (#365).
            summary["rectangle_mm"] = [json_number(size) for size in entry.rectangle_mm]
        if entry.category == CYLINDRICAL_LENSES:
            # Its focal length is that of its power section, along y until it is turned
            # (set_lens_rotation); it has no power in the other.
            summary["cylindrical"] = True
        if entry.off_axis is not None:
            summary.update(
                mirror=True,
                reflected_focal_length_mm=json_number(entry.focal_length),
                parent_focal_length_mm=json_number(entry.off_axis.parent_focal_length_mm),
                off_axis_deg=entry.off_axis.off_axis_deg,
                sources=list(entry.off_axis.sources),
            )
        return summary

    def _element_index(self, element: int | str) -> int:
        """The index of an element given as an index or an id (``OpticalState.element_index``)."""
        return self.model.state.element_index(element)

    def _check_field_index(self, field_index: int) -> None:
        field_count = len(self.model.state.fields)
        if not 0 <= field_index < field_count:
            raise ValueError(f"There is no field {field_index}; there are {field_count} field(s)")

    def _check_nothing_to_lose(self, discard_unsaved: bool) -> None:
        """Refuse to throw away unsaved work unless the agent says that is intended."""
        if self.model.has_unsaved_changes() and not discard_unsaved:
            raise ValueError(
                "The design has unsaved changes. Call save_project first, or pass "
                "discard_unsaved=true to throw them away."
            )
