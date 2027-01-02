"""The operations an AI agent can perform on a lens bench.

``DesignTools`` wraps one ``OpticalModel``. Every method returns a dictionary of plain Python
values (numbers, strings, lists) so that it can be sent as JSON, and raises ``ValueError`` with
a message the agent can act on when a request makes no sense. This module does not import the
MCP library or Qt, so the same tools serve the MCP server and the open window's link
(``raycrafter.gui.agent_link``). Many of the methods come from mixins in their own modules
(``window_tools``, ``field_tools``, ...); the tool names are in ``tool_names``.

Conventions: element and field indices start at 0 and follow the order along the axis
(elements: lenses, apertures, mirrors and obstructions) or the order in ``get_design``
(fields); distances are in mm, angles in degrees, vergence in dioptres (1/m), wavelengths in nm.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict

from raycrafter.control.aberrated_lens_tools import AberratedLensTools, aberration_properties
from raycrafter.control.analysis_tools import AnalysisTools, json_number
from raycrafter.control.collar_tools import CollarTools, collar_properties
from raycrafter.control.collimation_tools import CollimationTools
from raycrafter.control.cube_tools import CubeTools, cube_properties
from raycrafter.control.cylinder_tools import CylinderTools, cylinder_properties
from raycrafter.control.detector_tools import DetectorTools, detector_properties
from raycrafter.control.field_tools import FieldTools, field_properties
from raycrafter.control.file_tools import FileTools
from raycrafter.control.fold_mirror_tools import FoldMirrorTools
from raycrafter.control.gap_search_tools import GapSearchTools
from raycrafter.control.glass_tools import GlassTools
from raycrafter.control.image_tools import ImageTools
from raycrafter.control.instrument_tools import InstrumentTools, instrument_properties
from raycrafter.control.label_tools import LabelTools
from raycrafter.control.lens_coating_tools import LensCoatingTools, coating_properties
from raycrafter.control.lens_swap_tools import LensSwapTools
from raycrafter.control.medium_tools import MediumTools, medium_properties, says_where_medium_ends
from raycrafter.control.mirror_tools import (
    MirrorTools,
    light_guide_properties,
)
from raycrafter.control.named_design_tools import NamedDesignTools
from raycrafter.control.objective_tools import ObjectiveTools
from raycrafter.control.obstruction_tools import ObstructionTools
from raycrafter.control.parts_list_tools import PartsListTools
from raycrafter.control.phantom_tools import PhantomTools, phantom_properties
from raycrafter.control.plane_tools import PlaneTools, evaluation_plane_properties
from raycrafter.control.plate_tilt_tools import PlateTiltTools, tilt_properties
from raycrafter.control.polarisation_part_tools import PolarisationPartTools
from raycrafter.control.polarisation_tools import PolarisationTools, plate_properties
from raycrafter.control.polychromatic_tools import PolychromaticTools
from raycrafter.control.return_pass_tools import ReturnPassTools, return_pass_properties
from raycrafter.control.scanner_tools import ScannerTools
from raycrafter.control.search_results_tools import SearchResultsTools
from raycrafter.control.singlet_tools import SingletTools
from raycrafter.control.stop_tools import StopTools, stop_properties
from raycrafter.control.sweep_tools import SweepTools
from raycrafter.control.tolerance_tools import ToleranceTools
from raycrafter.control.user_part_tools import UserPartTools
from raycrafter.control.wavefront_tools import WavefrontTools
from raycrafter.control.window_tools import WindowTools, window_properties
from raycrafter.core import cage_cubes, gap_optimisation, return_pass
from raycrafter.core.cylinders import rectangle_of_sides
from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.element_drawing import black_box_facing
from raycrafter.core.fold_path import is_folded
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_apertures import input_stop_diameter_mm
from raycrafter.core.own_focus import ignores_field_curvature
from raycrafter.core.scanners import fast_mirror, has_scanners, part_limit_deg
from raycrafter.core.state import (
    AnyElement,
    MirrorScan,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
    PolarisationKind,
    state_to_dict,
)
from raycrafter.core.windows import is_window
from raycrafter.lenscatalog import vendors
from raycrafter.lenscatalog.catalog import CYLINDRICAL_LENSES, CatalogEntry
from raycrafter.lenscatalog.selection import search_catalog
from raycrafter.report import figures

DEFAULT_SEARCH_LIMIT = 20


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
            "diameter_mm": element.diameter_mm,  # null while open, and for a rectangle
            "rectangle_mm": None if element.rectangle_mm is None else list(element.rectangle_mm),
            "is_open": element.is_open,
        }
    if isinstance(element, PlacedMirror):
        return {
            "type": "curved_mirror" if element.is_curved else "fold_mirror",
            "incidence_deg": element.incidence_deg,
            "tilt_deg": element.tilt_deg,  # of a flat mirror at incidence 0 (#588)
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
            # The catalogue mirror it is (#481, #534); null for a mirror made by hand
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
        # The glass's outside size, by which it is drawn and spaced (#145); a rectangular
        # lens's is its height, and the clear one where no other is known
        "outside_diameter_mm": json_number(2.0 * element.outside_semi_diameter_mm),
        "flipped": element.flipped,
        "paraxial_focal_length_mm": element.paraxial_focal_length_mm,
        "is_window": is_window(element),
        "is_black_box": element.is_black_box,
        "objective": None if element.objective is None else element.objective.to_dict(),
        "sine_condition": element.sine_condition,
        "provenance": element.provenance or None,
        "discontinued": vendors.is_discontinued(element.part_number, element.vendor),
        "reversed": element.is_black_box and element.flipped,
        "facing": black_box_facing(element),
        "input_stop_diameter_mm": input_stop_diameter_mm(element),
        "window": window_properties(element),
        "beam_splitter_cube": cube_properties(element),
        "polarisation_plate": plate_properties(element),
        "correction_collar": collar_properties(element),
        **cylinder_properties(element),
        **tilt_properties(element),
    }


class DesignTools(
    AberratedLensTools,
    ObjectiveTools,
    AnalysisTools,
    CollarTools,
    CollimationTools,
    DetectorTools,
    PartsListTools,
    FoldMirrorTools,
    ScannerTools,
    ObstructionTools,
    MirrorTools,
    GlassTools,
    NamedDesignTools,
    PlaneTools,
    StopTools,
    LabelTools,
    LensCoatingTools,
    InstrumentTools,
    ReturnPassTools,
    MediumTools,
    SweepTools,
    WavefrontTools,
    WindowTools,
    CubeTools,
    PolarisationPartTools,
    PolarisationTools,
    PolychromaticTools,
    ImageTools,
    ToleranceTools,
    PhantomTools,
    SingletTools,
    CylinderTools,
    PlateTiltTools,
    GapSearchTools,
    LensSwapTools,
    SearchResultsTools,
    FieldTools,
    UserPartTools,
    FileTools,
):
    """What an agent can ask of one ``OpticalModel``.

    Parameters
    ----------
    model : OpticalModel
        The bench to read and edit.
    """

    def __init__(self, model: OpticalModel) -> None:
        self.model = model
        # Called once a tool has placed the image plane itself, for a front end that would
        # otherwise move it: the window's "Lock focus" (#515, ``gui.agent_link``).
        self.image_plane_placed: Callable[[], None] = lambda: None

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
        variable apertures (``type`` "aperture"; ``is_open`` while it blocks nothing, else it has
        a ``diameter_mm`` or a ``rectangle_mm``, see ``set_aperture``) and flat fold mirrors (``type``
        "fold_mirror"; ``incidence_deg`` 0 is a flat mirror at normal incidence, sending the light
        back, at twice its ``tilt_deg`` if it has one; with ``incidence_deg``, ``turn_deg``, ``shape``, ``diameter_mm``,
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
        mirror, or a beam splitter cube that turns the light. ``instruments`` lists
        the live instruments (``add_instrument``): each one's
        ``id`` (its assembly's), ``kind``, ``name``, ``element_indices``, ``inputs`` and
        ``results``. ``return_passes`` says where a mirror sends the light back through the
        elements in front of it (``send_light_back``): ``mirror_index``, ``first_pass_indices`` and
        ``return_indices``. ``return_of`` is then, for an element of the way back, the ``id`` of
        the same part on the first pass; null for every other element.

        A glass window (``add_window``) is a lens (``type`` "lens") with ``is_window`` true and
        its ``window`` spec (``diameter_mm``, null if it has a ``rectangle_mm``, ``thickness_mm``, ``material``,
        ``material_label``, ``coating``); ``window`` is null for any other element. A
        beam splitter cube (``add_beam_splitter_cube``) is a square window whose
        ``beam_splitter_cube`` holds ``size_mm``, ``side_deg``, ``turns``, ``turns_back`` and how it
        shares the light, and a wave plate or polariser (``add_polarisation_plate``) a round one
        whose ``polarisation_plate`` holds ``kind``, ``axis_deg``, ``design_wavelength_nm`` and
        ``extinction_ratio`` (both null for any other element). Each
        element's ``medium_after`` is what fills the gap behind it (``name`` and ``label``,
        "air" unless ``set_gap_medium`` filled it), so behind the last element it is the
        medium the image is in, also given as ``image_medium``; ``source.medium`` fills the gap
        from the source plane (``set_source_medium``).

        ``coating`` is how a lens of real glass is coated, from the catalogue or as set by
        ``set_lens_coating`` ("Unknown" if neither says: it is then taken as uncoated), and
        ``can_set_coating`` whether that tool can set it; ``coating`` is null for any other
        element, and for a window, whose own is in ``window``.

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
        its diameter as ``input_stop_diameter_mm`` (so has the Cousa from its published lenses;
        null for any other element): rays beyond
        it are stopped, though ``semi_aperture_mm`` is the box's drawn size.

        The Cousa from its published lenses has a ``correction_collar`` (``set_correction_collar``):
        the ``cover_glass_mm`` at its mark and the ``gap_mm`` it stands for, with their ranges; null
        for every other element.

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
        (``set_emitter``). ``unscattered_rays`` says what the fields, its unscattered rays, fill
        (null with no phantom).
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
                **coating_properties(element, self.model.catalog),
                "aberrations": aberration_properties(element, wavelength_nm),
                "surface_range": list(state.surface_range(index))
                if element.surface_count
                else None,
                "is_stop": element.is_stop,
                "is_back_aperture": element.is_back_aperture,
                "return_of": return_pass.return_of(state, index),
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
                **field_properties(light),
                "selected": index == state.selected_field_index,
            }
            for index, light in enumerate(state.fields)
        ]
        source_gap = self.model.source_gap()
        return {
            "elements": elements,
            "folded": is_folded(state),
            "fields": fields,
            "rays_per_field": state.rays_per_field,
            "colour_rule": str(state.colour_rule),
            "colour_rule_automatic": state.colour_rule_automatic,
            "ignores_field_curvature": ignores_field_curvature(state),
            "ignores_field_curvature_automatic": state.ignore_field_curvature is None,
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
            "image_conic": state.image_conic,
            "image_aspheric_coefficients": list(state.image_aspheric_coefficients),
            "image_semi_aperture_mm": state.image_semi_aperture_mm,
            "evaluation_plane": evaluation_plane_properties(self.model),
            "detector": detector_properties(state.detector),
            "stop": stop_properties(state),
            "scan_pattern": str(state.scan_pattern),
            # The scanning mirror the sweeps turn (``scanners.fast_mirror``), by name; null
            # without scanners
            "fast_scanner": fast_scanner_name(state),
            "instruments": instrument_properties(state),
            "return_passes": return_pass_properties(state),
            "light_guide": light_guide_properties(self.model),
            "beam_profile": str(state.beam_profile),
            "gaussian_fill_factor": state.gaussian_fill_factor,
            "source_polarisation": {
                "kind": str(state.source_polarisation.kind),
                "angle_deg": state.source_polarisation.angle_deg
                if state.source_polarisation.kind == PolarisationKind.LINEAR
                else None,
            },
            "source_power_mw": state.source_power_mw,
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
        """Catalogue lenses matching all the given filters, shortest |focal length| first. The
        discontinued ones (``discontinued`` true; still usable) come after all the others, unless
        ``query`` is the start of their part number; ``discontinued_matches`` counts them, as
        ``limit`` may leave them out.

        ``query`` is matched (case-insensitively) against the part number, family, coating,
        vendor and description. The catalogue also has mirrors, each with ``mirror`` true:
        concave and convex ones used on axis (category "Mirrors"), and off-axis parabolas
        (category "Off-axis parabolas", e.g. query "OAP"), whose ``focal_length_mm`` is the
        reflected focal length. Place one with ``add_mirror`` or ``insert_mirror``
        (``part_number``), not ``add_lens``.
        ``min_diameter_mm`` is the smallest outside diameter: 25.4 finds the 1 inch lenses. Each
        lens has both sizes: ``outside_diameter_mm``, and ``clear_diameter_mm``, beyond which it
        stops light (less for most of Edmund's; equal where the whole glass is clear or only one
        size is known). ``stated_clear_aperture_mm`` is given where the vendor guarantees less
        than passes (Thorlabs, usually 90 %): keep the beam within it, as a mount may cover the
        rest. It is the diameter, or a rectangular lens's [width, height].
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
            "discontinued_matches": sum(entry.discontinued for entry in matches),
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
        (``immersion_warnings``), and any lens with 1 % or more of a field's light outside the
        clear aperture its vendor states: that light is traced on, but the lens's quality is not
        guaranteed there and a mount may block it.

        The focal lengths and f-number are null for an afocal system, such as a beam expander,
        or one that is afocal but for a small error in its spacing.

        Each spot's rays_transmitted is how many rays of its pattern get through, of the
        rays_launched that are part of the beam (all of the pattern, but for rays that pass
        beside a scanner's face the beam overfills).

        With a light guide, ``spots`` is empty and ``core_image`` gives the RMS radius and
        centroid of the image of its whole core.

        Each spot's airy_half_widths_um is its first dark ring's half widths (x, y): equal for a
        design of revolution, whose airy_radius_um they are; with a cylindrical lens the ring is
        an ellipse and airy_radius_um is null (#477). With Gaussian light (``set_beam_profile``)
        these are the *equivalent* Airy radius: the Airy radius of an evenly lit pupil whose
        spot is as wide (FWHM) as that of the Gaussian pupil, so larger (1.10 times
        for a beam cut at its 1/e^2 radius, less where an aperture cuts it closer in);
        airy_radius_name says which it is, "Airy radius" or
        "Equivalent Airy radius".

        With a cylindrical lens (#365) the focal lengths, magnification and f-number are
        those of the y-z section, the one the side view shows, and ``sections`` gives the
        effective and back focal lengths, magnification and f-number of the y-z (``y``) and
        x-z (``x``) sections, and whether the focal lengths differ.
        """
        state = self.model.state
        summary = compute_design_summary(
            state,
            self.model.trace_fast(),
            None if self.model.evaluation_z() is None else self.model.trace_at_evaluation_plane(),
        )
        spot_results = [
            {
                "field_index": index,
                "rms_radius_um": json_number(rms),
                "airy_radius_um": None if airy is None else json_number(airy),
                "airy_half_widths_um": None
                if half_widths is None
                else [json_number(half_width) for half_width in half_widths],
                "rays_transmitted": rays,
                "rays_launched": launched,
                "chief_ray_image_mm": [json_number(x), json_number(y)],
            }
            for index, (rms, airy, half_widths, rays, launched, (x, y)) in enumerate(
                zip(
                    summary.rms_spot_radius_um,
                    summary.airy_radius_um,
                    summary.airy_half_widths_um,
                    summary.rays_transmitted,
                    summary.rays_launched,
                    summary.chief_ray_image_mm,
                    strict=True,
                )
            )
        ]

        def number(value: float | None) -> float | None:
            return None if value is None else json_number(value)

        core_image = {}
        if summary.core_image_centroid_mm is not None:
            core_image = {
                "core_image": {
                    "rms_radius_um": number(summary.core_image_rms_radius_um),
                    "centroid_mm": [json_number(each) for each in summary.core_image_centroid_mm],
                },
                "note": "A light guide: its core is imaged as a whole, so there are no spots of "
                "single points (core_image).",
            }
        return {
            "effective_focal_length_mm": number(summary.effective_focal_length_mm),
            "back_focal_length_mm": number(summary.back_focal_length_mm),
            "magnification": number(summary.magnification),
            "f_number": number(summary.f_number),
            "transmitted_beam_diameter_mm": number(summary.transmitted_beam_diameter_mm),
            "beam_is_clipped": summary.beam_is_clipped,
            "image_z_mm": json_number(summary.image_z_mm),
            "evaluation_plane_z_mm": summary.evaluation_plane_z_mm,
            "airy_radius_name": summary.airy_radius_name,
            "spots": spot_results,
            **core_image,
            **self._section_summary(),
            "warnings": summary.warnings,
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

    @says_where_medium_ends
    def add_lens(self, part_number: str, vendor: str | None = None) -> dict:
        """Place a catalogue lens just after the last lens (the image plane moves if needed).

        ``vendor`` is needed only if two vendors use the part number. The result includes
        ``new_element_index``. A complete design (vendor "Other") put on a bench with no
        aperture stop becomes the stop, at its own iris, and the fields are set to fill it
        (``set_fields_fill_stop`` turns that off). An immersion objective (``get_lens`` gives
        its ``immersion``) brings no medium: fill the gap on its front with it, the source gap
        (``set_source_medium``) if it faces the source, the gap after it (``set_gap_medium``)
        if turned round; ``get_summary`` warns until then. A collimating asphere whose design
        includes a laser diode's window comes with that window, locked to it as an assembly
        named after the part; ``new_element_index`` is the lens's.
        """
        entry = self._catalog_entry(part_number, vendor)
        new_lens = self.model.add_lens(entry.part_number, entry.vendor)
        return {**self.get_design(), "new_element_index": self._index_of(new_lens)}

    @says_where_medium_ends
    def insert_lens(self, part_number: str, front_z_mm: float, vendor: str | None = None) -> dict:
        """Place a catalogue lens with its front vertex as near ``front_z_mm`` as fits.

        Lenses never overlap, so the lens goes into the nearest gap it fits in. ``vendor`` is
        needed only if two vendors use the part number. The result includes
        ``new_element_index``. An immersion objective brings no medium: fill the gap on its
        front, as for ``add_lens``; ``get_summary`` warns until then.
        """
        entry = self._catalog_entry(part_number, vendor)
        try:
            new_lens = self.model.insert_lens(entry.part_number, front_z_mm, entry.vendor)
        except ValueError as error:
            if "no room" in str(error):
                raise ValueError(f"{part_number} does not fit anywhere on the bench") from error
            raise
        return {**self.get_design(), "new_element_index": self._index_of(new_lens)}

    @says_where_medium_ends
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
            return self._append(new_lens)
        return self._place(new_lens, front_z_mm, "A paraxial lens does not fit anywhere")

    @says_where_medium_ends
    def add_aperture(
        self,
        front_z_mm: float | None = None,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
    ) -> dict:
        """Put a variable aperture (an iris) on the bench.

        With no size it is open: it follows the rays and blocks none. With a ``diameter_mm``
        (0 is totally closed) it blocks the rays outside that diameter; with ``width_mm`` (along
        x) and ``height_mm`` (along y) instead, those outside that rectangle, centred on the
        axis. With no
        ``front_z_mm`` it goes just after the last element; otherwise into the free position
        nearest that z. Unlike a lens, it may go into a locked gap or inside an assembly,
        which does not move anything else. The result includes ``new_element_index``. With
        beams, an aperture may stand in front of the source plane; with object points it may
        not.
        """
        rectangle_mm = None
        if width_mm is not None or height_mm is not None:
            rectangle_mm = rectangle_of_sides(width_mm, height_mm, what="aperture")
        if front_z_mm is None:
            self.model.add_aperture(diameter_mm, rectangle_mm)
            return {**self.get_design(), "new_element_index": len(self.model.state.elements) - 1}
        new_aperture = self.model.make_aperture(front_z_mm, diameter_mm, rectangle_mm)
        return self._place(new_aperture, front_z_mm, "An aperture does not fit anywhere")

    def set_aperture(
        self,
        element: int | str,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
    ) -> dict:
        """Set an aperture's size in mm, or open it (no size given).

        ``diameter_mm`` makes it round (0 is totally closed); ``width_mm`` (along x) and
        ``height_mm`` (along y) make it a rectangle centred on the axis (one of them is enough if
        it is one already). An open aperture follows the rays and blocks none of them; a set one
        keeps its size and blocks whatever falls outside it. The aperture stop has to be round.
        """
        element_index = self._element_index(element)
        if width_mm is None and height_mm is None:
            self.model.set_aperture_diameter(element_index, diameter_mm)
        elif diameter_mm is not None:
            raise ValueError("Give an aperture a diameter, or a width and height, not both")
        else:
            self.model.set_aperture_rectangle(element_index, width_mm, height_mm)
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
        if element_index == len(self.model.state.elements) - 1:
            self.image_plane_placed()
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
        """Turn a lens round. No effect on paraxial lenses or lenses in an assembly. A datasheet
        objective turned round sends light to a sample behind it (``add_objective``).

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
        state = self.model.state
        if state.elements[return_pass.part_index(state, element_index)].assembly_id is None:
            raise ValueError("This lens is in no assembly; use flip_lens to flip it")
        self.model.flip_assembly(element_index)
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
        """Put the source plane (or the object plane) on the front focal point (F) of the first
        lens or assembly: each beam then leaves it collimated, as the start of a 4f scan relay
        needs, and autofocus can put the image plane where the beams cross.

        With a scanning mirror in front of every lens, it is that scanner which moves (a
        close-coupled pair by its midpoint, both mirrors together); otherwise only the source
        plane does. With a tissue phantom it is the emitter that goes on F, not the tissue's top:
        the middle of its thickness, where its unscattered rays look to come from once refracted
        at the top (their smallest spot, so that autofocus agrees). The tissue moves, with the
        coverslip on it. Before a black-box scan lens (by itself, not turned round) the scanner goes
        to the vendor's scan mirror position, the scan plane, which is not quite F.

        Refused, changing nothing, while a locked gap holds what would move to the lens, or if
        it cannot get to F (the start of the axis, or something in the way).
        """
        self.model.put_source_on_focus()
        return self.get_design()

    def set_image_z(self, image_z_mm: float) -> dict:
        """Put the image plane at ``image_z_mm`` (it must be behind the last lens).

        Refused if the gap to the image plane is locked.
        """
        self.model.set_image_z(image_z_mm)
        self.image_plane_placed()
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

        With the gap to the image plane locked (``lock_gap``) and a cover glass (a window) in
        front of it, the glass and the image plane move together instead, as a sample under a
        microscope: the water between them keeps its thickness.
        """
        if not self.model.state.focusing_elements:
            raise ValueError("There are no lenses to focus")
        self.model.autofocus(criterion=criterion)
        self.image_plane_placed()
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
            if goal == gap_optimisation.FOCUS:  # for the image plane where it is
                self.image_plane_placed()
        optimisation = {
            name: json_number(value) if isinstance(value, float) else value
            for name, value in asdict(result).items()
        }
        return {**self.get_design(), "optimisation": optimisation}

    # ------------------------------------------------------------------ helpers

    def _append(self, new_element: AnyElement) -> dict:
        """Put an element not yet on the bench just after the last one, as ``add_lens`` does
        (refused while the gap to the image plane is locked)."""
        new_element_index = self.model.append_element(new_element)
        return {**self.get_design(), "new_element_index": new_element_index}

    def _index_of(self, element: AnyElement) -> int:
        """Where an element on the bench is in its list."""
        return next(i for i, each in enumerate(self.model.state.elements) if each is element)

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
        objectives, black boxes) says it. A part its maker no longer sells has ``discontinued``
        true (it can still be placed). A rectangular lens has ``rectangle_mm`` (width,
        height), and a cylindrical one ``cylindrical`` (#365). An off-axis parabola (#481), a
        mirror, has ``mirror`` true, its ``reflected_focal_length_mm`` (the ``focal_length_mm``),
        ``parent_focal_length_mm``, ``off_axis_deg`` and ``sources``; a curved mirror used on
        axis (#534) has ``mirror`` true, ``radius_mm`` (+ concave), ``conic`` and ``sources``.
        Place either with ``add_mirror``.
        """
        summary: dict = {
            "part_number": entry.part_number,
            "vendor": entry.vendor,
            "description": entry.description,
            "mount_type": entry.mount_type,
            "focal_length_mm": json_number(entry.focal_length),
            "clear_diameter_mm": json_number(entry.clear_diameter_mm),
            "outside_diameter_mm": json_number(entry.glass_diameter_mm),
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
            "discontinued": entry.discontinued,
            "notes": entry.notes if full_notes else first_sentence(entry.notes),
        }
        summary.update({key: value for key, value in stated.items() if value})
        if entry.stated_clear_mm is not None:  # less than passes light (#145)
            summary["stated_clear_aperture_mm"] = [
                json_number(size) for size in entry.stated_clear_mm
            ]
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
        if entry.on_axis is not None:
            summary.update(
                mirror=True,
                radius_mm=json_number(entry.on_axis.radius_mm),
                conic=entry.on_axis.conic,
                sources=list(entry.on_axis.sources),
            )
        return summary

    def _element_index(self, element: int | str) -> int:
        """The index of an element given as an index or an id (``OpticalState.element_index``)."""
        return self.model.state.element_index(element)
