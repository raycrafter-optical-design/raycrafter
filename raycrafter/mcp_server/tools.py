"""The operations an AI agent can perform on a lens bench.

``DesignTools`` wraps one ``OpticalModel``. Every method returns a dictionary of plain Python
values (numbers, strings, lists) so that it can be sent as JSON, and raises ``ValueError`` with
a message the agent can act on when a request makes no sense. This module does not import the
MCP library or Qt, so the same tools can later be pointed at the model inside a running GUI.

Conventions: element and field indices start at 0 and follow the order along the axis
(elements: lenses and apertures) or the order in ``get_design`` (fields); distances are in mm,
angles in degrees, vergence in dioptres (1/m), wavelengths in nm.
"""

from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np

from raycrafter.core import analysis
from raycrafter.core.examples import EXAMPLES
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.model import INITIAL_LENS_Z, LENS_GAP_MM, OpticalModel
from raycrafter.core.placement import lens_offset_mm
from raycrafter.core.project_file import ProjectFileError
from raycrafter.core.state import (
    AnyElement,
    AnyField,
    ObjectPoint,
    PlacedAperture,
    PlacedLens,
    state_to_dict,
)
from raycrafter.core.zmx_import import ZmxImportError
from raycrafter.lenscatalog.catalog import CatalogEntry
from raycrafter.lenscatalog.selection import search_catalog
from raycrafter.mcp_server.collimation_tools import CollimationTools
from raycrafter.mcp_server.detector_tools import DetectorTools, detector_properties
from raycrafter.mcp_server.plane_tools import PlaneTools
from raycrafter.mcp_server.stop_tools import StopTools, stop_properties
from raycrafter.mcp_server.sweep_tools import SweepTools
from raycrafter.palette import is_hex_colour
from raycrafter.report import figures

MAX_CURVE_POINTS = 25  # curves sent to the agent are thinned to about this many points
DEFAULT_SEARCH_LIMIT = 20
WAVELENGTH_COLOUR = "wavelength"  # set_field(colour=...) value meaning "colour of its wavelength"

# The DesignTools methods that are offered to agents, in the order they are listed.
READ_ONLY_TOOL_NAMES = [
    "get_design",
    "get_detector",
    "get_stop",
    "get_key_planes",
    "search_lenses",
    "get_lens",
    "get_summary",
    "get_collimation",
    "get_mtf",
    "get_ray_fan",
    "get_through_focus",
    "get_field_curvature",
    "get_distortion",
    "get_footprint",
    "get_rms_vs_field",
    "get_back_aperture",
    "get_plot",
    "list_user_parts",
]
EDITING_TOOL_NAMES = [  # these change the design, so a window must redraw after them
    "add_lens",
    "insert_lens",
    "add_paraxial_lens",
    "add_aperture",
    "set_aperture",
    "move_element",
    "move_element_to",
    "set_gap",
    "lock_gap",
    "set_source_gap",
    "lock_source_gap",
    "set_source_z",
    "flip_lens",
    "delete_element",
    "replace_lens",
    "make_plossl",
    "make_assembly",
    "split_assembly",
    "flip_assembly",
    "save_user_part",
    "insert_user_part",
    "set_field",
    "set_finite_object",
    "add_field",
    "remove_fields",
    "select_field",
    "set_rays_per_field",
    "set_colour_rule",
    "set_image_z",
    "set_detector",
    "remove_detector",
    "set_stop",
    "set_back_aperture",
    "set_fields_fill_stop",
    "autofocus",
    "optimise_gap",
    "new_design",
    "save_project",
    "load_project",
    "load_zmx",
    "save_zmx",
]
TOOL_NAMES = READ_ONLY_TOOL_NAMES + EDITING_TOOL_NAMES

# Calls the window's link answers that are not offered to agents: the Python API
# (``raycrafter.api.Bench``) uses them to run analyses on a copy of the window's design.
LINK_ONLY_TOOL_NAMES = ["get_state"]


def _number(value: float, digits: int = 4) -> float | None:
    """A float rounded for sending, with NaN and infinity turned into None (not valid JSON)."""
    value = float(value)
    return round(value, digits) if np.isfinite(value) else None


def _element_properties(element: AnyElement) -> dict:
    """An element's type ("lens" or "aperture") and the properties of that type."""
    if isinstance(element, PlacedAperture):
        return {
            "type": "aperture",
            "diameter_mm": element.diameter_mm,  # null while open
        }
    return {
        "type": "lens",
        "part_number": element.part_number,
        "vendor": element.vendor,
        "mount_type": element.mount_type,
        "semi_aperture_mm": _number(element.semi_aperture),
        "flipped": element.flipped,
        "paraxial_focal_length_mm": element.paraxial_focal_length_mm,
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
        }
    return {
        "kind": "beam",
        "diameter_mm": light.diameter_mm,
        "angle_deg": light.angle_deg,
        "vergence_dioptres": light.vergence_dioptres,
        "offset_mm": light.offset_mm,
        "wavelength_nm": light.wavelength_nm,
    }


# The properties ``set_field`` may change on each kind of field (besides the colour).
_FIELD_PROPERTY_NAMES = {
    "beam": ["diameter_mm", "angle_deg", "vergence_dioptres", "offset_mm", "wavelength_nm"],
    "object_point": ["height_x_mm", "height_y_mm", "numerical_aperture", "wavelength_nm"],
}


def _thinned(values: np.ndarray, indices: np.ndarray, digits: int = 5) -> list[float | None]:
    """The chosen entries of an array, rounded and made JSON-safe."""
    return [_number(values[index], digits) for index in indices]


def _thinning_indices(point_count: int) -> np.ndarray:
    """Evenly spaced indices, at most MAX_CURVE_POINTS of them, always including the last."""
    if point_count <= MAX_CURVE_POINTS:
        return np.arange(point_count)
    return np.unique(np.linspace(0, point_count - 1, MAX_CURVE_POINTS).round().astype(int))


class DesignTools(CollimationTools, DetectorTools, PlaneTools, StopTools, SweepTools):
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

        ``elements`` lists what is on the bench, left to right: lenses (``type`` "lens") and
        variable apertures (``type`` "aperture"; ``diameter_mm`` is null while it is open
        and blocks nothing, see ``set_aperture``). Each element's ``gap_after_mm`` is the air
        gap from its back vertex to the next element's front, or to the image plane behind
        the last one; ``gap_after_locked`` says whether that gap is locked (see
        ``lock_gap``). A lens's ``vendor`` and ``mount_type`` are null where unknown.
        ``surface_range`` holds the numbers of the element's first and last surface, as in
        the exported ZMX file (null for an open aperture, which has none). ``source`` is the
        source plane, where every field's diameter, offset, angle and vergence are defined
        (see ``set_source_gap``). ``assembly`` is the id of the assembly the element is in
        (null if none), and ``assembly_name`` its name.
        """
        state = self.model.state
        gaps = self.model.air_gaps()
        elements = [
            {
                "index": index,
                **_element_properties(element),
                "surface_range": list(state.surface_range(index))
                if element.surface_count
                else None,
                "is_stop": element.is_stop,
                "is_back_aperture": element.is_back_aperture,
                "front_z_mm": _number(element.z),
                "back_z_mm": _number(element.back_z),
                "gap_after_mm": _number(gaps[index].width_mm),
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
            "fields": fields,
            "rays_per_field": state.rays_per_field,
            "colour_rule": str(state.colour_rule),
            "source": {
                "z_mm": _number(state.source_z),
                "gap_to_first_lens_mm": None
                if source_gap is None
                else _number(source_gap.width_mm),
                "gap_locked": state.source_gap_locked,
            },
            "image_z_mm": _number(state.image_z),
            "detector": detector_properties(state.detector),
            "stop": stop_properties(state),
            "has_unsaved_changes": self.model.has_unsaved_changes(),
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

        ``query`` is matched (case-insensitively) against the part number, family and coating.
        Focal lengths are signed: a diverging lens has a negative one.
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
            "lenses": [self._lens_summary(entry) for entry in matches[: max(limit, 0)]],
        }

    def get_lens(self, part_number: str) -> dict:
        """The catalogue details of one lens."""
        return self._lens_summary(self._catalog_entry(part_number))

    def get_summary(self) -> dict:
        """First-order properties and the spot of every field at the current image plane."""
        state = self.model.state
        fast_trace = self.model.trace_fast()
        f_number = self.model.compute_f_number()

        summary = fast_trace.summary
        spot_results = []
        for index, spot in enumerate(fast_trace.spots):
            airy = analysis.airy_radius(spot)
            image_x, image_y = fast_trace.chief_ray_image_points[index]
            spot_results.append(
                {
                    "field_index": index,
                    "rms_radius_um": _number(spot.rms_radius * 1000.0),
                    "airy_radius_um": None if airy is None else _number(airy * 1000.0),
                    "rays_transmitted": len(spot.x),
                    "chief_ray_image_mm": [_number(image_x), _number(image_y)],
                }
            )
        return {
            "effective_focal_length_mm": None
            if summary is None
            else _number(summary.effective_focal_length),
            "back_focal_length_mm": None if summary is None else _number(summary.back_focal_length),
            "magnification": None
            if summary is None or summary.magnification is None
            else _number(summary.magnification),
            "f_number": None if f_number is None else _number(f_number.f_number),
            "transmitted_beam_diameter_mm": None
            if f_number is None
            else _number(f_number.transmitted_beam_diameter),
            "beam_is_clipped": None if f_number is None else f_number.beam_is_clipped,
            "image_z_mm": _number(state.image_z),
            "spots": spot_results,
        }

    def get_mtf(self) -> dict:
        """MTF of the selected field against spatial frequency, with the diffraction limit."""
        result = self.model.compute_mtf()
        indices = _thinning_indices(len(result.frequency))
        return {
            "field_index": self.model.state.selected_field_index,
            "frequency_cycles_per_mm": _thinned(result.frequency, indices, 2),
            "tangential": _thinned(result.tangential, indices),
            "sagittal": _thinned(result.sagittal, indices),
            "diffraction_limit": _thinned(result.diffraction_limit, indices),
            "note": "Empty lists mean the beam is blocked, so no MTF can be computed.",
        }

    def get_ray_fan(self) -> dict:
        """Transverse ray aberration (um) against pupil position, selected field."""
        result = self.model.compute_ray_fan()
        indices = _thinning_indices(len(result.pupil))
        return {
            "field_index": self.model.state.selected_field_index,
            "pupil_position": _thinned(result.pupil, indices, 3),
            "tangential_error_um": _thinned(result.tangential_error * 1000.0, indices, 3),
            "sagittal_error_um": _thinned(result.sagittal_error * 1000.0, indices, 3),
            "note": "null means the ray was blocked.",
        }

    def get_through_focus(self) -> dict:
        """RMS spot radius (um) of the selected field against image plane offset (mm)."""
        fast_trace = self.model.trace_fast()
        result = self.model.compute_through_focus(fast_trace)
        indices = _thinning_indices(len(result.offsets))
        return {
            "field_index": fast_trace.selected_field_index,
            "offset_from_image_plane_mm": _thinned(result.offsets, indices, 3),
            "rms_radius_um": _thinned(result.rms_current * 1000.0, indices, 3),
            "best_offset_mm": _number(result.best_offset),
            "airy_radius_um": None
            if result.airy_radius is None
            else _number(result.airy_radius * 1000.0),
        }

    def get_field_curvature(self) -> dict:
        """Best-focus shift (mm, from the image plane) of both fans against field angle."""
        result = self.model.compute_field_curvature()
        indices = _thinning_indices(len(result.angles))
        return {
            "angle_deg": _thinned(result.angles, indices, 3),
            "tangential_shift_mm": _thinned(result.tangential_shift, indices, 3),
            "sagittal_shift_mm": _thinned(result.sagittal_shift, indices, 3),
            "note": "null means too few rays got through to find a focus.",
        }

    def get_distortion(self, reference: str = "chief_ray") -> dict:
        """Distortion (%) of a finite object against object height, and the largest value.

        reference is "chief_ray" or "centroid" (how each image point is located). Positive is
        pincushion, negative barrel. Needs object points (set_finite_object), at least one off
        the axis; the farthest sets the field of view.
        """
        result = self.model.compute_distortion(reference)
        indices = _thinning_indices(len(result.heights))
        return {
            "field_index": self.model.state.selected_field_index,
            "reference": result.reference,
            "magnification": _number(result.magnification),
            "max_distortion_percent": _number(result.max_distortion_percent),
            "object_height_mm": _thinned(result.heights, indices),
            "distortion_percent": _thinned(result.height_distortion_percent, indices),
            "blocked_grid_points": result.blocked_point_count,
            "note": result.unavailable_reason or "null means the light of that point was blocked.",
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

    def add_lens(self, part_number: str) -> dict:
        """Place a catalogue lens just after the last lens (the image plane moves if needed).

        The result includes ``new_element_index``.
        """
        self._catalog_entry(part_number)
        self.model.add_lens(part_number)
        return {**self.get_design(), "new_element_index": len(self.model.state.elements) - 1}

    def insert_lens(self, part_number: str, front_z_mm: float) -> dict:
        """Place a catalogue lens with its front vertex as near ``front_z_mm`` as fits.

        Lenses never overlap, so the lens goes into the nearest gap it fits in. The result
        includes ``new_element_index``.
        """
        new_lens = self.model.make_lens(self._catalog_entry(part_number).part_number)
        return self._place(new_lens, front_z_mm, f"{part_number} does not fit anywhere")

    def add_paraxial_lens(self, focal_length_mm: float, front_z_mm: float | None = None) -> dict:
        """Place an ideal, aberration-free thin lens (clear diameter 2 inches).

        With no ``front_z_mm`` it goes just after the last lens, as ``add_lens`` does. The
        result includes ``new_element_index``.
        """
        new_lens = self.model.make_paraxial_lens(focal_length_mm)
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

    def set_aperture(self, element_index: int, diameter_mm: float | None = None) -> dict:
        """Set an aperture's diameter in mm (0 is totally closed), or open it (null).

        An open aperture follows the rays and blocks none of them; a set one keeps its size
        and blocks whatever falls outside it.
        """
        self._check_element_index(element_index)
        self.model.set_aperture_diameter(element_index, diameter_mm)
        return self.get_design()

    def move_element(self, element_index: int, front_z_mm: float) -> dict:
        """Move an element towards ``front_z_mm``, with those joined to it by locked gaps.

        A lens stops at its neighbours; carried past the middle of a neighbouring lens it
        changes places with it, and it passes apertures, which stay where they are. An
        aperture moves by itself to the free place nearest ``front_z_mm``, past lenses and
        into or out of locked gaps and assemblies, without moving any lens (unless a locked
        gap joins it to its neighbour on one side only: they then move together). The result
        includes ``moved_element_index``, the element's index afterwards.
        """
        self._check_element_index(element_index)
        new_order = self.model.move_element(element_index, front_z_mm)
        moved_element_index = element_index if new_order is None else new_order.index(element_index)
        return {**self.get_design(), "moved_element_index": moved_element_index}

    def set_gap(self, element_index: int, gap_mm: float) -> dict:
        """Set the air gap behind an element: back vertex to the next front vertex.

        Behind the last element it is the distance to the image plane. All later elements and the
        image plane shift together, so no other gap changes. A locked gap (always so inside an
        assembly) cannot be set, and surfaces may not overlap.
        """
        self._check_element_index(element_index)
        self.model.set_gap(element_index, gap_mm)
        return self.get_design()

    def lock_gap(self, element_index: int, locked: bool = True) -> dict:
        """Lock (or, with ``locked=False``, unlock) the air gap behind an element.

        A locked gap keeps its length: elements joined by locked gaps move together, and
        ``set_gap`` refuses to change it. Behind the last element it is the gap to the image
        plane, which then moves with the last element and cannot be autofocused or moved on its
        own. The gaps inside an assembly are always locked.
        """
        self._check_element_index(element_index)
        self.model.set_gap_locked(element_index, bool(locked))
        return self.get_design()

    def flip_lens(self, element_index: int) -> dict:
        """Turn a lens round. No effect on paraxial lenses or lenses in an assembly."""
        self._check_element_index(element_index)
        if not isinstance(self.model.state.elements[element_index], PlacedLens):
            raise ValueError(f"Element {element_index} is an aperture, which has no sides")
        self.model.flip_lens(element_index)
        return self.get_design()

    def delete_element(self, element_index: int) -> dict:
        """Remove a lens or aperture.

        A lens's assembly, if any, is dissolved. Removing an aperture leaves the lenses as
        locked, and as assembled, as they were around it.
        """
        self._check_element_index(element_index)
        self.model.delete_element(element_index)
        return self.get_design()

    def replace_lens(
        self,
        element_index: int,
        part_number: str | None = None,
        paraxial_focal_length_mm: float | None = None,
        plossl_pair: str | None = None,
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
        self._check_element_index(element_index)
        if (part_number is None) == (paraxial_focal_length_mm is None):
            raise ValueError("Give exactly one of part_number and paraxial_focal_length_mm")
        if plossl_pair not in (None, "replace_both", "split"):
            raise ValueError('plossl_pair must be "replace_both", "split" or null')
        if plossl_pair == "replace_both":
            if part_number is None:
                raise ValueError("A Plossl pair can only be replaced with a catalogue lens")
            self._catalog_entry(part_number)
            self.model.replace_plossl_pair(element_index, part_number)
            return self.get_design()
        if paraxial_focal_length_mm is not None:
            new_lens = self.model.make_paraxial_lens(paraxial_focal_length_mm)
        else:
            new_lens = self.model.make_lens(self._catalog_entry(str(part_number)).part_number)
        self.model.replace_lens(element_index, new_lens, split_plossl_pair=plossl_pair == "split")
        return self.get_design()

    def make_plossl(self, element_index: int) -> dict:
        """Turn one lens into a Plossl pair: two copies of it facing each other, 1 mm apart.

        The pair is centred on the optical centre of the original lens and becomes an
        assembly, "Plossl pair", at element indices ``element_index`` and ``element_index + 1``;
        later elements' indices go up by one. The lens must be a real (not paraxial), positive lens
        in no assembly, with room for the pair. A locked gap either side keeps its length.
        """
        self._check_element_index(element_index)
        self.model.make_plossl(element_index)
        return self.get_design()

    def make_assembly(
        self, first_element_index: int, last_element_index: int, name: str | None = None
    ) -> dict:
        """Group a run of neighbouring elements into an assembly that moves and flips as one.

        The gaps between them are locked (their spacing is kept as it is now). Assemblies
        wholly inside the run are absorbed. The result includes ``assembly``, the new id.
        """
        self._check_element_index(first_element_index)
        self._check_element_index(last_element_index)
        assembly_id = self.model.make_assembly(first_element_index, last_element_index, name)
        return {**self.get_design(), "assembly": assembly_id}

    def split_assembly(self, element_index: int) -> dict:
        """Dissolve the assembly (e.g. a Plossl pair) this lens is in, unlocking its gaps."""
        self._check_element_index(element_index)
        self.model.split_assembly(element_index)
        return self.get_design()

    def flip_assembly(self, element_index: int) -> dict:
        """Turn this lens's assembly round: its lenses in reverse order, each one flipped.

        It stays in the same stretch of the axis. Element indices inside it are reversed.
        """
        self._check_element_index(element_index)
        if self.model.state.elements[element_index].assembly_id is None:
            raise ValueError("This lens is in no assembly; use flip_lens to flip it")
        self.model.flip_assembly(element_index)
        return self.get_design()

    def save_user_part(self, element_index: int, name: str, overwrite: bool = False) -> dict:
        """Save this lens's assembly as a user part, which can be inserted in any design.

        The result includes ``file`` (where it was saved). Refused if a part of that name
        exists, unless ``overwrite`` is true.
        """
        self._check_element_index(element_index)
        file_path = self.model.save_assembly_as_part(element_index, name, overwrite)
        return {"file": str(file_path), "user_parts": self.list_user_parts()["user_parts"]}

    def list_user_parts(self) -> dict:
        """The user parts that can be inserted: name, element names and length (mm)."""
        return {
            "user_parts": [
                {
                    "name": part.name,
                    "elements": [element.name for element in part.elements],
                    "length_mm": _number(part.length_mm),
                }
                for part in self.model.user_parts()
            ]
        }

    def insert_user_part(self, name: str, front_z_mm: float) -> dict:
        """Place a user part (as one assembly) with its front as near ``front_z_mm`` as fits.

        The result includes ``new_element_indices``.
        """
        part = self.model.user_part(name)
        free_z = self.model.free_front_z(
            part.length_mm, front_z_mm, first_lens_offset_mm=lens_offset_mm(part.elements)
        )
        if free_z is None:
            raise ValueError(f"The user part {name!r} does not fit anywhere on the bench")
        new_indices = self.model.insert_elements(part.elements_at(free_z), assembly_name=part.name)
        return {**self.get_design(), "new_element_indices": new_indices}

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
    ) -> dict:
        """Change any of a field's properties; the ones left out stay as they are.

        A beam (kind "beam") has a diameter, angle, vergence and offset, all at the source
        plane (see ``set_source_gap``), which by default is at the first lens. An object
        point (kind "object_point", see ``set_finite_object``) has heights on the source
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
            "wavelength_nm": wavelength_nm,
            "height_x_mm": height_x_mm,
            "height_y_mm": height_y_mm,
            "numerical_aperture": numerical_aperture,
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
        if numerical_aperture is not None and not 0 < numerical_aperture < 1:
            raise ValueError("numerical_aperture must be between 0 and 1")
        if wavelength_nm is not None and wavelength_nm <= 0:
            raise ValueError("wavelength_nm must be positive")
        if colour is not None and colour != WAVELENGTH_COLOUR and not is_hex_colour(colour):
            raise ValueError(
                f"colour must be a hex colour such as '#ff8800', or {WAVELENGTH_COLOUR!r}"
            )

        for name, value in numbers.items():
            if value is not None:
                setattr(light, name, float(value))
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

    def select_field(self, field_index: int) -> dict:
        """Choose the field that autofocus, MTF, ray fan and through-focus analyse."""
        self._check_field_index(field_index)
        self.model.select_field(field_index)
        return self.get_design()

    def set_colour_rule(self, rule: str) -> dict:
        """Choose how all the fields are coloured.

        "wavelength" (the default): by wavelength. "angle": by beam angle, or by position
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

        The source plane is where every field is defined: a light source, a scan mirror or a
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

    def autofocus(self) -> dict:
        """Move the image plane to the smallest RMS spot of the selected field."""
        if not self.model.state.lenses:
            raise ValueError("There are no lenses to focus")
        self.model.autofocus()
        return self.get_design()

    def optimise_gap(
        self,
        element_index: int,
        goal: str,
        apply: bool = True,
        lock: bool = False,
        flip_if_better: bool = False,
        measure_after_element_index: int | None = None,
    ) -> dict:
        """Find (and by default set) the gap behind an element that best meets a goal.

        ``goal`` is "collimate" (the rays leaving the last lens, or the lens given by
        ``measure_after_element_index``, are parallel; merit is their RMS angle in µrad; later
        lenses and the image plane move together) or "focus" (the
        smallest RMS spot on the image plane, which stays put; merit in µm). Real rays of the
        selected field are used. ``element_index`` -1 means the gap from the source plane. The
        gap must be unlocked and not the gap to the image plane (use autofocus for that).
        Gaps that clip rays are never chosen. The result's ``optimisation`` gives the gap
        and merit before and after, and ``at_bound`` (true if the best gap is at an end of
        the allowed range, so there may be no real solution). With ``apply`` false the bench
        is not changed; with ``lock`` true the gap is locked afterwards.

        ``measure_after_element_index`` (collimate only) names a lens behind the gap after which
        the light is measured; lenses behind it are ignored. Give ``element_index + 1`` (0 for
        the source gap) to collimate the light leaving the next lens, e.g. to put a source at
        the first lens's focus before placing the others. By default it is the last lens.

        Each lens next to the gap is also tried turned round (a lens the wrong way round
        cannot be fixed by spacing). If that is clearly better, ``flip_element_index``,
        ``flipped_gap_mm`` and ``flipped_merit`` say so; with ``flip_if_better`` true that
        lens is then flipped and its gap applied. Lenses are never flipped otherwise.
        """
        if element_index != SOURCE_GAP_INDEX:
            self._check_element_index(element_index)
        if measure_after_element_index is not None:
            self._check_element_index(measure_after_element_index)
        result = self.model.optimise_gap(element_index, goal, measure_after_element_index)
        if apply:
            flip = bool(flip_if_better) and result.flip_element_index is not None
            self.model.apply_gap_optimisation(result, lock=bool(lock), flip=flip)
        optimisation = {
            name: _number(value) if isinstance(value, float) else value
            for name, value in asdict(result).items()
        }
        return {**self.get_design(), "optimisation": optimisation}

    # ------------------------------------------------------------------ files

    def new_design(self, discard_unsaved: bool = False, example: str | None = None) -> dict:
        """Start again with an empty bench (no lenses, one default field), or an example.

        ``example`` names a design to start from instead: "Basic microscope" (two paraxial
        lenses, objective f = 10 mm and tube lens f = 200 mm, imaging a finite object).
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
        """Replace the design with a saved RayCrafter project (.raycrafter)."""
        self._check_nothing_to_lose(discard_unsaved)
        try:
            self.model.load_project(file_path)
        except ProjectFileError as error:
            raise ValueError(f"Could not open {file_path}: {error}") from error
        return self.get_design()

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

    def save_zmx(self, file_path: str) -> dict:
        """Export the design to a Zemax .zmx file.

        This does not save the design (``has_unsaved_changes`` stays true): a ZMX file keeps
        only the selected field, and no assemblies. Use ``save_project`` to save it.
        """
        try:
            self.model.save_zmx(file_path)
        except OSError as error:
            raise ValueError(f"Could not save {file_path}: {error}") from error
        return {"saved_to": file_path}

    # ------------------------------------------------------------------ helpers

    def _place(self, new_element: AnyElement, front_z_mm: float, no_room_message: str) -> dict:
        """Put an element not yet on the bench into the free position nearest ``front_z_mm``."""
        free_z = self.model.free_front_z(
            new_element.thickness, front_z_mm, first_lens_offset_mm=lens_offset_mm([new_element])
        )
        if free_z is None:
            raise ValueError(f"{no_room_message} on the bench")
        new_element.z = free_z
        new_element_index = self.model.insert_element(new_element)
        return {**self.get_design(), "new_element_index": new_element_index}

    def _catalog_entry(self, part_number: str) -> CatalogEntry:
        """The catalogue entry for a part number, or a ValueError that suggests a search."""
        entry = self.model.catalog.get(part_number)
        if entry is None:
            raise ValueError(f"Unknown part number {part_number!r}; use search_lenses to find one")
        return entry

    @staticmethod
    def _lens_summary(entry: CatalogEntry) -> dict:
        """The catalogue facts about a lens that matter when choosing one."""
        return {
            "part_number": entry.part_number,
            "vendor": entry.vendor,
            "mount_type": entry.mount_type,
            "focal_length_mm": _number(entry.focal_length),
            "clear_diameter_mm": _number(entry.clear_diameter_mm),
            "category": entry.category,
            "family": entry.family,
            "coating": entry.coating,
        }

    def _check_element_index(self, element_index: int) -> None:
        element_count = len(self.model.state.elements)
        if not 0 <= element_index < element_count:
            raise ValueError(
                f"There is no element {element_index}; the bench has {element_count} element(s)"
            )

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
