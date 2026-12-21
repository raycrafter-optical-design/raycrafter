"""The lens bench model: the one object that front ends (GUI, report, scripts) talk to.

``OpticalModel`` owns the bench state (``raycrafter.core.state``), the lenses that can be
placed (the catalogue), the user parts folder, the undo history and the project file. Its
methods are the editing operations and the analyses, applied to its current state. It has
no Qt code.

Most methods are one-line wrappers: the work, and the rules it follows, are in the module
named in each docstring, as functions of an ``OpticalState``:

- ``placement``: making, adding, inserting and deleting elements; the source plane.
- ``apertures``: variable apertures (irises).
- ``moving``: moving elements along the axis and swapping neighbouring blocks.
- ``gaps``: setting and locking the air gaps.
- ``assemblies``: assemblies and flipping.
- ``plossl``: Plossl pairs.
- ``instruments``: live instruments, which rebuild from their inputs; their guard.
- ``replacement``: replacing a lens in place.
- ``gap_optimisation``: setting a gap to collimate the output or focus.
- ``focusing``: autofocus, and the image of the source plane.
- ``evaluation_plane``: the plane the image-plane analyses are worked out at; the analyses
  that follow it are given ``evaluated_state`` (the design cut off there).
- ``analysis``: spots, MTF, ray fans and the other analyses.
- ``focus_curves``: through-focus and field curvature.
- ``availability``: which analyses mean something for a design.
- ``focal_rays``: the rays near the image plane, by wavelength.
- ``overlays``: the teaching overlays.
- ``collimation``: readouts of the light leaving the system.
- ``back_aperture``: which element the beams are looked at on.
- ``field_sweep``: footprints (image plane, back aperture), spot size against field angle.
- ``scene``: the bench as 3D geometry.
- ``named_designs``: variants of the design kept under a name.

What stays here is what needs more than the state: the catalogue, the user parts folder,
the undo history, and saving and opening files.

Example
-------
>>> from raycrafter.core.model import OpticalModel
>>> model = OpticalModel()  # starts with the packaged default design (an ACT508-200-A)
>>> model.autofocus()  # doctest: +SKIP
>>> model.trace_fast().spot.rms_radius  # doctest: +SKIP
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import fields as dataclass_fields
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from raycrafter.core import (
    aberrated_lens_fit,
    alignment_card,
    all_fields,
    analysis,
    apertures,
    assemblies,
    availability,
    back_aperture,
    beam_crossing,
    beam_profile,
    collection,
    collimation,
    cylinder_focus,
    cylinders,
    detector,
    dispersion,
    distortion,
    evaluation_plane,
    examples,
    field_colours,
    field_sweep,
    fields,
    focal_links,
    focal_rays,
    focus_curves,
    focusing,
    fold_mirrors,
    footprint_diagram,
    gap_optimisation,
    gaps,
    image_surface,
    instruments,
    key_planes,
    labels,
    light_guide,
    light_guide_image,
    light_sheet,
    media,
    mirror_design,
    moving,
    mtf,
    named_designs,
    oap_parts,
    obstructions,
    overlays,
    phantom_settings,
    placement,
    plate_tilt,
    plossl,
    polychromatic,
    project_file,
    ray_export,
    replacement,
    scan_mirror,
    scanner_parts,
    scanners,
    scattered_collection,
    scattered_rays_at,
    scene,
    singlet_design,
    star_field,
    star_test,
    step_export,
    stop,
    svg_export,
    tolerances,
    transmission,
    user_parts,
    vignetting,
    wavefront,
    wavefront_map,
    wavefront_results,
    windows,
    zmx_export,
    zmx_import,
    zmx_insert,
    zmx_left_out,
    zmx_reimport,
)
from raycrafter.core.aim_memory import (
    AimMemory,
)
from raycrafter.core.history import UndoHistory, same_design
from raycrafter.core.mirror_design import MirrorSpec
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.placement import (  # noqa: F401  (imported from here too)
    FIRST_ELEMENT_MIN_Z,
    INITIAL_LENS_Z,
    LENS_GAP_MM,
)
from raycrafter.core.plossl import PLOSSL_GAP_MM  # noqa: F401  (imported from here too)
from raycrafter.core.singlet_design import SingletDesign, SingletSpec
from raycrafter.core.state import (
    AnyElement,
    AnyField,
    Detector,
    ElementRef,
    Instrument,
    LensAberrations,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.core.tissue_scattering import Emitter
from raycrafter.core.user_parts import UserPart
from raycrafter.lenscatalog import scanners as scanner_catalogue
from raycrafter.lenscatalog import thorlabs, vendors
from raycrafter.lenscatalog.catalog import UNCOATED, CatalogEntry, LensCatalog

_Edit = TypeVar("_Edit", bound=Callable[..., Any])


def _edits_fields(method: _Edit) -> _Edit:
    """Mark a model method that changes the fields (their number, angles, positions or
    wavelengths): the automatic colour rule is brought up to date after it (#284,
    ``field_colours.update_automatic_rule``). The one place field edits are caught."""

    @functools.wraps(method)
    def edit_then_update_colours(self: OpticalModel, *args: Any, **kwargs: Any) -> Any:
        result = method(self, *args, **kwargs)
        field_colours.update_automatic_rule(self.state)
        return result

    return edit_then_update_colours  # type: ignore[return-value]


def _keeps_instruments(method: _Edit) -> _Edit:
    """Mark a model method that can change elements: it is refused, and the bench put back, if
    it changed an instrument's elements other than by moving the whole instrument (#377,
    ``instruments.edit_problem``). The one place such edits are caught.

    The bench is copied before the edit only while it holds an instrument (~0.3 ms).

    Every edit it marks is also followed by ``media.join_gap_media``, so that gaps joined across
    an open aperture, obstruction or mirror never hold two media after a move or a
    deletion (#382); one that would leave an instrument's mirror between two is refused (#432).
    """

    @functools.wraps(method)
    def edit_then_check(self: OpticalModel, *args: Any, **kwargs: Any) -> Any:
        if not self.state.instruments:
            result = method(self, *args, **kwargs)
            media.join_gap_media(self.state)
            return result
        before = copy.deepcopy(self.state)
        result = method(self, *args, **kwargs)
        media.join_gap_media(self.state)
        problem = instruments.edit_problem(before, self.state) or media.edge_mirror_problem(
            self.state
        )
        if problem is not None:
            # In place, so that whatever holds the state object sees it as it was.
            for state_field in dataclass_fields(before):
                setattr(self.state, state_field.name, getattr(before, state_field.name))
            raise ValueError(problem)
        return result

    edit_then_check.keeps_instruments = True  # type: ignore[attr-defined]  # (a test checks)
    return edit_then_check  # type: ignore[return-value]


# The design every new ``OpticalModel`` starts with (unless told to start empty).
DEFAULT_DESIGN_FILE = Path(__file__).with_name("default_design.raycrafter")
# Its lens. A model whose catalogue lacks it starts empty, as it has no such part to show.
DEFAULT_LENS_PART = "ACT508-200-A"


class OpticalModel:
    """A row of lenses on an optical axis, a beam and an image plane.

    Parameters
    ----------
    catalog : LensCatalog or dict, optional
        The lenses that can be placed. Defaults to the packaged lenses of every vendor.
    empty : bool
        If False (the default), start with the packaged default design
        (``DEFAULT_DESIGN_FILE``): an untitled design that counts as saved, with an
        ACT508-200-A, three Gaussian beams and the image plane at its focus. A catalogue that does
        not hold that lens gives an empty bench too. If True, start with no lenses and one
        default field, as File > New does.

    Attributes
    ----------
    state : OpticalState
        The lenses, fields (beams) and image plane. Front ends may set ``image_z`` directly;
        lenses, and the fields and their values, should be changed through the methods here.
        ``undo``, ``redo``, ``new_design``, ``load_project`` and ``load_zmx`` replace this
        object, so do not keep a reference to it.
    catalog : dict
        Part number -> CatalogEntry.
    project_path : Path or None
        The project file last saved or opened, where ``save_project`` saves by default;
        None for a new or imported design.
    parts_folder : Path
        Where user parts are saved and read (``user_parts.default_parts_folder()`` unless
        changed).

    Notes
    -----
    Undo steps are not recorded automatically: a front end calls ``record_undo_step`` when a
    user action is complete.
    """

    def __init__(
        self,
        catalog: LensCatalog | Mapping[str, CatalogEntry] | None = None,
        empty: bool = False,
    ) -> None:
        self.state = OpticalState()
        self.named_designs: list[named_designs.NamedDesign] = []
        self.recent_designs: list[str] = []  # named designs shown, the latest last
        self.chosen_design = None
        if catalog is None:
            catalog = vendors.load_catalog()
        elif not isinstance(catalog, LensCatalog):
            catalog = LensCatalog(catalog.values())
        self.catalog = catalog
        if not empty and self.catalog.get(DEFAULT_LENS_PART, thorlabs.VENDOR_NAME):
            default_design = project_file.read_project(DEFAULT_DESIGN_FILE)  # about 1 ms
            self.state = default_design.state
            self.named_designs = default_design.named_designs
            self.chosen_design = named_designs.matching_design(self.named_designs, self.state)
        self.saved_state: OpticalState = copy.deepcopy(
            self.state
        )  # the start-up bench counts as saved
        self.project_path: Path | None = None  # the project file last saved or opened
        self.parts_folder: Path = user_parts.default_parts_folder()
        # What the window's Focus button and "Lock focus" go by; a choice of the session's, not
        # part of the design, so it is neither saved nor undone.
        self.focus_criterion: str = focusing.FOCUS_ON_SPOT
        self.aim_memory = AimMemory()  # starts each redraw's aiming from the last
        self.history = UndoHistory(self.state)
        # The variants of the design kept with it (``named_designs``), as last saved.
        self.saved_named_designs: list[named_designs.NamedDesign] = copy.deepcopy(
            self.named_designs
        )

    # --------------------------------------------------------------- adding and removing

    def make_lens(
        self, part_number: str, front_z: float = INITIAL_LENS_Z, vendor: str | None = None
    ) -> PlacedLens:
        """A catalogue lens at the given front-vertex z, not yet on the bench.

        Front ends use this to preview a lens (e.g. the ghost that follows the pointer)
        before ``insert_element`` puts it on the bench. Raises ValueError for a part number
        that is unknown, or that two vendors use while ``vendor`` is not given.
        """
        entry = self.catalog.find(part_number, vendor)
        if entry.is_mirror:
            raise ValueError(f"{part_number} is an off-axis parabola, a mirror: use add_mirror")
        return placement.make_lens(entry, front_z)

    def make_catalogue_part(
        self, part_number: str, front_z: float = INITIAL_LENS_Z, vendor: str | None = None
    ) -> PlacedLens | PlacedMirror:
        """What a catalogue part is on the bench, not yet placed: a lens (``make_lens``) or, for
        an off-axis parabola, a mirror (``make_mirror``). The lens browser places both."""
        if self.catalog.find(part_number, vendor).is_mirror:
            return self.make_mirror(front_z, part_number, vendor)
        return self.make_lens(part_number, front_z, vendor)

    @staticmethod
    def make_paraxial_lens(
        focal_length_mm: float,
        z: float = INITIAL_LENS_Z,
        diameter_mm: float = 2.0 * placement.PARAXIAL_SEMI_APERTURE_MM,
        aberrations: LensAberrations | None = None,
    ) -> PlacedLens:
        """An ideal thin lens at ``z``, with aberrations if given
        (see ``placement.make_paraxial_lens``)."""
        return placement.make_paraxial_lens(focal_length_mm, z, diameter_mm, aberrations)

    @staticmethod
    def make_objective(
        objective: AplanaticObjective, z: float = INITIAL_LENS_Z, label: str = ""
    ) -> PlacedLens:
        """A datasheet objective with its principal plane at ``z`` (``placement.make_objective``)."""
        return placement.make_objective(objective, z, label)

    @_keeps_instruments
    def set_objective(self, element_index: int, objective: AplanaticObjective) -> None:
        """Change a datasheet objective's values (``placement.set_objective``)."""
        placement.set_objective(self.state, element_index, objective)

    @_keeps_instruments
    def set_paraxial_lens(
        self, element_index: int, focal_length_mm: float, diameter_mm: float
    ) -> None:
        """Change a paraxial lens's focal length and diameter (``placement.set_paraxial_lens``)."""
        placement.set_paraxial_lens(self.state, element_index, focal_length_mm, diameter_mm)

    def fit_beams_to_lens(self, element_index: int) -> bool:
        """Make a paraxial lens with aberrations the stop the beams fill, with the design's
        largest field as its full field (``aberrated_lens_fit.fit_beams_to_lens``)."""
        return aberrated_lens_fit.fit_beams_to_lens(self.state, element_index)

    @_keeps_instruments
    def set_lens_rotation(self, element_index: int, rotation_deg: float) -> None:
        """Turn a cylindrical or rectangular lens by 0 or 90 degrees (``cylinders.set_lens_rotation``)."""
        cylinders.set_lens_rotation(self.state, element_index, rotation_deg)

    @_keeps_instruments
    def set_plate_tilt(self, element_index: int, tilt_x_deg: float, tilt_y_deg: float) -> None:
        """Tilt a flat plate about x or y, about its centre (``plate_tilt.set_plate_tilt``)."""
        plate_tilt.set_plate_tilt(self.state, element_index, tilt_x_deg, tilt_y_deg)

    @_keeps_instruments
    def set_lens_aberrations(self, element_index: int, aberrations: LensAberrations | None) -> None:
        """Give a paraxial lens aberrations, or none (``placement.set_lens_aberrations``)."""
        placement.set_lens_aberrations(self.state, element_index, aberrations)

    @staticmethod
    def make_window(
        diameter_mm: float = windows.DEFAULT_DIAMETER_MM,
        thickness_mm: float = windows.DEFAULT_THICKNESS_MM,
        material: str = windows.DEFAULT_MATERIAL,
        coating: str = UNCOATED,
        z: float = INITIAL_LENS_Z,
    ) -> PlacedLens:
        """A flat glass window at ``z``, not yet on the bench (``windows.make_window``)."""
        return windows.make_window(diameter_mm, thickness_mm, material, coating, z)

    @_keeps_instruments
    def set_window(
        self,
        element_index: int,
        diameter_mm: float | None = None,
        thickness_mm: float | None = None,
        material: str | None = None,
        coating: str | None = None,
    ) -> None:
        """Change a window's size, material or coating; None keeps a setting
        (``windows.set_window``)."""
        windows.set_window(self.state, element_index, diameter_mm, thickness_mm, material, coating)

    @_keeps_instruments
    def set_gap_medium(self, gap_index: int, medium: str) -> None:
        """Fill a gap with a medium, or "air" to empty it (``media.set_gap_medium``)."""
        media.set_gap_medium(self.state, gap_index, medium)

    @_keeps_instruments
    def add_lens(self, part_number: str, vendor: str | None = None) -> PlacedLens:
        """Place a catalogue lens just after the last one and return it (``placement.append_element``)."""
        new_lens = self.make_lens(part_number, vendor=vendor)
        placement.append_element(self.state, new_lens)
        return new_lens

    def free_front_z(
        self,
        new_elements: list[AnyElement],
        requested_front_z: float,
        max_back_z: float = np.inf,
    ) -> float | None:
        """Nearest front z where new elements fit (see ``placement.free_front_z``)."""
        return placement.free_front_z(self.state, new_elements, requested_front_z, max_back_z)

    @_edits_fields
    @_keeps_instruments
    def insert_element(self, new_element: AnyElement, max_image_z: float = np.inf) -> int:
        """Put one element on the bench at its own z; its index (``placement.insert_elements``)."""
        return placement.insert_elements(self.state, [new_element], max_image_z)[0]

    @_edits_fields
    @_keeps_instruments
    def insert_elements(
        self,
        new_elements: list[AnyElement],
        max_image_z: float = np.inf,
        assembly_name: str | None = None,
    ) -> list[int]:
        """Put a run of elements on the bench as one block (see ``placement.insert_elements``)."""
        return placement.insert_elements(self.state, new_elements, max_image_z, assembly_name)

    def delete_element(self, element_index: int) -> None:
        """Remove one element and the locks either side of it (``placement.delete_element``);
        an element of a cage cube, which is one part, removes the whole cube
        (``instruments.single_part_indices``)."""
        if instruments.single_part_indices(self.state, element_index) is not None:
            self.remove_instrument(element_index)
        else:
            self._delete_one_element(element_index)

    @_edits_fields
    @_keeps_instruments
    def _delete_one_element(self, element_index: int) -> None:
        placement.delete_element(self.state, element_index)

    @_keeps_instruments
    def flip_lens(self, element_index: int) -> None:
        """Turn one lens around, unless paraxial or in an assembly (``assemblies.flip_lens``)."""
        assemblies.flip_lens(self.state, element_index)

    # ---------------------------------------------------------------- apertures

    def make_aperture(self, z: float, diameter_mm: float | None = None) -> PlacedAperture:
        """An aperture not yet on the bench (see ``apertures.make_aperture``)."""
        return apertures.make_aperture(z, diameter_mm)

    @_keeps_instruments
    def add_aperture(self, diameter_mm: float | None = None) -> PlacedAperture:
        """Put an aperture just behind the last element (see ``placement.append_element``)."""
        new_aperture = apertures.make_aperture(0.0, diameter_mm)
        placement.append_element(self.state, new_aperture)
        return new_aperture

    @_keeps_instruments
    def set_aperture_diameter(self, element_index: int, diameter_mm: float | None) -> None:
        """Set or open an aperture (see ``apertures.set_aperture_diameter``)."""
        apertures.set_aperture_diameter(self.state, element_index, diameter_mm)

    # ---------------------------------------------------------------- obstructions

    def make_obstruction(self, z: float, **settings: Any) -> PlacedObstruction:
        """An obstruction not yet on the bench (see ``obstructions.make_obstruction``)."""
        return obstructions.make_obstruction(z, **settings)

    @_keeps_instruments
    def add_obstruction(self, **settings: Any) -> PlacedObstruction:
        """Put an obstruction just behind the last element (see ``placement.append_element``)."""
        new_obstruction = obstructions.make_obstruction(0.0, **settings)
        placement.append_element(self.state, new_obstruction)
        return new_obstruction

    @_keeps_instruments
    def set_obstruction(self, element_index: int, **settings: Any) -> None:
        """Change an obstruction's settings (see ``obstructions.set_obstruction``)."""
        obstructions.set_obstruction(self.state, element_index, **settings)

    # ---------------------------------------------------------------- fold mirrors

    def make_mirror(
        self, z: float, part_number: str | None = None, vendor: str | None = None, **settings: Any
    ) -> PlacedMirror:
        """A mirror not yet on the bench (see ``fold_mirrors.make_mirror``); with a
        ``part_number``, the catalogue off-axis parabola (``oap_parts.make_catalogue_mirror``)."""
        if part_number is None:
            return fold_mirrors.make_mirror(z, **settings)
        return oap_parts.make_catalogue_mirror(
            self._catalogue_mirror(part_number, vendor), z, **settings
        )

    def _catalogue_mirror(self, part_number: str, vendor: str | None) -> CatalogEntry:
        """The catalogue's off-axis parabola of this number; ValueError if it is a lens or none."""
        entry = self.catalog.find(part_number, vendor)
        if not entry.is_mirror:
            raise ValueError(f"{part_number} is a lens, not an off-axis parabola: use add_lens")
        return entry

    @_edits_fields
    @_keeps_instruments
    def add_mirror(
        self, part_number: str | None = None, vendor: str | None = None, **settings: Any
    ) -> PlacedMirror:
        """Put a mirror (or a catalogue off-axis parabola) just behind the last element (see
        ``placement.append_element``)."""
        new_mirror = self.make_mirror(0.0, part_number, vendor, **settings)
        placement.append_element(self.state, new_mirror)
        return new_mirror

    @_edits_fields
    @_keeps_instruments
    def set_mirror(self, element_index: int, **settings: Any) -> None:
        """Change a fold mirror's settings (see ``fold_mirrors.set_mirror``)."""
        fold_mirrors.set_mirror(self.state, element_index, **settings)

    @_edits_fields
    @_keeps_instruments
    def set_mirror_scan(self, element_index: int, scanning: bool = True, **settings: Any) -> None:
        """Make a flat mirror scan, change its scan or stop it (see ``scanners.change_scan``)."""
        scanners.change_scan(self.state, element_index, scanning, settings)

    @_edits_fields
    @_keeps_instruments
    def add_scanner(
        self,
        part_number: str,
        rotation_deg: float | None = None,
        mirror_index: int | None = None,
    ) -> list[int]:
        """Put a catalogue scanner just behind the last element (one mirror of a pair if
        ``mirror_index``); the new mirrors' indices (see ``scanner_parts.place_scanner``)."""
        entry = scanner_catalogue.find_scanner(part_number)
        return scanner_parts.place_scanner(self.state, entry, rotation_deg, mirror_index)

    @_edits_fields
    @_keeps_instruments
    def insert_scanner(
        self,
        part_number: str,
        z: float,
        rotation_deg: float | None = None,
        max_image_z: float = np.inf,
        mirror_index: int | None = None,
    ) -> list[int]:
        """Put a catalogue scanner (or one mirror of a pair) on the bench with its face at ``z``
        (see ``scanner_parts.insert_scanner``)."""
        entry = scanner_catalogue.find_scanner(part_number)
        return scanner_parts.insert_scanner(
            self.state, entry, z, rotation_deg, max_image_z, mirror_index
        )

    @_edits_fields
    def switch_light_to_beams(self) -> None:
        """Make the light beams that scanners can take (see
        ``scanner_parts.switch_light_to_beams``)."""
        scanner_parts.switch_light_to_beams(self.state)

    def set_fast_scanner(self, element_index: int | None) -> None:
        """Choose the scanner the sweeps turn, None for the automatic choice (see
        ``scanners.set_fast_scanner``)."""
        scanners.set_fast_scanner(self.state, element_index)

    @_edits_fields
    def set_scan_pattern(self, pattern: str) -> None:
        """Choose which combinations of the scanners' angles are fields (see
        ``scanners.set_scan_pattern``)."""
        scanners.set_scan_pattern(self.state, pattern)

    # ---------------------------------------------------------------- replacing lenses

    def lens_focal_length_mm(self, element_index: int) -> float:
        """The focal length (mm) of one lens on its own, at the selected field's wavelength."""
        lens = self.state.elements[element_index]
        if not isinstance(lens, PlacedLens):
            raise ValueError(f"Element {element_index} is not a lens")
        wavelength_nm = self.state.selected_field.wavelength_nm
        return replacement.focal_length_mm(lens, wavelength_nm)

    def in_plossl_pair(self, element_index: int) -> bool:
        """True if the lens is one of a Plossl pair."""
        return assemblies.in_plossl_pair(self.state, element_index)

    @_keeps_instruments
    def replace_lens(
        self, element_index: int, new_lens: PlacedLens, split_plossl_pair: bool = False
    ) -> None:
        """Put ``new_lens`` in place of a lens (see ``replacement.replace_lens``)."""
        replacement.replace_lens(self.state, element_index, new_lens, split_plossl_pair)

    @_keeps_instruments
    def replace_plossl_pair(
        self, element_index: int, part_number: str, vendor: str | None = None
    ) -> None:
        """Replace both lenses of a Plossl pair with ``part_number`` (``plossl``)."""
        new_lens = self.make_lens(part_number, vendor=vendor)
        plossl.replace_plossl_pair(self.state, element_index, new_lens)

    # ---------------------------------------------------------------- air gaps

    def air_gaps(self) -> list[gaps.AirGap]:
        """The air gap behind every lens (see ``gaps.air_gaps``)."""
        return gaps.air_gaps(self.state)

    @_keeps_instruments
    def set_gap(self, element_index: int, gap_mm: float) -> None:
        """Set the gap behind an element, moving everything downstream (``placement.set_gap``)."""
        placement.set_gap(self.state, element_index, gap_mm)

    @_keeps_instruments
    def set_gap_locked(self, element_index: int, locked: bool) -> None:
        """Lock or unlock the gap behind an element (see ``gaps.set_gap_locked``)."""
        gaps.set_gap_locked(self.state, element_index, locked)

    def optimise_gap(
        self, element_index: int, goal: str, measure_after_element_index: int | None = None
    ) -> gap_optimisation.GapOptimisation:
        """Find the best gap for a goal, changing nothing (``gap_optimisation.optimise_gap``)."""
        return gap_optimisation.optimise_gap(
            self.state, element_index, goal, measure_after_element_index=measure_after_element_index
        )

    @_keeps_instruments
    def apply_gap_optimisation(
        self, result: gap_optimisation.GapOptimisation, lock: bool = False, flip: bool = False
    ) -> float | None:
        """Set the gap that was found (see ``gap_optimisation.apply_optimisation``)."""
        return gap_optimisation.apply_optimisation(self.state, result, lock, flip)

    # ---------------------------------------------------------------- the source plane

    def source_gap(self) -> gaps.AirGap | None:
        """The gap from the source plane to the first lens (see ``gaps.source_gap``)."""
        return gaps.source_gap(self.state)

    @_keeps_instruments
    def set_source_gap(self, gap_mm: float) -> None:
        """Set the gap from the source plane (see ``placement.set_source_gap``)."""
        placement.set_source_gap(self.state, gap_mm)

    def set_source_gap_locked(self, locked: bool) -> None:
        """Lock or unlock the gap from the source plane to the first lens.

        While it is locked the source plane moves with the first lens, keeping its distance.
        """
        self.state.source_gap_locked = locked

    @_keeps_instruments
    def set_source_z(self, source_z: float) -> None:
        """Move the source plane to ``source_z`` mm (see ``placement.set_source_z``)."""
        placement.set_source_z(self.state, source_z)

    def put_source_on_focus(self) -> None:
        """Put the source plane on the first lens's front focal point
        (``focal_links.put_source_on_focus``)."""
        focal_links.put_source_on_focus(self.state)

    def set_image_radius(
        self, radius_mm: float | None, sagittal_radius_mm: float | None = None
    ) -> None:
        """Curve the image surface, or make it flat (see ``image_surface.set_image_radius``)."""
        image_surface.set_image_radius(self.state, radius_mm, sagittal_radius_mm)

    def set_image_semi_aperture(self, radius_mm: float | None) -> None:
        """Give the image surface a round clear opening, or none (see
        ``image_surface.set_image_semi_aperture``)."""
        image_surface.set_image_semi_aperture(self.state, radius_mm)

    def highest_source_z(self) -> float:
        """The largest z the source plane can move to (see ``placement.highest_source_z``)."""
        return placement.highest_source_z(self.state)

    # ---------------------------------------------------------------- moving

    def block_indices(self, element_index: int) -> list[int]:
        """Indices of the lenses that move with this one: those joined to it by locked gaps."""
        return gaps.block_indices(self.state, element_index)

    @_keeps_instruments
    def move_element(self, element_index: int, requested_front_z: float) -> list[int] | None:
        """Move an element and its block, as a drag does (see ``moving.move_element``)."""
        return moving.move_element(self.state, element_index, requested_front_z)

    # ---------------------------------------------------------------- assemblies

    def assembly_indices(self, element_index: int) -> list[int]:
        """Indices of the lenses in this lens's assembly (just itself if it is in none)."""
        return assemblies.assembly_indices(self.state, element_index)

    def assembly_name(self, element_index: int) -> str | None:
        """The name of this lens's assembly, or None if it is in none."""
        return assemblies.assembly_name(self.state, element_index)

    @_keeps_instruments
    def make_assembly(self, first_index: int, last_index: int, name: str | None = None) -> int:
        """Group a run of neighbouring lenses into an assembly (see ``assemblies``)."""
        return assemblies.make_assembly(self.state, first_index, last_index, name)

    def rename_assembly(self, element_index: int, name: str) -> None:
        """Rename this element's assembly (see ``assemblies.rename_assembly``)."""
        assemblies.rename_assembly(self.state, element_index, name)

    def set_label(self, element_index: int, label: str) -> None:
        """Give an element the user's name, blank for its usual one (``labels.set_label``)."""
        labels.set_label(self.state, element_index, label)

    def set_tolerances(self, **settings) -> None:
        """Change the design's tolerance set (``tolerances.set_tolerances``)."""
        tolerances.set_tolerances(self.state, **settings)

    def set_element_tolerances(self, element_index: int, reset: bool = False, **values) -> None:
        """Give one lens its own tolerances (``tolerances.set_element_tolerances``)."""
        tolerances.set_element_tolerances(self.state, element_index, reset, **values)

    @_keeps_instruments
    def split_assembly(self, element_index: int) -> None:
        """Dissolve this lens's assembly and unlock the gaps inside it."""
        assemblies.split_assembly(self.state, element_index)

    @_keeps_instruments
    def flip_assembly(self, element_index: int) -> list[int]:
        """Turn this lens's assembly round as a whole; returns the new order of old indices."""
        return assemblies.flip_assembly(self.state, element_index)

    def reason_no_plossl(self, element_index: int) -> str | None:
        """Why a lens cannot become a Plossl pair, or None (``plossl.reason_not_possible``)."""
        return plossl.reason_not_possible(self.state, element_index)

    @_keeps_instruments
    def make_plossl(self, element_index: int) -> None:
        """Turn the lens into a Plossl pair of two copies of itself (``plossl.make_plossl``)."""
        plossl.make_plossl(self.state, element_index)

    # ---------------------------------------------------------------- instruments

    @_edits_fields
    def add_instrument(
        self,
        kind_name: str,
        inputs: Mapping[str, object] | None = None,
        front_z: float | None = None,
    ) -> int:
        """Build an instrument and put it on the bench; its id (``instruments.add_instrument``)."""
        return instruments.add_instrument(self.state, kind_name, inputs, front_z)

    @_edits_fields
    @_keeps_instruments
    def insert_instrument(
        self,
        instrument: Instrument,
        new_elements: list[AnyElement],
        max_image_z: float = np.inf,
        assembly_name: str | None = None,
    ) -> list[int]:
        """Put elements a recipe built (a user part's) on the bench as a live instrument; their
        indices (``instruments.insert_instrument``)."""
        return instruments.insert_instrument(
            self.state, instrument, new_elements, max_image_z, assembly_name
        )

    @_edits_fields
    def set_instrument_inputs(self, element_index: int, changes: Mapping[str, object]) -> None:
        """Change an instrument's inputs and rebuild it in place (``instruments.set_inputs``)."""
        instruments.set_inputs(self.state, element_index, changes)

    def detach_instrument(self, element_index: int) -> None:
        """Make an instrument a plain assembly that no longer rebuilds (``instruments.detach``)."""
        instruments.detach(self.state, element_index)

    @_edits_fields
    def remove_instrument(self, element_index: int) -> None:
        """Take a whole instrument off the bench (``instruments.remove_instrument``)."""
        instruments.remove_instrument(self.state, element_index)

    # ---------------------------------------------------------------- user parts

    def save_user_part(
        self,
        element_index: int,
        name: str,
        overwrite: bool = False,
        vendor: str | None = None,
        part_number: str | None = None,
    ) -> Path:
        """Save a lens, or the assembly it is in, in ``parts_folder``
        (``user_parts.part_from_bench``, ``user_parts.save_part``)."""
        part = user_parts.part_from_bench(
            self.state, element_index, name, self.catalog, vendor, part_number
        )
        return user_parts.save_part(part, self.parts_folder, overwrite)

    def user_parts(self) -> list[UserPart]:
        """The user parts in ``parts_folder``, sorted by name (unreadable files are skipped)."""
        return user_parts.load_parts(self.parts_folder)[0]

    def user_parts_and_problems(self) -> tuple[list[UserPart], list[str]]:
        """The user parts, and why each part file that could not be read was refused, from one
        reading of ``parts_folder`` (``user_parts.load_parts``)."""
        return user_parts.load_parts(self.parts_folder)

    def user_part(self, name: str) -> UserPart:
        """The user part with this name (``user_parts.find_part``)."""
        return user_parts.find_part(name, self.parts_folder)

    def part_from_file(self, file_path: str) -> tuple[UserPart, list[str]]:
        """A ZMX or Optiland JSON file's elements as a part (``zmx_insert.part_from_file``)."""
        return zmx_insert.part_from_file(file_path, self.catalog)

    def rename_user_part(self, name: str, new_name: str) -> Path:
        """Rename a user part and its file (``user_parts.rename_part``)."""
        return user_parts.rename_part(name, new_name, self.parts_folder, self.catalog)

    def delete_user_part(self, name: str) -> None:
        """Delete a user part's file, for good (``user_parts.delete_part``)."""
        user_parts.delete_part(name, self.parts_folder)

    def make_singlet_part(
        self, spec: SingletSpec, name: str | None = None, overwrite: bool = False
    ) -> tuple[SingletDesign, UserPart]:
        """Design a glass singlet; save it as a user part (``singlet_design.save_singlet_part``)."""
        return singlet_design.save_singlet_part(
            spec, self.parts_folder, name, overwrite, self.catalog
        )

    def make_mirror_part(
        self, spec: MirrorSpec, name: str | None = None, overwrite: bool = False
    ) -> tuple[PlacedMirror, UserPart]:
        """Design a curved mirror; save it as a user part (``mirror_design.save_mirror_part``)."""
        return mirror_design.save_mirror_part(spec, self.parts_folder, name, overwrite)

    # ---------------------------------------------------------------- fields

    @_edits_fields
    def add_field(self) -> AnyField:
        """Add a field: a copy of the selected one, which then becomes the selected field.

        Starting from a copy means a new field is already sensible for the bench, and the
        user changes only what should differ. It gets the colour of its wavelength, even if
        the copied field had a colour of its own, so the two can be told apart once edited.

        Returns
        -------
        BeamField or ObjectPoint
            The new field (the last in ``state.fields``).
        """
        scan_mirror.check_may_add_or_remove(self.state)
        light_guide.check_may_add_or_remove(self.state)
        scanners.check_may_add_or_remove(self.state)
        new_field = replace(self.state.selected_field, colour=None)
        kept = list(range(len(self.state.fields)))
        fields.rearrange_set_aside(self.state, [*kept, self.state.selected_field_index])
        self.state.fields.append(new_field)
        self.state.selected_field_index = len(self.state.fields) - 1
        return new_field

    @_edits_fields
    def remove_fields(self, field_indices: list[int]) -> None:
        """Remove the given fields, always keeping at least one.

        If every field is listed, the first field is kept. The selection moves to the field
        just before the first one removed (or to the first field).

        Raises
        ------
        IndexError
            If any index is not a field; nothing is removed then.
        """
        scan_mirror.check_may_add_or_remove(self.state)
        light_guide.check_may_add_or_remove(self.state)
        scanners.check_may_add_or_remove(self.state)
        all_fields = self.state.fields
        for field_index in field_indices:
            if not 0 <= field_index < len(all_fields):
                raise IndexError(f"There is no field {field_index}")
        to_remove = sorted(set(field_indices))
        if len(to_remove) >= len(all_fields):
            to_remove = to_remove[1:]  # keep the first field
        if not to_remove:
            return
        kept = [index for index in range(len(all_fields)) if index not in to_remove]
        fields.rearrange_set_aside(self.state, kept)
        for index in reversed(to_remove):
            del all_fields[index]
        self.state.selected_field_index = min(max(to_remove[0] - 1, 0), len(all_fields) - 1)

    def select_field(self, field_index: int) -> None:
        """Make this field the one that autofocus and the single-field analyses use."""
        if not 0 <= field_index < len(self.state.fields):
            raise IndexError(f"There is no field {field_index}")
        self.state.selected_field_index = field_index

    @_edits_fields
    def set_field_value(self, field_index: int, attribute: str, value: float | bool) -> None:
        """Set one value of a field (see ``fields.set_field_value``)."""
        fields.set_field_value(self.state, field_index, attribute, value)

    @_edits_fields
    def set_fields_value(self, field_indices: list[int], attribute: str, value: float) -> None:
        """Give several fields one value, all or none (see ``fields.set_fields_value``)."""
        fields.set_fields_value(self.state, field_indices, attribute, value)

    @_edits_fields
    def set_all_fields(
        self, attribute: str, value: float, spread: all_fields.FieldSpread | None = None
    ) -> None:
        """Change one value of every field at once (see ``all_fields.set_all_fields``)."""
        all_fields.set_all_fields(self.state, attribute, value, spread)

    @_edits_fields
    def set_field_wavelengths(self, wavelengths_nm: list[float]) -> None:
        """Give every angle (or object point) every one of these wavelengths (see
        ``fields.set_wavelengths``)."""
        fields.set_wavelengths(self.state, wavelengths_nm)

    def set_colour_rule(self, rule: str) -> None:
        """Colour the fields by a rule (see ``field_colours.set_colour_rule``)."""
        field_colours.set_colour_rule(self.state, rule)

    def set_field_colour(self, field_index: int, colour: str | None) -> None:
        """Choose one field's colour (see ``field_colours.set_field_colour``)."""
        field_colours.set_field_colour(self.state, field_index, colour)

    def set_rays_per_field(self, ray_count: int) -> None:
        """Set how many rays are drawn per field (see ``fields.set_rays_per_field``)."""
        fields.set_rays_per_field(self.state, ray_count)

    @_edits_fields
    def set_finite_object(self, finite: bool) -> None:
        """Make the fields object points or beams (see ``fields.set_finite_object``)."""
        fields.set_finite_object(self.state, finite)

    # ---------------------------------------------------------------- key planes

    @_keeps_instruments
    def move_to(self, element_index: int, front_z: float) -> list[int] | None:
        """Put an element exactly somewhere (see ``key_planes.move_to``)."""
        return key_planes.move_to(self.state, element_index, front_z)

    # ---------------------------------------------------------------- aperture stop

    @_keeps_instruments
    def set_stop(self, element_index: int | None) -> None:
        """Choose the aperture stop, or none (see ``stop.set_stop``)."""
        open_diameter_mm = None
        if element_index is not None and 0 <= element_index < len(self.state.elements):
            element = self.state.elements[element_index]
            if isinstance(element, PlacedAperture) and element.is_open:
                open_diameter_mm = analysis.open_aperture_diameter_mm(self.state, element_index)
        stop.set_stop(self.state, element_index, open_diameter_mm)

    def stop_clipped_by(self) -> int | None:
        """What cuts the on-axis light before the stop (``analysis.stop_clipped_by``)."""
        return analysis.stop_clipped_by(self.state)

    def set_beam_profile(self, profile: str) -> None:
        """Make the beams uniform or Gaussian (see ``beam_profile.set_beam_profile``)."""
        beam_profile.set_beam_profile(self.state, profile)

    def set_gaussian_fill_factor(self, fill_factor: float) -> None:
        """Set how much Gaussian beams overfill their edge (see ``beam_profile.set_fill_factor``)."""
        beam_profile.set_fill_factor(self.state, fill_factor)

    @_edits_fields
    def set_scan_mirror(self, enabled: bool | None = None, **settings: Any) -> None:
        """Set the scan mirror on the source plane (see ``scan_mirror.set_scan_mirror``)."""
        scan_mirror.set_scan_mirror(self.state, enabled, **settings)

    @_edits_fields
    def set_light_guide(
        self,
        diameter_mm: float | None = None,
        numerical_aperture: float | None = None,
        rays: str | None = None,
    ) -> None:
        """Give the design a light guide, or change it (see ``light_guide.set_light_guide``)."""
        light_guide.set_light_guide(self.state, diameter_mm, numerical_aperture, rays)

    @_edits_fields
    def clear_light_guide(self) -> None:
        """Switch the light guide off, putting back the user's fields
        (``light_guide.clear_light_guide``)."""
        light_guide.clear_light_guide(self.state)

    def set_fields_fill_stop(self, fill: bool) -> None:
        """Aim the fields at the stop, or not (see ``stop.set_fields_fill_stop``)."""
        stop.set_fields_fill_stop(self.state, fill)

    def set_stop_fill_fraction(self, fraction: float) -> None:
        """Fill this fraction of the stop (see ``stop.set_stop_fill_fraction``)."""
        stop.set_stop_fill_fraction(self.state, fraction)

    # ---------------------------------------------------------------- detector

    def set_detector(
        self,
        shape: str | None = None,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
        acceptance_na: float | None = None,
        acceptance_half_angle_deg: float | None = None,
    ) -> Detector:
        """Add or change the image plane's detector (see ``detector.set_detector``)."""
        return detector.set_detector(
            self.state,
            shape,
            diameter_mm,
            width_mm,
            height_mm,
            acceptance_na,
            acceptance_half_angle_deg,
        )

    def remove_detector(self) -> None:
        """Take the detector away (see ``detector.remove_detector``)."""
        detector.remove_detector(self.state)

    def place_detector(
        self,
        z_mm: float,
        max_z_mm: float = np.inf,
        image_fixed: bool = False,
        new_detector: Detector | None = None,
    ) -> bool:
        """Move the image plane and give it a detector (see ``detector.place_detector``)."""
        return detector.place_detector(self.state, z_mm, max_z_mm, image_fixed, new_detector)

    # ---------------------------------------------------------------- tissue phantom

    @_edits_fields
    def set_tissue_phantom(self, preset: str | None = None, **values: Any) -> list[str]:
        """Give the design a tissue phantom or change it, and return warnings
        (``phantom_settings.set_tissue_phantom``)."""
        return phantom_settings.set_tissue_phantom(self.state, preset, **values)

    def clear_tissue_phantom(self) -> str:
        """Take the phantom and emitter away, and say what became of the source gap's medium
        (``phantom_settings.clear_tissue_phantom``)."""
        return phantom_settings.clear_tissue_phantom(self.state)

    def set_emitter(self, shape: str | None = None, **values: Any) -> Emitter:
        """Set the emitter in the phantom (``phantom_settings.set_emitter``)."""
        return phantom_settings.set_emitter(self.state, shape, **values)

    def compute_scattered_collection(
        self, depths_um: Sequence[float] | None = None, **sampling: Any
    ) -> scattered_collection.ScatteredCollection:
        """The phantom's light arriving at each place, at each depth
        (``scattered_collection.compute_scattered_collection``, on the design's phantom and
        emitter, ``phantom_settings.design_phantom``)."""
        phantom, emitter = phantom_settings.design_phantom(self.state)
        return scattered_collection.compute_scattered_collection(
            self.state, phantom, emitter, depths_um, **sampling
        )

    def compute_scattered_rays_at(
        self, depth_um: float | None = None, **settings: Any
    ) -> scattered_rays_at.RaysAtPlane:
        """The phantom's light at a plane behind the objective
        (``scattered_rays_at.scattered_rays_at`` on the design's phantom and emitter)."""
        phantom, emitter = phantom_settings.design_phantom(self.state)
        depth = emitter.depth_um if depth_um is None else depth_um
        return scattered_rays_at.scattered_rays_at(self.state, phantom, emitter, depth, **settings)

    def export_scattered_rays(
        self, path: str | Path, depth_um: float | None = None, **settings: Any
    ) -> tuple[Path, dict]:
        """Write one Stage A run's rays to a file (``ray_export.export_scattered_rays`` on the
        design's phantom, and its emitter at ``depth_um`` if given)."""
        phantom, emitter = phantom_settings.design_phantom(self.state)
        if depth_um is not None:
            emitter = replace(emitter, depth_um=float(depth_um))
        return ray_export.export_scattered_rays(self.state, phantom, emitter, path, **settings)

    # ---------------------------------------------------------------- optics

    def autofocus(self, move_source: bool = True, criterion: str | None = None) -> float:
        """Move the image plane to focus, and return its z (``focusing.autofocus``). With
        ``move_source`` False, as for "Lock focus", only the image plane moves
        (``focusing.focus_z``). ``criterion`` is ``focus_criterion`` if left out.

        Raises
        ------
        ValueError
            If the gap to the image plane is locked, or there is nowhere to focus.
        """
        placement.refuse_if_image_gap_locked(self.state, "focus")
        criterion = self.focus_criterion if criterion is None else criterion
        if move_source:
            return focusing.autofocus(self.state, criterion)
        self.state.image_z = focusing.focus_z(self.state, criterion)
        return self.state.image_z

    def source_image_z(self) -> float | None:
        """Where the source plane is imaged (see ``focusing.source_image_z``)."""
        return focusing.source_image_z(self.state)

    def trace_fast(
        self,
        detector_ray_count: int = 0,
        ray_count: int | None = None,
        exact_lit_pupil: bool = True,
        fan_along: str = "y",
    ) -> analysis.FastTrace:
        """Every field's spot and rays, and the first-order summary (``analysis.trace_fast``)."""
        return analysis.trace_fast(
            self.state,
            detector_ray_count,
            self.aim_memory,
            ray_count=ray_count,
            exact_lit_pupil=exact_lit_pupil,
            fan_along=fan_along,
        )

    def trace_at_evaluation_plane(
        self, spot_rings: int = analysis.SPOT_RINGS, exact_lit_pupil: bool = True
    ) -> analysis.FastTrace:
        """Every field's spot at the evaluation plane (``analysis.trace_fast`` of
        ``evaluated_state``); the same as ``trace_fast`` while it is the image plane."""
        return analysis.trace_fast(
            self.evaluated_state(),
            0,
            self.aim_memory,
            spot_rings,
            exact_lit_pupil=exact_lit_pupil,
        )

    def evaluated_state(self) -> OpticalState:
        """The design the analyses that follow the evaluation plane are given
        (``evaluation_plane.evaluated_state``)."""
        return evaluation_plane.evaluated_state(self.state)

    def evaluation_z(self) -> float | None:
        """z (mm) of the evaluation plane in use; None while it is the image plane
        (``evaluation_plane.evaluation_z``)."""
        return evaluation_plane.evaluation_z(self.state)

    def set_evaluation_plane(self, z_mm: float) -> None:
        """Put the evaluation plane at z and make it separate
        (``evaluation_plane.set_evaluation_plane``)."""
        evaluation_plane.set_evaluation_plane(self.state, z_mm)

    def separate_evaluation_plane(self) -> float:
        """Make the evaluation plane separate, where it last was
        (``evaluation_plane.separate_evaluation_plane``)."""
        return evaluation_plane.separate_evaluation_plane(self.state)

    def move_evaluation_plane_to_nearest_focus(self) -> float:
        """Put the evaluation plane on the real focus nearest it (``key_planes.nearest_focus_z``);
        the image plane stays where it is. Returns its z (mm)."""
        z_mm = key_planes.nearest_focus_z(self.state)
        evaluation_plane.set_evaluation_plane(self.state, z_mm)
        return z_mm

    def couple_evaluation_plane(self) -> None:
        """Make the evaluation plane the image plane again
        (``evaluation_plane.couple_evaluation_plane``)."""
        evaluation_plane.couple_evaluation_plane(self.state)

    def compute_detector(self) -> list[analysis.DetectorLight]:
        """Each field's light at the detector (see ``analysis.compute_detector``)."""
        return analysis.compute_detector(self.state)

    def compute_section_summaries(self) -> cylinder_focus.SectionSummaries | None:
        """First-order properties of both sections, with a cylindrical lens
        (``cylinder_focus.section_summaries``)."""
        return cylinder_focus.section_summaries(self.state)

    def compute_f_number(self) -> analysis.FNumberResult | None:
        """f-number from the transmitted beam (see ``analysis.compute_f_number``)."""
        return analysis.compute_f_number(self.state)

    def build_scene(self) -> scene.Scene:
        """The bench as 3D geometry, for the 3D views (``scene.build_scene``)."""
        return scene.build_scene(self.state)

    def compute_core_image(self) -> light_guide_image.CoreImage:
        """The image of the light guide's core at the evaluation plane
        (``light_guide_image.compute_core_image``)."""
        return light_guide_image.compute_core_image(self.evaluated_state())

    def compute_core_on_detector(self) -> list[analysis.DetectorLight]:
        """The light guide's core at the detector, per wavelength
        (``light_guide_image.compute_core_on_detector``)."""
        return light_guide_image.compute_core_on_detector(self.state)

    def unavailable_analyses(
        self, selected_spot: analysis.SpotResult | None = None
    ) -> dict[str, str]:
        """Why analyses mean nothing for this design (``availability.unavailable_reasons``)."""
        return availability.unavailable_reasons(self.evaluated_state(), selected_spot)

    def compute_through_focus(
        self, fast_trace: analysis.FastTrace
    ) -> focus_curves.ThroughFocusResult:
        """RMS radius against image plane position (``focus_curves.compute_through_focus``)."""
        return focus_curves.compute_through_focus(self.evaluated_state(), fast_trace)

    def compute_ray_fan(self) -> analysis.RayFanResult:
        """Transverse ray aberration (see ``analysis.compute_ray_fan``)."""
        return analysis.compute_ray_fan(self.evaluated_state())

    def compute_mtf(self) -> mtf.MtfResult:
        """The MTF of the selected field (see ``mtf.compute_mtf``)."""
        return mtf.compute_mtf(self.evaluated_state())

    def compute_field_curvature(self) -> focus_curves.FieldCurvatureResult:
        """Best focus against field angle (see ``focus_curves.compute_field_curvature``)."""
        return focus_curves.compute_field_curvature(self.evaluated_state())

    def compute_distortion(
        self, reference: str = "chief_ray", mapping: str = "f-tan"
    ) -> distortion.DistortionResult:
        """Grid distortion of points or beam angles (``distortion.compute_distortion``)."""
        return distortion.compute_distortion(self.evaluated_state(), reference, mapping=mapping)

    def compute_focal_rays(
        self, field_index: int | None = None, fan_rays: int = focal_rays.FAN_RAYS
    ) -> focal_rays.FocalRaysResult:
        """The rays near the image plane by wavelength (``focal_rays.compute_focal_rays``)."""
        return focal_rays.compute_focal_rays(self.evaluated_state(), field_index, fan_rays)

    def compute_annotations(self) -> overlays.Annotations:
        """The teaching overlays (see ``overlays.compute_annotations``)."""
        return overlays.compute_annotations(self.state)

    def is_nearly_afocal(self) -> bool:
        """True if the design is afocal but for a little (``availability.design_is_nearly_afocal``)."""
        return availability.design_is_nearly_afocal(self.state)

    def compute_collimation(self) -> collimation.CollimationResult:
        """The light leaving the last lens (see ``collimation.compute_collimation``)."""
        return collimation.compute_collimation(self.state)

    def compute_transmission(self) -> transmission.TransmissionResult:
        """What the glass and surfaces pass (``transmission.compute_transmission``)."""
        return transmission.compute_transmission(self.state, catalog=self.catalog)

    def compute_collection(
        self, replicates: int = collection.REPLICATES
    ) -> collection.CollectionResult:
        """Of the light the objective collects, the share delivered to the detector
        (``collection.compute_collection``)."""
        return collection.compute_collection(self.state, self.catalog, replicates)

    def compute_transmission_spectrum(self) -> transmission.TransmissionSpectrum:
        """Transmission against wavelength (``transmission.compute_transmission_spectrum``)."""
        return transmission.compute_transmission_spectrum(self.state, catalog=self.catalog)

    def compute_dispersion(self) -> dispersion.DispersionResult:
        """The GDD of the glass (``dispersion.compute_dispersion``)."""
        return dispersion.compute_dispersion(self.state)

    def compute_dispersion_spectrum(self) -> dispersion.DispersionSpectrum:
        """GDD against wavelength (``dispersion.compute_dispersion_spectrum``)."""
        return dispersion.compute_dispersion_spectrum(self.state)

    def compute_vignetting(
        self, max_angle_deg: float | None = None, points: int = vignetting.VIGNETTING_POINTS
    ) -> vignetting.VignettingResult:
        """Light lost against field angle (see ``vignetting.compute_vignetting``)."""
        return vignetting.compute_vignetting(self.evaluated_state(), max_angle_deg, points)

    def compute_psf(self) -> wavefront_results.PsfResult:
        """The selected field's PSF (see ``wavefront_results.compute_psf``)."""
        return wavefront_results.compute_psf(self.evaluated_state())

    def compute_light_sheet(self) -> light_sheet.LightSheetResult:
        """The selected field's light sheet across a line focus
        (``light_sheet.compute_light_sheet``)."""
        return light_sheet.compute_light_sheet(self.evaluated_state())

    def prepare_light_sheet(self) -> light_sheet.LightSheetPlan:
        """The selected field's light sheet traced, its sums left to do
        (``light_sheet.prepare_light_sheet``)."""
        return light_sheet.prepare_light_sheet(self.evaluated_state())

    def compute_star_field(
        self, width_deg: float | None = None, magnification: float | None = None
    ) -> star_field.StarFieldResult:
        """A field of stars as the design images them (``star_field.compute_star_field``)."""
        return star_field.compute_star_field(self.state, width_deg, magnification)

    def compute_star_test(
        self, largest_defocus_waves: float = star_test.DEFAULT_LARGEST_DEFOCUS_WAVES
    ) -> star_test.StarTestResult:
        """One star in and out of focus, from the PSF (``star_test.compute_star_test``)."""
        return star_test.compute_star_test(self.state, largest_defocus_waves)

    def compute_wavefront_vs_field(
        self, max_angle_deg: float | None = None, points: int = wavefront.WAVEFRONT_POINTS
    ) -> wavefront_results.WavefrontVsFieldResult:
        """Strehl and wavefront error across the field
        (``wavefront_results.compute_wavefront_vs_field``)."""
        return wavefront_results.compute_wavefront_vs_field(
            self.evaluated_state(), max_angle_deg, points
        )

    def compute_wavefront_map(self) -> wavefront_map.WavefrontMapResult:
        """The selected field's OPD across its pupil (``wavefront_map.compute_wavefront_map``)."""
        return wavefront_map.compute_wavefront_map(self.evaluated_state())

    def compute_opd_fan(self) -> wavefront_map.OpdFanResult:
        """The selected field's OPD fans (``wavefront_map.compute_opd_fan``)."""
        return wavefront_map.compute_opd_fan(self.evaluated_state())

    def compute_polychromatic_spot(
        self, field_index: int | None = None
    ) -> polychromatic.PolychromaticSpotResult:
        """The spot at all wavelengths (``polychromatic.compute_polychromatic_spot``)."""
        return polychromatic.compute_polychromatic_spot(self.evaluated_state(), field_index)

    def compute_polychromatic_mtf(
        self, field_index: int | None = None
    ) -> polychromatic.PolychromaticMtfResult:
        """The MTF for all wavelengths (``polychromatic.compute_polychromatic_mtf``)."""
        return polychromatic.compute_polychromatic_mtf(self.evaluated_state(), field_index)

    def compute_focal_shift(
        self, field_index: int | None = None, points: int = polychromatic.FOCAL_SHIFT_POINTS
    ) -> polychromatic.FocalShiftResult:
        """Best focus against wavelength (``polychromatic.compute_focal_shift``)."""
        return polychromatic.compute_focal_shift(self.evaluated_state(), field_index, points)

    def compute_beam_crossing(self) -> beam_crossing.BeamCrossingResult:
        """Where scanned beams cross behind the lenses
        (``beam_crossing.compute_beam_crossing``)."""
        return beam_crossing.compute_beam_crossing(self.state)

    @_keeps_instruments
    def put_back_on_focus(self, keys: list[focal_links.LinkKey]) -> None:
        """Move planes back onto focal points (``focal_links.put_back_on_focus``)."""
        focal_links.put_back_on_focus(self.state, keys)

    def set_back_aperture(self, element_index: int | None) -> None:
        """Mark the element the beams are looked at on (``back_aperture.set_back_aperture``)."""
        back_aperture.set_back_aperture(self.state, element_index)

    def compute_back_aperture(
        self,
        element_index: int | None = None,
        max_angle_deg: float | None = None,
        points: int = field_sweep.FOOTPRINT_POINTS,
    ) -> field_sweep.BackApertureResult:
        """The beams on the back aperture (see ``field_sweep.compute_back_aperture``)."""
        return field_sweep.compute_back_aperture(self.state, element_index, max_angle_deg, points)

    def compute_footprint_diagram(
        self,
        element: ElementRef | None = None,
        surface: int | None = None,
        fields: Sequence[int] | None = None,
        wavelengths_nm: Sequence[float] | None = None,
    ) -> footprint_diagram.FootprintDiagramResult:
        """Every field's rays on one surface (see ``footprint_diagram``)."""
        return footprint_diagram.compute_footprint_diagram(
            self.state, element, surface, fields, wavelengths_nm
        )

    def compute_alignment_card(
        self, plane: str | None = None, total_rays: int = alignment_card.SETTLED_TOTAL_RAYS
    ) -> alignment_card.AlignmentCardResult:
        """The light on an alignment card held at a plane (``alignment_card``)."""
        return alignment_card.compute_alignment_card(self.state, plane, total_rays)

    def compute_footprint(
        self, max_angle_deg: float | None = None, points: int = field_sweep.FOOTPRINT_POINTS
    ) -> field_sweep.FootprintResult:
        """Where the light lands, and the field of view (``field_sweep.compute_footprint``)."""
        return field_sweep.compute_footprint(self.evaluated_state(), max_angle_deg, points)

    def compute_rms_vs_field(
        self, max_angle_deg: float | None = None, points: int = field_sweep.RMS_VS_FIELD_POINTS
    ) -> field_sweep.RmsVsFieldResult:
        """RMS spot radius against angle (see ``field_sweep.compute_rms_vs_field``)."""
        return field_sweep.compute_rms_vs_field(self.evaluated_state(), max_angle_deg, points)

    # ---------------------------------------------------------------- named designs

    @property
    def chosen_design(self) -> str | None:
        """The named design last chosen or saved. Setting it adds it to ``recent_designs``."""
        return self._chosen_design

    @chosen_design.setter
    def chosen_design(self, name: str | None) -> None:
        self._chosen_design = name
        if name is not None:
            self.recent_designs = [each for each in self.recent_designs if each != name] + [name]

    def current_design(self) -> str | None:
        """The named design on the bench: the one last chosen or kept, else one the bench
        matches, else None."""
        if any(design.name == self.chosen_design for design in self.named_designs):
            return self.chosen_design
        return named_designs.matching_design(self.named_designs, self.state)

    def design_is_edited(self) -> bool:
        """True if the bench differs from every named design (and there is at least one)."""
        found = named_designs.matching_design(self.named_designs, self.state)
        return bool(self.named_designs) and found is None

    def keep_bench_in_design(self) -> None:
        """Keep the bench's changes in the design on it (``named_designs.keep_bench``)."""
        named_designs.keep_bench(self.named_designs, self.current_design(), self.state)

    def designs_as_shown(self) -> list[named_designs.NamedDesign]:
        """The named designs, the one on the bench as the bench has it
        (``named_designs.with_bench``)."""
        return named_designs.with_bench(self.named_designs, self.current_design(), self.state)

    def add_named_design(self, name: str, note: str = "") -> None:
        """Keep the bench as a new named design (``named_designs.add_design``)."""
        named_designs.add_design(self.named_designs, self.state, name, note)
        self.chosen_design = self.history.current_tag = name.strip()

    def update_named_design(self, name: str) -> None:
        """Keep the bench in place of a named design (``named_designs.update_design``)."""
        named_designs.update_design(self.named_designs, name, self.state)
        self.chosen_design = self.history.current_tag = name

    def edit_named_design(self, name: str, new_name: str, note: str) -> None:
        """Rename a named design, change its note (``named_designs.edit_design``)."""
        named_designs.edit_design(self.named_designs, name, new_name, note)
        self.history.rename_tag(name, new_name.strip())
        self.recent_designs = [
            new_name.strip() if each == name else each for each in self.recent_designs
        ]
        if self.chosen_design == name:
            self.chosen_design = new_name.strip()

    def remove_named_design(self, name: str) -> None:
        """Forget a named design; the bench stays (``named_designs.remove_design``)."""
        named_designs.remove_design(self.named_designs, name)
        self.history.rename_tag(name, None)  # or undo could write into a new one of that name
        if self.chosen_design == name:
            self.chosen_design = None

    def delete_named_design(self, name: str) -> None:
        """Delete a named design; if the bench was it, show another, or an empty bench
        (``named_designs.design_to_show_after_deleting``)."""
        on_bench = name == self.current_design()
        successor = named_designs.design_to_show_after_deleting(
            self.named_designs, name, self.recent_designs
        )
        self.remove_named_design(name)
        if not on_bench:
            return
        if successor is None:
            self.state = named_designs.empty_bench(self.state)
        else:
            self.choose_named_design(successor)

    def choose_named_design(self, name: str) -> None:
        """Put a named design on the bench (``named_designs.design_for_bench``).

        The design left keeps the bench's changes. A bench that is no design's is replaced;
        undo brings it back.
        """
        self.keep_bench_in_design()
        self.state = named_designs.design_for_bench(self.named_designs, name, self.state)
        self.chosen_design = name

    # ---------------------------------------------------------------- undo and redo

    def record_undo_step(self, merge_key: Hashable | None = None) -> None:
        """Make the changes since the last step undoable as one (see ``UndoHistory.record``)."""
        # The fields follow the scanners, also after an edit that only reordered them.
        scanners.sync_fields(self.state)
        self.history.record(self.state, merge_key, self.chosen_design)

    def amend_undo_step(self) -> None:
        """Take the bench as it is into the current step, without making a new one."""
        self.history.amend(self.state, self.chosen_design)

    def clear_undo_history(self) -> None:
        """Forget every undo step: the bench as it is now becomes the starting point."""
        self.history.reset(self.state, self.chosen_design)

    def undo(self) -> bool:
        """Go back one step. Returns False (changing nothing) if there is none."""
        return self._show_history_state(self.history.undo())

    def redo(self) -> bool:
        """Redo the step last undone. Returns False (changing nothing) if there is none."""
        return self._show_history_state(self.history.redo())

    def _show_history_state(self, state: OpticalState | None) -> bool:
        if state is None:
            return False
        self.state = state
        self.chosen_design = self.history.current_tag
        return True

    # ---------------------------------------------------------------- files

    def has_unsaved_changes(self) -> bool:
        """True if the design differs from the one last saved, opened, imported or started.

        Adding, changing or removing a named design counts. Which field is selected is saved
        in a project file, but choosing another one does not count as a change. Nor does an
        image plane moved by less than ``history.IMAGE_Z_TOLERANCE_MM``, as "Lock focus"
        refocusing an unchanged bench does.
        """
        changed_designs = self.named_designs != self.saved_named_designs
        return changed_designs or not same_design(self.state, self.saved_state)

    def mark_saved(self) -> None:
        """Remember the current design as the saved one.

        Called by ``save_project``, ``load_project``, ``load_zmx`` and ``new_design``. A
        front end calls it itself after changes that count as part of starting up (e.g. the
        first autofocus).
        """
        self.saved_state = copy.deepcopy(self.state)
        self.saved_named_designs = copy.deepcopy(self.named_designs)

    def new_design(self) -> None:
        """Start again: no lenses, one default field, no project file.

        Counts as saved; clears undo.
        """
        self.state = OpticalState()
        self.project_path = None
        self.named_designs = []
        self.recent_designs = []
        self.chosen_design = None
        self.mark_saved()
        self.clear_undo_history()

    def new_design_from_example(self, name: str) -> None:
        """Start again from the example design ``name``, as ``new_design`` does.

        The examples, by name, are ``examples.EXAMPLES``.

        Raises
        ------
        KeyError
            If there is no example of that name.
        """
        example = examples.EXAMPLES[name]()
        self.new_design()
        self.state = example
        field_colours.start_automatic_rule(self.state)
        self.mark_saved()
        self.clear_undo_history()

    def save_project(
        self, file_path: str | Path | None = None, forget_import: bool = False
    ) -> Path:
        """Save the whole design as a RayCrafter project file, and count it as saved.

        Parameters
        ----------
        file_path : str or Path, optional
            Where to save. Defaults to ``project_path``, the file last saved or opened.
            ``project_file.FILE_EXTENSION`` is added if the name has no extension.
        forget_import : bool
            If True, drop the record of the file the design was imported from
            (``OpticalState.imported_from``), so that from now on it is a design of its own
            rather than an import. The record is dropped only if the save succeeds.

        Returns
        -------
        Path
            The file written, which becomes ``project_path``.

        Raises
        ------
        ValueError
            If no path is given and the design has no project file yet.
        """
        if file_path is None:
            if self.project_path is None:
                raise ValueError("The design has no project file yet, so give a file path.")
            file_path = self.project_path
        target = Path(file_path)
        if not target.suffix:
            target = target.with_suffix(project_file.FILE_EXTENSION)
        self.keep_bench_in_design()
        state_to_save = replace(self.state, imported_from=None) if forget_import else self.state
        project_file.save_project(state_to_save, target, self.named_designs)
        self.state.imported_from = state_to_save.imported_from
        if forget_import:
            self.history.forget_imported_source()  # or undo would bring the record back
        self.project_path = target
        self.mark_saved()
        return target

    def load_project(self, file_path: str | Path) -> list[str]:
        """Replace the design with the one in a project file, clearing the undo history.
        Returns what was put right as it was read (``project_file.Project.notes``).

        Raises
        ------
        project_file.ProjectFileError
            If the file cannot be read or is not a valid project. The design is then left
            as it was.
        """
        project = project_file.read_project(file_path)
        self.state = project.state
        self.named_designs = project.named_designs
        self.recent_designs = []
        self.chosen_design = named_designs.matching_design(self.named_designs, self.state)
        self.project_path = Path(file_path)
        self.mark_saved()
        self.clear_undo_history()
        return project.notes

    def save_zmx(self, file_path: str) -> list[str]:
        """Export the system to a Zemax .zmx file; return what the file leaves out.

        This does not count as saving the design. The list is ``zmx_left_out.left_out_of_zmx``
        (empty if the file holds the whole design).
        """
        zmx_export.save_zmx(self.state, file_path)
        return zmx_left_out.left_out_of_zmx(self.state, self.named_designs)

    def save_step(self, file_path: str | Path, ray_rings: int = 0) -> step_export.StepExport:
        """Export the design as a STEP file for CAD (``step_export.export_step``)."""
        return step_export.export_step(self.state, file_path, ray_rings)

    def save_svg(self, file_path: str | Path) -> Path:
        """Export the bench as an SVG drawing (``svg_export.save_svg``)."""
        return svg_export.save_svg(self.state, file_path)

    def load_zmx(self, file_path: str) -> list[str]:
        """Replace the bench with the system in a Zemax .zmx file, clearing the undo history.

        The imported design counts as saved, and has no project file until it is saved.

        Returns
        -------
        list of str
            Notes on anything that was simplified (see ``zmx_import.load_zmx``).

        Raises
        ------
        zmx_import.ZmxImportError
            If the file cannot be read or describes something RayCrafter cannot show. The
            bench is then left as it was.
        """
        imported = zmx_import.load_zmx(file_path, self.catalog)
        self.state = imported.state
        self.project_path = None
        self.named_designs = []
        self.recent_designs = []
        self.chosen_design = None
        self.mark_saved()
        self.clear_undo_history()
        return imported.notes

    def can_reimport_original_zmx(self) -> bool:
        """Whether the design carries the ZMX file it came from (``zmx_reimport``)."""
        return zmx_reimport.why_cannot_reimport(self.state) is None

    def reimport_original_zmx(self, discard_changes: bool = False) -> list[str]:
        """Replace only the bench with a fresh import of its embedded ZMX file; undoable.

        The project file and the named designs stay, and the design counts as unsaved if it
        now differs from the saved one. Returns the import notes. Details, and the
        ``ValueError`` cases, are in ``zmx_reimport.reimport_original_zmx``.
        """
        imported = zmx_reimport.reimport_original_zmx(self.state, self.catalog, discard_changes)
        self.record_undo_step()  # anything not yet a step, so that undo returns to it
        self.state = imported.state
        self.record_undo_step()
        return imported.notes
