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
- ``return_pass``: light sent back through the same lenses; ``return_pass_edits`` runs the
  edits of a design that has it.
- ``replacement``: replacing a lens in place.
- ``gap_optimisation``: setting a gap to collimate the output or focus.
- ``gap_search``: setting several gaps at once for a task and its targets.
- ``lens_swap``: a better lens from the catalogue in the place of one.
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
the undo history, and saving and opening files. What follows an edit of any kind (the colour
rule, the guard of the instruments, the return pass) is in ``model_guards``. The read-only analyses are inherited from
``ModelAnalyses`` (``model_analyses``), and the named designs, undo, files and user parts from
``ModelFiles`` (``model_files``).

Example
-------
>>> from raycrafter.core.model import OpticalModel
>>> model = OpticalModel()  # starts with the packaged default design (an ACT508-200-A)
>>> model.autofocus()  # doctest: +SKIP
>>> model.trace_fast().spot.rms_radius  # doctest: +SKIP
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from raycrafter.core import (
    aberrated_lens_fit,
    all_fields,
    analysis,
    apertures,
    assemblies,
    back_aperture,
    beam_profile,
    beam_splitter_cube,
    correction_collar,
    cylinders,
    detector,
    evaluation_plane,
    field_colours,
    fields,
    focal_links,
    focusing,
    fold_mirrors,
    gap_optimisation,
    gap_search,
    gaps,
    image_surface,
    instruments,
    key_planes,
    labels,
    lens_coating,
    lens_swap_bench,
    light_guide,
    media,
    moving,
    named_designs,
    oap_parts,
    obstructions,
    own_focus,
    phantom_settings,
    placement,
    plate_tilt,
    plossl,
    polarisation,
    polarisation_parts,
    polarisation_plates,
    project_file,
    ray_export,
    replacement,
    return_pass,
    scanner_parts,
    scanners,
    source_power,
    stop,
    tolerances,
    user_parts,
    windows,
)
from raycrafter.core.aim_memory import (
    AimMemory,
)
from raycrafter.core.design_request import DesignRequest
from raycrafter.core.history import UndoHistory
from raycrafter.core.model_analyses import ModelAnalyses
from raycrafter.core.model_files import ModelFiles
from raycrafter.core.model_guards import (
    edits_fields,
    edits_instruments,
    follows_return_pass,
    keeps_instruments,
)
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.placement import (  # noqa: F401  (imported from here too)
    FIRST_ELEMENT_MIN_Z,
    INITIAL_LENS_Z,
    LENS_GAP_MM,
)
from raycrafter.core.plossl import PLOSSL_GAP_MM  # noqa: F401  (imported from here too)
from raycrafter.core.state import (
    AnyElement,
    AnyField,
    Detector,
    DetectorHousing,
    Instrument,
    LensAberrations,
    LensCoating,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.core.tissue_scattering import Emitter
from raycrafter.lenscatalog import scanners as scanner_catalogue
from raycrafter.lenscatalog import thorlabs, vendors
from raycrafter.lenscatalog.catalog import UNCOATED, CatalogEntry, LensCatalog

# The design every new ``OpticalModel`` starts with (unless told to start empty).
DEFAULT_DESIGN_FILE = Path(__file__).with_name("default_design.raycrafter")
# Its lens. A model whose catalogue lacks it starts empty, as it has no such part to show.
DEFAULT_LENS_PART = "ACT508-200-A"


class OpticalModel(ModelFiles, ModelAnalyses):
    """A row of lenses on an optical axis, a beam and an image plane.

    Its methods are in three files: this one (editing the bench), ``model_files.ModelFiles``
    (named designs, undo, files and user parts) and ``model_analyses.ModelAnalyses`` (the
    analyses, which change nothing). Each is a one-line wrapper on a topic module of ``core``.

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
        # The window's "Lock focus": it puts the image plane in focus after every edit, so the
        # image plane is not in the way of what is moved (``image_gives_way``). Neither saved.
        self.focus_is_locked: bool = False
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
            raise ValueError(f"{part_number} is a mirror, not a lens: use add_mirror")
        return placement.make_lens(entry, front_z)

    def make_catalogue_part(
        self, part_number: str, front_z: float = INITIAL_LENS_Z, vendor: str | None = None
    ) -> tuple[list[AnyElement], str | None]:
        """What a catalogue part is on the bench, not yet placed, and the name of the assembly
        it makes (None for one element): a mirror (``make_mirror``), or a lens, with the
        diode window of a collimating asphere (``placement.make_catalogue_elements``). The
        lens browser places both."""
        entry = self.catalog.find(part_number, vendor)
        if entry.is_mirror:
            return [self.make_mirror(front_z, part_number, vendor)], None
        return placement.make_catalogue_elements(entry, front_z)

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
        objective: AplanaticObjective,
        z: float = INITIAL_LENS_Z,
        label: str = "",
        to_sample: bool = False,
    ) -> PlacedLens:
        """A datasheet objective with its principal plane at ``z`` (``placement.make_objective``)."""
        return placement.make_objective(objective, z, label, to_sample)

    @keeps_instruments
    def set_objective(self, element_index: int, objective: AplanaticObjective) -> None:
        """Change a datasheet objective's values (``placement.set_objective``)."""
        placement.set_objective(self.state, element_index, objective)

    @keeps_instruments
    def set_paraxial_lens(
        self, element_index: int, focal_length_mm: float, diameter_mm: float
    ) -> None:
        """Change a paraxial lens's focal length and diameter (``placement.set_paraxial_lens``)."""
        placement.set_paraxial_lens(self.state, element_index, focal_length_mm, diameter_mm)

    @follows_return_pass
    def fit_beams_to_lens(self, element_index: int) -> bool:
        """Make a paraxial lens with aberrations the stop the beams fill, with the design's
        largest field as its full field (``aberrated_lens_fit.fit_beams_to_lens``)."""
        return aberrated_lens_fit.fit_beams_to_lens(self.state, element_index)

    @keeps_instruments
    def set_lens_rotation(self, element_index: int, rotation_deg: float) -> None:
        """Turn a cylindrical or rectangular lens by 0 or 90 degrees (``cylinders.set_lens_rotation``)."""
        cylinders.set_lens_rotation(self.state, element_index, rotation_deg)

    @keeps_instruments
    def set_plate_tilt(self, element_index: int, tilt_x_deg: float, tilt_y_deg: float) -> None:
        """Tilt a flat plate about x or y, about its centre (``plate_tilt.set_plate_tilt``)."""
        plate_tilt.set_plate_tilt(self.state, element_index, tilt_x_deg, tilt_y_deg)

    @keeps_instruments
    def set_lens_aberrations(self, element_index: int, aberrations: LensAberrations | None) -> None:
        """Give a paraxial lens aberrations, or none (``placement.set_lens_aberrations``)."""
        placement.set_lens_aberrations(self.state, element_index, aberrations)

    @keeps_instruments
    def set_lens_coating(
        self, element_index: int, coating: LensCoating | None, whole_assembly: bool = False
    ) -> None:
        """Say how a lens, or each of its assembly, is coated (``lens_coating.set_lens_coating``)."""
        lens_coating.set_lens_coating(
            self.state, element_index, coating, self.catalog, whole_assembly
        )

    @staticmethod
    def make_window(
        diameter_mm: float | None = None,
        thickness_mm: float = windows.DEFAULT_THICKNESS_MM,
        material: str = windows.DEFAULT_MATERIAL,
        coating: str = UNCOATED,
        z: float = INITIAL_LENS_Z,
        width_mm: float | None = None,
        height_mm: float | None = None,
    ) -> PlacedLens:
        """A flat glass window at ``z``, not yet on the bench (``windows.make_window``)."""
        return windows.make_window(
            diameter_mm, thickness_mm, material, coating, z, width_mm, height_mm
        )

    @keeps_instruments
    def set_window(
        self,
        element_index: int,
        diameter_mm: float | None = None,
        thickness_mm: float | None = None,
        material: str | None = None,
        coating: str | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
    ) -> None:
        """Change a window's size, material or coating; None keeps a setting
        (``windows.set_window``)."""
        windows.set_window(
            self.state,
            element_index,
            diameter_mm,
            thickness_mm,
            material,
            coating,
            width_mm,
            height_mm,
        )

    @staticmethod
    def make_cube(z: float = INITIAL_LENS_Z, **settings: Any) -> PlacedLens:
        """A beam splitter cube at ``z``, not yet on the bench (``beam_splitter_cube.make_cube``)."""
        return beam_splitter_cube.make_cube(z=z, **settings)

    @keeps_instruments
    def set_cube(
        self,
        element_index: int,
        size_mm: float | None = None,
        material: str | None = None,
        coating: str | None = None,
        side_deg: float | None = None,
        turns: bool | None = None,
        turns_back: bool | None = None,
        kind: str | None = None,
        turned_share: float | None = None,
        p_transmitted: float | None = None,
        s_turned: float | None = None,
    ) -> None:
        """Change a beam splitter cube, which way the light goes in it or how it is shared; None
        keeps a setting (``polarisation_parts.set_cube``)."""
        shares = dict(turned_share=turned_share, p_transmitted=p_transmitted, s_turned=s_turned)
        polarisation_parts.set_cube(
            self.state,
            element_index,
            size_mm=size_mm,
            material=material,
            coating=coating,
            side_deg=side_deg,
            turns=turns,
            turns_back=turns_back,
            kind=kind,
            **shares,
        )

    @staticmethod
    def make_polarisation_plate(z: float = INITIAL_LENS_Z, **settings: Any) -> PlacedLens:
        """A wave plate or polariser at ``z``, not yet on the bench
        (``polarisation_plates.make_plate``)."""
        return polarisation_plates.make_plate(z=z, **settings)

    @keeps_instruments
    def set_polarisation_plate(self, element_index: int, settings: dict[str, Any]) -> None:
        """Change a wave plate or polariser (``polarisation_parts.set_plate``)."""
        polarisation_parts.set_plate(self.state, element_index, **settings)

    @staticmethod
    def make_polarisation_part(
        part_number: str, z: float = INITIAL_LENS_Z, **settings: Any
    ) -> tuple[list[PlacedLens], str | None]:
        """A catalogue wave plate, polariser or polarising cube at ``z``, not yet on the bench, and
        the name of its assembly (``polarisation_parts.make_part``)."""
        return polarisation_parts.make_part(part_number, z, **settings)

    @edits_fields
    @keeps_instruments
    def add_polarisation_part(
        self, part_number: str, front_z: float | None = None, settings: dict[str, Any] | None = None
    ) -> list[int]:
        """Put a catalogue wave plate, polariser or polarising cube on the bench
        (``polarisation_parts.add_part``)."""
        return polarisation_parts.add_part(self.state, part_number, front_z, **(settings or {}))

    @keeps_instruments
    def set_collar(
        self, element_index: int, cover_glass_mm: float | None = None, gap_mm: float | None = None
    ) -> None:
        """Turn an objective's correction collar to a mark, or to a gap
        (``correction_collar.set_cover_glass``, ``set_gap``)."""
        if gap_mm is not None:
            correction_collar.set_gap(self.state, element_index, gap_mm)
        elif cover_glass_mm is not None:
            correction_collar.set_cover_glass(self.state, element_index, cover_glass_mm)

    @keeps_instruments
    def set_collar_for_bench(self, element_index: int) -> correction_collar.CollarSetting:
        """Turn the collar to its best for the glass and water on the bench, and focus again
        (``correction_collar.set_for_bench``)."""
        return correction_collar.set_for_bench(self.state, element_index)

    @keeps_instruments
    def set_gap_medium(self, gap_index: int, medium: str) -> None:
        """Fill a gap with a medium, or "air" to empty it (``media.set_gap_medium``)."""
        media.set_gap_medium(self.state, gap_index, medium)

    @keeps_instruments
    def add_lens(self, part_number: str, vendor: str | None = None) -> PlacedLens:
        """Place a catalogue lens just after the last one and return it
        (``placement.append_element``); with its diode window, if it has one, as an assembly
        (``placement.place_run``)."""
        return self.insert_lens(part_number, None, vendor)

    @edits_fields
    @keeps_instruments
    def insert_lens(
        self, part_number: str, front_z: float | None, vendor: str | None = None
    ) -> PlacedLens:
        """Place a catalogue lens, with its diode window if it has one, its front as near
        ``front_z`` as fits (None: just after the last element), and return the lens
        (``placement.make_catalogue_elements``, ``placement.place_run``)."""
        entry = self.catalog.find(part_number, vendor)
        if entry.is_mirror:
            raise ValueError(f"{part_number} is a mirror, not a lens: use add_mirror")
        new_elements, assembly_name = placement.make_catalogue_elements(entry)
        lens = next(e for e in new_elements if isinstance(e, PlacedLens) and e.window is None)
        if len(new_elements) == 1 and front_z is None:
            placement.append_element(self.state, lens)
        else:
            placement.place_run(self.state, new_elements, front_z, assembly_name)
        return lens

    @keeps_instruments
    def append_element(self, new_element: AnyElement) -> int:
        """Put an element not yet on the bench just after the last one, as ``add_lens`` does;
        its index (``placement.append_element``)."""
        placement.append_element(self.state, new_element)
        return next(i for i, each in enumerate(self.state.elements) if each is new_element)

    def free_front_z(
        self,
        new_elements: list[AnyElement],
        requested_front_z: float,
        max_back_z: float = np.inf,
    ) -> float | None:
        """Nearest front z where new elements fit (see ``placement.free_front_z``)."""
        return placement.free_front_z(self.state, new_elements, requested_front_z, max_back_z)

    @edits_fields
    @keeps_instruments
    def insert_element(self, new_element: AnyElement, max_image_z: float = np.inf) -> int:
        """Put one element on the bench at its own z; its index (``placement.insert_elements``)."""
        return placement.insert_elements(self.state, [new_element], max_image_z)[0]

    @edits_fields
    @keeps_instruments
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
        an element of a part that is one, such as a cage cube, removes the whole part
        (``instruments.single_part_indices``), also where the light meets it again on its way back."""
        part = return_pass.part_index(self.state, element_index)
        if instruments.single_part_indices(self.state, part) is not None:
            self.remove_instrument(part)
        else:
            self._delete_one_element(element_index)

    @edits_fields
    @keeps_instruments
    def _delete_one_element(self, element_index: int) -> None:
        placement.delete_element(self.state, element_index)

    @keeps_instruments
    def flip_lens(self, element_index: int) -> None:
        """Turn one lens around, unless paraxial or in an assembly (``assemblies.flip_lens``)."""
        assemblies.flip_lens(self.state, element_index)

    # ---------------------------------------------------------------- apertures

    def make_aperture(
        self,
        z: float,
        diameter_mm: float | None = None,
        rectangle_mm: tuple[float, float] | None = None,
    ) -> PlacedAperture:
        """An aperture not yet on the bench (see ``apertures.make_aperture``)."""
        return apertures.make_aperture(z, diameter_mm, rectangle_mm)

    @keeps_instruments
    def add_aperture(
        self, diameter_mm: float | None = None, rectangle_mm: tuple[float, float] | None = None
    ) -> PlacedAperture:
        """Put an aperture just behind the last element (see ``placement.append_element``)."""
        new_aperture = apertures.make_aperture(0.0, diameter_mm, rectangle_mm)
        placement.append_element(self.state, new_aperture)
        return new_aperture

    @keeps_instruments
    def set_aperture_diameter(self, element_index: int, diameter_mm: float | None) -> None:
        """Set or open an aperture (see ``apertures.set_aperture_diameter``)."""
        apertures.set_aperture_diameter(self.state, element_index, diameter_mm)

    @keeps_instruments
    def set_aperture_rectangle(
        self, element_index: int, width_mm: float | None = None, height_mm: float | None = None
    ) -> None:
        """Make an aperture rectangular (see ``apertures.set_aperture_rectangle``)."""
        apertures.set_aperture_rectangle(self.state, element_index, width_mm, height_mm)

    # ---------------------------------------------------------------- obstructions

    def make_obstruction(self, z: float, **settings: Any) -> PlacedObstruction:
        """An obstruction not yet on the bench (see ``obstructions.make_obstruction``)."""
        return obstructions.make_obstruction(z, **settings)

    @keeps_instruments
    def add_obstruction(self, **settings: Any) -> PlacedObstruction:
        """Put an obstruction just behind the last element (see ``placement.append_element``)."""
        new_obstruction = obstructions.make_obstruction(0.0, **settings)
        placement.append_element(self.state, new_obstruction)
        return new_obstruction

    @keeps_instruments
    def set_obstruction(self, element_index: int, **settings: Any) -> None:
        """Change an obstruction's settings (see ``obstructions.set_obstruction``)."""
        obstructions.set_obstruction(self.state, element_index, **settings)

    # ---------------------------------------------------------------- fold mirrors

    def make_mirror(
        self, z: float, part_number: str | None = None, vendor: str | None = None, **settings: Any
    ) -> PlacedMirror:
        """A mirror not yet on the bench (see ``fold_mirrors.make_mirror``); with a
        ``part_number``, the catalogue mirror (``oap_parts.make_catalogue_mirror``)."""
        if part_number is None:
            return fold_mirrors.make_mirror(z, **settings)
        return oap_parts.make_catalogue_mirror(
            self._catalogue_mirror(part_number, vendor), z, **settings
        )

    def _catalogue_mirror(self, part_number: str, vendor: str | None) -> CatalogEntry:
        """The catalogue's mirror of this number; ValueError if it is a lens or none."""
        entry = self.catalog.find(part_number, vendor)
        if not entry.is_mirror:
            raise ValueError(f"{part_number} is a lens, not a mirror: use add_lens")
        return entry

    @edits_fields
    @keeps_instruments
    def add_mirror(
        self, part_number: str | None = None, vendor: str | None = None, **settings: Any
    ) -> PlacedMirror:
        """Put a mirror (or a catalogue one) just behind the last element (see
        ``placement.append_element``)."""
        new_mirror = self.make_mirror(0.0, part_number, vendor, **settings)
        placement.append_element(self.state, new_mirror)
        return new_mirror

    @edits_fields
    @keeps_instruments
    def set_mirror(self, element_index: int, **settings: Any) -> None:
        """Change a fold mirror's settings (see ``fold_mirrors.set_mirror``)."""
        fold_mirrors.set_mirror(self.state, element_index, **settings)

    @edits_fields
    @keeps_instruments
    def set_mirror_scan(self, element_index: int, scanning: bool = True, **settings: Any) -> None:
        """Make a flat mirror scan, change its scan or stop it (see ``scanners.change_scan``)."""
        scanners.change_scan(self.state, element_index, scanning, settings)

    @edits_fields
    @keeps_instruments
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

    @edits_fields
    @keeps_instruments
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

    @edits_fields
    def switch_light_to_beams(self) -> None:
        """Make the light beams that scanners can take (see
        ``scanner_parts.switch_light_to_beams``)."""
        scanner_parts.switch_light_to_beams(self.state)

    def set_fast_scanner(self, element_index: int | None) -> None:
        """Choose the scanner the sweeps turn, None for the automatic choice (see
        ``scanners.set_fast_scanner``)."""
        scanners.set_fast_scanner(self.state, element_index)

    @edits_fields
    def set_scan_pattern(self, pattern: str) -> None:
        """Choose which combinations of the scanners' angles are fields (see
        ``scanners.set_scan_pattern``)."""
        scanners.set_scan_pattern(self.state, pattern)

    def set_ignore_field_curvature(self, ignore: bool | None) -> None:
        """Choose whether each point of the field is judged at its own best focus, None for the
        automatic choice (see ``own_focus.set_ignore_field_curvature``)."""
        own_focus.set_ignore_field_curvature(self.state, ignore)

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

    @keeps_instruments
    def replace_lens(
        self, element_index: int, new_lens: PlacedLens, split_plossl_pair: bool = False
    ) -> None:
        """Put ``new_lens`` in place of a lens (see ``replacement.replace_lens``)."""
        replacement.replace_lens(self.state, element_index, new_lens, split_plossl_pair)

    @keeps_instruments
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

    @keeps_instruments
    def set_gap(self, element_index: int, gap_mm: float) -> None:
        """Set the gap behind an element, moving everything downstream (``placement.set_gap``)."""
        placement.set_gap(self.state, element_index, gap_mm)

    @keeps_instruments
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

    @keeps_instruments
    def apply_gap_optimisation(
        self, result: gap_optimisation.GapOptimisation, lock: bool = False, flip: bool = False
    ) -> float | None:
        """Set the gap that was found (see ``gap_optimisation.apply_optimisation``)."""
        return gap_optimisation.apply_optimisation(self.state, result, lock, flip)

    def optimise_gaps(
        self,
        request: DesignRequest,
        progress: gap_search.Progress | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> gap_search.GapsOptimisation:
        """Find the best lengths of several gaps, changing nothing (``gap_search.optimise_gaps``)."""
        return gap_search.optimise_gaps(self.state, request, progress, stop)

    @keeps_instruments
    def apply_optimised_gaps(
        self, request: DesignRequest, changes: Sequence[gap_search.GapChange], design: str
    ) -> None:
        """Set the gaps that were found (see ``gap_search.apply_optimised_gaps``)."""
        gap_search.apply_optimised_gaps(self.state, request, changes, design)

    @keeps_instruments
    def apply_lens_swap(
        self,
        request: DesignRequest,
        element_index: int,
        lens: PlacedLens | None,
        flipped: bool,
        changes: Sequence[gap_search.GapChange],
        design: str,
    ) -> None:
        """Put a lens that was found in the place of another (see ``lens_swap_bench.apply_lens_swap``)."""
        lens_swap_bench.apply_lens_swap(
            self.state, request, element_index, lens, flipped, changes, design
        )

    # ---------------------------------------------------------------- the source plane

    def source_gap(self) -> gaps.AirGap | None:
        """The gap from the source plane to the first lens (see ``gaps.source_gap``)."""
        return gaps.source_gap(self.state)

    @keeps_instruments
    def set_source_gap(self, gap_mm: float) -> None:
        """Set the gap from the source plane (see ``placement.set_source_gap``)."""
        placement.set_source_gap(self.state, gap_mm)

    def set_source_gap_locked(self, locked: bool) -> None:
        """Lock or unlock the gap from the source plane to the first lens.

        While it is locked the source plane moves with the first lens, keeping its distance.
        """
        self.state.source_gap_locked = locked

    @keeps_instruments
    def set_source_z(self, source_z: float) -> None:
        """Move the source plane to ``source_z`` mm (see ``placement.set_source_z``)."""
        placement.set_source_z(self.state, source_z)

    @follows_return_pass
    def put_source_on_focus(self) -> None:
        """Put the source plane or front scanner on the first lens's front focal point
        (``focal_links.put_source_on_focus``)."""
        focal_links.put_source_on_focus(self.state)

    def set_image_radius(
        self,
        radius_mm: float | None,
        sagittal_radius_mm: float | None = None,
        conic: float = 0.0,
        aspheric_coefficients: Sequence[float] = (),
    ) -> None:
        """Curve the image surface, or make it flat (see ``image_surface.set_image_radius``)."""
        image_surface.set_image_radius(
            self.state, radius_mm, sagittal_radius_mm, conic, aspheric_coefficients
        )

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

    @keeps_instruments
    def move_element(
        self, element_index: int, requested_front_z: float, push_image_plane: bool = False
    ) -> list[int] | None:
        """Move an element and its block, as a drag does (see ``moving.move_element``)."""
        return moving.move_element(self.state, element_index, requested_front_z, push_image_plane)

    # ---------------------------------------------------------------- assemblies

    def assembly_indices(self, element_index: int) -> list[int]:
        """Indices of the lenses in this lens's assembly (just itself if it is in none)."""
        return assemblies.assembly_indices(self.state, element_index)

    def assembly_name(self, element_index: int) -> str | None:
        """The name of this lens's assembly, or None if it is in none."""
        return assemblies.assembly_name(self.state, element_index)

    @keeps_instruments
    def make_assembly(self, first_index: int, last_index: int, name: str | None = None) -> int:
        """Group a run of neighbouring lenses into an assembly (see ``assemblies``)."""
        return assemblies.make_assembly(self.state, first_index, last_index, name)

    @follows_return_pass
    def rename_assembly(self, element_index: int, name: str) -> None:
        """Rename this element's assembly (see ``assemblies.rename_assembly``)."""
        assemblies.rename_assembly(self.state, element_index, name)

    @follows_return_pass
    def set_label(self, element_index: int, label: str) -> None:
        """Give an element the user's name, blank for its usual one (``labels.set_label``)."""
        labels.set_label(self.state, element_index, label)

    @follows_return_pass
    def set_tolerances(self, **settings) -> None:
        """Change the design's tolerance set (``tolerances.set_tolerances``)."""
        tolerances.set_tolerances(self.state, **settings)

    @follows_return_pass
    def set_element_tolerances(self, element_index: int, reset: bool = False, **values) -> None:
        """Give one lens its own tolerances (``tolerances.set_element_tolerances``)."""
        tolerances.set_element_tolerances(self.state, element_index, reset, **values)

    @keeps_instruments
    def split_assembly(self, element_index: int) -> None:
        """Dissolve this lens's assembly and unlock the gaps inside it."""
        assemblies.split_assembly(self.state, element_index)

    @keeps_instruments
    def flip_assembly(self, element_index: int) -> list[int]:
        """Turn this lens's assembly round as a whole; returns the new order of old indices."""
        return assemblies.flip_assembly(self.state, element_index)

    def reason_no_plossl(self, element_index: int) -> str | None:
        """Why a lens cannot become a Plossl pair, or None (``plossl.reason_not_possible``)."""
        return plossl.reason_not_possible(self.state, element_index)

    @keeps_instruments
    def make_plossl(self, element_index: int) -> None:
        """Turn the lens into a Plossl pair of two copies of itself (``plossl.make_plossl``)."""
        plossl.make_plossl(self.state, element_index)

    # ---------------------------------------------------------------- the return pass

    @edits_fields
    def send_light_back(
        self, mirror_index: int, first_index: int | None = None
    ) -> return_pass.ReturnPassLayout:
        """Send the light back from a mirror at incidence 0 through the elements in front of it,
        as far as ``first_index`` (``return_pass.send_light_back``)."""
        return return_pass.send_light_back(self.state, mirror_index, first_index)

    def release_return_pass(self, mirror_index: int | None = None) -> None:
        """Make the elements of the way back ordinary ones (``return_pass.release``)."""
        return_pass.release(self.state, mirror_index)

    # ---------------------------------------------------------------- instruments

    @edits_fields
    @edits_instruments
    def add_instrument(
        self,
        kind_name: str,
        inputs: Mapping[str, object] | None = None,
        front_z: float | None = None,
    ) -> int:
        """Build an instrument and put it on the bench; its id (``instruments.add_instrument``)."""
        return instruments.add_instrument(self.state, kind_name, inputs, front_z)

    @edits_fields
    @keeps_instruments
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

    @edits_fields
    @edits_instruments
    def set_instrument_inputs(self, element_index: int, changes: Mapping[str, object]) -> None:
        """Change an instrument's inputs and rebuild it in place (``instruments.set_inputs``)."""
        instruments.set_inputs(self.state, element_index, changes)

    @edits_instruments
    def detach_instrument(self, element_index: int) -> None:
        """Make an instrument single, unlocked elements (``instruments.detach``)."""
        instruments.detach(self.state, element_index)

    @edits_fields
    @edits_instruments
    def remove_instrument(self, element_index: int) -> None:
        """Take a whole instrument off the bench (``instruments.remove_instrument``)."""
        instruments.remove_instrument(self.state, element_index)

    # ---------------------------------------------------------------- fields

    @edits_fields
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
        fields.check_no_phantom(self.state)
        light_guide.check_may_add_or_remove(self.state)
        scanners.check_may_add_or_remove(self.state)
        new_field = replace(self.state.selected_field, colour=None)
        kept = list(range(len(self.state.fields)))
        fields.rearrange_set_aside(self.state, [*kept, self.state.selected_field_index])
        self.state.fields.append(new_field)
        self.state.selected_field_index = len(self.state.fields) - 1
        return new_field

    @edits_fields
    def remove_fields(self, field_indices: list[int]) -> None:
        """Remove the given fields, always keeping at least one.

        If every field is listed, the first field is kept. The selection moves to the field
        just before the first one removed (or to the first field).

        Raises
        ------
        IndexError
            If any index is not a field; nothing is removed then.
        """
        fields.check_no_phantom(self.state)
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
        """Choose the field the single-field analyses use (``fields.select_field``)."""
        fields.select_field(self.state, field_index)

    @edits_fields
    def set_field_value(self, field_index: int, attribute: str, value: float | bool) -> None:
        """Set one value of a field (see ``fields.set_field_value``)."""
        fields.set_field_value(self.state, field_index, attribute, value)

    @edits_fields
    def set_fields_value(self, field_indices: list[int], attribute: str, value: float) -> None:
        """Give several fields one value, all or none (see ``fields.set_fields_value``)."""
        fields.set_fields_value(self.state, field_indices, attribute, value)

    @edits_fields
    def set_field_values(self, field_index: int, values: dict[str, float | bool]) -> None:
        """Set several values of one field, all or none (see ``fields.set_field_values``)."""
        fields.set_field_values(self.state, field_index, values)

    @edits_fields
    def set_all_fields(
        self, attribute: str, value: float, spread: all_fields.FieldSpread | None = None
    ) -> None:
        """Change one value of every field at once (see ``all_fields.set_all_fields``)."""
        all_fields.set_all_fields(self.state, attribute, value, spread)

    @edits_fields
    def set_field_wavelengths(self, wavelengths_nm: list[float]) -> None:
        """Give every angle (or object point) every one of these wavelengths (see
        ``fields.set_wavelengths``)."""
        fields.check_no_phantom(self.state)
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

    @edits_fields
    def set_finite_object(self, finite: bool) -> None:
        """Make the fields object points or beams (see ``fields.set_finite_object``)."""
        if not finite:  # a phantom's points are object points already
            fields.check_no_phantom(self.state)
        fields.set_finite_object(self.state, finite)

    # ---------------------------------------------------------------- key planes

    @keeps_instruments
    def move_to(self, element_index: int, front_z: float) -> list[int] | None:
        """Put an element exactly somewhere (see ``key_planes.move_to``)."""
        return key_planes.move_to(self.state, element_index, front_z)

    # ---------------------------------------------------------------- aperture stop

    @keeps_instruments
    def set_stop(self, element_index: int | None) -> None:
        """Choose the aperture stop, or none (see ``stop.set_stop``)."""
        open_diameter_mm = None
        if element_index is not None and 0 <= element_index < len(self.state.elements):
            element = self.state.elements[element_index]
            if isinstance(element, PlacedAperture) and element.is_open:
                open_diameter_mm = analysis.open_aperture_diameter_mm(self.state, element_index)
        stop.set_stop(self.state, element_index, open_diameter_mm)

    def set_beam_profile(self, profile: str) -> None:
        """Make the beams uniform or Gaussian (see ``beam_profile.set_beam_profile``)."""
        beam_profile.set_beam_profile(self.state, profile)

    def set_source_polarisation(self, kind: str, angle_deg: float | None = None) -> None:
        """Set the polarisation of the fields' light (see ``polarisation.set_source``)."""
        polarisation.set_source(self.state, kind, angle_deg)

    def set_source_power(self, power_mw: float | None) -> None:
        """Set the power of each beam, or none (see ``source_power.set_source_power``)."""
        source_power.set_source_power(self.state, power_mw)

    def set_profile_and_fill_factor(self, profile: str | None, fill_factor: float | None) -> None:
        """Set the beam profile and fill factor, both or neither
        (see ``beam_profile.set_profile_and_fill_factor``)."""
        beam_profile.set_profile_and_fill_factor(self.state, profile, fill_factor)

    def set_gaussian_fill_factor(self, fill_factor: float) -> None:
        """Set how much Gaussian beams overfill their edge (see ``beam_profile.set_fill_factor``)."""
        beam_profile.set_fill_factor(self.state, fill_factor)

    @edits_fields
    def set_light_guide(
        self,
        diameter_mm: float | None = None,
        numerical_aperture: float | None = None,
        rays: str | None = None,
    ) -> None:
        """Give the design a light guide, or change it (see ``light_guide.set_light_guide``)."""
        fields.check_no_phantom(self.state)
        light_guide.set_light_guide(self.state, diameter_mm, numerical_aperture, rays)

    @edits_fields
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
        part_number: str | None = None,
        housing: DetectorHousing | None = None,
        label: str | None = None,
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
            part_number,
            housing,
            label,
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

    @edits_fields
    @follows_return_pass
    def set_tissue_phantom(self, preset: str | None = None, **values: Any) -> list[str]:
        """Give the design a tissue phantom or change it, and return warnings
        (``phantom_settings.set_tissue_phantom``)."""
        return phantom_settings.set_tissue_phantom(self.state, preset, **values)

    @follows_return_pass
    def clear_tissue_phantom(self) -> str:
        """Take the phantom and emitter away, and say what became of the source gap's medium
        (``phantom_settings.clear_tissue_phantom``)."""
        return phantom_settings.clear_tissue_phantom(self.state)

    def set_emitter(self, shape: str | None = None, **values: Any) -> Emitter:
        """Set the emitter in the phantom (``phantom_settings.set_emitter``)."""
        return phantom_settings.set_emitter(self.state, shape, **values)

    def export_scattered_rays(
        self, path: str | Path, depth_um: float | None = None, **settings: Any
    ) -> tuple[Path, dict]:
        """Write one Stage A run's rays to a file (``ray_export.export_scattered_rays`` on the
        design's phantom, and its emitter at ``depth_um`` if given)."""
        phantom, emitter = phantom_settings.design_phantom(self.state)
        if depth_um is not None:
            emitter = replace(emitter, depth_um=float(depth_um))
        return ray_export.export_scattered_rays(self.state, phantom, emitter, path, **settings)

    # ---------------------------------------------------------------- focus and planes

    def autofocus(self, move_source: bool = True, criterion: str | None = None) -> float:
        """Move the image plane to focus, and return its z (``focusing.autofocus``). With
        ``move_source`` False, as for "Lock focus", only the image plane moves
        (``focusing.focus_z``). ``criterion`` is ``focus_criterion`` if left out.

        With the gap to the image plane locked and a cover glass in front of it, the two move
        together instead (``focusing.focus_by_moving_sample``).

        Raises
        ------
        ValueError
            If the gap to the image plane is locked, or there is nowhere to focus.
        """
        criterion = self.focus_criterion if criterion is None else criterion
        if (
            move_source
            and self.state.image_gap_locked
            and focusing.sample_gap_index(self.state) is not None
        ):
            return focusing.focus_by_moving_sample(self.state, criterion)
        placement.refuse_if_image_gap_locked(self.state, "focus")
        if move_source:
            return focusing.autofocus(self.state, criterion)
        self.state.image_z = focusing.focus_z(self.state, criterion)
        return self.state.image_z

    def set_image_z(self, image_z: float) -> None:
        """Put the image plane at a z, behind the last element (``focusing.set_image_z``)."""
        focusing.set_image_z(self.state, image_z)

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

    @keeps_instruments
    def put_back_on_focus(self, keys: list[focal_links.LinkKey]) -> None:
        """Move planes back onto focal points (``focal_links.put_back_on_focus``)."""
        focal_links.put_back_on_focus(self.state, keys)

    def set_back_aperture(self, element_index: int | None) -> None:
        """Mark the element the beams are looked at on (``back_aperture.set_back_aperture``)."""
        back_aperture.set_back_aperture(self.state, element_index)
        phantom_settings.follow_emitter(self.state)
