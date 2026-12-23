"""The agent tools for files: new designs, projects, ZMX import and export, STEP export.

``DesignTools`` (``raycrafter.control.tools``) inherits these, kept apart to keep that module a
manageable size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.examples import EXAMPLES
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import ProjectFileError
from raycrafter.core.zmx_import import ZmxImportError


class FileTools:
    """Opening and saving designs, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

    def new_design(self, discard_unsaved: bool = False, example: str | None = None) -> dict:
        """Start again with an empty bench (no lenses, one default field), or an example.

        ``example`` names a design to start from instead, one of ``EXAMPLES`` in
        ``raycrafter.core.examples``: beam expanders and telescopes, scan systems (4f, galvo
        pairs, a parabolic scan engine), a basic microscope (paraxial lenses imaging a finite
        object), relays imaging a tissue phantom or an optical fibre, Kohler illumination and
        two camera lenses from Optiland. A wrong name is refused with the list of names.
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

    def load_zmx(
        self, file_path: str, discard_unsaved: bool = False, configuration: int | None = None
    ) -> dict:
        """Import a Zemax .zmx file in place of the design. Returns the design and any notes.

        The imported design has no project file until ``save_project`` is called. A file with
        several configurations (a zoom lens's positions, say) has one imported: the one its
        surfaces are saved in, unless ``configuration`` names another (from 1). The notes say
        how many there are. A scan's configurations are all imported, as a scanning mirror's.
        """
        self._check_nothing_to_lose(discard_unsaved)
        try:
            notes = self.model.load_zmx(file_path, configuration)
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

    def _check_nothing_to_lose(self, discard_unsaved: bool) -> None:
        """Refuse to throw away unsaved work unless the agent says that is intended."""
        if self.model.has_unsaved_changes() and not discard_unsaved:
            raise ValueError(
                "The design has unsaved changes. Call save_project first, or pass "
                "discard_unsaved=true to throw them away."
            )
