"""What the model keeps beyond the bench state, for ``OpticalModel`` to inherit: the named
designs, the undo history, the project file and the other files (ZMX, STEP, SVG), and the user
parts folder.
"""

from __future__ import annotations

import copy
from collections.abc import Hashable, Mapping
from dataclasses import replace
from pathlib import Path

from raycrafter.core import (
    examples,
    field_colours,
    mirror_design,
    named_designs,
    project_file,
    scanners,
    singlet_design,
    step_export,
    svg_export,
    tunable_lens,
    user_parts,
    zmx_export,
    zmx_import,
    zmx_insert,
    zmx_left_out,
    zmx_reimport,
)
from raycrafter.core.history import UndoHistory, same_design
from raycrafter.core.mirror_design import MirrorSpec
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.singlet_design import SingletDesign, SingletSpec
from raycrafter.core.state import (
    Instrument,
    OpticalState,
    PlacedMirror,
)
from raycrafter.core.user_parts import UserPart
from raycrafter.lenscatalog.catalog import LensCatalog


class ModelFiles:
    """Named designs, undo, files and user parts of the model."""

    # Set by ``OpticalModel.__init__``.
    state: OpticalState
    catalog: LensCatalog
    named_designs: list[NamedDesign]
    recent_designs: list[str]
    saved_state: OpticalState
    saved_named_designs: list[NamedDesign]
    project_path: Path | None
    parts_folder: Path
    history: UndoHistory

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

    def make_tunable_lens_part(
        self, settings: Mapping[str, object], name: str | None = None, overwrite: bool = False
    ) -> UserPart:
        """Save a custom tunable lens as a user part (``tunable_lens.new_part_inputs``)."""
        recipe = Instrument(tunable_lens.KIND_NAME, tunable_lens.new_part_inputs(settings))
        part = user_parts.part_from_recipe(recipe, name or "")
        user_parts.save_part(part, self.parts_folder, overwrite)
        return part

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

    def designs_as_shown(self) -> list[NamedDesign]:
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

    def replace_bench(self, state: OpticalState) -> None:
        """Put another design on the bench, to be recorded as one undo step, which brings back the
        one that was there. The project's file and its named designs stay; the design left keeps
        the bench's changes."""
        self.keep_bench_in_design()
        self.record_undo_step()  # anything not yet a step, so that undo returns to it
        self.state = state
        self.chosen_design = None

    def open_versions(self, versions: list[NamedDesign]) -> None:
        """As ``replace_bench`` with the first of these, and keep all of them as named designs: a
        design that a search found, and the same in another form beside it. One that is in the
        list already is not added again. Undo brings back the bench; the list keeps them."""
        self.replace_bench(versions[0].state)
        names = [named_designs.keep_version(self.named_designs, each) for each in versions]
        self.chosen_design = names[0]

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

    def has_unsaved_changes(self) -> bool:
        """True if the design differs from the one last saved, opened, imported or started.

        Adding, changing or removing a named design counts. Which field is selected is saved
        in a project file, but choosing another one does not count as a change. Nor does an
        image plane moved by less than ``history.IMAGE_Z_TOLERANCE_MM``, as "Lock focus"
        refocusing an unchanged bench does, nor putting another named design on the bench
        (``named_designs.only_switched``).
        """
        if self.named_designs != self.saved_named_designs:
            return True
        return not same_design(self.state, self.saved_state) and not named_designs.only_switched(
            self.named_designs, self.current_design(), self.state, self.saved_state
        )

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

    def load_zmx(self, file_path: str, configuration: int | None = None) -> list[str]:
        """Replace the bench with the system in a Zemax .zmx file, clearing the undo history.

        The imported design counts as saved, and has no project file until it is saved.
        ``configuration`` picks one of the file's configurations (from 1; default the active
        one, ``zmx_configurations``).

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
        imported = zmx_import.load_zmx(file_path, self.catalog, configuration)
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

    def reimport_would_lose_edits(self) -> bool:
        """Whether re-importing would lose any edit, optical or not (``zmx_reimport``)."""
        return zmx_reimport.reimport_would_lose_edits(self.state)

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
