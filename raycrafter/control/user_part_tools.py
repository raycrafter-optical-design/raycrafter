"""The agent tools for user parts: saving, listing, renaming, deleting and inserting them,
and inserting the lenses of a ZMX or Optiland file.

``DesignTools`` (``raycrafter.control.tools``) inherits these, kept apart to keep that module a
manageable size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.control.analysis_tools import json_number
from raycrafter.control.medium_tools import says_where_medium_ends
from raycrafter.core.model import OpticalModel
from raycrafter.core.user_parts import UserPart
from raycrafter.core.zmx_import import ZmxImportError


class UserPartTools:
    """User parts, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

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

    @says_where_medium_ends
    def insert_user_part(self, name: str, front_z_mm: float) -> dict:
        """Place a user part with its front as near ``front_z_mm`` as fits.

        A part of several elements goes in as one assembly; one saved from a live instrument
        goes in as that instrument, with its inputs. The result includes
        ``new_element_indices``.
        """
        return self._place_part(self.model.user_part(name), front_z_mm)

    @says_where_medium_ends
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
