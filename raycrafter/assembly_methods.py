"""The ``Bench`` methods for assemblies (such as Plossl pairs) and user parts.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench:

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> for focal_length_mm in (100.0, 100.0):
...     _ = bench.add_paraxial_lens(focal_length_mm)
>>> bench.set_gap(0, 200.0).gap_after_mm  # a 4f relay
200.0
>>> bench.make_assembly(0, 1, name="4f relay")
>>> [lens.assembly_name for lens in bench.elements]
['4f relay', '4f relay']
>>> bench.save_user_part(0, "4f relay")  # doctest: +SKIP

An assembly is a run of neighbouring lenses that moves and flips as one; the gaps inside it
are locked. A user part is a lens or an assembly saved to the user's parts folder, from which
it can be inserted into any design, as a catalogue lens can, until it is renamed or deleted.

They are kept apart from ``raycrafter.api`` to keep that file a manageable size.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference

if TYPE_CHECKING:
    from raycrafter.api import ElementInfo


class AssemblyMethods:
    """Making, splitting and flipping assemblies, and user parts, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        @property
        def elements(self) -> list[ElementInfo]: ...

    def make_plossl(self, element: int | str) -> None:
        """Turn one lens into a Plossl pair: two copies of it facing each other.

        The pair is centred on the optical centre of the original lens, with the positive
        elements (of a singlet, the more strongly curved faces) inside and 1 mm apart. A
        locked gap either side keeps its length, so what is joined to it moves outwards.
        The pair is an assembly called "Plossl pair", at the original lens's index and the
        next; the first of the pair keeps the original's id. ``split_assembly`` turns it
        back into two separate lenses.

        Raises
        ------
        ValueError
            If the lens is paraxial, diverging or already in an assembly, or the pair would
            overlap a neighbour.

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> _ = bench.add_lens("AC254-050-A")
        >>> bench.make_plossl(0)
        >>> [lens.assembly_name for lens in bench.elements]
        ['Plossl pair', 'Plossl pair']
        """
        self._call("make_plossl", element=plain_reference(element))

    def make_assembly(
        self, first_element: int | str, last_element: int | str, name: str | None = None
    ) -> None:
        """Group lenses ``first_element`` to ``last_element`` into an assembly.

        The gaps between them are locked at their current lengths, so they move as one.
        Assemblies wholly inside the run are absorbed into the new one. Without a name it is
        called "Assembly <number>".

        Raises
        ------
        ValueError
            If the run has fewer than two lenses, or would cut an assembly in two.
        """
        self._call(
            "make_assembly",
            first_element=plain_reference(first_element),
            last_element=plain_reference(last_element),
            name=name,
        )

    def split_assembly(self, element: int | str) -> None:
        """Dissolve the assembly this lens is in; its lenses stay where they are, unlocked."""
        self._call("split_assembly", element=plain_reference(element))

    def flip_assembly(self, element: int | str) -> None:
        """Turn this lens's assembly round in place: lenses in reverse order, each flipped.

        The indices of the lenses inside it are reversed. Flipping twice restores it.

        Raises
        ------
        ValueError
            If the lens is in no assembly (use ``flip_lens``).
        """
        self._call("flip_assembly", element=plain_reference(element))

    def save_user_part(
        self,
        element: int | str,
        name: str,
        overwrite: bool = False,
        vendor: str | None = None,
        part_number: str | None = None,
    ) -> Path:
        """Save a lens, or the assembly it is in, as a user part called ``name``; return the file.

        Parts are kept in the user's parts folder (see
        ``raycrafter.core.user_parts.default_parts_folder``) and can be inserted in any
        design with ``insert_user_part``.

        Parameters
        ----------
        element : int or str
            A lens, or any element of an assembly, by index or id.
        name : str
            What to call the part.
        overwrite : bool
            Replace a part of the same name.
        vendor, part_number : str, optional
            Who makes a lens saved on its own, and its number, e.g. for one imported from a
            ZMX file. Left out, the lens keeps what it has.

        Raises
        ------
        ValueError
            If the element is neither a lens nor in an assembly, a part of that name exists
            and ``overwrite`` is False, a vendor or part number is given for an assembly or a
            window, or the new number is that of a catalogue lens.
        """
        result = self._call(
            "save_user_part",
            element=plain_reference(element),
            name=name,
            overwrite=bool(overwrite),
            vendor=vendor,
            part_number=part_number,
        )
        return Path(result["file"])

    def user_parts(self) -> list[str]:
        """The names of the user parts that can be inserted, sorted."""
        return [part["name"] for part in self._call("list_user_parts")["user_parts"]]

    def rename_user_part(self, name: str, new_name: str) -> Path:
        """Rename a user part; return its file.

        Assemblies already on a bench keep the old name.

        Raises
        ------
        ValueError
            If there is no such part, or the new name is blank or taken.
        """
        result = self._call("rename_user_part", name=name, new_name=new_name)
        return Path(result["file"])

    def delete_user_part(self, name: str) -> None:
        """Delete a user part for good: its file is removed and cannot be recovered.

        Designs that already hold its lenses keep them.

        Raises
        ------
        ValueError
            If there is no such part.
        """
        self._call("delete_user_part", name=name)

    def insert_user_part(self, name: str, front_z_mm: float) -> list[ElementInfo]:
        """Place a user part with its front as near ``front_z_mm`` as fits.

        A part of several elements goes in as one assembly.

        Returns
        -------
        list of ElementInfo
            Snapshots of the new lenses.

        Raises
        ------
        ValueError
            If there is no such part, or it fits nowhere.
        """
        result = self._call("insert_user_part", name=name, front_z_mm=float(front_z_mm))
        lenses = self.elements
        return [lenses[index] for index in result["new_element_indices"]]
