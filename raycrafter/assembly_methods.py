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
        design with ``insert_user_part``. A live instrument's part keeps its recipe: inserted,
        it is a live instrument again.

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

    def make_singlet_part(
        self,
        focal_length_mm: float,
        diameter_mm: float,
        glass: str = "N-BK7",
        wavelength_nm: float | None = None,
        shape: str = "best form",
        shape_factor: float | None = None,
        asphere: str = "none",
        min_thickness_mm: float | None = None,
        centre_thickness_mm: float | None = None,
        name: str | None = None,
        overwrite: bool = False,
        cylinder: bool = False,
        width_mm: float | None = None,
    ) -> str:
        """Design a real glass singlet for an object at infinity and save it as a user part;
        return the part's name, for ``insert_user_part``.

        The design is ``raycrafter.core.singlet_design``'s: radii from the thick-lens formula
        for the shape, the centre thickness from the minimum thickness rule, and, if asked
        for, an aspheric front face that removes the on-axis spherical aberration.

        Parameters
        ----------
        focal_length_mm : float
            Effective focal length at ``wavelength_nm``; negative for a diverging lens.
        diameter_mm : float
            Clear diameter.
        glass : str
            A catalogue glass name, e.g. "N-BK7", "SILICA", "N-SF11", "CAF2".
        wavelength_nm : float, optional
            Where the focal length is meant; the selected field's wavelength if left out.
        shape : str
            "plano", "equi", "best form" or "meniscus".
        shape_factor : float, optional
            Coddington's q of a meniscus (|q| > 1); only for a meniscus.
        asphere : str
            "none", "conic" or "even" (a conic with h^4, h^6 and h^8 terms).
        min_thickness_mm : float, optional
            The thinnest the glass may be; by default 8 % of the diameter, at least 1 mm.
        centre_thickness_mm : float, optional
            The centre thickness, instead of the minimum thickness rule.
        name : str, optional
            The part's name; by default one made from the design.
        overwrite : bool
            Replace a part of that name.
        cylinder : bool
            True for a cylindrical lens (#365), with its power in its own y-z section only
            (turn it with ``set_lens_rotation``).
        width_mm : float, optional
            Makes the lens rectangular, this wide along its own x and ``diameter_mm`` high.

        Raises
        ------
        ValueError
            If no such lens can be made, the glass is unknown, or the name is taken and
            ``overwrite`` is False.

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> bench.make_singlet_part(100.0, 25.4, asphere="conic")  # doctest: +SKIP
        'N-BK7 f=100 Ø25.4 best form, conic asphere'
        """
        result = self._call(
            "make_singlet_part",
            focal_length_mm=float(focal_length_mm),
            diameter_mm=float(diameter_mm),
            glass=glass,
            wavelength_nm=None if wavelength_nm is None else float(wavelength_nm),
            shape=shape,
            shape_factor=None if shape_factor is None else float(shape_factor),
            asphere=asphere,
            min_thickness_mm=None if min_thickness_mm is None else float(min_thickness_mm),
            centre_thickness_mm=None if centre_thickness_mm is None else float(centre_thickness_mm),
            name=name,
            overwrite=bool(overwrite),
            cylinder=bool(cylinder),
            width_mm=None if width_mm is None else float(width_mm),
        )
        return result["name"]

    def make_mirror_part(
        self,
        focal_length_mm: float,
        diameter_mm: float,
        face: str = "sphere",
        conic: float = 0.0,
        name: str | None = None,
        overwrite: bool = False,
    ) -> str:
        """Design a curved mirror and save it as a user part; return the part's name, for
        ``insert_user_part``.

        The design is ``raycrafter.core.mirror_design``'s: R = 2 f, and the conic of the face.

        Parameters
        ----------
        focal_length_mm : float
            Positive for a concave mirror, negative for a convex one.
        diameter_mm : float
            Of the round face.
        face : str
            "sphere", "parabola" or "conic" (give ``conic``). Off-axis parabolas are catalogue
            parts: place one with ``add_mirror(part_number=...)``.
        conic : float
            The conic constant of a "conic" face.
        name : str, optional
            The part's name; by default one made from the design.
        overwrite : bool
            Replace a part of that name.

        Raises
        ------
        ValueError
            If no such mirror can be made, or the name is taken and ``overwrite`` is False.

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> bench.make_mirror_part(100.0, 25.4, face="parabola")  # doctest: +SKIP
        'Concave paraboloid f=100 Ø25.4'
        """
        result = self._call(
            "make_mirror_part",
            focal_length_mm=float(focal_length_mm),
            diameter_mm=float(diameter_mm),
            face=face,
            conic=float(conic),
            name=name,
            overwrite=bool(overwrite),
        )
        return result["name"]

    def make_tunable_lens_part(
        self,
        min_power_dpt: float,
        max_power_dpt: float,
        diameter_mm: float,
        power_dpt: float | None = None,
        wavelength_nm: float | None = None,
        liquid_index: float | None = None,
        liquid_abbe: float | None = None,
        liquid_mm: float | None = None,
        air_mm: float | None = None,
        window_mm: float | None = None,
        window_glass: str | None = None,
        facing: str | None = None,
        name: str | None = None,
        overwrite: bool = False,
    ) -> str:
        """Save a custom electrically tunable lens (ETL) as a user part; return the part's name,
        for ``insert_user_part``.

        It is a generic liquid lens, no maker's (``raycrafter.core.tunable_lens``). On the bench
        its power is set with ``set_instrument_inputs(element, power_dpt=...)``.

        Parameters
        ----------
        min_power_dpt, max_power_dpt : float
            The tuning range (dioptres; negative: diverging). A focal length f mm is 1000 / f.
        diameter_mm : float
            Clear diameter.
        power_dpt : float, optional
            What it is set to at first; by default the power nearest none in the range.
        wavelength_nm : float, optional
            Where the powers are meant; the selected field's wavelength if left out.
        liquid_index, liquid_abbe : float, optional
            Of the liquid, at 587.6 nm.
        liquid_mm, air_mm : float, optional
            With the membrane flat: the thickness of the liquid, and the air between the
            membrane and the cover window.
        window_mm : float, optional
            Thickness of each window.
        window_glass : str, optional
            Glass of both windows: "N-BK7", "SILICA", "B270", "BOROFLOAT33", ...
        facing : str, optional
            "membrane_first" (the light meets the membrane before the liquid) or
            "membrane_last".
        name : str, optional
            The part's name; by default one from the design, e.g. "ETL Ø16 -2 to 3 dpt".
        overwrite : bool
            Replace a part of that name.

        Raises
        ------
        ValueError
            If no such lens can be made, or the name is taken and ``overwrite`` is False.

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> bench.make_tunable_lens_part(-2.0, 3.0, 16.0)  # doctest: +SKIP
        'ETL Ø16 -2 to 3 dpt'
        """
        result = self._call(
            "make_tunable_lens_part",
            min_power_dpt=min_power_dpt,
            max_power_dpt=max_power_dpt,
            diameter_mm=diameter_mm,
            power_dpt=power_dpt,
            wavelength_nm=wavelength_nm,
            liquid_index=liquid_index,
            liquid_abbe=liquid_abbe,
            liquid_mm=liquid_mm,
            air_mm=air_mm,
            window_mm=window_mm,
            window_glass=window_glass,
            facing=facing,
            name=name,
            overwrite=bool(overwrite),
        )
        return result["name"]

    def insert_user_part(self, name: str, front_z_mm: float) -> list[ElementInfo]:
        """Place a user part with its front as near ``front_z_mm`` as fits.

        A part of several elements goes in as one assembly; one saved from a live instrument
        goes in as that instrument, with its inputs.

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

    def insert_from_file(
        self, file_path: str | Path, front_z_mm: float
    ) -> tuple[list[ElementInfo], list[str]]:
        """Add the lenses of a Zemax ``.zmx`` or Optiland ``.json`` file to the design.

        Its lenses, apertures and mirrors go in with their spacings, as one assembly named
        after the file, with the front as near ``front_z_mm`` as fits. The file's fields,
        source plane and image plane are left behind.

        Returns
        -------
        tuple of (list of ElementInfo, list of str)
            Snapshots of the new elements, and notes on anything that was simplified.

        Raises
        ------
        ValueError
            If the file cannot be read or inserted, or it fits nowhere.
        """
        result = self._call(
            "insert_from_file",
            file_path=str(Path(file_path).expanduser().resolve()),
            front_z_mm=float(front_z_mm),
        )
        elements = self.elements
        return [elements[index] for index in result["new_element_indices"]], result["notes"]
