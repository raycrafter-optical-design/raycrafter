"""The ``Bench`` methods for live instruments (#377): assemblies built from a few inputs, which
rebuild when an input changes.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. The rules
are those of ``raycrafter.core.instruments``: an instrument's elements change only through
its inputs, it may be moved as a whole, and detaching it leaves a plain assembly.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> relay = bench.add_instrument("relay_4f", f1_mm=50.0, f2_mm=100.0)
>>> relay.name, relay.element_indices, relay.results["magnification"]
('4f relay', [0, 1], -2.0)
>>> relay = bench.set_instrument_inputs(0, f2_mm=150.0)
>>> round(bench.elements[1].front_z_mm - bench.elements[0].front_z_mm, 6)
200.0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from raycrafter.core.state import InstrumentInput, plain_reference


@dataclass(frozen=True)
class InstrumentInfo:
    """A snapshot of one instrument on the bench.

    Attributes
    ----------
    id : int
        Its id (that of its assembly).
    kind : str
        Its kind, e.g. "relay_4f" (``Bench.instrument_kinds``).
    name : str
        Its name: its assembly's, the kind's title unless renamed.
    element_indices : list of int
        The indices of its elements, left to right.
    inputs : dict of str to float or str
        Its inputs, by name.
    results : dict of str to float
        The numbers it shows about itself, by name, e.g. "magnification"; None for one that has no
        value, as the length of a focus that is not sharp.
    warnings : list of str
        Its warnings in words, e.g. "mirror 2 clips the beam" (empty if none).
    verdict : str
        What its panel in the window says of it, "" for a kind without one.
    """

    id: int
    kind: str
    name: str
    element_indices: list[int]
    inputs: dict[str, InstrumentInput]
    results: dict[str, float | None]
    warnings: list[str]
    verdict: str = ""


class InstrumentMethods:
    """Adding, rebuilding, detaching and removing instruments, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

    @property
    def instruments(self) -> list[InstrumentInfo]:
        """Snapshots of the instruments on the bench, in the order they were made."""
        return [InstrumentInfo(**entry) for entry in self._call("get_design")["instruments"]]

    def instrument(self, element: int | str) -> InstrumentInfo:
        """A snapshot of the instrument this element (index or id) belongs to.

        Raises
        ------
        ValueError
            If it belongs to none.
        """
        design = self._call("get_design")
        if isinstance(element, str):
            ids = [entry["id"] for entry in design["elements"]]
            if element not in ids:
                raise ValueError(f"There is no element with id {element!r}")
            element = ids.index(element)
        for entry in design["instruments"]:
            if element in entry["element_indices"]:
                return InstrumentInfo(**entry)
        raise ValueError(f"Element {element} is not part of an instrument")

    def instrument_kinds(self) -> list[dict]:
        """The kinds of instrument ``add_instrument`` can build, each with its ``kind``,
        ``title``, ``description`` and ``inputs`` (name, label, unit, default, limits or
        choices, description), and the ``publication`` of one taken from a paper (citation, url, validation_url,
        licence). A kind that is a list of instruments, as "remote_focusing", has its ``presets``."""
        return self._call("list_instrument_kinds")["kinds"]

    def add_instrument(
        self, kind: str, front_z_mm: float | None = None, **inputs: InstrumentInput
    ) -> InstrumentInfo:
        """Build a live instrument and put it on the bench; return its snapshot.

        Parameters
        ----------
        kind : str
            Which kind, e.g. "relay_4f" (``instrument_kinds`` lists them).
        front_z_mm : float, optional
            Where its front goes; by default just behind the last element.
        **inputs
            Its inputs by name, e.g. ``f1_mm=50.0``; those left out take their defaults.

        Raises
        ------
        ValueError
            If the kind or an input is unknown, a value is outside its limits, or it does not
            fit on the bench.
        """
        result = self._call("add_instrument", kind=kind, inputs=inputs, front_z_mm=front_z_mm)
        return next(
            InstrumentInfo(**entry)
            for entry in result["instruments"]
            if entry["id"] == result["instrument"]
        )

    def set_instrument_inputs(
        self, element: int | str, **inputs: InstrumentInput
    ) -> InstrumentInfo:
        """Change inputs of the instrument ``element`` belongs to, and rebuild it in place
        (its front stays; what is behind it moves by the change in its length).

        A telescope (Newtonian, refractor, SCT) also takes an eyepiece (#419): ``eyepiece``
        ("none", "plossl", "kellner" or "erfle"), ``eyepiece_focal_length_mm`` and
        ``eyepiece_view`` ("eyepiece", or "eye" to add an ideal eye); its results then give the
        magnification, true field and exit pupil. A telescope, placed or rebuilt, makes the
        fields beams on the axis and at the edge of the field seen (#459).

        Example
        -------
        The focus of a remote focusing microscope, as its mirror moves:

        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> microscope = bench.add_instrument("remote_focusing", system="matched_pair")
        >>> for mirror_mm in (0.0, 0.05):
        ...     moved = bench.set_instrument_inputs(0, mirror_mm=mirror_mm)
        ...     print(round(moved.results["focus_shift_um"]), round(moved.results["strehl"], 1))
        0 1.0
        97 1.0

        Raises
        ------
        ValueError
            If the element is in no instrument, or an input is unknown or not allowed.
        """
        self._call("set_instrument_inputs", element=plain_reference(element), inputs=inputs)
        return self.instrument(element)

    def detach_instrument(self, element: int | str) -> None:
        """Make the instrument ``element`` belongs to a plain assembly that never rebuilds.

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> _ = bench.add_instrument("relay_4f")
        >>> bench.detach_instrument(0)
        >>> bench.instruments, bench.elements[0].assembly_name
        ([], '4f relay')
        """
        self._call("detach_instrument", element=plain_reference(element))

    def remove_instrument(self, element: int | str) -> None:
        """Take the whole instrument ``element`` belongs to off the bench."""
        self._call("remove_instrument", element=plain_reference(element))
