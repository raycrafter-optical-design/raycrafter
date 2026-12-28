"""The agent tools for live instruments (#377): assemblies built from a few inputs, which
rebuild when an input changes.

``DesignTools`` (``raycrafter.control.tools``) inherits it. It is kept apart from that module
to keep it a manageable size. The rules are those of ``raycrafter.core.instruments``; a refused
request raises its ``ValueError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.control.analysis_tools import json_number
from raycrafter.control.medium_tools import says_where_medium_ends
from raycrafter.core import instruments
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import OpticalState


def instrument_properties(state: OpticalState) -> list[dict]:
    """``get_design``'s ``instruments``: each instrument's id, kind, name, elements, inputs,
    results, and its warnings in words (e.g. "mirror 2 clips the beam")."""
    described = []
    for assembly_id, instrument in sorted(state.instruments.items()):
        indices = [
            index
            for index, element in enumerate(state.elements)
            if element.assembly_id == assembly_id
        ]
        results = instruments.instrument_results(state, indices[0])
        described.append(
            {
                "id": assembly_id,
                "kind": instrument.kind,
                "name": instruments.instrument_name(state, assembly_id),
                "element_indices": indices,
                "inputs": dict(instrument.inputs),
                "results": {result.name: result.value for result in results},
                "warnings": [result.text() for result in results if result.warning],
            }
        )
    return described


class InstrumentTools:
    """Adding, rebuilding, detaching and removing instruments, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

    def list_instrument_kinds(self) -> dict:
        """The kinds of instrument that ``add_instrument`` can build.

        Each has its ``kind`` (the name to pass), ``title``, ``description`` and ``inputs``:
        for each input its ``name``, ``label``, ``unit``, ``default``, ``minimum`` and
        ``maximum`` (or ``choices`` and what the window calls them, ``choice_labels``, for one
        chosen from a list) and ``description``. One taken from a paper also has its
        ``publication``: the paper's ``citation`` and ``url``, and its ``licence`` ("" if the paper
        gives none).
        """
        kinds = []
        for kind in instruments.KINDS.values():
            inputs = []
            for spec in kind.inputs:
                limits: dict[str, object] = (
                    {
                        "choices": list(spec.choices),
                        "choice_labels": [spec.choice_label(choice) for choice in spec.choices],
                    }
                    if spec.is_choice
                    else {
                        "minimum": json_number(spec.minimum),
                        "maximum": json_number(spec.maximum),
                    }
                )
                inputs.append(
                    {
                        "name": spec.name,
                        "label": spec.label,
                        "unit": spec.unit,
                        "default": spec.default,
                        **limits,
                        "description": spec.description,
                    }
                )
            described: dict[str, object] = {
                "kind": kind.name,
                "title": kind.title,
                "description": kind.description,
                "inputs": inputs,
            }
            if (paper := kind.publication) is not None:
                described["publication"] = {
                    "citation": paper.citation,
                    "validation_url": paper.validation_url,
                    "url": paper.url,
                    "licence": paper.licence,
                }
            kinds.append(described)
        return {"kinds": kinds}

    @says_where_medium_ends
    def add_instrument(
        self, kind: str, inputs: dict | None = None, front_z_mm: float | None = None
    ) -> dict:
        """Build a live instrument (e.g. kind "relay_4f", a 4f relay) and put it on the bench.

        An instrument is an assembly built from a few inputs (``list_instrument_kinds`` gives
        each kind's, with their limits and defaults). ``inputs`` maps input names to values;
        inputs left out take their defaults. Its front goes at ``front_z_mm``, or by default
        just behind the last element (refused while the gap to the image plane is locked). Its
        elements change only through its inputs (``set_instrument_inputs``): editing one of them
        in any other way is refused. It may be moved as a whole; ``detach_instrument`` makes it
        a plain assembly. ``get_design`` lists the instruments (``instruments``: id, kind, name,
        element_indices, inputs, results). The result includes ``instrument``, the new
        instrument's id. A telescope replaces the fields by beams on the axis and at the edge of
        its field, at the wavelengths they had; ``set_instrument_inputs`` does so again. One taken from
        a paper brings the paper's light when it is placed as the first thing on the bench.
        """
        instrument_id = self.model.add_instrument(kind, inputs or {}, front_z_mm)
        return {**self.get_design(), "instrument": instrument_id}

    def set_instrument_inputs(self, element: int | str, inputs: dict) -> dict:
        """Change some inputs of the instrument ``element`` belongs to, and rebuild it.

        ``inputs`` maps input names to new values; the others keep theirs. The instrument's
        front stays where it is and everything behind it moves by the change in its length.
        A telescope makes the fields again: on the axis and at the edge of its field.
        """
        self.model.set_instrument_inputs(self._element_index(element), inputs)
        return self.get_design()

    def detach_instrument(self, element: int | str) -> dict:
        """Make the instrument ``element`` belongs to a plain assembly: its elements stay as
        they are, can then be edited freely, and are never rebuilt."""
        self.model.detach_instrument(self._element_index(element))
        return self.get_design()

    def remove_instrument(self, element: int | str) -> dict:
        """Take the whole instrument ``element`` belongs to off the bench."""
        self.model.remove_instrument(self._element_index(element))
        return self.get_design()
