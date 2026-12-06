"""``MaterialInfo``: how ``Bench`` describes a material, medium or coating on offer."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MaterialInfo:
    """One choice offered for a window's material or coating, or a gap's medium.

    Attributes
    ----------
    name : str
        What to pass to the ``Bench`` method, e.g. ``"WATER"`` or ``"Thorlabs A"``.
    label : str
        What the window shows the user, e.g. ``"Water"``.
    note : str
        Anything the user should know about its data; empty if nothing.
    """

    name: str
    label: str
    note: str = ""
