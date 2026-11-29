"""The clash check: which lenses and mounts occupy the same space (#119).

``find_clashes`` makes the solids the STEP export would write and intersects them pair by pair
with the CAD library, so a mount with a STEP file is checked with the vendor's own shape.
Parts that only touch, such as a lens seated in a bore of its own diameter, occupy no common
volume and are not clashes. Paraxial lenses and apertures have no solid and are not checked.
It needs the optional CAD library, and has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

from raycrafter.core import step_export
from raycrafter.core.state import OpticalState

# Overlaps smaller than this are rounding, or surfaces in contact.
CLASH_VOLUME_MM3 = 0.1


@dataclass(frozen=True)
class Clash:
    """Two parts that occupy the same space.

    Attributes
    ----------
    first, second : str
        The parts' names, as in the STEP export.
    volume_mm3 : float
        The volume both occupy.
    """

    first: str
    second: str
    volume_mm3: float

    def __str__(self) -> str:
        return f"{self.first} and {self.second} overlap by {self.volume_mm3:.3g} mm³"


@dataclass(frozen=True)
class ClashReport:
    """What a clash check found.

    Attributes
    ----------
    clashes : list of Clash
        Largest first.
    notes : list of str
        Anything that limits the check, e.g. a STEP file that was not found.
    """

    clashes: list[Clash] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """The result in plain sentences, one on each line."""
        lines = [f"{clash}." for clash in self.clashes] or ["No parts overlap."]
        return "\n".join(lines + self.notes)


def find_clashes(state: OpticalState) -> ClashReport:
    """Every pair of lenses and mounts that occupy the same space.

    Raises
    ------
    step_export.StepExportError
        If the CAD library is not installed, a lens cannot be made into a solid, or a
        mount's STEP file cannot be read.
    """
    kernel = step_export.load_kernel()
    bodies, notes = step_export.design_bodies(kernel, state)
    placed = []
    for body in bodies:
        solids = [kernel.moved(shape, z_mm=body.z_mm) for _name, shape in body.shapes]
        boxes = [kernel.bounding_box(solid) for solid in solids]
        placed.append((body.name, list(zip(solids, boxes))))

    clashes = []
    for (first_name, first), (second_name, second) in combinations(placed, 2):
        volume = sum(
            kernel.common_volume(solid, other)
            for solid, box in first
            for other, other_box in second
            if _boxes_overlap(box, other_box)  # far quicker than intersecting the solids
        )
        if volume > CLASH_VOLUME_MM3:
            clashes.append(Clash(first_name, second_name, volume))
    clashes.sort(key=lambda clash: clash.volume_mm3, reverse=True)
    return ClashReport(clashes, notes)


def _boxes_overlap(first: tuple, second: tuple) -> bool:
    """True if two bounding boxes (smallest and largest corner) share some volume."""
    return bool((first[0] < second[1]).all() and (second[0] < first[1]).all())
