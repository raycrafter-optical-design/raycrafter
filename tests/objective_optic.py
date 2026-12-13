"""A small Optiland system holding one aplanatic objective, for the tests (#355)."""

import numpy as np
from optiland.materials import IdealMaterial
from optiland.optic import Optic

from raycrafter.core.objective_optiland import give_objective


def objective_optic(objective, after_distance_mm=100.0):
    """A small Optiland system: the object plane (the focus, in a medium of index n), the
    objective's surface and an image plane behind it."""
    optic = Optic()
    radius = objective.object_sphere_radius_mm
    optic.surfaces.add(
        index=0, radius=np.inf, thickness=radius, material=IdealMaterial(objective.object_index)
    )
    optic.surfaces.add(
        index=1, radius=-radius, thickness=after_distance_mm, material=IdealMaterial(1.0)
    )
    give_objective(optic.surfaces.surfaces[1], objective)
    optic.surfaces.add(index=2)
    optic.wavelengths.add(value=0.55, is_primary=True)
    return optic
