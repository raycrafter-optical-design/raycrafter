"""Optiland's toroid as a cylindrical lens face (#365): its paraxial section.

``optic_builder`` makes each cylindrical surface Optiland's toroid with a flat x-z section, and
then calls ``give_cylinder_face`` (recorded in ``optiland_fix.md``). Optiland's paraxial trace is
of the y-z section only, and reads a surface's ``geometry.radius`` alone, ignoring a toroid's x-z
radius and the surface's turn about the axis (``rz``). A cylinder turned by 90 degrees would still
have its power in y. So the ``radius`` of each cylinder's geometry is set to that of its section
along y: its own radius unturned, flat turned by 90 degrees (``cylinders``). Every paraxial result
(focal lengths, focal points, pupils, f-number) is then that of the y-z section, the one the side
view shows. The x-z section's paraxial values come from a system with every lens turned a further
90 degrees (``cylinder_focus``). Not an Optiland bug: its paraxial trace is meant for systems of
revolution. Keep this while Optiland has no paraxial trace of two sections.

It has no Qt code.
"""

from __future__ import annotations

import math

from optiland.optic import Optic

from raycrafter.core.prescription import LensSurface


def give_cylinder_face(
    optic: Optic, surface_index: int, surface: LensSurface, quarter_turned: bool
) -> None:
    """Make one cylindrical surface of the system, just added as Optiland's toroid, right for
    the paraxial trace (see the module docstring). Its real trace uses ``radius`` only as the
    seed of its iteration; a ray that misses that sphere is started from the vertex plane."""
    toroid = optic.surfaces.surfaces[surface_index].geometry
    toroid.radius = math.inf if quarter_turned else surface.radius
