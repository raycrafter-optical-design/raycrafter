"""The agent tools for mounts, the mechanical parts about the axis, and the clash check.

``DesignTools`` (``raycrafter.mcp_server.tools``) inherits these. They are kept apart from
that module to keep it a manageable size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core import mounts
from raycrafter.core.model import OpticalModel
from raycrafter.core.mount_state import Bore, Mount, MountShape
from raycrafter.core.state import OpticalState


def mount_properties(state: OpticalState) -> list[dict]:
    """Every mount of the design: what it is, where it stands and what it follows."""
    listed = []
    for index, mount in enumerate(state.mounts):
        front_z = mounts.front_z(state, index)
        listed.append(
            {
                "index": index,
                "name": mount.name,
                "shape": str(mount.shape),
                "front_z_mm": round(front_z, 4),
                "back_z_mm": round(front_z + mount.length_mm, 4),
                "length_mm": mount.length_mm,
                "outer_size_mm": mount.outer_size_mm,
                "bores": [
                    {
                        "offset_mm": bore.offset_mm,
                        "length_mm": bore.length_mm,
                        "diameter_mm": bore.diameter_mm,
                    }
                    for bore in mount.bores
                ],
                "follows_element": mounts.followed_element(state, index),
                "step_file": mount.step_file,
            }
        )
    return listed


def _bores(bores: list[dict]) -> list[Bore]:
    """The bores an agent describes, each ``{"diameter_mm", "offset_mm", "length_mm"}``."""
    try:
        return [
            Bore(
                float(bore.get("offset_mm", 0.0)),
                float(bore.get("length_mm", 0.0)),
                float(bore["diameter_mm"]),
            )
            for bore in bores
        ]
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise ValueError(
            "Each bore needs diameter_mm, and may have offset_mm and length_mm"
        ) from error


class MountTools:
    """Placing, changing and checking mounts, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

    def get_mounts(self) -> dict:
        """The design's mounts, and the names of the mounts that can be placed.

        A mount is a mechanical part about the axis (a lens tube, plate or cube). Its bores
        block light, as apertures at their ends would. ``available`` lists simple generic
        mounts and those the user has saved, for ``add_mount``.
        """
        return {
            "mounts": mount_properties(self.model.state),
            "available": list(self.model.available_mounts()),
        }

    def add_mount(self, name: str, front_z_mm: float) -> dict:
        """Place a generic or saved mount (see ``get_mounts``) with its front face at a z."""
        available = self.model.available_mounts()
        if name not in available:
            raise ValueError(f"There is no mount {name!r}; there are {list(available)}")
        return self._added(available[name], front_z_mm)

    def add_custom_mount(
        self,
        name: str,
        front_z_mm: float,
        length_mm: float,
        outer_size_mm: float,
        bores: list[dict],
        shape: str = "round",
    ) -> dict:
        """Place a simple mount of your own sizes.

        ``shape`` is "round" (``outer_size_mm`` is its diameter) or "square" (its side).
        Each bore is ``{"diameter_mm": ..., "offset_mm": ..., "length_mm": ...}``: a round
        opening starting ``offset_mm`` behind the front face and running ``length_mm`` along
        the axis (0 for a thin ring).
        """
        if shape not in list(MountShape):
            raise ValueError(f"A mount's shape is one of {[str(each) for each in MountShape]}")
        sizes = float(length_mm), float(outer_size_mm)
        mount = Mount(name, *sizes, _bores(bores), shape=MountShape(shape))
        return self._added(mount, front_z_mm)

    def add_step_mount(
        self,
        file_path: str,
        front_z_mm: float,
        axis: str | None = None,
        centre_mm: list[float] | None = None,
        name: str | None = None,
    ) -> dict:
        """Place a real part from its STEP file (needs the optional CAD library).

        The mating frame and bores are worked out from the file's round holes: check the
        result, as only the model's holes are used. ``axis`` is the direction of the file
        along the optical axis ("+x", "-x", "+y", "-y", "+z" or "-z"; by default that of the
        widest hole, pointing along +), and ``centre_mm`` a point [x, y, z] of the file that
        the optical axis passes through.
        """
        centre = None
        if centre_mm is not None:
            if len(centre_mm) != 3:
                raise ValueError("centre_mm is a point: three numbers")
            centre = (float(centre_mm[0]), float(centre_mm[1]), float(centre_mm[2]))
        mount = self.model.mount_from_step(file_path, axis, centre, name)
        return self._added(mount, front_z_mm)

    def set_mount(
        self,
        mount_index: int,
        front_z_mm: float | None = None,
        name: str | None = None,
        shape: str | None = None,
        length_mm: float | None = None,
        outer_size_mm: float | None = None,
        bores: list[dict] | None = None,
    ) -> dict:
        """Move a mount, or change its name, shape, sizes or bores. What is not given stays.

        A mount that follows a lens goes on following it from its new position.
        """
        if shape is not None and shape not in list(MountShape):
            raise ValueError(f"A mount's shape is one of {[str(each) for each in MountShape]}")
        changes: dict = {"name": name}
        changes["shape"] = None if shape is None else MountShape(shape)
        changes["length_mm"] = None if length_mm is None else float(length_mm)
        changes["outer_size_mm"] = None if outer_size_mm is None else float(outer_size_mm)
        changes["bores"] = None if bores is None else _bores(bores)
        changes = {key: value for key, value in changes.items() if value is not None}
        if changes:
            self.model.change_mount(mount_index, **changes)
        if front_z_mm is not None:
            self.model.move_mount(mount_index, front_z_mm)
        return self.get_design()

    def mount_follow_lens(self, mount_index: int, element_index: int | None = None) -> dict:
        """Make a mount follow a lens, keeping its distance from it as the lens moves.

        With no ``element_index`` the mount stands on its own again. It does not move either
        way.
        """
        self.model.follow_lens(mount_index, element_index)
        return self.get_design()

    def remove_mount(self, mount_index: int) -> dict:
        """Take a mount off the bench."""
        self.model.remove_mount(mount_index)
        return self.get_design()

    def save_mount_definition(self, mount_index: int, overwrite: bool = False) -> dict:
        """Save a mount (not its position) among the user's, to place in other designs."""
        if not 0 <= mount_index < len(self.model.state.mounts):
            raise ValueError(f"There is no mount {mount_index}")
        return {"saved_to": str(self.model.save_mount_definition(mount_index, overwrite))}

    def check_clashes(self) -> dict:
        """Which lenses and mounts occupy the same space (needs the optional CAD library).

        Parts that only touch, such as a lens seated in a bore of its own diameter, are not
        clashes. ``notes`` says anything that limits the check.
        """
        report = self.model.find_clashes()
        return {
            "clashes": [
                {
                    "first": clash.first,
                    "second": clash.second,
                    "volume_mm3": round(clash.volume_mm3, 4),
                }
                for clash in report.clashes
            ],
            "notes": report.notes,
        }

    def _added(self, mount: Mount, front_z_mm: float) -> dict:
        index = self.model.add_mount(mount, front_z_mm)
        return {**self.get_design(), "new_mount_index": index}
