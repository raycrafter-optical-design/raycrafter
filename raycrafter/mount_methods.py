"""The ``Bench`` methods for mounts, the mechanical parts about the axis, and the clash check.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. They are
kept apart from ``raycrafter.api`` to keep that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench()  # one lens, 100 mm along the axis
>>> mount = bench.add_mount("Tube for 25.4 mm optics", front_z_mm=40)
>>> mount.back_z_mm
65.0
>>> bench.set_mount(0, bores=[{"diameter_mm": 6.0}]).bores  # a thin ring that clips
[BoreInfo(offset_mm=0.0, length_mm=0.0, diameter_mm=6.0)]
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from raycrafter.core.clashes import Clash, ClashReport


@dataclass(frozen=True)
class BoreInfo:
    """A round opening of a mount.

    Attributes
    ----------
    offset_mm : float
        Where it starts, behind the mount's front face.
    length_mm : float
        How far it runs along the axis; 0 for a thin ring.
    diameter_mm : float
        Light further than half of this from the axis is blocked.
    """

    offset_mm: float
    length_mm: float
    diameter_mm: float


@dataclass(frozen=True)
class MountInfo:
    """A snapshot of one mount, as in ``Bench.mounts``.

    Attributes
    ----------
    index : int
        The mount's number, from 0 in the order they were added.
    name : str
        What it is.
    shape : str
        "round" or "square".
    front_z_mm, back_z_mm : float
        Where it starts and ends along the axis.
    length_mm : float
        Its length along the axis.
    outer_size_mm : float
        Its diameter if round, its side if square.
    bores : list of BoreInfo
        Its openings, which block light.
    follows_element : int or None
        The lens it moves with.
    step_file : str or None
        The STEP file of the real part.
    """

    index: int
    name: str
    shape: str
    front_z_mm: float
    back_z_mm: float
    length_mm: float
    outer_size_mm: float
    bores: list[BoreInfo]
    follows_element: int | None
    step_file: str | None


def _mount_info(properties: dict) -> MountInfo:
    bores = [BoreInfo(**bore) for bore in properties["bores"]]
    return MountInfo(**{**properties, "bores": bores})


class MountMethods:
    """Placing, changing and checking mounts, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

    @property
    def mounts(self) -> list[MountInfo]:
        """The design's mounts, in the order they were added."""
        return [_mount_info(each) for each in self._call("get_mounts")["mounts"]]

    def available_mounts(self) -> list[str]:
        """The names of the mounts ``add_mount`` can place: the generic ones and yours."""
        return self._call("get_mounts")["available"]

    def add_mount(self, name: str, front_z_mm: float) -> MountInfo:
        """Place a generic or saved mount with its front face at ``front_z_mm``.

        Raises
        ------
        ValueError
            If there is no mount of that name.

        Example
        -------
        >>> Bench().add_mount("Plate for 25.4 mm optics", front_z_mm=60).shape
        'square'
        """
        return self._new_mount(self._call("add_mount", name=name, front_z_mm=front_z_mm))

    def add_custom_mount(
        self,
        name: str,
        front_z_mm: float,
        length_mm: float,
        outer_size_mm: float,
        bores: list[dict],
        shape: str = "round",
    ) -> MountInfo:
        """Place a simple mount of your own sizes.

        Parameters
        ----------
        name : str
            What to call it.
        front_z_mm : float
            Where its front face goes.
        length_mm : float
            Along the axis.
        outer_size_mm : float
            Its diameter, or for a square one its side.
        bores : list of dict
            Each ``{"diameter_mm": ..., "offset_mm": ..., "length_mm": ...}``; the last two
            default to 0 (a thin ring at the front face).
        shape : {"round", "square"}, optional
            Its outline along the axis.

        Raises
        ------
        ValueError
            If the mount could not exist, e.g. a bore wider than the mount.
        """
        result = self._call(
            "add_custom_mount",
            name=name,
            front_z_mm=front_z_mm,
            length_mm=length_mm,
            outer_size_mm=outer_size_mm,
            bores=bores,
            shape=shape,
        )
        return self._new_mount(result)

    def add_step_mount(
        self,
        file_path: str | Path,
        front_z_mm: float,
        axis: str | None = None,
        centre_mm: tuple[float, float, float] | None = None,
        name: str | None = None,
    ) -> MountInfo:
        """Place a real part from its STEP file, such as one downloaded from its vendor.

        The mating frame (how the file sits on the axis) and the bores are worked out from
        the file's round holes: check the result. Needs the optional CAD library:
        ``pip install "raycrafter[cad]"``.

        Parameters
        ----------
        file_path : str or Path
            The STEP file. The design remembers where it is; it is not copied.
        front_z_mm : float
            Where the part's front face goes.
        axis : str, optional
            The direction of the file along the optical axis: "+x", "-x", "+y", "-y", "+z"
            or "-z". By default that of the widest hole, pointing along +.
        centre_mm : tuple of three float, optional
            A point of the file that the optical axis passes through.
        name : str, optional
            By default the file's name.

        Raises
        ------
        ValueError
            If the library is not installed, the file cannot be read, or no hole about the
            axis is found.

        Example
        -------
        >>> Bench().add_step_mount("C4W.step", front_z_mm=80)  # doctest: +SKIP
        """
        result = self._call(
            "add_step_mount",
            file_path=str(Path(file_path).expanduser().resolve()),
            front_z_mm=front_z_mm,
            axis=axis,
            centre_mm=None if centre_mm is None else list(centre_mm),
            name=name,
        )
        return self._new_mount(result)

    def set_mount(
        self,
        mount_index: int,
        front_z_mm: float | None = None,
        name: str | None = None,
        shape: str | None = None,
        length_mm: float | None = None,
        outer_size_mm: float | None = None,
        bores: list[dict] | None = None,
    ) -> MountInfo:
        """Move a mount or change what it is; what is not given stays. Returns the mount.

        Raises
        ------
        ValueError
            If there is no such mount, or the changed one could not exist.
        """
        self._call(
            "set_mount",
            mount_index=mount_index,
            front_z_mm=front_z_mm,
            name=name,
            shape=shape,
            length_mm=length_mm,
            outer_size_mm=outer_size_mm,
            bores=bores,
        )
        return self.mounts[mount_index]

    def mount_follow_lens(self, mount_index: int, element_index: int | None = None) -> MountInfo:
        """Make a mount follow a lens (None: stand on its own). It does not move either way.

        Raises
        ------
        ValueError
            If there is no such mount, or the element is not a lens.

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.add_mount("Tube for 25.4 mm optics", front_z_mm=90)
        >>> bench.mount_follow_lens(0, 0).follows_element
        0
        """
        self._call("mount_follow_lens", mount_index=mount_index, element_index=element_index)
        return self.mounts[mount_index]

    def remove_mount(self, mount_index: int) -> None:
        """Take a mount off the bench."""
        self._call("remove_mount", mount_index=mount_index)

    def save_mount_definition(self, mount_index: int, overwrite: bool = False) -> Path:
        """Save a mount among your own, to place in other designs; returns the file."""
        result = self._call("save_mount_definition", mount_index=mount_index, overwrite=overwrite)
        return Path(result["saved_to"])

    def check_clashes(self) -> ClashReport:
        """Which lenses and mounts occupy the same space; contact is not a clash.

        Needs the optional CAD library.

        Example
        -------
        >>> print(Bench().check_clashes().summary())  # doctest: +SKIP
        No parts overlap.
        """
        result = self._call("check_clashes")
        return ClashReport([Clash(**each) for each in result["clashes"]], result["notes"])

    def _new_mount(self, result: dict) -> MountInfo:
        return self.mounts[result["new_mount_index"]]
