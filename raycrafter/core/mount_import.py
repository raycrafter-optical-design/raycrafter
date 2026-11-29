"""A mount described from a vendor's STEP file (#117).

A STEP file's origin and orientation are arbitrary, so a mount needs a mating frame saying how
the file sits on the optical axis. ``mount_from_step`` proposes one, with the bores, from the
file's cylindrical holes: the axis is that of the widest hole lying along one of the file's
axes, the origin is on it at the front face, and every hole about it becomes a bore. The
proposal is only as good as the model: check it, and give ``axis`` and ``centre_mm`` where it
is wrong. It needs the optional CAD library, and has no Qt code.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from raycrafter.core import mounts, step_export
from raycrafter.core.mount_state import (
    FRAME_AXES,
    Bore,
    MatingFrame,
    Mount,
    MountShape,
    frame_rotation,
)

ALIGNED = 0.999  # the cosine of the angle within which a direction counts as along an axis
ON_AXIS_MM = 0.05  # a hole whose axis passes this close to the optical axis is about it
ROUNDING_MM = 3  # decimal places kept: 1 um


def mount_from_step(
    file_path: str | Path,
    axis: str | None = None,
    centre_mm: tuple[float, float, float] | None = None,
    name: str | None = None,
) -> Mount:
    """Propose a mount for a STEP file: its mating frame, envelope and bores.

    Parameters
    ----------
    file_path : str or Path
        The STEP file. The mount remembers where it is.
    axis : str, optional
        The direction of the file along the optical axis (the way the light goes), one of
        ``FRAME_AXES``. By default, that of the widest hole, pointing along + .
    centre_mm : tuple of three float, optional
        A point of the file, in its own coordinates, that the optical axis passes through.
        By default, on the axis of the widest hole along ``axis``.
    name : str, optional
        The mount's name; by default the file's.

    Raises
    ------
    step_export.StepExportError
        If the library is not installed, the file cannot be read, ``axis`` is not one, or no
        hole about the axis is found.
    """
    path = Path(file_path).expanduser().resolve()
    if axis is not None and axis not in FRAME_AXES:
        raise step_export.StepExportError(f"The axis must be one of {', '.join(FRAME_AXES)}.")
    kernel = step_export.load_kernel()
    try:
        shape = kernel.read_step(path)
    except OSError as error:
        raise step_export.StepExportError(str(error)) from error

    if axis is None or centre_mm is None:
        holes, _outer = kernel.cylinders(shape)
        axis_number = None if axis is None else "xyz".index(axis[1])
        along = [
            hole
            for hole in holes
            if max(abs(value) for value in hole.direction) > ALIGNED
            and (axis_number is None or abs(hole.direction[axis_number]) > ALIGNED)
        ]
        if not along:
            raise step_export.StepExportError(
                f"No round hole lies along an axis of {path.name}: give the axis and a point "
                "the optical axis passes through."
            )
        widest = max(along, key=lambda hole: (hole.radius, hole.high - hole.low))
        if axis is None:
            axis = "+" + "xyz"[int(np.argmax(np.abs(widest.direction)))]
        if centre_mm is None:
            centre_mm = widest.point

    # Place the file with the given centre as origin, then slide the origin along the axis to
    # the front face.
    centred = MatingFrame(centre_mm, axis)
    rotation = np.array(frame_rotation(centred))
    low, _high = kernel.bounding_box(kernel.moved(shape, frame_rotation(centred), centre_mm))
    origin = np.array(centre_mm) + rotation.T @ np.array([0.0, 0.0, low[2]])
    x, y, z = (float(value) for value in np.round(origin, 6) + 0.0)
    frame = MatingFrame((x, y, z), axis)

    placed = kernel.moved(shape, frame_rotation(frame), frame.origin_mm)
    low, high = kernel.bounding_box(placed)
    length_mm = round(float(high[2]), ROUNDING_MM)
    outer_size_mm = round(2.0 * float(np.max(np.abs([low[:2], high[:2]]))), ROUNDING_MM)
    holes, outer_radii = kernel.cylinders(placed)
    bores = _bores_about_the_axis(holes, length_mm, outer_size_mm)
    if not bores:
        raise step_export.StepExportError(
            f"No round hole about that axis was found in {path.name}."
        )
    is_round = any(
        abs(2.0 * radius - outer_size_mm) < 0.01 * outer_size_mm for radius in outer_radii
    )
    mount = Mount(
        name=name or path.stem,
        length_mm=length_mm,
        outer_size_mm=outer_size_mm,
        bores=bores,
        shape=MountShape.ROUND if is_round else MountShape.SQUARE,
        step_file=str(path),
        frame=frame,
    )
    mounts.check_mount(mount)
    return mount


def _bores_about_the_axis(holes: list, length_mm: float, outer_size_mm: float) -> list[Bore]:
    """The bores that the holes about the z axis make, front to back, joining up the pieces
    that a CAD model splits one hole into."""
    stretches: dict[float, list[tuple[float, float]]] = {}
    for hole in holes:
        if abs(hole.direction[2]) <= ALIGNED or np.hypot(*hole.point[:2]) > ON_AXIS_MM:
            continue
        ends = sorted(hole.point[2] + hole.direction[2] * v for v in (hole.low, hole.high))
        low = max(round(ends[0], ROUNDING_MM), 0.0)
        high = min(round(ends[1], ROUNDING_MM), length_mm)
        diameter = round(2.0 * hole.radius, ROUNDING_MM)
        if high > low and diameter < outer_size_mm:
            stretches.setdefault(diameter, []).append((low, high))

    bores = []
    for diameter, pieces in stretches.items():
        joined: list[list[float]] = []
        for low, high in sorted(pieces):
            if joined and low <= joined[-1][1] + 1e-3:
                joined[-1][1] = max(joined[-1][1], high)
            else:
                joined.append([low, high])
        bores += [Bore(low, round(high - low, ROUNDING_MM), diameter) for low, high in joined]
    return sorted(bores, key=lambda bore: (bore.offset_mm, bore.diameter_mm))
