"""Beam splitter cubes: a cube of glass whose 45-degree diagonal passes or turns the light (#592).

A cube is a square window (``windows``) as long as it is wide, a ``PlacedLens`` with ``cube`` set:
everything that works for a plate of glass (the trace, losses, dispersion, moving, gaps and locks)
works for it. What it adds is the diagonal, which either lets the light straight through or turns
it by 90 degrees out of one of the cube's four sides, and may do the one for light going in and the
other for light coming back (``BeamSplitterCube.turns``, ``turns_back``).

**Unfolded** (as the whole design is kept, ``fold_path``) the cube is one block of glass of its own
length either way: the mirror image of the cube in its own diagonal is the cube itself. A straight
line that goes in through one square end of the block and out of the other crosses the diagonal
inside the glass, so the diagonal clips nothing the ends do not. Turned, the path also folds, at the
middle of the block.

**How the diagonal shares the light** is its kind (``CubeKind``). A *split* turns one share of all light
(``turned_share``), 50% unless told otherwise. A *polarising* cube lets p light straight on (the share
``p_transmitted``, Tp) and turns s light (``s_turned``, Rs), where p is the field along the side it
turns to and s the field across it. Either way what is not let straight on is turned, so the diagonal
loses nothing. Makers may give extinction ratios instead (``shares_from_extinction``). What becomes
of the light is worked out in ``raycrafter.core.polarisation``.

**On the way back** of a return pass (``return_pass``) the light meets the same diagonal from the
other side: it is turned the opposite way, and ``turns`` and ``turns_back`` change places. A cube
that does not do the same on both passes *parts* the light (``state.parts_light``): coming back it goes
another way than it came, so it meets nothing that stands in front of the cube again.

Users say which *side* the turned light leaves by (``side_deg``), in the axes across the path (0 is
+x, 90 is +y, up in the side view): of the light going in if that is turned, else of the light
coming back. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from raycrafter.core import replacement, windows
from raycrafter.core.materials import CUBE_MATERIALS, material_label, model_glass_numbers
from raycrafter.core.state import (
    BeamSplitterCube,
    CubeKind,
    OpticalState,
    PlacedLens,
    WindowSpec,
    turns_light,
)
from raycrafter.lenscatalog.catalog import UNCOATED

DEFAULT_SIZE_MM = 25.4
DEFAULT_MATERIAL = "N-BK7"
CUBE_NAME_PREFIX = "Beam splitter cube"
UP_DEG = 90.0  # the side of a new cube: +y, up in the side view
SIDE_NAMES = {0.0: "+x", 90.0: "+y", 180.0: "-x", 270.0: "-y"}
SIDES_DEG = tuple(SIDE_NAMES)

SHARING_NAMES = ("kind", "turned_share", "p_transmitted", "s_turned")  # of ``BeamSplitterCube``

ZMX_REASON = (
    "{names} turns the light, which RayCrafter cannot write to a ZMX file yet: set it to let the "
    "light straight through both ways, or leave it out"
)


def side_deg(cube: BeamSplitterCube) -> float:
    """The side by which the light the diagonal turns leaves (module docstring)."""
    return cube.turn_deg if cube.turns else (cube.turn_deg + 180.0) % 360.0


def _turn_deg(side: float, turns: bool) -> float:
    """``BeamSplitterCube.turn_deg`` of a cube whose turned light leaves by ``side``."""
    return side if turns else (side + 180.0) % 360.0


def met_from_behind(cube: BeamSplitterCube) -> BeamSplitterCube:
    """The same cube as light coming back meets it (module docstring)."""
    return replace(
        cube, turn_deg=(cube.turn_deg + 180.0) % 360.0, turns=cube.turns_back, turns_back=cube.turns
    )


def shares_from_extinction(straight: float, turned: float) -> tuple[float, float]:
    """Tp and Rs of a polarising cube that loses nothing, from the extinction ratios of the light it
    lets straight on (Tp : Ts) and of the light it turns (Rs : Rp).

    With Rp = 1 - Tp and Ts = 1 - Rs the two ratios fix all four.

    Raises
    ------
    ValueError
        If either is not above 1 and finite.
    """
    if not all(math.isfinite(ratio) and ratio > 1.0 for ratio in (straight, turned)):
        raise ValueError(
            "The extinction ratios of a polarising cube are above 1, as 1000 for 1000:1"
        )
    both = straight * turned - 1.0
    return straight * (turned - 1.0) / both, turned * (straight - 1.0) / both


def share_text(cube: BeamSplitterCube) -> str:
    """How the diagonal shares the light, e.g. "50% turned" or "polarising, Tp 95%, Rs 99.5%"."""
    if cube.kind == CubeKind.SPLIT:
        return f"{100.0 * cube.turned_share:.4g}% turned"
    return f"polarising, Tp {100.0 * cube.p_transmitted:.4g}%, Rs {100.0 * cube.s_turned:.4g}%"


def _checked_shares(kind: str, shares: dict[str, float]) -> dict:
    """``BeamSplitterCube``'s kind and shares, checked; the defaults for those not given."""
    try:
        cube_kind = CubeKind(kind.strip().casefold())
    except ValueError:
        raise ValueError(
            f"{kind!r} is not a kind of beam splitter cube: choose from {', '.join(CubeKind)}"
        ) from None
    for name, share in shares.items():
        if not 0.0 <= share <= 1.0:
            raise ValueError(
                f"A share of the light ({name}) is between 0 and 1 (0.95 for 95%), not {share:g}"
            )
    return {"kind": cube_kind, **{name: float(share) for name, share in shares.items()}}


def make_cube(
    size_mm: float = DEFAULT_SIZE_MM,
    material: str = DEFAULT_MATERIAL,
    coating: str = UNCOATED,
    side_deg: float = UP_DEG,
    turns: bool = False,
    turns_back: bool = True,
    z: float = 0.0,
    turn_deg: float | None = None,
    kind: str = CubeKind.SPLIT,
    **shares: float,
) -> PlacedLens:
    """A cube with its front face at ``z``, not yet on the bench.

    Parameters
    ----------
    size_mm : float
        The length of its edges.
    material : str
        One of ``materials.CUBE_MATERIALS`` or a model glass.
    coating : str
        Of the outer faces, as a window's (``windows.WINDOW_COATINGS``).
    side_deg : float
        The side the turned light leaves by: 0 (+x), 90 (+y), 180 (-x) or 270 (-y).
    turns, turns_back : bool
        Whether the diagonal turns the light going in, and light coming back.
    turn_deg : float, optional
        ``BeamSplitterCube.turn_deg`` itself, in place of ``side_deg`` (for a project file).
    kind : str
        How the diagonal shares the light: "split" or "polarising" (module docstring).
    **shares : float
        ``turned_share`` (of a split), ``p_transmitted`` and ``s_turned`` (of a polarising cube), 0
        to 1; ``BeamSplitterCube`` has the defaults.

    Raises
    ------
    ValueError
        If the size is not above 0, the glass or coating is not one offered, the side is not
        one of the four, or a share is not between 0 and 1.
    """
    if not (math.isfinite(size_mm) and size_mm > 0.0):
        raise ValueError("A beam splitter cube needs a size greater than 0 mm")
    if turn_deg is not None:
        side_deg = turn_deg if turns else turn_deg + 180.0
    side = side_deg % 360.0 if math.isfinite(side_deg) else math.nan
    if side not in SIDES_DEG:
        raise ValueError(
            "The turned light leaves a beam splitter cube by one of its four sides: 0 (+x), 90 "
            f"(+y), 180 (-x) or 270 (-y) degrees, not {side_deg:g}"
        )
    size_mm = float(size_mm)
    turns, turns_back = bool(turns), bool(turns_back)
    spec = WindowSpec(material=material, thickness_mm=size_mm, coating=coating)
    square = (size_mm, size_mm)
    offered = [glass.name for glass in CUBE_MATERIALS]
    if material not in offered and model_glass_numbers(material) is None:
        raise ValueError(
            f"{material} is not a glass RayCrafter offers for a beam splitter cube: choose from "
            f"{', '.join(offered)}"
        )
    windows.check_spec(spec, size_mm, square, CUBE_MATERIALS)
    return PlacedLens(
        part_number=f"{CUBE_NAME_PREFIX} {material_label(material)} {size_mm:g} mm",
        surfaces=windows.window_surfaces(spec),
        semi_aperture=0.5 * size_mm,
        z=z,
        window=spec,
        rectangle_mm=square,
        cube=BeamSplitterCube(
            _turn_deg(side, turns), turns, turns_back, **_checked_shares(kind, shares)
        ),
    )


def set_cube(
    state: OpticalState,
    element_index: int,
    size_mm: float | None = None,
    material: str | None = None,
    coating: str | None = None,
    side_deg: float | None = None,
    turns: bool | None = None,
    turns_back: bool | None = None,
    **sharing: str | float | None,
) -> None:
    """Change a cube on the bench; a setting left out (None) stays as it is, the side the turned
    light leaves by included. ``sharing`` is ``make_cube``'s ``kind`` and shares. It keeps its place
    as a window does (``windows``).

    Raises
    ------
    ValueError
        If the element is not a cube, or the new one cannot be made (``make_cube``) or would
        overlap a neighbour. Nothing is changed then.
    """
    old = state.elements[element_index]
    if not isinstance(old, PlacedLens) or old.cube is None or old.window is None:
        raise ValueError(f"{old.name} is not a beam splitter cube")
    new_cube = make_cube(
        size_mm=old.thickness if size_mm is None else size_mm,
        material=old.window.material if material is None else material,
        coating=old.window.coating if coating is None else coating,
        side_deg=_side_of(old.cube) if side_deg is None else side_deg,
        turns=old.cube.turns if turns is None else turns,
        turns_back=old.cube.turns_back if turns_back is None else turns_back,
        z=old.z,
        **{  # type: ignore[arg-type]
            **sharing_of(old.cube),
            **{name: value for name, value in sharing.items() if value is not None},
        },
    )
    replacement.replace_lens(state, element_index, new_cube)


def sharing_of(cube: BeamSplitterCube) -> dict:
    """How a cube shares the light, as keyword arguments of ``make_cube``."""
    return {name: getattr(cube, name) for name in SHARING_NAMES}


_side_of = side_deg  # the function, where a parameter has its name


def settings_from_behind(
    cube: BeamSplitterCube,
    side_deg: float | None,
    turns: bool | None,
    turns_back: bool | None,
) -> dict:
    """``set_cube``'s side and ways, given for a cube as light coming back meets it (``cube``, as
    it stands there), as they are for the light going in."""
    seen = replace(
        cube,
        turns=cube.turns if turns is None else bool(turns),
        turns_back=cube.turns_back if turns_back is None else bool(turns_back),
    )
    if side_deg is not None and seen.turns == seen.turns_back:
        # Turned on both passes, the light coming back leaves where the light going in came from
        side_deg = side_deg + 180.0
    return {
        "side_deg": side_deg,
        "turns": None if turns_back is None else seen.turns_back,
        "turns_back": None if turns is None else seen.turns,
    }


def ways_text(cube: BeamSplitterCube) -> str:
    """What a cube does to the light on each pass, e.g. "light in: straight on, light back: turned
    to +y". ``cube`` is as the light going in meets it."""
    side = side_deg(cube)
    # Turned on both passes, the light coming back leaves by the face it came in at
    back = "to where it came from" if cube.turns else f"to {SIDE_NAMES[side]}"
    going_in = f"turned to {SIDE_NAMES[side]}" if cube.turns else "straight on"
    coming_back = f"turned {back}" if cube.turns_back else "straight on"
    return f"light in: {going_in}, light back: {coming_back}"


def way_text(cube: BeamSplitterCube) -> str:
    """What a cube does to the light on the pass it stands for: "straight on" or "turned to +y"."""
    return f"turned to {SIDE_NAMES[cube.turn_deg]}" if cube.turns else "straight on"


def diagonal_corners_mm(cube_lens: PlacedLens) -> np.ndarray:
    """The four corners of a cube's diagonal, in order round it, in path coordinates (mm):
    shape (4, 3). The diagonal is the plane through the cube's middle with its normal at 45
    degrees to the light, towards ``turn_deg``."""
    assert cube_lens.cube is not None
    half_mm = 0.5 * cube_lens.thickness
    turn = math.radians(cube_lens.cube.turn_deg)
    towards = np.round([math.cos(turn), math.sin(turn), 0.0])  # one of the four sides, exactly
    across = np.array([-towards[1], towards[0], 0.0])
    along = towards + np.array([0.0, 0.0, 1.0])  # further on, further towards the turn
    middle = np.array([0.0, 0.0, cube_lens.z + half_mm])
    return np.array(
        [
            middle + half_mm * (a * across + b * along)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
    )


def zmx_problem(state: OpticalState) -> str | None:
    """Why the design's cubes keep it from being written to a ZMX file; None if they do not."""
    names = [element.name for element in state.elements if turns_light(element)]
    return ZMX_REASON.format(names=", ".join(dict.fromkeys(names))) if names else None
