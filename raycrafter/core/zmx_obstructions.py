"""Obstructions (#374) in Zemax files, both ways.

Zemax gives a surface one aperture; three of its kinds block the middle of the beam and let the
rest through, as an obstruction's body does: a circular obscuration (``OBSC r_min r_max``,
which blocks between the two radii), an elliptical one (``ELOB x_half y_half``) and a
rectangular one (``SQOB x_half y_half``), each decentred by ``OBDC x y``. An obstruction is
written as one of them on its flat surface in air (``write_obscurations``), and an obscuration
on a flat surface in air is read back as an obstruction (``obstructions_from_air``).

Spider vanes are Zemax's spider (``SPID width arms pickup``, #393): arms of the full width
given, half-lines from the centre (``OBDC`` moves it), equally spaced, the first along the
surface's local +x, with no hub and no outer end. That is RayCrafter's vanes exactly, but
for their direction. Zemax turns a spider only with coordinate breaks, so where the first vane
is not at a multiple of 360 / n degrees from +x (the default 4 vanes at 45 degrees, for one),
the spider's surface is put between two breaks that turn the axes about z, by the vanes' turn
and back (``turn_spiders``, #418)::

    COORDBRK  tilt t about z (PARM 5), thickness 0
    (spider)  a flat surface (air or the gap's medium): SPID, OBDC in the turned axes; thickness 0
    COORDBRK  tilt -t about z, then the thickness to the next surface

with t the vanes' turn from Zemax's directions, at most half the angle between two vanes
(``spider_turn_deg``). A turn about z moves no point along z, and its sense is that of a vane's
angle (from +x towards +y) in front of a mirror and behind one alike: after a mirror Zemax's
local x and y are RayCrafter's path x and y (``zmx_unfold``), and its local z, which points
back, does not change how a turn about it moves x and y. A spider is an aperture of its own, so
with a body it goes on a second surface at the same place, put in last
(``separate_spiders``), and is then turned. The geometry was pinned down with single rays
traced in OpticStudio (optiland/optiland#1014; Optiland reads ``SPID`` from its release after
0.6.3). A spider on a flat surface in air is read back as vanes, joined to an obscuration at the
same place and centre; a spider surface between such a pair of breaks is read back turned
(``read_turned_spider``, called by ``zmx_unfold``, and ``turned_obscuration``). Breaks about z
round anything else are refused, as before.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Callable

from raycrafter.core.obstructions import MAX_VANE_COUNT, make_obstruction
from raycrafter.core.placement import Z_TOLERANCE_MM
from raycrafter.core.state import ObstructionShape, OpticalState, PlacedObstruction
from raycrafter.core.zmx_errors import ZmxImportError
from raycrafter.core.zmx_fold_export import _coordinate_break

# The keyword of each body shape in a ZMX file.
KEYWORDS = {
    ObstructionShape.ROUND: "OBSC",
    ObstructionShape.ELLIPSE: "ELOB",
    ObstructionShape.RECTANGLE: "SQOB",
}
SHAPES = {keyword: shape for shape, keyword in KEYWORDS.items()}
SPIDER = "SPID"  # Zemax's spider: SPID width arms pickup
ANGLE_TOLERANCE_DEG = 1e-9  # vanes this close to Zemax's directions are written unturned
CENTRE_TOLERANCE_MM = 1e-9  # a spider this close to a body's centre is that body's


@dataclass(frozen=True)
class ZmxObscuration:
    """An obscuration a file gives a surface (``SurfaceExtras.obscuration``).

    ``first`` and ``second`` are the keyword's two numbers: for ``OBSC`` the inner and outer
    radius of the blocked ring, for ``ELOB`` and ``SQOB`` the half-widths in x and y (mm), for
    ``SPID`` the arms' full width (mm) and their number.
    ``centre_x_mm`` and ``centre_y_mm`` are the surface's aperture decentre (``OBDC``).
    ``turn_deg`` is how far coordinate breaks about z turn a spider's surface (its first arm's
    angle from +x towards +y, #418); the centre is then in the axes in front of the breaks
    (``turned_obscuration``).
    """

    keyword: str
    first: float
    second: float
    centre_x_mm: float = 0.0
    centre_y_mm: float = 0.0
    turn_deg: float = 0.0


# ------------------------------------------------------------------------------- export


def write_obscurations(lines: list[str], state: OpticalState) -> list[str]:
    """Give each obstruction's surface its obscuration (and decentre) and its spider, in the
    lines Optiland wrote (surfaces numbered as the optic's).

    ``state`` is the bench without its fold mirrors (``zmx_fold_export.without_fold_mirrors``),
    whose surfaces the lines follow. A surface given both is split in two by
    ``separate_spiders``, once the surfaces no longer need to match the optic's; a spider is
    then turned to its vanes' direction by ``turn_spiders``.
    """
    blocks = _surface_blocks(lines)
    surface_number = 0
    for element in state.elements:
        surface_number += element.surface_count
        if not (isinstance(element, PlacedObstruction) and element.surface_count):
            continue
        # The first block is the file's header, so block n + 1 is surface n.
        block = blocks[surface_number + 1]
        if element.has_body:
            block += _aperture_lines(element)
        if element.has_vanes:
            block.append(
                f"  {SPIDER} {element.vane_width_mm:.16E} {float(element.vane_count):.1f} 0"
            )
            if not element.has_body:
                block += _decentre_lines(element)
    return [line for block in blocks for line in block]


def spider_turn_deg(obstruction: PlacedObstruction) -> float:
    """How far a spider's breaks turn it about z to the obstruction's vanes (degrees, from +x
    towards +y): the first vane's angle from the nearest of Zemax's arm directions (multiples of
    360 / n degrees), so at most half the angle between two vanes; 0 where they are Zemax's."""
    step_deg = 360.0 / obstruction.vane_count
    turn_deg = obstruction.vane_angle_deg % step_deg
    if turn_deg > step_deg / 2.0:
        turn_deg -= step_deg
    if min(abs(turn_deg), step_deg - abs(turn_deg)) <= ANGLE_TOLERANCE_DEG:
        return 0.0
    return turn_deg


def separate_spiders(lines: list[str]) -> list[str]:
    """Put each spider that shares a surface with an obscuration on a surface of its own, right
    behind it (Zemax gives a surface one aperture), and renumber the surfaces.

    The body's surface keeps the distance 0 to the spider's, which takes the distance on, its
    comment (with " spider") and decentre, but not the stop. For the file's last step but the
    scanners' (``zmx_scanner.write_scanners`` numbers its surfaces itself): no other line of
    the text refers to a surface by its number.
    """
    blocks = _surface_blocks(lines)
    header, surfaces = blocks[0], blocks[1:]
    written: list[list[str]] = []
    for block in surfaces:
        keywords = {line.split()[0] for line in block[1:] if line.split()}
        if SPIDER not in keywords or not keywords & set(SHAPES):
            written.append(block)
            continue
        body, spider = [], []
        for line in block:
            word = line.split()[0] if line.split() else ""
            if word == "DISZ":
                body.append("  DISZ 0")
                spider.append(line)
                continue
            if word != SPIDER:
                body.append(line)
            if word == "COMM":
                spider.append(f"{line.rstrip()} spider")
            elif word not in (*SHAPES, "STOP"):
                spider.append(line)
        if not any(line.split()[:1] == ["COMM"] for line in spider):
            spider.insert(1, "  COMM spider")
        written += [body, spider]
    if len(written) == len(surfaces):
        return lines
    numbered = [[f"SURF {number}", *block[1:]] for number, block in enumerate(written)]
    return header + [line for block in numbered for line in block]


def turn_spiders(lines: list[str], state: OpticalState) -> list[str]:
    """Put each spider whose vanes are not along Zemax's arms between two coordinate breaks that
    turn it about z and back (module docstring), and renumber the surfaces.

    ``lines`` is the file once ``separate_spiders`` has put each spider on a surface of its own;
    its spiders are the obstructions with vanes of ``state``, in the same order. The spider's
    decentre (``OBDC``) is turned into the turned axes; the spider's distance on moves to the
    second break. As ``separate_spiders``, for the file's last step but the scanners'.
    """
    turns_deg = [
        spider_turn_deg(element)
        for element in state.elements
        if isinstance(element, PlacedObstruction) and element.surface_count and element.has_vanes
    ]
    blocks = _surface_blocks(lines)
    header, surfaces = blocks[0], blocks[1:]
    written: list[list[str]] = []
    spiders = 0
    for block in surfaces:
        if not any(line.split()[:1] == [SPIDER] for line in block):
            written.append(block)
            continue
        turn_deg = turns_deg[spiders]
        spiders += 1
        if turn_deg == 0.0:
            written.append(block)
            continue
        distance_mm = 0.0
        spider = []
        for line in block:
            words = line.split()
            if words[:1] == ["DISZ"] and len(words) > 1:
                distance_mm = float(words[1])
                line = "  DISZ 0"
            elif words[:1] == ["OBDC"] and len(words) > 2:
                x_mm, y_mm = _turned(float(words[1]), float(words[2]), -turn_deg)
                line = f"  OBDC {x_mm:.16E} {y_mm:.16E}"
            spider.append(line)
        written += [
            _coordinate_break("z", turn_deg, 0.0),
            spider,
            _coordinate_break("z", -turn_deg + 0.0, distance_mm),
        ]
    if len(written) == len(surfaces):
        return lines
    numbered = [[f"SURF {number}", *block[1:]] for number, block in enumerate(written)]
    return header + [line for block in numbered for line in block]


def _turned(x_mm: float, y_mm: float, turn_deg: float) -> tuple[float, float]:
    """A point turned about the origin by ``turn_deg`` (from +x towards +y). A point given in
    axes turned by t is turned by t to be in the axes in front of them, and by -t the other
    way."""
    cosine, sine = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))
    return cosine * x_mm - sine * y_mm + 0.0, sine * x_mm + cosine * y_mm + 0.0


def _aperture_lines(obstruction: PlacedObstruction) -> list[str]:
    """The obscuration of one obstruction's body, and its decentre if it has one."""
    keyword = KEYWORDS[obstruction.shape]
    if obstruction.shape == ObstructionShape.ROUND:
        numbers = (0.0, 0.5 * obstruction.diameter_mm)
    else:
        numbers = (obstruction.half_width_mm, obstruction.half_height_mm)
    return [f"  {keyword} {numbers[0]:.16E} {numbers[1]:.16E} 0", *_decentre_lines(obstruction)]


def _decentre_lines(obstruction: PlacedObstruction) -> list[str]:
    """The aperture decentre (``OBDC``) of an obstruction off the axis; none on it."""
    if obstruction.centre_x_mm or obstruction.centre_y_mm:
        return [f"  OBDC {obstruction.centre_x_mm:.16E} {obstruction.centre_y_mm:.16E}"]
    return []


def _surface_blocks(lines: list[str]) -> list[list[str]]:
    """The lines split before every ``SURF``: the header first, then one block per surface."""
    starts = [0] + [number for number, line in enumerate(lines) if line.startswith("SURF ")]
    ends = starts[1:] + [len(lines)]
    return [lines[start:end] for start, end in zip(starts, ends)]


# ------------------------------------------------------------------------------- import


def read_obscuration(words: list[str], current: ZmxObscuration | None) -> ZmxObscuration | None:
    """The obscuration after one line of a surface's block (its words), given what the lines
    before it gave: an ``OBSC``, ``ELOB``, ``SQOB`` or ``SPID`` line sets it, ``OBDC``
    decentres it."""
    keyword = words[0]
    if keyword in (*SHAPES, SPIDER) and len(words) > 2:
        centre = (0.0, 0.0) if current is None else (current.centre_x_mm, current.centre_y_mm)
        return ZmxObscuration(keyword, float(words[1]), float(words[2]), *centre)
    if keyword == "OBDC" and len(words) > 2:
        x_mm, y_mm = float(words[1]), float(words[2])
        if current is None:  # a decentre given first: kept for an obscuration after it
            return ZmxObscuration("", 0.0, 0.0, x_mm, y_mm)
        return ZmxObscuration(current.keyword, current.first, current.second, x_mm, y_mm)
    return current


def read_turned_spider(
    surfaces: list[Any], index: int, parm: Callable[[Any, int], float], glass_in_front: str | None
) -> float | None:
    """The turn (degrees) of a spider that the file turns with coordinate breaks about z, if the
    surfaces from ``index`` are one (``turn_spiders`` writes it); None if they are not.

    That is a break that only turns about z, by t; a flat ``STANDARD`` surface with the same
    medium behind it as in front (``glass_in_front``: None for air) with a spider (``SPID``) and
    no other aperture but its decentre; and a break that only turns by -t. ``surfaces`` are ``zmx_unfold``'s, ``parm``
    reads a break's ``PARM``.

    Raises
    ------
    ZmxImportError
        If the breaks are on the stop.
    """
    if index + 3 >= len(surfaces):  # the second break must not be the image surface
        return None
    first, spider, second = surfaces[index : index + 3]
    if first.kind != "COORDBRK" or second.kind != "COORDBRK":
        return None
    turn_deg = parm(first, 5)
    turned_only = all(
        abs(parm(surface, number)) <= ANGLE_TOLERANCE_DEG
        for surface in (first, second)
        for number in (1, 2, 3, 4)
    )
    if not turned_only or abs(turn_deg) <= ANGLE_TOLERANCE_DEG:
        return None
    if abs(parm(second, 5) + turn_deg) > ANGLE_TOLERANCE_DEG:
        return None
    apertures = {line.split()[0] for line in spider.lines[1:] if line.split()} & {
        *SHAPES,
        SPIDER,
        "CLAP",
        "FLAP",
        "SQAP",
        "ELAP",
    }
    flat = abs(spider.number_after("CURV")) == 0.0
    # In air or in a medium, the same on both sides (the spider sits inside a gap).
    one_medium = spider.glass == glass_in_front and not spider.is_mirror
    if spider.kind != "STANDARD" or not flat or not one_medium or apertures != {SPIDER}:
        return None
    for surface in (first, second):
        if surface.words("STOP") is not None:
            raise ZmxImportError(
                f"The stop is on a coordinate break (surface {surface.number}); RayCrafter cannot "
                "use a coordinate break as the aperture stop."
            )
    return turn_deg


def turned_obscuration(obscuration: ZmxObscuration, turn_deg: float) -> ZmxObscuration:
    """A spider read in axes turned by ``turn_deg`` about z, in the axes in front of the turn:
    its first arm at ``turn_deg``, its centre turned with it (``read_turned_spider``)."""
    x_mm, y_mm = _turned(obscuration.centre_x_mm, obscuration.centre_y_mm, turn_deg)
    return replace(obscuration, centre_x_mm=x_mm, centre_y_mm=y_mm, turn_deg=turn_deg)


def obstruction_of(obscuration: ZmxObscuration, z_mm: float) -> PlacedObstruction | str:
    """The obstruction an obscuration is, at ``z_mm`` (a body with no vanes, or a spider's vanes
    with no body); or, if it cannot be one, why not (as "has ...")."""
    centre = {"centre_x_mm": obscuration.centre_x_mm, "centre_y_mm": obscuration.centre_y_mm}
    if obscuration.keyword == SPIDER:
        arms = obscuration.second
        if not (arms.is_integer() and 1 <= arms <= MAX_VANE_COUNT):
            return f"has a spider of {arms:g} arms (RayCrafter holds 1 to {MAX_VANE_COUNT})"
        settings: dict[str, object] = {
            "diameter_mm": 0.0,
            "vane_count": int(arms),
            "vane_width_mm": obscuration.first,
            "vane_angle_deg": obscuration.turn_deg,
        }
        try:
            return make_obstruction(z_mm, **settings, **centre)
        except ValueError as error:
            return f"has a spider RayCrafter cannot hold ({error})"
    if obscuration.keyword == "OBSC":
        if obscuration.first > 0.0:
            return (
                f"has a circular obscuration that blocks a ring from {obscuration.first:g} to "
                f"{obscuration.second:g} mm, not a disc"
            )
        settings = {"diameter_mm": 2.0 * obscuration.second}
    else:
        settings = {
            "shape": SHAPES[obscuration.keyword],
            "width_mm": 2.0 * obscuration.first,
            "height_mm": 2.0 * obscuration.second,
        }
    try:
        return make_obstruction(z_mm, vane_count=0, **settings, **centre)
    except ValueError as error:
        return f"has an obscuration RayCrafter cannot hold ({error})"


def obstructions_from_air(
    air_apertures: list,
    surface_z: list[float],
    source_z: float,
    finite_object: bool,
    notes: list[str],
    where: str = "",
) -> list[tuple[PlacedObstruction, int]]:
    """Make an obstruction of each obscuration or spider the file has on a surface in air, and
    tell the user; take those surfaces out of ``air_apertures``
    (``zmx_import_surfaces.AirAperture``), so that ``zmx_import_apertures.apertures_from_air``
    does not see them.

    Each is returned with its surface's number (in what Optiland read), to be put among the
    lenses in path order. A spider at the place and centre of an obscuration (as
    ``separate_spiders`` writes them) becomes that obstruction's vanes. Beams are traced back
    from the source plane through what is in front of it, so an obscuration there (a
    telescope's secondary, in front of its primary) is kept; with a finite object
    (``finite_object``) one at or in front of the object plane is left out with a note, as is
    one that cannot be an obstruction. ``where`` is added to each note on one made, e.g. where
    it stands.
    """
    made: list[tuple[PlacedObstruction, int, str]] = []
    # An OBDC alone decentres the surface's clear aperture, not an obscuration.
    for air in [air for air in air_apertures if air.obscuration and air.obscuration.keyword]:
        air_apertures.remove(air)
        label = f' ("{air.comment}")' if air.comment else ""
        name = f"Surface {air.file_number}{label}"
        z_mm = surface_z[air.surface_number]
        what = "a spider" if air.obscuration.keyword == SPIDER else "an obscuration"
        obstruction = obstruction_of(air.obscuration, z_mm)
        if isinstance(obstruction, str):
            notes.append(f"{name} {obstruction}, so it was left out.")
        elif finite_object and z_mm <= source_z + Z_TOLERANCE_MM:
            notes.append(
                f"{name} has {what} at or in front of the object plane, so it was left out."
            )
        else:
            obstruction.label = air.comment
            made.append((obstruction, air.surface_number, name))
    made = _joined_spiders(made)
    notes += [f"{name} {_imported_as(obstruction)}{where}." for obstruction, _number, name in made]
    return [(obstruction, number) for obstruction, number, _name in made]


def _joined_spiders(
    made: list[tuple[PlacedObstruction, int, str]],
) -> list[tuple[PlacedObstruction, int, str]]:
    """Join each spider (vanes with no body) to a body at its place and centre: the body takes
    its vanes, and the spider is taken out of ``made``. Returns what is left, the names of
    joined surfaces together."""
    for spider in [each for each in made if not each[0].has_body]:
        body = next((each for each in made if takes_vanes(each[0], spider[0])), None)
        if body is None:
            continue
        made.remove(spider)
        position = made.index(body)
        made[position] = (
            with_vanes(body[0], spider[0]),
            body[1],
            f"{body[2]}, with {spider[2][0].lower()}{spider[2][1:]} behind it,",
        )
    return made


def takes_vanes(body: PlacedObstruction, spider: PlacedObstruction) -> bool:
    """True if ``spider`` (vanes with no body) belongs to ``body``: a body with no vanes yet, at
    the same place and centre (as ``separate_spiders`` writes the two)."""
    return (
        body.has_body
        and not body.has_vanes
        and not spider.has_body
        and abs(body.z - spider.z) <= Z_TOLERANCE_MM
        # a turned spider's centre was turned back (#418): equal up to rounding
        and abs(body.centre_x_mm - spider.centre_x_mm) <= CENTRE_TOLERANCE_MM
        and abs(body.centre_y_mm - spider.centre_y_mm) <= CENTRE_TOLERANCE_MM
    )


def with_vanes(body: PlacedObstruction, spider: PlacedObstruction) -> PlacedObstruction:
    """``body`` with the vanes of ``spider``."""
    return replace(
        body,
        vane_count=spider.vane_count,
        vane_width_mm=spider.vane_width_mm,
        vane_angle_deg=spider.vane_angle_deg,
    )


def _imported_as(obstruction: PlacedObstruction) -> str:
    """What became of a file's obscuration or spider, as the end of a note."""
    vanes = "vane" if obstruction.vane_count == 1 else "vanes"
    spider = f"{obstruction.vane_count} spider {vanes} of {obstruction.vane_width_mm:g} mm"
    if obstruction.vane_angle_deg:
        spider += f", the first at {obstruction.vane_angle_deg:g} degrees"
    if not obstruction.has_body:
        return f"has a spider: it was imported as an obstruction of {spider} and no body"
    if obstruction.has_vanes:
        return (
            f"has an obscuration and a spider: they were imported as one obstruction with {spider}"
        )
    return "has an obscuration: it was imported as an obstruction with no spider vanes"
