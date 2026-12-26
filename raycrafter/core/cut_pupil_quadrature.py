"""The RMS wavefront and Strehl ratio over a pupil cut by a rim, from points along spokes that end
at the edge of the light (#298, evaluation #275).

An uncut pupil's RMS wavefront is integrated over polar Gauss-Legendre points
(``pupil_quadrature``), to within 0.02 %. Where a rim cut any of the pupil the sweep over field
angle fell back to its grid of 33 rays across, about 1 % short, so a cut of vanishing width
moved the RMS by the whole error of the grid.

Here the points follow the light. Spokes run from the middle of the light (the box of
``pupil_fit.find_light_box``) to the edge of the pupil. Along each, rays find where the light
begins and ends, and Gauss-Legendre points are laid over every lit stretch, each standing for
its share of the area: r dr dtheta. A cut that shrinks to nothing leaves the uncut pupil's
integral, a round opening of any size is integrated as well as the whole pupil, and so is the
ring an obstruction leaves. Where two rims meet, the edge has a corner, and the error is of the
order of the square of the angle between spokes (0.05 % for a pupil cut to half).

The Strehl ratio of the sweep and of tolerancing is summed over the same points
(``PupilWave.strehl``): the grid of 33 across, each ray counted whole, was up to 0.008 off on the
evaluation's objectives, these within 0.0003.

Something narrower than a step along the spokes (a spider's vane) may be passed over: the rays
that hit it are left out, but its edges are not placed. A vane is then measured by how many spokes
fall on it, so with vanes there are more spokes, ``VANED_SPOKES``. That number has no factor in
common with 2, 3, 4 or 6 vanes, so that the spokes fall differently on each vane, and what one
gains another loses. On a 200 mm f/5 Newtonian with four 1 mm vanes, turned to six angles, the
Strehl ratio is then within 0.0006 of that of 4609 spokes. 144 spokes were up to 0.004 off, 288
up to 0.0018 and even 720 up to 0.0006.

It costs four small traces, about 13 ms a field, less than finding the light's box did (a
tolerance analysis, which moves the image plane of each build, finds the edge once for it). The rays on the
edge of the light and the triangles of ``rim_quadrature`` do the same for the PSF's and the
map's finer grid, at some ten times the cost.

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from optiland.optic import Optic

from raycrafter.core.aim_memory import ChiefMemory
from raycrafter.core.obstructions import has_spider_vanes
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.pupil_fit import get_through
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.state import AnyField, OpticalState
from raycrafter.core.wavefront import trace_pupil_points

CUT_SPOKES = 144  # equal steps of angle round the middle of the light
VANED_SPOKES = 433  # the same with spider vanes on the bench (see the module docstring)
CUT_RINGS = 12  # Gauss-Legendre points over each lit stretch of a spoke
SPOKE_STEPS = 32  # a spoke is first looked at in so many steps ...
EDGE_SECTIONS = 16  # ... and a step the light ends in is cut into so many parts, ...
EDGE_LOOKS = 2  # ... this many times over: an edge is placed to 1/16000 of the spoke

# Whether a ray launched at each pupil point (x, y) gets through.
IsLit = Callable[[np.ndarray, np.ndarray], np.ndarray]


def lit_nodes(
    is_lit: IsLit,
    centre: np.ndarray,
    half_width: np.ndarray,
    spokes: int = CUT_SPOKES,
    rings: int = CUT_RINGS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points over the lit part of the unit pupil (x, y) and the share of the whole pupil's area
    each stands for (they add up to the lit share).

    ``centre`` and ``half_width`` (x, y) are those of the box about the light: the spokes run from
    its centre to the edge of the pupil, spread evenly round the ellipse in the box, with ``rings``
    points over each lit stretch."""
    angle = (np.arange(spokes) + 0.5) * (2.0 * np.pi / spokes)
    along = np.column_stack([half_width[0] * np.cos(angle), half_width[1] * np.sin(angle)])
    # How many times ``along`` each spoke is, from the centre to the unit circle.
    square, middle = np.sum(along**2, axis=1), along @ centre
    length = (np.sqrt(middle**2 + square * (1.0 - centre @ centre)) - middle) / square

    def points(spoke: np.ndarray, fraction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The pupil x and y a fraction of the way out along spokes (by number)."""
        at = centre + (fraction * length[spoke])[:, None] * along[spoke]
        return at[:, 0], at[:, 1]

    steps = np.linspace(0.0, 1.0, SPOKE_STEPS + 1)
    every_spoke = np.repeat(np.arange(spokes), steps.size)
    lit = is_lit(*points(every_spoke, np.tile(steps, spokes))).reshape(spokes, steps.size)

    # The steps in which the light begins or ends, with nothing lit before the centre or beyond
    # the pupil: stretches that reach those begin at 0 and end at 1.
    padded = np.pad(lit, ((0, 0), (1, 1))).astype(int)
    change = np.diff(padded, axis=1)
    spoke, step = np.nonzero(change)
    begins = change[spoke, step] > 0
    low, high = steps[np.maximum(step - 1, 0)], steps[np.minimum(step, SPOKE_STEPS)]
    inside = np.nonzero(high > low)[0]
    parts = np.arange(1, EDGE_SECTIONS) / EDGE_SECTIONS
    for _look in range(EDGE_LOOKS if inside.size else 0):
        width = high[inside] - low[inside]
        at = low[inside][:, None] + width[:, None] * parts
        found = is_lit(*points(np.repeat(spoke[inside], parts.size), at.ravel())).reshape(at.shape)
        # The first part whose far end is on the other side of the edge.
        crossed = np.column_stack(
            [found == begins[inside][:, None], np.ones(inside.size, dtype=bool)]
        )
        part = np.argmax(crossed, axis=1)
        low[inside] += width * part / EDGE_SECTIONS
        high[inside] = low[inside] + width / EDGE_SECTIONS
    edge = 0.5 * (low + high)

    # Along a spoke the changes alternate, so the beginnings and ends pair up in order.
    start, end, spoke = edge[begins], edge[~begins], spoke[begins]
    nodes, weights = np.polynomial.legendre.leggauss(rings)
    out = start[:, None] + (end - start)[:, None] * 0.5 * (nodes + 1.0)
    x, y = points(np.repeat(spoke, rings), out.ravel())
    # The area r dr dtheta, in the ellipse's own units, times the area of its box's quarter.
    radial = out * (end - start)[:, None] * 0.5 * weights * length[spoke][:, None] ** 2
    share = radial.ravel() * (2.0 * np.pi / spokes) * float(np.prod(half_width)) / np.pi
    return x, y, share


def _nodes_of(
    state: OpticalState,
    optic: Optic,
    light: AnyField,
    wave: PupilWave,
    vaned_spokes: int,
    rings: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``lit_nodes`` of a field, from the middle of its wave's light box, or of the pupil where
    it has none."""
    box = wave.light_box
    centre, half_width = (np.zeros(2), np.ones(2)) if box is None else (box.centre, box.half_width)
    chief_memory = ChiefMemory()  # the field's chief ray, solved once for its traces

    def is_lit(pupil_x: np.ndarray, pupil_y: np.ndarray) -> np.ndarray:
        return get_through(state, optic, light, pupil_x, pupil_y, chief_memory)

    spokes = vaned_spokes if has_spider_vanes(state) else CUT_SPOKES
    return lit_nodes(is_lit, centre, half_width, spokes, rings)


def with_cut_quadrature(
    state: OpticalState,
    lights: list[AnyField],
    waves: list[PupilWave],
    earlier: list[PupilWave] | None = None,
    vaned_spokes: int = VANED_SPOKES,
    rings: int = CUT_RINGS,
) -> list[PupilWave]:
    """``waves`` (of ``lights``), each of a cut pupil whose wavefront has no jumps from ray to ray
    (``PupilWave.has_no_jumps``), with the same field traced at ``lit_nodes`` for its RMS
    wavefront and best focus (``PupilWave.nodes``): what ``wavefront.with_quadrature`` does for
    an uncut pupil, and is to be called first. The Strehl ratio is summed over them where it is asked
    for (``PupilWave.strehl(over_quadrature=True)``); the PSF and MTF stay on the grid.
    A wave that has its points or its edge rays (``wavefront.with_edge_rays``) already is left as
    it is. The waves are changed and returned.

    A cut that passes between the grid's rays but stops one of ``with_quadrature``'s leaves a wave
    with no ``light_box`` and no points (#530): its spokes run from the middle of the pupil.

    ``earlier``: the same fields' waves with the image plane elsewhere and nothing else changed,
    if the caller has them. The same light gets through, so their points are traced again and
    the edge of the light is not looked for (about 4 ms a field, not 10).

    ``vaned_spokes``: the spokes where there are spider vanes. Tolerancing takes ``CUT_SPOKES``
    there too: more would add some 45 ms a field to each of its many builds. ``rings``: the points
    over each lit stretch (more for ``two_photon``, whose sums go far from the focus); the
    ``earlier`` waves' are kept."""
    chosen = [
        number
        for number, wave in enumerate(waves)
        if not wave.unavailable_reason
        and wave.chief is not None
        and wave.quadrature is None
        and wave.rim is None
        and wave.has_no_jumps
    ]
    if not chosen:
        return waves
    optic = build_optic(state)
    for number in chosen:
        light, wave = lights[number], waves[number]
        points = None if earlier is None else earlier[number].quadrature
        if earlier is not None and points is not None:
            x, y, share = points.pupil_x, points.pupil_y, earlier[number].quadrature_share
            place = points.row  # among all the points laid out, some of which were stopped
        else:
            x, y, share = _nodes_of(state, optic, light, wave, vaned_spokes, rings)
            place = np.arange(x.size)
        if not x.size:
            continue
        (traced,) = trace_pupil_points(state, [light], x, y, chiefs=[wave.chief])
        if traced.unavailable_reason:
            continue
        wave.quadrature_share = share[traced.row]  # of the rays that arrived
        traced.row = traced.column = place[traced.row]
        wave.quadrature_per_stretch = rings
        wave.quadrature = traced.against_plane_wave() if wave.tilt_in_pupil else traced
    return waves
