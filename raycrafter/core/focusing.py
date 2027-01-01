"""Where the image plane belongs: autofocus, "Lock focus" and what a collimated output does.

The image plane is moved only to somewhere that means something (#57):

1. **A real focus.** Behind the last element, the selected field's rays come together: where
   their RMS radius is smallest, it is less than FOCUS_SHRINK of what it is as they leave
   that element. The image plane goes there or, with the criterion FOCUS_ON_WAVEFRONT, to
   where the RMS wavefront error is smallest (``PupilWave.best_focus_offset_mm``, over the
   pupil points the window's RMS wavefront uses: the quadrature of an uncut smooth pupil, #275). With
   spherical aberration the two differ: the smallest spot is nearer the marginal focus. They
   are Zemax's Quick Focus on "Spot Size Radial" (from the centroid) and "Wavefront Error",
   but for the selected field alone; Zemax averages over every field and wavelength.
2. **A collimated output** (below 1 mrad RMS, as in ``collimation``) with no real focus: what
   is done depends on how many angles the beams come in at:

   - **One angle** (e.g. a laser beam expander): no plane behind the lenses is special, so
     the image plane goes just behind the last element. With every beam also on the axis and
     collimated, autofocus and "Collimate" put the source plane on the first lens too, which
     changes none of those beams (not if the source gap is locked).
   - **Two or more angles** (e.g. a scanned beam in a 4f system), and object points: the image
     of the source plane, where the beams cross: the back focal plane of the tube lens when
     the source plane is at the front focal plane of the scan lens.
   - **Scanning mirrors part way along the path** (#375, #388) that turn through two or more
     angles: the image of the first scanner on the path (``scanner_image_z``), where its scan's beams
     cross whatever angle they come in at, e.g. the back aperture behind a scan lens and tube
     lens. The source plane is never moved then: on the first lens it could be behind the
     scanner.
3. **Otherwise there is nowhere to put it** and it stays where it is. This is so for light that
   diverges, and for a collimated output whose source plane has no real image. The refusal
   then says why where it can (``no_source_image_error``): a scanner or object plane off the
   first lens's front focal point, which ``focal_links.put_source_on_focus`` cures (#279).

With a cylindrical lens (#365) a line focus counts too: there the light narrows across the
line to less than FOCUS_SHRINK of what it is across the same direction as it leaves the last
element, though its RMS radius shrinks only to about 1/sqrt(2) (``_narrows_to_a_line``). The
place is still where the RMS radius is smallest.

A real focus counts only if it is near enough behind the last lens, collimated or not (#167):
within FURTHEST_FOCUS_MM (far enough for a narrow beam through the longest catalogue lens,
f = 2500 mm), or, further, only if the light converges to it as a real cone faster than
f/SLOWEST_FAR_FOCUS_F_NUMBER (``focus_is_near_enough``). The Hubble's focus (#422), 6.4 m behind
its secondary at f/24, passes; the almost parallel output of an eyepiece, or of a telescope a
little out of adjustment (f/800 and slower), does not and counts as collimated. The beam width is
that of the measured rays at the last lens (``beam_width_at_last_lens_mm``). Distances are from
the last lens, not the image plane, so that whether there is a focus does not depend on where
the image plane happens to be. Rays through focus and the focal shift use the same test, so
every analysis agrees on whether there is a focus; the wavefront search uses it too.

"Lock focus" moves only the image plane (``focus_z``), never the source plane.

It has no Qt code.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np

from raycrafter.core import analysis, focal_links, gaps, placement, scanners
from raycrafter.core.best_focus import best_offset_on_image
from raycrafter.core.collimation import (
    COLLIMATED_DIVERGENCE_URAD,
    MIN_FOCUS_RAYS,
    rms_divergence_urad,
)
from raycrafter.core.cut_pupil_quadrature import with_cut_quadrature
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.fields import has_one_beam_angle
from raycrafter.core.image_surface import on_shifted_image
from raycrafter.core.materials import AIR
from raycrafter.core.media import medium_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.plate_tilt import as_centred
from raycrafter.core.spots import SpotResult, rms_through_focus
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts
from raycrafter.core.windows import is_window

FOCUS_ON_SPOT = "spot"  # the smallest RMS spot
FOCUS_ON_WAVEFRONT = "wavefront"  # the smallest RMS wavefront error
FOCUS_CRITERIA = (FOCUS_ON_SPOT, FOCUS_ON_WAVEFRONT)

FOCUS_SHRINK = 0.5  # a focus narrows the light to less than this much of what leaves the lenses
# A focus further than this behind the last lens is none (#167), unless the light converges to it
# as a real cone at least as fast as f/SLOWEST_FAR_FOCUS_F_NUMBER (#422).
FURTHEST_FOCUS_MM = 3000.0
# Light with a focus further off than this is meant to be parallel (``comes_to_a_focus``).
FURTHEST_USEFUL_FOCUS_MM = 5000.0
SLOWEST_FAR_FOCUS_F_NUMBER = 100.0
WAVEFRONT_FOCUS_STEPS = 6  # most steps of the search for the smallest RMS wavefront error
WAVEFRONT_FOCUS_TOLERANCE_MM = 1e-5  # it stops when a step is shorter than this
# An image of the source plane, or a crossing of beams, further than this (mm) behind the last
# lens is none. (A focus of the light itself follows ``focus_is_near_enough`` instead.)
FURTHEST_IMAGE_MM = 10000.0
SAMPLE_FOCUS_STEPS = 12  # most steps of ``focus_by_moving_sample``
SAMPLE_FOCUS_TOLERANCE_MM = 1e-5
PLATE_SHIFT = 0.3  # 0.25 for water, 0.34 for glass
# Where to look for it first: so much nearer the lens than expected
SAMPLE_STARTS_MM = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0)
NO_SAMPLE_FOCUS = "No position of the cover glass brings the image plane into focus"
SAMPLE_TOO_THICK = (
    "The focus is too near the lens for this glass and the gap behind it, so nothing was moved"
)
TOO_LITTLE_LIGHT = "Too little light gets through to find a focus"


def focus_z(state: OpticalState, criterion: str = FOCUS_ON_SPOT) -> float:
    """The z (mm) the image plane should go to for the selected field (see the module docstring).

    ``criterion`` (one of FOCUS_CRITERIA) says what is best at a real focus. If no light reaches
    the image plane, that is where it already is.

    Raises
    ------
    ValueError
        If there is nowhere for it to go, saying why, or there is no such criterion.
    """
    if criterion not in FOCUS_CRITERIA:
        raise ValueError(f"Focus on one of {', '.join(FOCUS_CRITERIA)}, not {criterion!r}")
    spot = analysis.trace_spot(state)
    if not spot.has_light:
        return state.image_z
    if spot.measuring_ray_count < MIN_FOCUS_RAYS:
        raise ValueError(f"{TOO_LITTLE_LIGHT}, so the image plane was left where it is")
    best_z = real_focus_z(state, spot)
    if best_z is not None:
        if criterion == FOCUS_ON_WAVEFRONT:
            best_z = _wavefront_focus_z(state, best_z, beam_width_at_last_lens_mm(state, spot))
        if not may_hold_image(state, best_z):  # a focus in front of a fold mirror behind the lens
            raise ValueError(
                "The light comes to a focus in front of a fold mirror, where the image plane "
                "cannot go, so it was left where it is"
            )
        return best_z

    if not is_collimated(spot):
        raise ValueError(
            "The light comes to no focus behind the last lens, so the image plane was left "
            "where it is"
        )
    image_z = collimated_image_z(state)
    if image_z is None:
        raise no_source_image_error(state)
    return image_z


class SourceOffFocusError(ValueError):
    """Autofocus refused because the source plane, or the scanner in front of the lenses, is off
    the first lens's front focal point (or a scanner off a scan lens's scan plane): the front end
    may offer ``focal_links.put_source_on_focus``."""


def no_source_image_error(state: OpticalState) -> ValueError:
    """The refusal for a collimated output whose source plane, or first scanning mirror while
    scanners turn the beams, has no real image behind the lenses (the caller raises it).

    It is a ``SourceOffFocusError`` naming the cause when that plane (the scanner, if it
    stands in front of the lenses) is off the front
    focal point of the first lens or assembly and putting it on F would give a real image
    (for beams at two or more angles: where they cross; for object points: the image of the
    points), else a plain ``ValueError``: the plane being off F is then no explanation.
    """
    scans = _scans(state)
    plane_name = "first scanning mirror" if scans else "source plane"
    plain = ValueError(
        f"The output is collimated and the {plane_name} has no real image behind the "
        "lenses, so the image plane was left where it is"
    )
    link = focal_links.source_link(state)
    # A scanner between lenses is not explained by where the source plane is.
    if link is None or link.is_on or (scans and link.plane != focal_links.SCANNER):
        return plain
    source_z, elements = state.source_z - link.offset_mm, state.elements
    if scans:  # the image of the first mirror, moved with the scanner, from the lens on
        assert link.element_index is not None
        source_z = link.focus_z_mm + elements[link.element_index].z - link.plane_z_mm
        elements = elements[elements.index(state.focusing_elements[0]) :]
    on_focus = replace(state, imported_from=None, elements=elements, source_z=source_z)
    image_z = source_image_z(on_focus)
    if image_z is None:
        return plain
    if state.has_finite_object:
        head, they = "The object points have no real image behind the lenses", "they are imaged"
    else:
        scanned = "scanned " if scans else ""
        head, they = f"The {scanned}beams cross nowhere behind the lenses", "they cross"
    direction = "behind" if link.offset_mm > 0 else "in front of"
    if link.is_scan_plane:
        target, move = "the scan plane (the vendor's scan mirror position)", "Put it there"
    else:
        target, move = "the front focal point (F)", "Put it on F"
    return SourceOffFocusError(
        f"{head}: the {focal_links.source_noun(state)} is {abs(link.offset_mm):.1f} mm "
        f"{direction} {target} of {link.owner}. {move} "
        f"({link.focal_distance_mm:.1f} mm from the glass) and {they} at z = {image_z:.1f} mm."
    )


def _wavefront_focus_z(state: OpticalState, start_z: float, beam_width_mm: float) -> float:
    """The z (mm) of the selected field's smallest RMS wavefront error, searched from ``start_z``
    (the spot focus: a plane far from the focus, such as the image plane left where it was, gives
    a step that is no guide to the minimum for a high-NA lens, and six steps from there only
    drift on along the axis, #321). ``beam_width_mm`` is the beam's width at the last lens
    (``beam_width_at_last_lens_mm``): the minimum must be near enough by the rule of a spot focus.

    Raises
    ------
    ValueError
        If the wavefront cannot be found, or is best at no plane behind the last lens.
    """
    last_lens_z = state.last_back_z_ignoring_mirrors()
    best_z = start_z
    for _step in range(WAVEFRONT_FOCUS_STEPS):
        at_plane = replace(state, image_z=best_z)
        lights = [state.selected_field]
        waves = trace_wavefronts(at_plane, lights, SWEEP_PUPIL_SAMPLES, quadrature=True)
        (wave,) = with_cut_quadrature(at_plane, lights, waves)  # if a rim cuts the pupil (#298)
        if wave.unavailable_reason:
            raise ValueError(f"{wave.unavailable_reason}, so the image plane was left where it is")
        offset_mm = wave.best_focus_offset_mm()
        best_z += offset_mm
        # The offset is exact for plane waves; with the exit pupil's sphere (c.wavefront) the
        # sphere moves with the plane, so the step is repeated from the new plane.
        if not _is_behind_and_near(last_lens_z, best_z, beam_width_mm):  # or NaN
            break
        if abs(offset_mm) < WAVEFRONT_FOCUS_TOLERANCE_MM:
            break
    if not _is_behind_and_near(last_lens_z, best_z, beam_width_mm):  # also for NaN
        raise ValueError(
            "The wavefront error is smallest at no plane behind the last lens, so the image "
            "plane was left where it is"
        )
    return best_z


def may_hold_image(state: OpticalState, image_z: float) -> bool:
    """True if the image plane may be put at this z by name or by autofocus: anywhere behind the
    last element, as a focus may be nearer than the room that is kept while dragging
    (``behind_last_element_z``)."""
    return image_z > state.last_back_z()


def behind_last_element_z(state: OpticalState) -> float:
    """The nearest the image plane may be dragged behind the last element (mm)."""
    return state.last_back_z() + gaps.minimum_image_gap_mm(state)


def image_z_within_limits(
    state: OpticalState,
    wanted_z: float,
    highest_z: float = np.inf,
    lowest_z_when_empty: float = -np.inf,
) -> float:
    """Where the image plane goes when dragged towards ``wanted_z`` (mm): no nearer the last
    element than ``behind_last_element_z`` (on an empty bench, ``lowest_z_when_empty``), and
    no further than ``highest_z`` (e.g. the edge of the view). Where the two limits cross,
    the one behind the last element wins."""
    lowest_z = behind_last_element_z(state) if state.elements else lowest_z_when_empty
    return float(max(min(wanted_z, highest_z), lowest_z))


def set_image_z(state: OpticalState, image_z: float) -> None:
    """Put the image plane at ``image_z`` (mm), as a script or agent asks.

    Raises
    ------
    ValueError
        If the gap to the image plane is locked, ``image_z`` is not a finite number, or it is
        not behind the last element (``may_hold_image``).
    """
    placement.refuse_if_image_gap_locked(state, "move the image")
    if not np.isfinite(image_z):
        raise ValueError("image_z_mm must be a finite number")
    if not may_hold_image(state, image_z):
        raise ValueError(
            f"The image plane must be at z > {state.last_back_z():.2f} mm (behind the lenses)"
        )
    state.image_z = float(image_z)


def collimated_image_z(state: OpticalState) -> float | None:
    """Where the image plane goes for a collimated output: the first scanner's image while
    scanning mirrors turn the beams (``scanner_image_z``), just behind the last element for
    beams at one angle, else the image of the source plane (None if it has no real one)."""
    if _scans(state):
        return scanner_image_z(state)
    if has_one_beam_angle(state):
        return behind_last_element_z(state)
    return source_image_z(state)


def source_may_go_to_first_lens(state: OpticalState) -> bool:
    """True if putting the source plane on the first lens would change no beam: the source gap
    is unlocked, every field is a collimated beam along the axis, no mirror scans (the
    first lens may be behind it, #388) and nothing but apertures stands in front of the lens
    (#486)."""
    if state.source_gap_locked or state.has_finite_object or not state.focusing_elements:
        return False
    if scanners.has_scanners(state):  # the first lens may be behind a scanner
        return False
    if placement.first_path_element(state) is not state.focusing_elements[0]:
        return False  # a fold mirror stands in front of the first lens (#486)
    return all(
        light.angle_to_axis_deg == 0.0
        and light.offset_mm == 0.0
        and light.offset_x_mm == 0.0
        and light.vergence_dioptres == 0.0
        for light in state.fields
        if isinstance(light, BeamField)
    )


def put_planes_for_collimated_output(state: OpticalState, image_z: float) -> None:
    """Put the image plane at ``image_z`` (from ``collimated_image_z``) and, where that
    changes no beam, the source plane on the first lens."""
    state.image_z = image_z
    if source_may_go_to_first_lens(state):
        state.source_z = state.first_lens_z()


def autofocus(state: OpticalState, criterion: str = FOCUS_ON_SPOT) -> float:
    """Move the image plane to ``focus_z``, by the same criterion, and return that z.

    Where that is just behind the last element, for a collimated output, the source plane goes
    to the first lens too (``source_may_go_to_first_lens``).

    Raises
    ------
    ValueError
        As ``focus_z``; nothing is moved then.
    """
    image_z = focus_z(state, criterion)
    if has_one_beam_angle(state) and not _scans(state) and image_z == behind_last_element_z(state):
        put_planes_for_collimated_output(state, image_z)
    else:
        state.image_z = image_z
    return image_z


def sample_gap_index(state: OpticalState) -> int | None:
    """The element in front of the sample's gap: the last one, where only windows (a cover glass)
    stand behind it. None if there is no window there, the gap in front of it is locked, or a mirror
    sends the light back (the windows may then be those of the first pass, met again)."""
    if state.return_passes:
        return None
    behind = len(state.elements)
    while behind > 0 and is_window(state.elements[behind - 1]):
        behind -= 1
    if behind in (0, len(state.elements)):
        return None
    gap = gaps.air_gaps(state)[behind - 1]
    return None if gap.locked or gap.in_assembly else behind - 1


def focus_by_moving_sample(state: OpticalState, criterion: str = FOCUS_ON_SPOT) -> float:
    """Focus as at a microscope: move the cover glass and the image plane behind it together, the
    distance between them kept, until the image plane is in focus. Returns its z (mm).

    For a design whose gap to the image plane is locked and that has a cover glass
    (``sample_gap_index``). Nothing moves if no light gets through the lenses.

    Raises
    ------
    ValueError
        As ``focus_z``, or if the glass would meet the lens. Nothing is moved then.
    """
    index = sample_gap_index(state)
    if index is None:
        raise ValueError("There is no cover glass to move behind the last lens")
    trial = copy.deepcopy(replace(state, imported_from=None))  # the record is large
    near_mm = _gap_near_focus_mm(trial, index, criterion)
    if near_mm is None:
        return state.image_z

    def width_mm() -> float:
        return gaps.air_gaps(trial)[index].width_mm

    def move_to(gap_mm: float) -> None:
        if gap_mm < gaps.minimum_gap_mm(trial, index):
            raise ValueError(SAMPLE_TOO_THICK)
        gaps.set_gap(trial, index, gap_mm)

    def error_mm() -> float:
        return focus_z(trial, criterion) - trial.image_z

    shortest_mm = gaps.minimum_gap_mm(trial, index)
    for closer_mm in SAMPLE_STARTS_MM:  # the focus may be in the glass, where none is found
        gaps.set_gap(trial, index, max(near_mm - closer_mm, shortest_mm))
        try:
            error = error_mm()
            break
        except ValueError as problem:
            refusal = problem
    else:
        raise refusal
    # Moving the glass moves the focus too where there is water behind it, by up to half as much at
    # a high NA: so by secants, which allow for that from the second step on.
    step_mm = error
    for _step in range(SAMPLE_FOCUS_STEPS):
        if abs(error) < SAMPLE_FOCUS_TOLERANCE_MM:
            break
        before_mm, before = width_mm(), error
        move_to(before_mm + step_mm)
        error = error_mm()
        if error == before:
            raise ValueError(NO_SAMPLE_FOCUS)
        step_mm = -error * (width_mm() - before_mm) / (error - before)
    else:
        raise ValueError(NO_SAMPLE_FOCUS)
    gaps.set_gap(state, index, width_mm())
    return state.image_z


def _gap_near_focus_mm(state: OpticalState, lens_index: int, criterion: str) -> float | None:
    """About the gap in front of the cover glass that focuses on the image plane, wherever the glass
    is now: from far off the light is so spread out, or so far past its focus, that none is found
    through the glass. None if no light gets through the lenses.

    The focus is found with the glass and water taken away. They put it further off by their
    thickness times ``1 - 1 / n``, near enough ``PLATE_SHIFT`` of it.

    Raises
    ------
    ValueError
        As ``focus_z``, or if the light leaves the lenses parallel, at one angle.
    """
    bare = copy.deepcopy(replace(state, imported_from=None))
    bare.elements = bare.elements[: lens_index + 1]
    bare.elements[-1].medium_after = AIR
    bare.image_gap_locked = False
    bare.image_z = max(bare.image_z, behind_last_element_z(bare))
    spot = analysis.trace_spot(bare)
    if not spot.has_light:
        return None
    if is_collimated(spot) and has_one_beam_angle(bare) and not _scans(bare):
        raise ValueError(
            "The light leaves the lenses parallel: there is no focus to move the glass to"
        )
    sample_mm = state.image_z - state.elements[lens_index + 1].z
    focus_mm = focus_z(bare, criterion) - state.elements[lens_index].back_z
    return focus_mm + (PLATE_SHIFT - 1.0) * sample_mm


def _scans(state: OpticalState) -> bool:
    """True if scanning mirrors turn the beams through two or more angles."""
    return len({light.scan_angles_deg for light in state.fields}) > 1 and scanners.has_scanners(
        state
    )


def scanner_image_z(state: OpticalState) -> float | None:
    """Where the elements behind the first scanning mirror image it (z in mm, paraxial): where
    the beams it scans cross, whatever angle they meet it at. None as ``source_image_z``.

    It is ``source_image_z`` of the bench from the scanner on, with the source plane on the
    scanner's centre. A pivot behind the face also shifts the beams a little as they turn;
    that is left out, as in every paraxial trace (the scanners at rest).
    """
    mirror = scanners.scanning_mirrors(state)[0]
    behind = state.elements[state.elements.index(mirror) :]
    return source_image_z(replace(state, elements=behind, source_z=mirror.z, imported_from=None))


def source_image_z(state: OpticalState) -> float | None:
    """Where the lenses image the source plane (z in mm, paraxial), or with a tissue phantom its
    emitter, inside the tissue.

    None if that image is not a real one behind the last element (virtual, at infinity, or
    further than FURTHEST_IMAGE_MM behind the last element).
    """
    if not state.focusing_elements:
        return None
    optic = build_optic(as_centred(state))
    last_surface = optic.surfaces.num_surfaces - 2  # the one before the image surface
    matrix = optic.paraxial.ray_transfer_matrix(1, last_surface, state.selected_field.wavelength_um)
    (a, b), (c, d) = np.asarray(matrix, dtype=float)

    # A ray leaving the axis at the source plane with unit slope, as it leaves the last
    # surface; it crosses the axis again at the image of the source plane.
    distance_mm = state.first_surface_z() - state.source_z
    light = state.selected_field
    if isinstance(light, ObjectPoint) and light.in_tissue is not None:
        index_above = medium_index(state.medium_at_source(), light.wavelength_nm)
        distance_mm += light.in_tissue.apparent_depth_mm(index_above)
    height = a * distance_mm + b
    slope = c * distance_mm + d
    if slope == 0.0:
        return None
    last_surface_z = next(each.back_z for each in reversed(state.elements) if each.surface_count)
    image_z = float(last_surface_z - height / slope)
    if not behind_last_element_z(state) <= image_z <= last_surface_z + FURTHEST_IMAGE_MM:
        return None
    return image_z


def focus_is_near_enough(distance_mm: float, beam_width_mm: float) -> bool:
    """True if a focus ``distance_mm`` behind the last lens counts (#167, #422): it is within
    FURTHEST_FOCUS_MM, or the beam, ``beam_width_mm`` wide at the last lens, converges to it
    faster than f/SLOWEST_FAR_FOCUS_F_NUMBER (width / distance at least 1 / that).

    A far focus is then a real cone (the Hubble's, f/24), while the almost parallel output of an
    eyepiece or a telescope a little out of adjustment, whose "focus" metres away is only the
    rays' slight spread, is not. False for NaN.
    """
    if not distance_mm > 0.0:
        return False
    return distance_mm <= FURTHEST_FOCUS_MM or (
        beam_width_mm * SLOWEST_FAR_FOCUS_F_NUMBER >= distance_mm
    )


def _is_behind_and_near(last_lens_z: float, focus_z: float, beam_width_mm: float) -> bool:
    """True if ``focus_z`` is behind the last lens (``last_lens_z``) and near enough by
    ``focus_is_near_enough``."""
    return focus_is_near_enough(focus_z - last_lens_z, beam_width_mm)


def beam_width_at_last_lens_mm(state: OpticalState, spot: SpotResult) -> float:
    """The full width (mm) of a spot's measured rays where they leave the last lens: twice the
    largest distance of a ray from the light's centroid there. The rays are straight behind the
    last lens, so it follows from the spot's rays with nothing traced. NaN with none."""
    if spot.measuring_ray_count < 1:
        return float("nan")
    offset_mm = state.last_back_z_ignoring_mirrors() - state.image_z
    xs, ys, _rate_x, _rate_y = on_shifted_image(
        spot.image_shape,
        spot.position_x,
        spot.position_y,
        spot.slope_x,
        spot.slope_y,
        offset_mm,
    )
    share = spot.weight / spot.weight.sum()
    return float(2.0 * np.hypot(xs - xs @ share, ys - ys @ share).max())


def real_focus_z(state: OpticalState, spot: SpotResult) -> float | None:
    """The z (mm) of a real focus of a spot's light, or None if it comes to none (see the
    module docstring). The spot must have been traced to the current image plane.

    The rays are straight lines in air, so where their RMS radius is smallest follows from
    their positions and slopes (``best_focus.best_offset_on_image``) with nothing traced again.
    """
    if spot.measuring_ray_count < MIN_FOCUS_RAYS:
        return None
    offset_mm = best_offset_on_image(
        spot.image_shape,
        spot.position_x,
        spot.position_y,
        spot.slope_x,
        spot.slope_y,
        spot.weight,
    )
    best_z = state.image_z + offset_mm
    # The light is straight behind the last lens, so a focus there counts, even in front of a fold
    # mirror (``focus_z`` then cannot put the image plane there).
    last_lens_z = state.last_back_z_ignoring_mirrors()
    if not last_lens_z < best_z:  # also False for NaN
        return None
    if best_z - last_lens_z > FURTHEST_FOCUS_MM and not focus_is_near_enough(
        best_z - last_lens_z, beam_width_at_last_lens_mm(state, spot)
    ):
        return None
    # The light is straight behind the last lens: a mirror after it does not change the test.
    offsets = [last_lens_z - state.image_z, best_z - state.image_z]
    at_lens, at_best = rms_through_focus(spot, offsets)
    if at_best < FOCUS_SHRINK * at_lens:
        return best_z
    if has_cylinders(state) and _narrows_to_a_line(spot, offsets):
        return best_z
    return None


def comes_to_a_focus(state: OpticalState) -> bool:
    """True if the light of the selected field comes to a real focus behind the last lens, no further
    off than ``FURTHEST_USEFUL_FOCUS_MM``; False for light that leaves parallel, for which
    ``focus_z`` gives a plane too."""
    best_z = real_focus_z(state, analysis.trace_spot(state))
    if best_z is None:
        return False
    return best_z - state.last_back_z_ignoring_mirrors() <= FURTHEST_USEFUL_FOCUS_MM


def _narrows_to_a_line(spot: SpotResult, offsets: list[float]) -> bool:
    """True if the light at the second offset (mm from the image plane) is narrower, across
    the direction in which it is narrowest there, than FOCUS_SHRINK of its width across the
    same direction at the first offset: a line focus of a cylindrical lens (#365).

    The widths are RMS about the centroid, from the 2 x 2 covariance of the ray positions."""
    xs, ys, _rate_x, _rate_y = on_shifted_image(
        spot.image_shape,
        spot.position_x[None, :],
        spot.position_y[None, :],
        spot.slope_x[None, :],
        spot.slope_y[None, :],
        np.asarray(offsets, dtype=float)[:, None],
    )
    share = spot.weight / spot.weight.sum()
    covariances = []
    for row in range(len(offsets)):
        across = np.vstack([xs[row] - xs[row] @ share, ys[row] - ys[row] @ share])
        covariances.append((across * share) @ across.T)
    at_lens, at_line = covariances
    if not (np.all(np.isfinite(at_lens)) and np.all(np.isfinite(at_line))):
        return False
    variances, directions = np.linalg.eigh(at_line)  # ascending: the narrowest first
    narrowest = directions[:, 0]
    width_at_lens_sq = float(narrowest @ at_lens @ narrowest)
    return bool(variances[0] < FOCUS_SHRINK**2 * width_at_lens_sq)


def is_collimated(spot: SpotResult) -> bool:
    """True if a spot's rays leave the lenses collimated.

    The same measure as ``collimation.compute_collimation`` takes, from rays already traced
    (they are straight behind the last lens), so that "Lock focus" costs no second trace.
    False with fewer than MIN_FOCUS_RAYS rays, as one ray spreads by no angle at all.
    """
    if spot.measuring_ray_count < MIN_FOCUS_RAYS:
        return False
    directions = np.column_stack([spot.slope_x, spot.slope_y, np.ones_like(spot.slope_x)])
    return rms_divergence_urad(directions, spot.weight) < COLLIMATED_DIVERGENCE_URAD
