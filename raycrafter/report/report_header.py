"""The top of the design report (stage 3 of the report redesign): the key numbers, and a short
list of indicators, each a plain statement of one number against a stated threshold.

The indicators inform; they do not advise. Each says what was measured, the number, and the
threshold it was compared with (and where that comes from), in its own sentence, so a reader can
disagree with the threshold. Where the question means nothing for the design (ideal lenses, a
collimated output, a black box) the indicator says so and is grey. Every number is a core result;
the only things added here are the thresholds, named below.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Collection
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core.availability import AFOCAL_PHANTOM
from raycrafter.core.cylinder_focus import SectionSummaries
from raycrafter.core.plot_geometry import (
    f_number_text,
    field_of_view_size_texts,
    field_of_view_sizes_mm,
    focal_length_text,
    magnification_text,
)
from raycrafter.core.spots import SpotResult, airy_ring_of
from raycrafter.core.state import PlacedLens
from raycrafter.core.strehl_bound import NOTHING_KNOWN, bound_text, rounded_up
from raycrafter.core.wavefront import DIFFRACTION_LIMIT_STREHL

# Thresholds, each "within" (the first) and "near" (the second); beyond the second is "beyond".
SPOT_VS_AIRY = (
    1.0,
    3.0,
)  # RMS radius over the Airy radius: the spot is no bigger than the diffraction blur
# The best focus's distance from the image plane over half the depth of focus, n' lambda /
# (2 NA^2): the defocus that adds a quarter wave at the rim of the pupil (Rayleigh), a Strehl
# ratio of 0.8 from defocus alone. (The whole depth, n' lambda / NA^2, spans both sides of focus.)
FOCUS_VS_DEPTH = (1.0, 3.0)
LIGHT_THROUGH = (
    0.99,
    0.9,
)  # the share of the light launched that reaches the image, at the worst angle
TRANSMISSION = (0.9, 0.7)  # through the lenses along the central ray (glass and coatings)
# The transmission indicator's and tile's name: it is the loss in the glass and at the surfaces
# along one ray, not the light that gets through rims and apertures (#301, "Light delivered").
TRANSMISSION_NAME = "Glass and coatings"
STREHL = (DIFFRACTION_LIMIT_STREHL, 0.5)  # 0.8 is the usual "diffraction-limited" (Marechal)

WITHIN, NEAR, BEYOND, UNASSESSED = "within", "near", "beyond", "unassessed"
STATUS_WORDS = {
    WITHIN: "Within",
    NEAR: "Near",
    BEYOND: "Beyond",
    UNASSESSED: "Not assessed",
}


@dataclass(frozen=True)
class Indicator:
    """One statement: what, its status against a threshold, the sentence, and the card that
    shows the numbers (its key, for the link)."""

    name: str
    status: str
    sentence: str
    card_key: str


@dataclass(frozen=True)
class HeaderFacts:
    """The core results the header is made of (the report has them already).

    ``spot`` is the selected field's (``field_name``) at the plane the report's chips follow:
    the evaluation plane while it is separate (#283), saying so in ``plane_note``; ``spots`` are
    every field's there, in order, named by ``field_names``: the spot indicator and the RMS tile
    judge the worst of them (``worst_spot``, Rob 261206), as the Strehl ratio does. The focus and
    Strehl ratio are the image plane's, as the cards they link to;
    ``image_spot`` is the image plane's spot (None: ``spot`` is). ``has_image`` is False for a
    collimated output, which has no focus to judge.
    """

    spot: SpotResult
    plane_note: str
    has_image: bool
    through_focus: object  # ThroughFocusResult
    sweep: object  # WavefrontVsFieldResult
    vignetting: object  # VignettingResult
    transmission: object  # TransmissionResult
    stop_warnings: list[str]
    has_stop: bool
    ideal_only: bool = False  # only ideal thin lenses focus the light: no aberrations
    without_glass: bool = False  # every lens an ideal thin lens: no glass or coatings
    objective_left_out: bool = False  # its losses are not in ``transmission`` (#429)
    field_name: str = ""
    field_angle_deg: float = math.inf  # the design's largest field angle: sweeps judged up to it
    image_spot: SpotResult | None = None
    spots: list[SpotResult] = field(default_factory=list)  # empty: only ``spot`` is judged
    field_names: list[str] = field(default_factory=list)
    light_guide: bool = False  # the light is a light guide's: nothing of one field is judged
    # The design has a tissue phantom: the fields' rays are only its ballistic light, which the
    # spot, focus, Strehl and light-through verdicts judge (#334)
    phantom: bool = False
    # An afocal design imaging a phantom: no spot, focus or Strehl ratio to judge (#335)
    afocal_phantom: bool = False
    # It brings the light of tissue or a guide onto a detector (``availability.collects_light``):
    # what does not apply is left out, not listed as not assessed (#611)
    collects: bool = False
    cylinders: bool = False  # a cylindrical lens: the Airy ring is an ellipse (#477)

    @property
    def image_plane_note(self) -> str:
        """ " (at the image plane)" where the header also has numbers of a separate evaluation
        plane, else ""."""
        return IMAGE_PLANE_NOTE if self.plane_note else ""


IMAGE_PLANE_NOTE = " (at the image plane)"


def airy_scale(spot: SpotResult, cylinders: bool) -> tuple[float | None, str]:
    """What a spot's RMS radius is judged against (mm; None for a parallel beam) and its name:
    the Airy radius, or with a cylindrical lens (``cylinders``) the mean radius of its elliptical
    Airy ring (``spots.AiryRing.mean_radius_mm``, #477). With Gaussian light it is
    the equivalent one (``beam_profile.airy_scale``, #139), and the name says so."""
    ring = airy_ring_of(spot, cylinders)
    equivalent = "equivalent " if spot.light_fill_factor is not None else ""
    if ring is None:
        return None, f"{equivalent}Airy radius"
    if cylinders:
        return ring.mean_radius_mm, f"{equivalent}Airy ring's mean radius"
    return ring.x_mm, f"{equivalent}Airy radius"


SMALLEST_UM = 0.01  # a spot radius below this is shown as "< 0.01 µm" (an ideal lens's 1e-12)


def angle_text(angle_deg: float) -> str:
    """A field angle to 3 significant figures, e.g. "8.8°"."""
    return f"{angle_deg:.3g}°"


def ratio_text(ratio: float) -> str:
    """A ratio to 2 significant figures, whole from 10 up ("740", not "7.4e+02"); "< 0.01"
    below that."""
    if ratio < 0.01:
        return "< 0.01"
    return f"{ratio:.2g}" if ratio < 10.0 else f"{ratio:.0f}"


def radius_text(radius_um: float) -> str:
    """A spot radius in µm to 3 significant figures, in mm from 1 mm up."""
    if radius_um < SMALLEST_UM:
        return f"< {SMALLEST_UM:g} µm"
    if radius_um >= 1000.0:
        return f"{radius_um / 1000.0:.3g} mm"
    return f"{radius_um:.3g} µm"


def reason_text(reason: str) -> str:
    """A core reason as the end of a sentence: ": needs the glass of every lens." ("." if none)."""
    reason = reason.strip().rstrip(".")
    return f": {reason[0].lower()}{reason[1:]}." if reason else "."


def grade(value: float, limits: tuple[float, float], higher_is_better: bool) -> str:
    """WITHIN, NEAR or BEYOND for ``value`` against (within, near) limits."""
    within, near = limits
    if higher_is_better:
        return WITHIN if value >= within else NEAR if value >= near else BEYOND
    return WITHIN if value <= within else NEAR if value <= near else BEYOND


def in_field(angles_deg, field_angle_deg: float) -> np.ndarray:
    """Which angles of a sweep the design's fields reach (0 to ``field_angle_deg``). A design
    with every field on the axis is swept to a default angle it does not use, so only the axis
    counts then."""
    return np.abs(np.asarray(angles_deg, dtype=float)) <= field_angle_deg + 1e-9


def worst_strehl(sweep, field_angle_deg: float = math.inf) -> tuple[float, float] | None:
    """(the lowest Strehl ratio of the sweep up to ``field_angle_deg``, its field angle in
    degrees); NaN, which stands for too much aberration to compute it (and no bound as low as
    ``strehl_bound.ABOUT_ZERO``, #551), counts as lowest: it may be lower than any computed one.
    Next comes 0, about 0 (only its bound known), below any computed one; ties go to the lowest
    bound. None if there is no sweep."""
    if sweep.unavailable_reason or not np.asarray(sweep.strehl).size:
        return None
    columns = np.flatnonzero(in_field(sweep.angles_deg, field_angle_deg))
    if not columns.size:
        return None
    swept = np.asarray(sweep.strehl)[:, columns]
    score = np.where(np.isnan(swept), -1.0, swept)
    bounds = np.full(swept.shape, np.inf)
    known = np.asarray(getattr(sweep, "strehl_bound", np.empty(0)))
    if known.shape == np.asarray(sweep.strehl).shape:
        bounds = np.nan_to_num(known[:, columns], nan=np.inf)
    order = np.lexsort((bounds.ravel(), score.ravel()))
    row, column = np.unravel_index(order[0], swept.shape)
    return float(swept[row, column]), float(sweep.angles_deg[columns[column]])


def worst_spot(spots: list[SpotResult], cylinders: bool = False) -> int:
    """The index of the field whose RMS spot radius is the largest against its Airy radius (a
    field with no light counts as the worst; where no field has an Airy radius, the first)."""

    def badness(spot: SpotResult) -> float:
        if not spot.has_light:
            return math.inf
        airy_mm, _name = airy_scale(spot, cylinders)
        return -1.0 if airy_mm is None else spot.rms_radius / airy_mm

    return int(np.argmax([badness(spot) for spot in spots]))


def worst_spot_label(names: list[str], index: int) -> str:
    """The field's name, with "the worst of N fields" where the design has several."""
    if len(names) < 2:
        return names[index] if names else ""
    return f"{names[index]}, the worst of {len(names)} fields"


def judged_spot(facts: HeaderFacts) -> tuple[SpotResult, str]:
    """The spot the header judges and the name it goes by: the worst field's."""
    if not facts.spots:
        return facts.spot, facts.field_name
    index = worst_spot(facts.spots, facts.cylinders)
    return facts.spots[index], worst_spot_label(facts.field_names, index)


def rms_wavefront_text(sweep, angle_deg: float) -> str:
    """The sweep's RMS wavefront error at ``angle_deg`` (the largest of its wavelengths) as
    " (RMS wavefront error 3.3 waves)"; empty if the sweep has no number there."""
    rms = getattr(sweep, "rms_waves", None)
    if rms is not None:
        column = int(np.argmin(np.abs(np.asarray(sweep.angles_deg, dtype=float) - angle_deg)))
        values = np.asarray(rms, dtype=float)[:, column]
        if np.isfinite(values).any():
            return f" (RMS wavefront error {np.nanmax(values):.1f} waves)"
    return ""


def bound_sentence_text(sweep, angle_deg: float) -> str:
    """ ", from the rays it is below 0.02" for the largest bound known at that angle (#551), or ""."""
    bounds = np.asarray(getattr(sweep, "strehl_bound", np.empty(0)), dtype=float)
    if bounds.shape != np.asarray(sweep.strehl).shape or not bounds.size:
        return ""
    column = int(np.argmin(np.abs(np.asarray(sweep.angles_deg, dtype=float) - angle_deg)))
    known = bounds[:, column][bounds[:, column] < NOTHING_KNOWN]
    if not known.size:
        return ""
    return f"; from the rays it is below {rounded_up(float(known.max())):g}"


def worst_strehl_text(value: float) -> str:
    """The worst Strehl ratio as the header gives it: 0 stands for one too aberrated to work out
    and known to be under ``strehl_bound.ABOUT_ZERO`` (#551)."""
    return bound_text(0.0) if value == 0.0 else f"{value:.2f}"


def strehl_indicator(sweep, plane_note: str = "", field_angle_deg: float = math.inf) -> Indicator:
    """The worst Strehl ratio over the field against the 0.8 of the diffraction limit."""
    worst = worst_strehl(sweep, field_angle_deg)
    if worst is None:
        reason = sweep.unavailable_reason or "there is no field to sweep"
        return Indicator(
            "Wavefront",
            UNASSESSED,
            "Strehl ratio not assessed" + reason_text(reason),
            "wavefront_vs_field",
        )
    value, angle = worst
    limit = STREHL[0]
    if math.isnan(value):
        return Indicator(
            "Wavefront",
            BEYOND,
            f"Strehl ratio{plane_note} cannot be computed at {angle_text(angle)}"
            f"{rms_wavefront_text(sweep, angle)}: the wavefront error is too large for a "
            f"diffraction calculation{bound_sentence_text(sweep, angle)} (the usual "
            f"diffraction-limit is {limit:g}).",
            "wavefront_vs_field",
        )
    side = "at or above" if value >= limit else "below"
    return Indicator(
        "Wavefront",
        grade(value, STREHL, True),
        f"Worst Strehl ratio{plane_note} {worst_strehl_text(value)} (at {angle_text(angle)}), "
        f"{side} the "
        f"{limit:g} usually called "
        f"diffraction-limited; near down to {STREHL[1]:g}.",
        "wavefront_vs_field",
    )


def spot_indicator(
    spot: SpotResult,
    plane_note: str,
    has_image: bool,
    field_name: str = "",
    cylinders: bool = False,
) -> Indicator:
    """A field's RMS spot radius against its Airy radius (the header gives the worst field's);
    with a cylindrical lens, against its Airy ring's mean radius (``airy_scale``)."""
    airy_mm, airy_name_text = airy_scale(spot, cylinders)
    if not has_image or airy_mm is None:
        why = "the output is parallel, so there is no spot"
        if has_image:
            why = "the light comes to a line, so there is no round spot"
        return Indicator(
            "Spot size", UNASSESSED, f"Spot size against the Airy radius: {why} to compare.", "spot"
        )
    if not spot.has_light:
        return Indicator("Spot size", BEYOND, "No ray reaches the plane" + plane_note + ".", "spot")
    rms_um, airy_um = spot.rms_radius * 1000.0, airy_mm * 1000.0
    ratio = rms_um / airy_um
    within, near = SPOT_VS_AIRY
    whose = f"{field_name}: RMS radius" if field_name else "RMS radius"
    return Indicator(
        "Spot size",
        grade(ratio, SPOT_VS_AIRY, False),
        f"{whose} {radius_text(rms_um)}{plane_note} is {ratio_text(ratio)} × the {airy_name_text} "
        f"({airy_um:.3g} µm); within up to {within:g} ×, near up to {near:g} ×.",
        "spot",
    )


def focus_indicator(through_focus, spot: SpotResult, has_image: bool) -> Indicator:
    """How far the best focus is from the image plane, against the depth of focus there
    (``spot`` is the image plane's): half of it, ±n'λ/(2 NA²), as the offset is to one side of
    focus (``FOCUS_VS_DEPTH``)."""
    half_depth_mm = 0.5 * spot.depth_of_focus_mm
    if not has_image or through_focus.unavailable_reason or not math.isfinite(half_depth_mm):
        return Indicator(
            "Focus",
            UNASSESSED,
            "Focus against the depth of focus: not assessed, there is no focus to find.",
            "through_focus",
        )
    offset_mm = abs(float(through_focus.best_offset))
    ratio = offset_mm / half_depth_mm if half_depth_mm > 0.0 else math.inf
    within, near = FOCUS_VS_DEPTH
    return Indicator(
        "Focus",
        grade(ratio, FOCUS_VS_DEPTH, False),
        f"Best focus is {offset_mm:.3f} mm from the image plane, {ratio_text(ratio)} × the depth "
        f"of focus (±{half_depth_mm:.3g} mm, n'λ/(2NA²), a quarter wave of defocus); within up "
        f"to {within:g} ×, near up to {near:g} ×.",
        "through_focus",
    )


def vignetting_indicator(vignetting, field_angle_deg: float = math.inf) -> Indicator:
    """The smallest share of the light that gets through, over the field."""
    transmitted = np.asarray(vignetting.transmitted, dtype=float)
    angles = np.asarray(vignetting.angles_deg, dtype=float)
    used = in_field(angles, field_angle_deg) & np.isfinite(transmitted)
    if vignetting.unavailable_reason or not used.any():
        return Indicator(
            "Light through",
            UNASSESSED,
            "Light reaching the image: not assessed, there is no field to sweep.",
            "vignetting",
        )
    index = int(np.flatnonzero(used)[np.argmin(transmitted[used])])
    share = float(transmitted[index])
    angle = float(angles[index])
    within, near = LIGHT_THROUGH
    rule = f"within at {within:.0%} or more, near at {near:.0%} or more."
    if f"{share:.1%}" == f"{1.0:.1%}":
        top = float(np.max(np.abs(angles[used])))
        where = f"at every angle up to {angle_text(top)}" if top > 0.0 else "on the axis"
        sentence = f"All the light reaches the image {where}; {rule}"
    else:
        sentence = (
            f"At worst {share:.1%} of the light reaches the image (at {angle_text(angle)}); {rule}"
        )
    return Indicator(
        "Light through",
        grade(share, LIGHT_THROUGH, True),
        sentence,
        "vignetting",
    )


def stop_indicator(facts: HeaderFacts) -> Indicator:
    """Whether a stop or aperture cuts off a beam it is set for (``plot_geometry.stop_warnings``)."""
    if facts.stop_warnings:
        more = len(facts.stop_warnings) - 1
        extra = f" (and {more} more)" if more else ""
        return Indicator("Stops", NEAR, facts.stop_warnings[0].rstrip(".") + extra + ".", "rays")
    if not facts.has_stop:
        return Indicator(
            "Stops", UNASSESSED, "No aperture stop is set, so no beam is cut to one.", "rays"
        )
    return Indicator(
        "Stops", WITHIN, "No stop or aperture cuts off the beams it is set for.", "rays"
    )


def transmission_indicator(transmission, objective_left_out: bool = False) -> Indicator:
    """The share of the light the glass and coatings pass along the central ray (not what rims
    and apertures stop: that is the light delivered, ``collection_report``). With
    ``objective_left_out`` the losses given are without the objective's (#429)."""
    total = float(transmission.glass_and_coatings)  # polarisation has figures of its own (#592)
    if transmission.unavailable_reason or math.isnan(total):
        return Indicator(
            TRANSMISSION_NAME,
            UNASSESSED,
            "Glass and coating transmission not assessed"
            + reason_text(transmission.unavailable_reason),
            "transmission",
        )
    within, near = TRANSMISSION
    left_out = ", nor the objective" if objective_left_out else ""
    return Indicator(
        TRANSMISSION_NAME,
        grade(total, TRANSMISSION, True),
        f"{total:.1%} of the light along the central ray gets past the reflections and "
        f"absorption of the lenses at {transmission.wavelength_nm:g} nm (rims and apertures "
        f"not counted{left_out}); within at {within:.0%} or more, near at {near:.0%} or more.",
        "transmission",
    )


def is_plain_ideal_lens(element) -> bool:
    """True for an ideal thin lens with no aberrations of its own, a datasheet objective apart."""
    return (
        isinstance(element, PlacedLens)
        and element.is_paraxial
        and element.aberrations is None
        and not element.is_objective
    )


def lenses_without_glass(state) -> bool:
    """True if every lens of the design is a plain ideal one: none has glass or coatings, so the
    transmission has nothing to judge, whatever mirrors there are (their losses are not in it)."""
    return bool(state.lenses) and all(is_plain_ideal_lens(lens) for lens in state.lenses)


def ideal_lenses_only(state) -> bool:
    """True if everything that focuses the light is an ideal thin lens: it has no aberrations,
    so the spot, focus and Strehl ratio have nothing to judge. A
    curved mirror is traced as it is, aberrations and all, so one is enough to judge. A
    paraxial lens with aberrations (#323) has a spot and a Strehl ratio worth judging, and so
    has a datasheet objective (#355), whose wavefront is a perfect objective's."""
    return bool(state.focusing_elements) and all(
        is_plain_ideal_lens(element) for element in state.focusing_elements
    )


AFOCAL_PHANTOM_REASON = AFOCAL_PHANTOM  # the grey indicators' reason (``core.availability``)
BALLISTIC_SENTENCE = " This is of the ballistic light."
NOT_OF_COLLECTED_LIGHT = ("Spot size", "Focus", "Wavefront", "Light through")
BALLISTIC_JUDGED = ("Spot size", "Focus", "Wavefront")
PHANTOM_LIGHT_THROUGH = (
    "Light through not assessed on the ballistic rays: with a tissue phantom the share of the "
    "collected light reaching the detector is the Light delivered tile."
)


def of_the_ballistic_light(indicator: Indicator) -> Indicator:
    """The indicator with its sentence saying it judges the ballistic light only (a tissue
    phantom's scattered light is not in the fields' rays); a grey one is left as it is."""
    if indicator.status == UNASSESSED or indicator.name not in BALLISTIC_JUDGED:
        return indicator
    return replace(indicator, sentence=indicator.sentence + BALLISTIC_SENTENCE)


IDEAL_REASON = (
    "ideal thin lenses have no aberrations, glass or coatings, so there is nothing to compare"
)


def ideal(name: str, what: str, card_key: str) -> Indicator:
    """A grey indicator for a design of ideal thin lenses only."""
    return Indicator(name, UNASSESSED, f"{what} not assessed: {IDEAL_REASON}.", card_key)


# The transmission's grey indicator where every lens is ideal but a mirror focuses light too.
NO_GLASS = Indicator(
    TRANSMISSION_NAME,
    UNASSESSED,
    "Glass and coating transmission not assessed: the lenses are ideal, with no glass or "
    "coatings, and what the mirrors lose is not counted.",
    "transmission",
)


def for_light_guide(name: str, what: str, card_key: str) -> Indicator:
    """A grey indicator for a question of one field, which a light guide is not (#331)."""
    return Indicator(
        name, UNASSESSED, f"{what} not assessed: it does not apply to a light guide.", card_key
    )


def indicators(facts: HeaderFacts) -> list[Indicator]:
    """The indicators of the header, in order. Each says so where its question means nothing.
    With a phantom the verdicts on the fields' rays say they are of the ballistic light."""
    judged = _indicators(facts)
    if facts.collects:
        return [
            each
            for each in judged
            if each.name not in NOT_OF_COLLECTED_LIGHT and each.status != UNASSESSED
        ]
    if not facts.phantom:
        return judged
    # The fields' rays say nothing of the scattered light's losses, so the ballistic verdict
    # would contradict the phantom's light delivered (all through, against e.g. 53 %)
    return [
        Indicator(each.name, UNASSESSED, PHANTOM_LIGHT_THROUGH, "phantom")
        if each.name == "Light through"
        else of_the_ballistic_light(each)
        for each in judged
    ]


def _indicators(facts: HeaderFacts) -> list[Indicator]:
    if facts.afocal_phantom:
        reason = f"not assessed: {AFOCAL_PHANTOM_REASON}."
        return [
            Indicator("Spot size", UNASSESSED, f"Spot size {reason}", "spot"),
            Indicator("Focus", UNASSESSED, f"Focus {reason}", "through_focus"),
            Indicator("Wavefront", UNASSESSED, f"Strehl ratio {reason}", "wavefront_vs_field"),
            vignetting_indicator(facts.vignetting, facts.field_angle_deg),
            stop_indicator(facts),
            transmission_indicator(facts.transmission, facts.objective_left_out),
        ]
    if facts.ideal_only:
        return [
            ideal("Spot size", "Spot size", "spot"),
            ideal("Focus", "Focus", "through_focus"),
            ideal("Wavefront", "Strehl ratio", "wavefront_vs_field"),
            vignetting_indicator(facts.vignetting, facts.field_angle_deg),
            stop_indicator(facts),
            ideal(TRANSMISSION_NAME, "Glass and coating transmission", "transmission"),
        ]
    if facts.light_guide:  # each of these judges one field (#331)
        return [
            for_light_guide("Spot size", "Spot size against the Airy radius", "spot"),
            for_light_guide("Focus", "Focus", "through_focus"),
            for_light_guide("Wavefront", "Strehl ratio", "wavefront_vs_field"),
            for_light_guide("Light through", "Light reaching the image", "vignetting"),
            stop_indicator(facts),
            transmission_indicator(facts.transmission, facts.objective_left_out),
        ]
    image_spot = facts.spot if facts.image_spot is None else facts.image_spot
    judged, judged_name = judged_spot(facts)
    spot = spot_indicator(
        judged,
        facts.plane_note,
        facts.has_image,
        judged_name,
        facts.cylinders,
    )
    if facts.plane_note:  # the evaluation plane's spot card (``html_report.EVALUATION_PREFIX``)
        spot = replace(spot, card_key="ep-spot")
    return [
        spot,
        focus_indicator(facts.through_focus, image_spot, facts.has_image),
        strehl_indicator(facts.sweep, facts.image_plane_note, facts.field_angle_deg),
        vignetting_indicator(facts.vignetting, facts.field_angle_deg),
        stop_indicator(facts),
        NO_GLASS
        if facts.without_glass
        else transmission_indicator(facts.transmission, facts.objective_left_out),
    ]


def indicator_html(indicator: Indicator, linked: bool = True) -> str:
    """One indicator as a list item that links to the card with the numbers; not a link if
    ``linked`` is False (the page has no such card: an analysis that does not apply)."""
    word = STATUS_WORDS[indicator.status]
    opening, closing = f'<a href="#card-{indicator.card_key}">', "</a>"
    if not linked:
        opening, closing = '<div class="plain">', "</div>"
    return (
        f'<li class="indicator" data-status="{indicator.status}">'
        f'{opening}<span class="dot" aria-hidden="true"></span>'
        f'<span class="what"><b>{html.escape(indicator.name)}</b>'
        f'<span class="word">{word}</span></span>'
        f'<span class="why">{html.escape(indicator.sentence)}</span>{closing}</li>'
    )


def kpi_html(label: str, value: str, note: str = "") -> str:
    """One large number with its name, and a small note under it (optional)."""
    note_html = f'<span class="n">{html.escape(note)}</span>' if note else ""
    size = " long" if len(re.sub(r"<[^>]+>", "", value)) > 14 else ""
    return (
        f'<div class="kpi"><span class="l">{html.escape(label)}</span>'
        f'<span class="v{size}">{value}</span>{note_html}</div>'
    )


def field_of_view_tile(footprint) -> tuple[str, str]:
    """The field of view as (the big value, the line under it): the half angle of the scan, and
    the size of the image field, one number if x and y are equal (3 significant figures)."""
    value = f"±{footprint.max_angle_deg:.3g}°"
    sizes = field_of_view_sizes_mm(footprint)
    if not np.isfinite(sizes).any():
        return value, "chief ray blocked"
    x, y = field_of_view_size_texts(footprint)
    if x == y:
        return value, f"{x} mm image field"
    return value, f"x {x} × y {y} mm image field"


def focal_length_chips(
    summary, sections: SectionSummaries | None, has_image: bool
) -> list[tuple[str, str]]:
    """The focal length chips, as (label, value): "EFL" and "BFL" of the design, shown if it
    has an image or a finite focal length (``has_image``: an image or a finite object).

    With a cylindrical lens (#365, ``sections``) they are those of both sections, labelled
    "(y section)" and "(x section)", with each section's magnification and f-number where it
    has one."""
    if sections is not None:
        chips = []
        for name, values, f_number in (
            ("y", sections.y, sections.y_f_number),
            ("x", sections.x, sections.x_f_number),
        ):
            chips += [
                (f"EFL ({name} section)", focal_length_text(values.effective_focal_length)),
                (f"BFL ({name} section)", focal_length_text(values.back_focal_length)),
            ]
            if values.magnification is not None and math.isfinite(values.magnification):
                magnification = magnification_text(values.magnification)
                chips.append((f"Magnification ({name} section)", magnification))
            if f_number is not None:
                chips.append((f"f-number ({name} section)", f_number_text(f_number)))
        return chips
    if summary is None or not (has_image or math.isfinite(summary.effective_focal_length)):
        return []
    return [
        ("EFL", focal_length_text(summary.effective_focal_length)),
        ("BFL", focal_length_text(summary.back_focal_length)),
    ]


def key_numbers(
    spot: SpotResult,
    plane_note: str,
    has_image: bool,
    summary,
    f_number,
    footprint,
    sweep,
    transmission,
    ideal_only: bool = False,
    field_name: str = "",
    field_angle_deg: float = math.inf,
    delivered: tuple[str, str] | None = None,
    on_target: tuple[str, str, str] | None = None,
    core_rms_um: float | None = None,
    ballistic: bool = False,
    afocal_phantom: bool = False,
    section_note: str = "",
    cylinders: bool = False,
    objective_left_out: bool = False,
    collects: bool = False,
    without_glass: bool = False,
) -> list[str]:
    """The large numbers at the top: focal length, f-number, field of view, RMS radius (with its
    ratio to the Airy radius), worst Strehl ratio, the light delivered (``delivered``: its
    value and note, ``collection_report.collection_tile``, None for none) and the glass and
    coating transmission (without the objective's losses if ``objective_left_out``), those the
    design has.

    ``summary`` (first-order data) and ``f_number`` are None where the design has no focal
    length or f-number worth quoting (an afocal system); ``footprint`` is None for a design
    with every field on the axis. A collimated output (``has_image`` False) has no spot to
    quote: its RMS radius is the beam's size (it stays among the chips). A light guide's RMS
    radius is that of the image of its core (``core_rms_um``; None for no guide), with no
    Strehl ratio, which is of one field (#331). ``ballistic``: the design has a tissue phantom,
    whose scattered light the fields' rays do not carry, so the spot and Strehl tiles say they
    are of the ballistic light (#334). ``afocal_phantom``: no spot or Strehl tile (#335).
    ``section_note``: said of the focal length and f-number when they are of one section only
    (a design with a cylindrical lens, #365), e.g. "of the y-z section". ``cylinders``: the
    spot is judged against its Airy ring's mean radius (``airy_scale``, #477). ``collects``: a design
    to collect light (``availability.collects_light``) has the light first, and no numbers of an image.
    ``without_glass``: no transmission tile, as no lens has glass (``lenses_without_glass``).
    """
    tiles = []
    if collects:
        summary = f_number = footprint = None
        afocal_phantom = True
        if delivered is not None:
            tiles.append(kpi_html("Light delivered", html.escape(delivered[0]), delivered[1]))
            delivered = None
    of_ballistic = ["of the ballistic light"] if ballistic else []
    if summary is not None and math.isfinite(summary.effective_focal_length):
        back = focal_length_text(summary.back_focal_length)
        section = f", {section_note}" if section_note else ""
        tiles.append(
            kpi_html(
                "Focal length",
                focal_length_text(summary.effective_focal_length),
                f"back focal length {back}{section}",
            )
        )
    if f_number is not None:
        tiles.append(kpi_html("f-number", html.escape(f_number_text(f_number)), section_note))
    if footprint is not None:
        value, note = field_of_view_tile(footprint)
        tiles.append(kpi_html("Field of view", html.escape(value), note))
    if core_rms_um is not None:  # a light guide: its points are no fields of their own (#331)
        if math.isfinite(core_rms_um):
            tiles.append(kpi_html("RMS spot radius", radius_text(core_rms_um), "image of the core"))
    elif spot.has_light and has_image and not ideal_only and not afocal_phantom:
        notes = ([field_name] if field_name else []) + of_ballistic
        if plane_note:
            notes.append("at the evaluation plane")
        airy_mm, airy_name_text = airy_scale(spot, cylinders)
        if airy_mm is not None:
            notes.append(f"{ratio_text(spot.rms_radius / airy_mm)} × the {airy_name_text}")
        tiles.append(
            kpi_html("RMS spot radius", radius_text(spot.rms_radius * 1000), ", ".join(notes))
        )
    worst = None if core_rms_um is not None else worst_strehl(sweep, field_angle_deg)
    if worst is not None and not math.isnan(worst[0]) and not ideal_only and not afocal_phantom:
        where = "at the image plane, " if plane_note else ""
        note = f"{where}at {angle_text(worst[1])}" + "".join(f", {each}" for each in of_ballistic)
        tiles.append(kpi_html("Worst Strehl ratio", html.escape(worst_strehl_text(worst[0])), note))
    if delivered is not None:
        tiles.append(kpi_html("Light delivered", html.escape(delivered[0]), delivered[1]))
    if on_target is not None:
        title, value, note = on_target
        tiles.append(kpi_html(title, html.escape(value), note))
    if (
        not (ideal_only or without_glass)
        and not transmission.unavailable_reason
        and not math.isnan(float(transmission.glass_and_coatings))
    ):
        tiles.append(
            kpi_html(
                TRANSMISSION_NAME,
                f"{float(transmission.glass_and_coatings):.1%}",
                f"central ray, at {transmission.wavelength_nm:g} nm"
                + (", objective not counted" if objective_left_out else ""),
            )
        )
    return tiles


def header_html(
    title: str,
    generated: str,
    version: str,
    kpis: list[str],
    health: list[Indicator],
    chips: str,
    card_ids: Collection[str] | None = None,
) -> str:
    """The page's header: the title, the key numbers beside the indicators, then every other
    number of the design folded away under "Specification". ``card_ids`` are the ids of the
    page's cards (``report_sections.card_ids``): an indicator links to its card only if it is
    one of them (None: every indicator links)."""
    items = "".join(
        indicator_html(each, card_ids is None or f"card-{each.card_key}" in card_ids)
        for each in health
    )
    return f"""<header class="hero">
    <h1>{html.escape(title)}</h1>
    <p class="when">Generated {generated} by RayCrafter {html.escape(version)}
    </p>
    <div class="hero-grid">
      <div class="kpi-row">{"".join(kpis)}</div>
      <ul class="health" aria-label="Checks against stated thresholds">{items}</ul>
    </div>
    <details class="spec"><summary>Specification</summary><div class="chips">{chips}</div></details>
  </header>"""
