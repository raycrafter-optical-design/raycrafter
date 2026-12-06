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
from dataclasses import dataclass

import numpy as np

from raycrafter.core.analysis import SpotResult, airy_radius
from raycrafter.core.plot_geometry import f_number_text, focal_length_text
from raycrafter.core.wavefront import DIFFRACTION_LIMIT_STREHL

# Thresholds, each "within" (the first) and "near" (the second); beyond the second is "beyond".
SPOT_VS_AIRY = (
    1.0,
    3.0,
)  # RMS radius over the Airy radius: the spot is no bigger than the diffraction blur
FOCUS_VS_DEPTH = (
    1.0,
    3.0,
)  # the best focus's distance from the image plane over the depth of focus
LIGHT_THROUGH = (
    0.99,
    0.9,
)  # the share of the light launched that reaches the image, at the worst angle
TRANSMISSION = (0.9, 0.7)  # through the lenses along the central ray (glass and coatings)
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

    ``spot`` is the plane's the report's chips follow (the evaluation plane while it is
    separate, saying so in ``plane_note``). ``has_image`` is False for a collimated output,
    which has no focus to judge.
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
    ideal_only: bool = False  # every lens an ideal thin lens: no aberrations, glass or coatings


def grade(value: float, limits: tuple[float, float], higher_is_better: bool) -> str:
    """WITHIN, NEAR or BEYOND for ``value`` against (within, near) limits."""
    within, near = limits
    if higher_is_better:
        return WITHIN if value >= within else NEAR if value >= near else BEYOND
    return WITHIN if value <= within else NEAR if value <= near else BEYOND


def worst_strehl(sweep) -> tuple[float, float] | None:
    """(the lowest Strehl ratio of the sweep, its field angle in degrees); NaN, which stands for
    too much aberration to compute it, counts as lowest. None if there is no sweep."""
    if sweep.unavailable_reason or not np.asarray(sweep.strehl).size:
        return None
    strehl = np.where(np.isnan(sweep.strehl), -1.0, sweep.strehl)
    row, column = np.unravel_index(np.argmin(strehl), strehl.shape)
    value = float(sweep.strehl[row, column])
    return value, float(sweep.angles_deg[column])


def strehl_indicator(sweep) -> Indicator:
    worst = worst_strehl(sweep)
    if worst is None:
        reason = sweep.unavailable_reason or "there is no field to sweep"
        return Indicator(
            "Wavefront", UNASSESSED, f"Strehl ratio not assessed: {reason}.", "wavefront_vs_field"
        )
    value, angle = worst
    limit = STREHL[0]
    if math.isnan(value):
        return Indicator(
            "Wavefront",
            BEYOND,
            f"Strehl ratio cannot be computed at {angle:g}°: the wavefront error is too large "
            f"(the usual diffraction-limit is {limit:g}).",
            "wavefront_vs_field",
        )
    side = "at or above" if value >= limit else "below"
    return Indicator(
        "Wavefront",
        grade(value, STREHL, True),
        f"Worst Strehl ratio {value:.2f} (at {angle:g}°), {side} the {limit:g} usually called "
        f"diffraction-limited; near down to {STREHL[1]:g}.",
        "wavefront_vs_field",
    )


def spot_indicator(spot: SpotResult, plane_note: str, has_image: bool) -> Indicator:
    airy_mm = airy_radius(spot)
    if not has_image or airy_mm is None:
        return Indicator(
            "Spot size",
            UNASSESSED,
            "Spot size against the Airy radius: the output is parallel, so there is no spot to compare.",
            "spot",
        )
    if not spot.has_light:
        return Indicator("Spot size", BEYOND, "No ray reaches the plane" + plane_note + ".", "spot")
    rms_um, airy_um = spot.rms_radius * 1000.0, airy_mm * 1000.0
    ratio = rms_um / airy_um
    within, near = SPOT_VS_AIRY
    return Indicator(
        "Spot size",
        grade(ratio, SPOT_VS_AIRY, False),
        f"RMS radius {rms_um:.3g} µm{plane_note} is {ratio:.2g} × the Airy radius ({airy_um:.3g} µm); "
        f"within up to {within:g} ×, near up to {near:g} ×.",
        "spot",
    )


def focus_indicator(through_focus, spot: SpotResult, has_image: bool) -> Indicator:
    depth_mm = spot.depth_of_focus_mm
    if not has_image or through_focus.unavailable_reason or not math.isfinite(depth_mm):
        return Indicator(
            "Focus",
            UNASSESSED,
            "Focus against the depth of focus: not assessed, there is no focus to find.",
            "through_focus",
        )
    offset_mm = abs(float(through_focus.best_offset))
    ratio = offset_mm / depth_mm if depth_mm > 0.0 else math.inf
    within, near = FOCUS_VS_DEPTH
    return Indicator(
        "Focus",
        grade(ratio, FOCUS_VS_DEPTH, False),
        f"Best focus is {offset_mm:.3g} mm from the image plane, {ratio:.2g} × the depth of focus "
        f"({depth_mm:.3g} mm, n'λ/NA²); within up to {within:g} ×, near up to {near:g} ×.",
        "through_focus",
    )


def vignetting_indicator(vignetting) -> Indicator:
    if vignetting.unavailable_reason or not np.asarray(vignetting.transmitted).size:
        return Indicator(
            "Light through",
            UNASSESSED,
            "Light reaching the image: not assessed, there is no field to sweep.",
            "vignetting",
        )
    index = int(np.nanargmin(vignetting.transmitted))
    share = float(vignetting.transmitted[index])
    angle = float(vignetting.angles_deg[index])
    within, near = LIGHT_THROUGH
    return Indicator(
        "Light through",
        grade(share, LIGHT_THROUGH, True),
        f"At worst {share:.1%} of the light reaches the image (at {angle:g}°); within at "
        f"{within:.0%} or more, near at {near:.0%} or more.",
        "vignetting",
    )


def stop_indicator(facts: HeaderFacts) -> Indicator:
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


def transmission_indicator(transmission) -> Indicator:
    total = float(transmission.total)
    if transmission.unavailable_reason or math.isnan(total):
        return Indicator(
            "Transmission",
            UNASSESSED,
            "Transmission: not assessed"
            + (
                f", {transmission.unavailable_reason.rstrip('.')}."
                if transmission.unavailable_reason
                else "."
            ),
            "transmission",
        )
    within, near = TRANSMISSION
    return Indicator(
        "Transmission",
        grade(total, TRANSMISSION, True),
        f"{total:.1%} gets through the lenses at {transmission.wavelength_nm:g} nm (glass and "
        f"coatings, along the central ray); within at {within:.0%} or more, near at {near:.0%} or more.",
        "transmission",
    )


IDEAL_REASON = (
    "ideal thin lenses have no aberrations, glass or coatings, so there is nothing to compare"
)


def ideal(name: str, what: str, card_key: str) -> Indicator:
    return Indicator(name, UNASSESSED, f"{what} not assessed: {IDEAL_REASON}.", card_key)


def indicators(facts: HeaderFacts) -> list[Indicator]:
    """The indicators of the header, in order. Each says so where its question means nothing."""
    if facts.ideal_only:
        return [
            ideal("Spot size", "Spot size", "spot"),
            ideal("Focus", "Focus", "through_focus"),
            ideal("Wavefront", "Strehl ratio", "wavefront_vs_field"),
            vignetting_indicator(facts.vignetting),
            stop_indicator(facts),
            ideal("Transmission", "Transmission", "transmission"),
        ]
    return [
        spot_indicator(facts.spot, facts.plane_note, facts.has_image),
        focus_indicator(facts.through_focus, facts.spot, facts.has_image),
        strehl_indicator(facts.sweep),
        vignetting_indicator(facts.vignetting),
        stop_indicator(facts),
        transmission_indicator(facts.transmission),
    ]


def indicator_html(indicator: Indicator) -> str:
    """One indicator as a list item that links to the card with the numbers."""
    word = STATUS_WORDS[indicator.status]
    return (
        f'<li class="indicator" data-status="{indicator.status}">'
        f'<a href="#card-{indicator.card_key}"><span class="dot" aria-hidden="true"></span>'
        f'<span class="what"><b>{html.escape(indicator.name)}</b>'
        f'<span class="word">{word}</span></span>'
        f'<span class="why">{html.escape(indicator.sentence)}</span></a></li>'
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
    sizes = [footprint.field_of_view_x_mm, footprint.field_of_view_y_mm]
    if not np.isfinite(sizes).any():
        return value, "chief ray blocked"
    x, y = (f"{size:.3g}" if np.isfinite(size) else "blocked" for size in sizes)
    if x == y:
        return value, f"{x} mm image field"
    return value, f"x {x} × y {y} mm image field"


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
) -> list[str]:
    """The large numbers at the top: focal length, f-number, field of view, RMS radius (with its
    ratio to the Airy radius), worst Strehl ratio and transmission, those the design has.

    ``summary`` (first-order data) and ``f_number`` are None where the design has no focal
    length or f-number worth quoting (an afocal system); ``footprint`` is None for a design
    with every field on the axis.
    """
    tiles = []
    if summary is not None and math.isfinite(summary.effective_focal_length):
        back = focal_length_text(summary.back_focal_length)
        tiles.append(
            kpi_html(
                "Focal length",
                focal_length_text(summary.effective_focal_length),
                f"back focal length {back}",
            )
        )
    if f_number is not None:
        tiles.append(kpi_html("f-number", html.escape(f_number_text(f_number))))
    if footprint is not None:
        value, note = field_of_view_tile(footprint)
        tiles.append(kpi_html("Field of view", html.escape(value), note))
    if spot.has_light and not ideal_only:
        note = "at the evaluation plane" if plane_note else ""
        airy_mm = airy_radius(spot)
        if has_image and airy_mm is not None:
            ratio = f"{spot.rms_radius / airy_mm:.2g} × the Airy radius"
            note = f"{note}, {ratio}" if note else ratio
        tiles.append(kpi_html("RMS spot radius", f"{spot.rms_radius * 1000:.3g} µm", note))
    worst = worst_strehl(sweep)
    if worst is not None and not math.isnan(worst[0]) and not ideal_only:
        tiles.append(kpi_html("Worst Strehl ratio", f"{worst[0]:.2f}", f"at {worst[1]:g}°"))
    if (
        not ideal_only
        and not transmission.unavailable_reason
        and not math.isnan(float(transmission.total))
    ):
        tiles.append(
            kpi_html(
                "Transmission",
                f"{float(transmission.total):.1%}",
                f"at {transmission.wavelength_nm:g} nm",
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
) -> str:
    """The page's header: the title, the key numbers beside the indicators, then every other
    number of the design folded away under "Specification"."""
    items = "".join(indicator_html(each) for each in health)
    return f"""<header class="hero">
    <h1>{html.escape(title)}</h1>
    <p class="when">Generated {generated} by RayCrafter {html.escape(version)}
      <label class="tutorial-switch"><input type="checkbox" id="tutorial-switch"> Tutorial</label>
    </p>
    <div class="hero-grid">
      <div class="kpi-row">{"".join(kpis)}</div>
      <ul class="health" aria-label="Checks against stated thresholds">{items}</ul>
    </div>
    <details class="spec"><summary>Specification</summary><div class="chips">{chips}</div></details>
  </header>"""
