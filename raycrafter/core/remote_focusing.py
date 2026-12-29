"""Remote focusing microscopes as live instruments (#605): the focus in the sample moves with a small
mirror far away from it.

``remote_focus_bench`` builds the microscope. Here are the two kinds made with it, and what is said
of them:

- ``KIND``, "Remote focusing": one of four systems to choose from, the two published by Rupprecht et
  al. (2016), theirs with the microscope's own objective in front of the mirror, and a pair of the
  same objective matched to each other. The mirror's position, the beam and the scan are inputs.
- ``PLAY_KIND``, "Remote focusing: try it yourself": the lens in front of the mirror, the
  magnification, what the mirror sits in and the errors of placement are inputs too, and the relay's
  lenses are perfect ones, so that what is seen comes from the inputs alone.

The list that the Instruments menu shows is ``KIND.presets``. The image plane stands on the focus,
and follows it as the mirror moves.

**What the paper gives.** Focal lengths, free apertures and distances, not the parts: its lenses are
here catalogue ones of the same focal length and size. Its objective is a Zeiss 20x/1.0 that no
design is published of; here it is an Olympus 20x/1.0 from a patent, of f 9 mm where the paper's
formulas have 10 mm. The formulas leave out the index of the water, by which the focus moves
further: ``n f^2`` is 108 mm^2 here and their ``f^2`` is 100 mm^2, so the two agree to 8 %. The paper
gives neither the wavelength nor the profile of its beam, only that it was about 20 mm wide at the
objective. A diffraction-limited beam that wide makes a two-photon spot 1.6 um long, not the 2.6 um
that they measured at rest. So the beam here is the one that does make 2.6 um: 9.6 mm (1/e^2) at
920 nm. The 30 mm lens is one that leaves the spot at rest as it is without it, as they found; the
25 mm wide achromat of that focal length does not (3.3 um, configuration 2).

**The numbers** are of the light on the axis, for a Gaussian beam whose width is its 1/e^2 diameter
(``axial_focus``): one design takes about 30 ms, and is kept (``measure``).

This module has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import lru_cache

from raycrafter.core import (
    axial_focus,
    polarisation,
    remote_focus_bench,
    scanners,
    transmission,
)
from raycrafter.core.instrument_kinds import (
    InputSpec,
    InstrumentCurve,
    InstrumentExplorer,
    InstrumentKind,
    InstrumentLight,
    InstrumentPreset,
    InstrumentResult,
    InstrumentVerdict,
    Publication,
)
from raycrafter.core.materials import AIR
from raycrafter.core.opening_view import OpeningView
from raycrafter.core.remote_focus_bench import (
    OBJECTIVE,
    WATER,
    WAVELENGTH_NM,
    LensChoice,
    RemoteFocusSystem,
)
from raycrafter.core.state import (
    AnyElement,
    BeamField,
    BeamProfile,
    InstrumentInput,
    OpticalState,
    ReturnPass,
    ScanPattern,
)

Inputs = Mapping[str, InstrumentInput]

BEAM_DIAMETER_MM = 9.6  # at the objective, 1/e^2: see above
SOURCE_GAP_MM = 20.0  # the source plane is then an image of the scanners (a telescope between)
FULL_SHARPNESS = 0.8  # the Strehl ratio down to which a focus counts as sharp (Marechal)
RULE_TOLERANCE = 0.02
CURVE_LIMIT_UM = 400.0
CURVE_STEP_UM = 16.0
SLIDER_LIMIT_UM = 400.0

SCAN_LENS = LensChoice("AC300-050-B", 50.0)
TUBE_LENS = LensChoice("AC508-200-B", 200.0)
ACHROMAT_30 = LensChoice("AC127-030-B", 30.0)
TELESCOPE_2X = (LensChoice("AC508-075-B", 75.0), LensChoice("AC508-150-B", 150.0))
# In a matched pair the light at the scanners is far from parallel as the mirror moves. One achromat
# of f 75 mm or 50 mm then spoils it; two of twice that, face to face, do not.
TELESCOPE_4X = (
    LensChoice("AC508-150-B", 75.0, as_pair=True),
    LensChoice("AC508-300-B", 300.0),
)
SCAN_LENS_PAIR = LensChoice("AC508-100-B", 50.0, as_pair=True)

RUPPRECHT_1 = "rupprecht_1"
RUPPRECHT_2 = "rupprecht_2"
SAME_OBJECTIVE = "same_objective"
MATCHED_PAIR = "matched_pair"

SYSTEMS: dict[str, RemoteFocusSystem] = {
    RUPPRECHT_1: RemoteFocusSystem(
        ACHROMAT_30, None, SCAN_LENS, TUBE_LENS, remote_to_scanners_mm=75.0
    ),
    RUPPRECHT_2: RemoteFocusSystem(ACHROMAT_30, TELESCOPE_2X, SCAN_LENS, TUBE_LENS),
    SAME_OBJECTIVE: RemoteFocusSystem(
        OBJECTIVE, TELESCOPE_2X, SCAN_LENS, TUBE_LENS, mirror_medium=WATER
    ),
    MATCHED_PAIR: RemoteFocusSystem(
        OBJECTIVE, TELESCOPE_4X, SCAN_LENS_PAIR, TUBE_LENS, mirror_medium=WATER
    ),
}
SYSTEM_TITLES = {
    RUPPRECHT_1: "Rupprecht 2016, no telescope",
    RUPPRECHT_2: "Rupprecht 2016, 2x telescope",
    SAME_OBJECTIVE: "Same objective twice, not matched",
    MATCHED_PAIR: "Matched pair of objectives",
}

SAME_LENS, PERFECT_LENS, ACHROMAT = "objective", "perfect", "achromat_30"

RUPPRECHT = Publication(
    introduction=(),
    authors="P.\u00a0Rupprecht, A.\u00a0Prendergast, C.\u00a0Wyart and R.\u00a0W.\u00a0Friedrich",
    paper_title=(
        "Remote z-scanning with a macroscopic voice coil motor for fast 3D multiphoton laser "
        "scanning microscopy"
    ),
    journal="Biomed. Opt. Express 7, 1656 (2016)",
    url="https://doi.org/10.1364/BOE.7.001656",
)
BOTCHERBY = Publication(
    introduction=(),
    authors="E.\u00a0J.\u00a0Botcherby, R.\u00a0Juškaitis, M.\u00a0J.\u00a0Booth and T.\u00a0Wilson",
    paper_title="Aberration-free optical refocusing in high numerical aperture microscopy",
    journal="Opt. Lett. 32, 2007 (2007)",
    url="https://doi.org/10.1364/OL.32.002007",
)


def _checked(publication: Publication, page: str, text: str) -> Publication:
    """``publication`` with the page that compares the system with Zemax, and what was compared."""
    return replace(
        publication, validation=f"from_raycrafter/remote_focusing_{page}", validation_text=text
    )


def _checked_itself(publication: Publication, page: str, mirror_moved: str) -> Publication:
    return _checked(
        publication,
        page,
        "This system, traced in Zemax and in RayCrafter at nine scan positions, with the mirror at "
        f"rest and {mirror_moved} mm nearer.",
    )


# ------------------------------------------------------------------------ from the inputs


def chosen_system(inputs: Inputs) -> RemoteFocusSystem:
    """The system of an instrument of the first kind."""
    return SYSTEMS[str(inputs["system"])]


def system_to_play_with(inputs: Inputs) -> RemoteFocusSystem:
    """The system that the inputs of the second kind describe."""
    choice = str(inputs["remote_lens"])
    remote = {
        SAME_LENS: OBJECTIVE,
        PERFECT_LENS: LensChoice("", float(inputs["remote_focal_length_mm"])),
        ACHROMAT: ACHROMAT_30,
    }[choice]
    # The lens near the remote lens sets the magnification; the others stay as they are.
    near_remote_mm = 75.0 * 4.0 / float(inputs["magnification"])
    return RemoteFocusSystem(
        remote,
        (LensChoice("", 75.0), LensChoice("", near_remote_mm)),
        LensChoice("", 50.0),
        LensChoice("", 200.0),
        mirror_medium=str(inputs["mirror_medium"]),
        telescope_error_mm=float(inputs["telescope_error_mm"]),
        remote_lens_error_mm=float(inputs["remote_lens_error_mm"]),
    )


def system_of(inputs: Inputs) -> RemoteFocusSystem:
    """The system of either kind's inputs."""
    return chosen_system(inputs) if "system" in inputs else system_to_play_with(inputs)


def _entering_beam_mm(system: RemoteFocusSystem, beam_mm: float) -> float:
    """The width of the beam in front of the cube that is ``beam_mm`` wide at the objective."""
    return beam_mm / system.scan_magnification


def bench(system: RemoteFocusSystem, mirror_mm: float, beam_mm: float) -> OpticalState:
    """The system on a bench of its own, its scanners at rest, with the light it is made for; the
    image plane is where the focus is with the mirror at rest."""
    elements, focus_behind_mm = remote_focus_bench.build(system, mirror_mm)
    elements[-1].medium_after = system.sample_medium
    diameter_mm = _entering_beam_mm(system, beam_mm)
    state = OpticalState(
        fields=[
            BeamField(
                diameter_mm=diameter_mm,
                wavelength_nm=WAVELENGTH_NM,
                scan_angles_deg=(0.0, 0.0),
            )
        ],
        elements=elements,
        source_z=-SOURCE_GAP_MM,
        image_z=elements[-1].back_z + focus_behind_mm,
        beam_profile=BeamProfile.GAUSSIAN,
    )
    mirror = elements[system.mirror_position]
    state.return_passes = [ReturnPass(mirror.element_id, system.mirror_position)]
    polarisation.set_source(state, "linear", 90.0)
    return state


@lru_cache(maxsize=512)
def measure(
    system: RemoteFocusSystem, mirror_mm: float, beam_mm: float
) -> tuple[axial_focus.AxialFocus, float]:
    """The focus on the axis, and how far behind the objective it is (mm).

    Raises
    ------
    ValueError
        If the system cannot be built so, or the light comes to no focus behind the objective.
    """
    state = bench(system, mirror_mm, beam_mm)
    focus = axial_focus.axial_focus(state)
    behind_mm = focus.z_mm - state.elements[-1].back_z
    if behind_mm <= 0.0:
        raise ValueError("The focus is inside the objective")
    return focus, behind_mm


@lru_cache(maxsize=64)
def light_through(system: RemoteFocusSystem, beam_mm: float) -> float:
    """The share of the light that the cube, the plate, the coatings and the glass let through, but
    for the outermost 1% of the beam, which no analysis launches (``scanners.launched_power_share``).
    """
    state = bench(system, 0.0, beam_mm)
    launched = scanners.launched_power_share(state, state.fields[0]) or 1.0
    return launched * float(transmission.compute_transmission(state).total)


def focus_shift_um(system: RemoteFocusSystem, mirror_mm: float, beam_mm: float) -> float:
    """How far the focus is from where it is with the mirror at rest (um, + deeper)."""
    at_rest_mm = measure(system, 0.0, beam_mm)[1]
    return 1000.0 * (measure(system, mirror_mm, beam_mm)[1] - at_rest_mm)


def _place(inputs: Inputs) -> tuple[RemoteFocusSystem, float, float]:
    """What ``measure`` needs."""
    return system_of(inputs), float(inputs["mirror_mm"]), float(inputs["beam_mm"])


def build(inputs: Inputs) -> list[AnyElement]:
    """The microscope's elements, those the light meets again on its way back included."""
    system, mirror_mm, beam_mm = _place(inputs)
    measure(system, mirror_mm, beam_mm)  # it is refused here if it has no focus
    return remote_focus_bench.build(system, mirror_mm, float(inputs.get("scan_um", 0.0)))[0]


def focus_behind_mm(inputs: Inputs) -> float:
    """How far behind the objective the focus is, wherever the mirror is."""
    return measure(*_place(inputs))[1]


# --------------------------------------------------------------------------- what is shown


def _signed(value: float, decimals: int) -> str:
    """A number with its sign, and none for zero: +28, −3, 0."""
    rounded = round(value, decimals)
    if rounded == 0.0:
        return f"{0.0:.{decimals}f}"
    return f"{rounded:+.{decimals}f}".replace("-", "\u2212")


def results(inputs: Inputs) -> list[InstrumentResult]:
    """What the light does in the sample.

    Raises
    ------
    ValueError
        If the inputs make no working instrument.
    """
    system, mirror_mm, beam_mm = _place(inputs)
    focus, _behind_mm = measure(system, mirror_mm, beam_mm)
    shift_um = focus_shift_um(system, mirror_mm, beam_mm)
    light = focus.fraction_through * light_through(system, beam_mm)
    length_um = focus.two_photon_length_um
    spot = "no sharp focus" if math.isnan(length_um) else f"{length_um:.1f} \u00b5m"

    def result(name: str, label: str, value: float, unit: str, shown: str) -> InstrumentResult:
        return InstrumentResult(name, label, value, unit, f"{label} = {shown}")

    return [
        result(
            "focus_shift_um", "Focus shift", shift_um, "\u00b5m", f"{_signed(shift_um, 0)} \u00b5m"
        ),
        result("strehl", "Strehl ratio", focus.strehl, "", f"{focus.strehl:.2f}"),
        result("two_photon_length_um", "Two-photon length", length_um, "\u00b5m", spot),
        result("numerical_aperture", "NA (1/e²)", focus.numerical_aperture, "", _na_text(focus)),
        result("light", "Light left", light, "", f"{100.0 * light:.0f}%"),
        result("rule_ratio", "Rule", system.rule_ratio, "", f"{system.rule_ratio:.2f}"),
    ]


def _na_text(focus: axial_focus.AxialFocus) -> str:
    return f"{focus.numerical_aperture:.2f}"


def verdict(inputs: Inputs) -> InstrumentVerdict:
    """Whether the rule of ``remote_focus_bench`` is met, and which way it is off."""
    system, _mirror_mm, beam_mm = _place(inputs)
    ratio = system.rule_ratio
    remote_mm = system.mirror_index * system.remote_lens.focal_length_mm
    left = f"M\u00b7n\u00b7f at the mirror is {system.magnification * remote_mm:.1f} mm"
    right = f"n\u00b7f at the sample ({system.objective_length_mm:.1f} mm)"
    if abs(ratio - 1.0) <= RULE_TOLERANCE:
        text = (
            f"The rule is met: {left}, as {right}. The light meets the mirror at the angles it has "
            "in the sample."
        )
    else:
        cure = system.magnification / ratio
        focal_mm = system.remote_lens.focal_length_mm / ratio
        if ratio >= 1.95:
            size = f"{ratio:.1f} times {right}"
        else:
            way = "more" if ratio > 1.0 else "less"
            size = f"{100.0 * abs(ratio - 1.0):.0f}% {way} than {right}"
        text = (
            f"The rule is not met: {left}, {size}. Magnification {cure:.2f} or a remote lens of "
            f"f {focal_mm:.1f} mm would meet it."
        )
    if measure(system, 0.0, beam_mm)[0].strehl < 0.5:
        text += " Not sharp even with the mirror at rest."
    return InstrumentVerdict(text, abs(ratio - 1.0) <= RULE_TOLERANCE)


# ------------------------------------------------------------------------------- the curve


def curve(inputs: Inputs, should_stop: Callable[[], bool]) -> InstrumentCurve | None:
    """The Strehl ratio against the focus shift, as the mirror moves."""
    system, _mirror_mm, beam_mm = _place(inputs)
    points = []
    steps = round(CURVE_LIMIT_UM / CURVE_STEP_UM)
    for step in range(-steps, steps + 1):
        if should_stop():
            return None
        mirror_mm = remote_focus_bench.mirror_for_shift_mm(system, 1e-3 * step * CURVE_STEP_UM)
        try:
            focus = measure(system, mirror_mm, beam_mm)[0]
            points.append((focus_shift_um(system, mirror_mm, beam_mm), focus.strehl))
        except ValueError:
            continue  # the mirror cannot go there
    if not points:
        raise ValueError("The light comes to no focus")
    points.sort()
    marked = sharp_range_um(points)
    return InstrumentCurve(
        x=tuple(x for x, _y in points),
        y=tuple(y for _x, y in points),
        threshold=FULL_SHARPNESS,
        marked=marked,
        text=_range_text(marked, points),
    )


def sharp_range_um(points: list[tuple[float, float]]) -> tuple[float, float] | None:
    """The longest stretch of focus shifts with a Strehl ratio of ``FULL_SHARPNESS`` or more, its
    ends between the points found by a straight line; None if there is none."""
    stretches: list[tuple[float, float]] = []
    start = None
    for number, (x, y) in enumerate(points):
        if y >= FULL_SHARPNESS and start is None:
            start = x if number == 0 else _crossing(points[number - 1], (x, y))
        if y < FULL_SHARPNESS and start is not None:
            stretches.append((start, _crossing(points[number - 1], (x, y))))
            start = None
    if start is not None:
        stretches.append((start, points[-1][0]))
    return max(stretches, key=lambda each: each[1] - each[0]) if stretches else None


def _crossing(before: tuple[float, float], after: tuple[float, float]) -> float:
    """Where the line between two points is at ``FULL_SHARPNESS``."""
    share = (FULL_SHARPNESS - before[1]) / (after[1] - before[1])
    return before[0] + share * (after[0] - before[0])


def _range_text(marked: tuple[float, float] | None, points: list[tuple[float, float]]) -> str:
    """The sharp range in words; "at least" if it goes on past the end of the curve."""
    if marked is None:
        return f"Strehl ratio below {FULL_SHARPNESS:g} at every focus shift"
    low, high = marked
    open_ended = low == points[0][0] or high == points[-1][0]
    at_least = "at least " if open_ended else ""
    return (
        f"Strehl ratio \u2265 {FULL_SHARPNESS:g} over {at_least}{high - low:.0f} \u00b5m "
        f"({_signed(low, 0)} to {_signed(high, 0)})"
    )


def here(shown: list[InstrumentResult]) -> tuple[float, float]:
    """Where the present inputs are on the curve."""
    values = {result.name: result.value for result in shown}
    return values["focus_shift_um"], values["strehl"]


def slider_limits(inputs: Inputs) -> dict[str, tuple[float, float]]:
    """The mirror's slider takes the focus 400 um each way, or as far as the mirror can go; the
    others go over what is worth trying."""
    system = system_of(inputs)
    far, near = (
        remote_focus_bench.mirror_for_shift_mm(system, sign * 1e-3 * SLIDER_LIMIT_UM)
        for sign in (-1.0, 1.0)
    )
    # Rounded down as the number box rounds, or the slider's end would touch the lens.
    steps_per_mm = 10**MIRROR_INPUT.decimals
    room_mm = math.floor(steps_per_mm * remote_focus_bench.mirror_room_mm(system)) / steps_per_mm
    return {
        "mirror_mm": (max(far, -MIRROR_LIMIT_MM), min(near, room_mm)),
        "beam_mm": (4.0, 18.0),
        "scan_um": (0.0, MAX_SCAN_UM),
        "remote_focal_length_mm": (6.0, 30.0),
        "magnification": (0.5, 2.0),
        "telescope_error_mm": (-20.0, 20.0),
        "remote_lens_error_mm": (-20.0, 20.0),
    }


def is_used(name: str, inputs: Inputs) -> bool:
    """The focal length is only that of the perfect lens."""
    return name != "remote_focal_length_mm" or inputs["remote_lens"] == PERFECT_LENS


# --------------------------------------------------------------------------------- the kinds

MIRROR_LIMIT_MM = 60.0
MAX_SCAN_UM = 200.0

MIRROR_INPUT = InputSpec(
    "mirror_mm",
    "Mirror position",
    0.0,
    unit="mm",
    minimum=-MIRROR_LIMIT_MM,
    maximum=MIRROR_LIMIT_MM,
    decimals=3,
    description="From the remote lens's focus, + towards the lens",
)
BEAM_INPUT = InputSpec(
    "beam_mm",
    "Beam diameter",
    BEAM_DIAMETER_MM,
    unit="mm",
    minimum=2.0,
    maximum=20.0,
    decimals=1,
    description="At the objective, 1/e\u00b2: it sets the NA",
)
EXPLORER = InstrumentExplorer(
    readings=("focus_shift_um", "strehl", "two_photon_length_um", "numerical_aperture", "light"),
    verdict=verdict,
    curve=curve,
    here=here,
    curve_title="Sharpness as the mirror moves",
    curve_labels=("Focus shift (\u00b5m)", "Strehl ratio"),
    curve_limits=(-CURVE_LIMIT_UM, CURVE_LIMIT_UM, 0.0, 1.05),
    swept_input="mirror_mm",
    slider_limits=slider_limits,
    is_used=is_used,
)
# Its two scanners turn the light out of any one plane, so only the 3D view shows it as it stands
OPENING_VIEW = OpeningView("Summary", ("spot",), view_3d=True)


def _beam_in_mm(inputs: Inputs) -> float:
    return _entering_beam_mm(system_of(inputs), float(inputs["beam_mm"]))


_LIGHT = InstrumentLight(
    BEAM_DIAMETER_MM / 4.0,
    WAVELENGTH_NM,
    polarised=True,
    scan_pattern=ScanPattern.LINES_AND_CORNERS,
    source_gap_mm=SOURCE_GAP_MM,
    gaussian=True,
)

PLAY_KIND = InstrumentKind(
    name="remote_focusing_play",
    title="Remote focusing: try it yourself",
    description=(
        "A remote focusing microscope with perfect relay lenses, to be played with: which lens is in "
        "front of the moving mirror, the magnification from there to the objective, what the mirror "
        "sits in, the beam, and lenses out of place. The focus stays sharp as it moves if the "
        "magnification x the mirror's index x the remote lens's focal length is the sample's index x "
        "the objective's focal length."
    ),
    inputs=(
        MIRROR_INPUT,
        InputSpec(
            "remote_lens",
            "Remote lens",
            SAME_LENS,
            choices=(SAME_LENS, PERFECT_LENS, ACHROMAT),
            choice_labels=("Same 20x objective", "Perfect lens", "Achromat, f 30 mm"),
            description="The lens in front of the moving mirror",
        ),
        InputSpec(
            "remote_focal_length_mm",
            "Its focal length",
            12.0,
            unit="mm",
            minimum=5.0,
            maximum=60.0,
            decimals=1,
            description="Of a perfect remote lens",
        ),
        InputSpec(
            "mirror_medium",
            "Mirror in",
            WATER,
            choices=(WATER, AIR),
            choice_labels=("Water", "Air"),
            description="What is between the remote lens and the mirror",
        ),
        InputSpec(
            "magnification",
            "Magnification",
            1.0,
            minimum=0.25,
            maximum=4.0,
            decimals=2,
            description="Beam width at the objective over that at the remote lens",
        ),
        BEAM_INPUT,
        InputSpec(
            "telescope_error_mm",
            "Relay spacing error",
            0.0,
            unit="mm",
            minimum=-40.0,
            maximum=40.0,
            decimals=1,
            description="How much too far apart the relay's two lenses are",
        ),
        InputSpec(
            "remote_lens_error_mm",
            "Remote lens misplaced",
            0.0,
            unit="mm",
            minimum=-40.0,
            maximum=40.0,
            decimals=1,
            description="The remote lens and mirror too far from the relay",
        ),
    ),
    build=build,
    results=results,
    focus_behind_mm=focus_behind_mm,
    image_medium=WATER,
    light=_LIGHT,
    opening_view=OPENING_VIEW,
    in_instruments_menu=False,  # it is in the other's list
    return_pass=lambda inputs: system_of(inputs).mirror_position,
    beam_diameter_mm=_beam_in_mm,
    explorer=EXPLORER,
)


def _preset(
    system: str, shows: str, facts: tuple[tuple[str, str], ...], publication: Publication
) -> InstrumentPreset:
    telescope = () if SYSTEMS[system].telescope is None else ("lens", "lens")
    remote = "lens" if SYSTEMS[system].remote_lens is not OBJECTIVE else "objective"
    return InstrumentPreset(
        SYSTEM_TITLES[system],
        shows,
        facts,
        "remote_focusing",
        {"system": system},
        ("mirror", remote, *telescope, "cube", "scanners", "lens", "lens", "objective", "sample"),
        publication,
    )


PRESETS = (
    _preset(
        RUPPRECHT_1,
        "The simplest one: a voice coil moves a mirror behind a 30 mm lens. The beam is narrower "
        "at the objective the shallower the focus, so the NA falls.",
        (
            ("Remote lens", "f 30 mm achromat"),
            ("Magnification", "4"),
            ("Focus per mm of mirror", "about 14 \u00b5m"),
        ),
        _checked(
            RUPPRECHT,
            "rupprecht_2x",
            "Not this system itself, but the same one with a 2x telescope, at nine scan positions.",
        ),
    ),
    _preset(
        RUPPRECHT_2,
        "A telescope puts the mirror's lens on an image of the scanners. The NA stays, and the "
        "focus moves four times as far for the same mirror.",
        (
            ("Remote lens", "f 30 mm achromat"),
            ("Magnification", "2"),
            ("Focus per mm of mirror", "about 58 \u00b5m"),
        ),
        _checked_itself(RUPPRECHT, "rupprecht_2x", "1.00"),
    ),
    _preset(
        SAME_OBJECTIVE,
        "The microscope's own objective in front of the mirror, in place of the 30 mm lens. The same "
        "lens twice does not help while the magnification between them is wrong.",
        (
            ("Remote lens", "20x objective, water"),
            ("Magnification", "2 (it should be 1)"),
            ("Sharp range", "about 100 \u00b5m"),
        ),
        _checked_itself(RUPPRECHT, "same_objective", "0.05"),
    ),
    _preset(
        MATCHED_PAIR,
        "The same objective twice with a magnification of 1 between them: each undoes the other's "
        "aberration as the mirror moves.",
        (
            ("Remote lens", "20x objective, water"),
            ("Magnification", "1"),
            ("Sharp range", "about 530 \u00b5m"),
        ),
        _checked_itself(BOTCHERBY, "matched_pair", "0.10"),
    ),
    InstrumentPreset(
        "Try it yourself",
        "Change the remote lens, the magnification, the beam and what the mirror sits in, or put a "
        "lens out of place, and see at once what becomes of the focus. The relay's lenses are "
        "perfect ones.",
        (
            ("Starts as", "a matched pair"),
            ("Shows", "Strehl ratio, two-photon length, NA"),
        ),
        PLAY_KIND.name,
        {},
        (
            "mirror",
            "objective",
            "lens",
            "lens",
            "cube",
            "scanners",
            "lens",
            "lens",
            "objective",
            "sample",
        ),
        BOTCHERBY,
    ),
)

KIND = InstrumentKind(
    name="remote_focusing",
    title="Remote focusing",
    description=(
        "A two-photon microscope that focuses with a small mirror far from the sample: a "
        "polarising cube and a quarter-wave plate send the light to the mirror and back, and on over "
        "the scanners to a 20x water objective. Choose the two systems of Rupprecht et al. (2016), "
        "theirs with the same objective twice, or a matched pair of objectives. Kind "
        "remote_focusing_play has every parameter to change."
    ),
    inputs=(
        InputSpec(
            "system",
            "System",
            RUPPRECHT_2,
            choices=tuple(SYSTEMS),
            choice_labels=tuple(SYSTEM_TITLES.values()),
            description="Which microscope",
        ),
        MIRROR_INPUT,
        BEAM_INPUT,
        InputSpec(
            "scan_um",
            "Scan \u00b1",
            100.0,
            unit="\u00b5m",
            minimum=0.0,
            maximum=MAX_SCAN_UM,
            decimals=0,
            description="How far each scanner takes the focus off the axis",
        ),
    ),
    build=build,
    results=results,
    focus_behind_mm=focus_behind_mm,
    image_medium=WATER,
    light=_LIGHT,
    opening_view=OPENING_VIEW,
    return_pass=lambda inputs: system_of(inputs).mirror_position,
    beam_diameter_mm=_beam_in_mm,
    presets=PRESETS,
    explorer=EXPLORER,
)
