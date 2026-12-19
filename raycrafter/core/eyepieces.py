"""Eyepieces for the telescope instruments (#419): generic forms scaled to any focal length.

**Forms.** RayCrafter generates a Plössl, a Kellner and an Erfle (Rob, 2026-12-19) by scaling the
catalogue's generic classical forms (``raycrafter.lenscatalog.other.generic_eyepieces``, from
lens-vault) to a focal length: every radius, thickness, clear aperture and the eye relief is
multiplied by f / f_form, so the focal length is exactly f at the d line and the apparent field,
the ratio of eye relief to f and the form's aberrations in angle space stay as they are. The
field stop is the ideal one, 2 f tan(half field).

**Placing.** ``with_eyepiece`` turns a telescope kind (``InstrumentKind.telescope_optics``) into
one with the same three inputs, shared by every telescope: ``eyepiece`` (none, or a form),
``eyepiece_focal_length_mm`` and ``eyepiece_view``. With no eyepiece, or the view "focal plane",
the kind is as it was. Otherwise the eyepiece is the last element of the instrument, its front
focal point on the telescope's focus at the d line, so that the output is collimated on the
axis at the d line (the focusing rule, confirmed by Rob 2026-12-19). That focus is the kind's
``focus_behind_mm``, or its ``collimating_focus_behind_mm`` where that differs (the refractor's
paraxial d focus). The Newtonian's parabola is exact; the SCT's and Hubble's are the d line's
best focus, so a little spherical aberration remains in their collimation. The views:

- ``eyepiece``: afocal. The image plane is at the exit pupil, where the eye would be (angle
  space: the eyepiece's field angles are those of the beams there).
- ``eye``: also an ideal 17 mm lens (``EYE_FOCAL_LENGTH_MM``, a relaxed eye) at the exit pupil,
  its pupil the exit pupil capped at 7 mm (``LARGEST_EYE_PUPIL_MM``); the image plane is its
  retina, 17 mm behind it.

The exit pupil is the telescope's stop imaged by everything behind it (traced, the paraxial
rays of ``overlays.compute_annotations``), so a telescope whose stop is far from the eyepiece
(an SCT's corrector) is placed right.

**Results.** Magnification (telescope f / eyepiece f), true field, exit pupil, and warnings (not
refusals) for an exit pupil above 7 mm, a field stop wider than the barrel's
(``BARREL_FIELD_STOPS_MM``), glass wider than the barrel (``BARREL_DIAMETERS_MM``) and a true
field wider than the telescope fully lights (``TelescopeOptics.lit_field_mm``, #458): the true
field reported stays the eyepiece's. The barrel is the kind's ``barrel`` input if it has one
(the Newtonian), else the shared ``eyepiece_barrel``.

Everything here runs when an instrument is built or rebuilt, never on the drag path; the build
is remembered for its inputs. This module has no Qt code.
"""

from __future__ import annotations

import copy
import functools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from raycrafter.core.glass_path import refractive_index
from raycrafter.core.instrument_kinds import (
    InputSpec,
    InstrumentKind,
    InstrumentResult,
    TelescopeOptics,
)
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.prescription import (
    LensSurface,
    flipped_prescription,
    prescription_from_zmx_text,
)
from raycrafter.core.state import (
    AnyElement,
    BeamField,
    InstrumentInput,
    OpticalState,
    PlacedLens,
)
from raycrafter.lenscatalog.other import generic_eyepieces

NO_EYEPIECE = "none"
D_LINE_NM = 587.5618
EYE_FOCAL_LENGTH_MM = 17.0
LARGEST_EYE_PUPIL_MM = 7.0
EYE_PUPIL_MARGIN = 1.01  # the eye's lens is this much wider than the beam it takes
STANDARD_FOCAL_LENGTHS_MM = (4.0, 6.0, 10.0, 15.0, 25.0, 32.0, 40.0)
FOCAL_LENGTH_RANGE_MM = (2.0, 60.0)
DEFAULT_FOCAL_LENGTH_MM = 25.0
MIN_EYE_RELIEF_MM = 1.0  # the eye goes at least this far behind the eyepiece
MIN_GAP_MM = 1.0  # the eyepiece starts at least this far behind the telescope's last element
# The field stops of the widest eyepieces of each size (mm): the fully illuminated field can be
# no wider. 27 mm and 46 mm are the usual largest field stops of 1.25 and 2 inch eyepieces (the
# barrels' inner diameters are about 28 and 48 mm).
BARREL_FIELD_STOPS_MM = {"1.25 inch": 27.0, "2 inch": 46.0}
# The barrels' nominal diameters (mm): an eyepiece whose glass is wider cannot be one.
BARREL_DIAMETERS_MM = {"1.25 inch": 31.75, "2 inch": 50.8}

BARRELS = tuple(BARREL_FIELD_STOPS_MM)
# The inputs every telescope shares for its eyepiece (``eyepiece_barrel`` only where the kind
# has no ``barrel`` of its own).
INPUT_NAMES = ("eyepiece", "eyepiece_focal_length_mm", "eyepiece_view", "eyepiece_barrel")

FOCAL_PLANE, EYEPIECE_VIEW, EYE_VIEW = "focal_plane", "eyepiece", "eye"
VIEWS = (EYEPIECE_VIEW, EYE_VIEW)
VIEW_LABELS = ("Eyepiece", "Eyepiece and eye")


@dataclass(frozen=True)
class EyepieceForm:
    """A generic eyepiece form RayCrafter can scale.

    Attributes
    ----------
    key : str
        The value of the ``eyepiece`` input, e.g. "plossl".
    label : str
        What the window and the drop-down entries call it, e.g. "Plössl".
    part_number : str
        The catalogue form it is scaled from, e.g. "Plossl-1in".
    """

    key: str
    label: str
    part_number: str


FORMS: dict[str, EyepieceForm] = {
    form.key: form
    for form in (
        EyepieceForm("plossl", "Plössl", "Plossl-1in"),
        EyepieceForm("kellner", "Kellner", "Kellner-1in"),
        EyepieceForm("erfle", "Erfle", "Erfle-1in"),
    )
}


@dataclass(frozen=True)
class Eyepiece:
    """A generic form scaled to a focal length, not yet on the bench.

    Attributes
    ----------
    form : EyepieceForm
        The form.
    focal_length_mm : float
        Its effective focal length at the d line.
    lens : PlacedLens
        One lens (all its glass), light entering from the telescope side, at z = 0. A copy is
        given each time (``placed_lens``); never change this one.
    eye_relief_mm : float
        From its last surface to the eye's pupil.
    front_focal_distance_mm : float
        From its first surface to its front focal point (mm, along the light, positive when
        the point is in front of the first surface).
    apparent_field_deg : float
        The full apparent field of view (degrees).
    field_stop_mm : float
        The diameter of the field stop, 2 f tan(half field).
    """

    form: EyepieceForm
    focal_length_mm: float
    lens: PlacedLens
    eye_relief_mm: float
    front_focal_distance_mm: float
    apparent_field_deg: float
    field_stop_mm: float

    @property
    def length_mm(self) -> float:
        """From its first surface to its last."""
        return self.lens.thickness

    def placed_lens(self, front_z_mm: float) -> PlacedLens:
        """A copy of the lens with its first surface at ``front_z_mm``."""
        lens = copy.deepcopy(self.lens)
        lens.z = front_z_mm
        return lens

    def label(self) -> str:
        """E.g. "25 mm Plössl"."""
        return f"{self.focal_length_mm:g} mm {self.form.label}"


# ------------------------------------------------------------------------- the glass


def _curvature(surface: LensSurface) -> float:
    return 0.0 if math.isinf(surface.radius) else 1.0 / surface.radius


def _index_after(surface: LensSurface) -> float:
    return float(refractive_index(surface.material_after, D_LINE_NM)[0])


def paraxial_trace(
    surfaces: list[LensSurface], height_mm: float, slope: float
) -> tuple[float, float]:
    """A paraxial ray through the surfaces, in air on both sides, from its height and slope at
    the first vertex: its height and slope after the last (slope in rad)."""
    index = 1.0
    reduced_slope = slope  # n u
    for number, surface in enumerate(surfaces):
        new_index = _index_after(surface)
        reduced_slope -= height_mm * _curvature(surface) * (new_index - index)
        index = new_index
        if number < len(surfaces) - 1:
            height_mm += surface.thickness_after * reduced_slope / index
    return height_mm, reduced_slope / index


def paraxial_properties(surfaces: list[LensSurface]) -> tuple[float, float]:
    """The effective focal length and the back focal distance (from the last vertex to the
    focal point) of surfaces in air at the d line (mm)."""
    height, slope = paraxial_trace(surfaces, 1.0, 0.0)
    return -1.0 / slope, -height / slope


def image_distance_mm(surfaces: list[LensSurface], object_distance_mm: float) -> float:
    """How far behind the last vertex the image of an axial point ``object_distance_mm`` in front
    of the first vertex is (mm; negative if virtual), at the d line."""
    slope = 1e-3
    height, slope_out = paraxial_trace(surfaces, slope * object_distance_mm, -slope)
    return -height / slope_out


# ------------------------------------------------------------------------ generating


@functools.cache
def make_eyepiece(form_key: str, focal_length_mm: float) -> Eyepiece:
    """The generic form ``form_key`` scaled to ``focal_length_mm`` (see the module docstring).

    Raises
    ------
    ValueError
        If the form is unknown or the focal length is not positive.
    """
    if form_key not in FORMS:
        known = ", ".join(repr(key) for key in FORMS)
        raise ValueError(f"The eyepiece form must be one of {known}, not {form_key!r}")
    if not focal_length_mm > 0.0:
        raise ValueError(f"The eyepiece's focal length must be positive, not {focal_length_mm:g}")
    form = FORMS[form_key]
    generic = generic_eyepieces()[form.part_number]
    stated = prescription_from_zmx_text(generic.entry.zmx_text, True)
    glass = stated[1:]  # the first surface is the eye's pupil
    glass[-1] = replace(glass[-1], thickness_after=0.0)  # the last: its distance to the focus
    form_focal_length_mm, _back = paraxial_properties(glass)
    scale = focal_length_mm / form_focal_length_mm
    scaled = [
        replace(
            surface,
            radius=surface.radius * scale,
            thickness_after=surface.thickness_after * scale,
            aspheric_coefficients=tuple(
                value / scale ** (2 * number - 1)
                for number, value in enumerate(surface.aspheric_coefficients, 1)
            ),
            semi_aperture_mm=(
                None if surface.semi_aperture_mm is None else surface.semi_aperture_mm * scale
            ),
            is_own_stop=False,
        )
        for surface in glass
    ]
    toward_telescope = flipped_prescription(scaled)  # light now enters at the telescope's side
    # Parallel light entering the form from the eye side focuses behind its last surface: that
    # is the point in front of the first surface, as the eyepiece is placed.
    _focal_length, front_focal_distance_mm = paraxial_properties(scaled)
    lens = PlacedLens(
        part_number=f"{focal_length_mm:g} mm {form.label} eyepiece",
        surfaces=toward_telescope,
        semi_aperture=max(surface.semi_aperture_mm or 0.0 for surface in toward_telescope),
        z=0.0,
    )
    return Eyepiece(
        form=form,
        focal_length_mm=focal_length_mm,
        lens=lens,
        eye_relief_mm=generic.eye_relief_mm * scale,
        front_focal_distance_mm=front_focal_distance_mm,
        apparent_field_deg=2.0 * generic.half_field_deg,
        field_stop_mm=2.0 * focal_length_mm * math.tan(math.radians(generic.half_field_deg)),
    )


# ------------------------------------------------------------- the inputs and entries


def magnification(telescope_focal_length_mm: float, eyepiece_focal_length_mm: float) -> float:
    """The angular magnification, f of the telescope over f of the eyepiece."""
    return telescope_focal_length_mm / eyepiece_focal_length_mm


def power_text(power: float) -> str:
    """A magnification for display: three figures, whole above 1000 (not "2.3e+03")."""
    return f"{power:.0f}" if power >= 1000.0 else f"{power:.3g}"


def entry_text(form_key: str, focal_length_mm: float, telescope_focal_length_mm: float) -> str:
    """A drop-down entry, e.g. "25 mm Plössl, 80×" ("none" for no eyepiece)."""
    if form_key == NO_EYEPIECE:
        return NO_EYEPIECE
    power = magnification(telescope_focal_length_mm, focal_length_mm)
    return f"{focal_length_mm:g} mm {FORMS[form_key].label}, {power_text(power)}×"


def entries(telescope_focal_length_mm: float) -> list[tuple[str, float, str]]:
    """Every standard eyepiece for a telescope as ``(form key, focal length, entry text)``, in
    the order of the drop-down: the forms in turn, longest focal length first."""
    return [
        (key, focal, entry_text(key, focal, telescope_focal_length_mm))
        for key in FORMS
        for focal in reversed(STANDARD_FOCAL_LENGTHS_MM)
    ]


def eyepiece_inputs(include_barrel: bool) -> tuple[InputSpec, ...]:
    """The inputs every telescope shares for an eyepiece; the barrel too unless the kind has
    one of its own."""
    shared = (
        InputSpec(
            "eyepiece",
            "Eyepiece",
            NO_EYEPIECE,
            choices=(NO_EYEPIECE, *FORMS),
            choice_labels=(NO_EYEPIECE, *(form.label for form in FORMS.values())),
            description="Eyepiece form; none = focal plane",
            may_be_absent=True,  # added after release (#419): older files open with none
        ),
        InputSpec(
            "eyepiece_focal_length_mm",
            "Eyepiece focal length",
            DEFAULT_FOCAL_LENGTH_MM,
            "mm",
            *FOCAL_LENGTH_RANGE_MM,
            decimals=1,
            description="Eyepiece's focal length",
            may_be_absent=True,
        ),
        InputSpec(
            "eyepiece_view",
            "View",
            EYEPIECE_VIEW,
            choices=VIEWS,
            choice_labels=VIEW_LABELS,
            description="Eyepiece alone, or with an eye",
            may_be_absent=True,
        ),
    )
    if not include_barrel:
        return shared
    return (
        *shared,
        InputSpec(
            "eyepiece_barrel",
            "Eyepiece size",
            BARRELS[0],
            choices=BARRELS,
            description="Largest eyepiece",
            may_be_absent=True,
        ),
    )


def view_of(inputs: Mapping[str, InstrumentInput]) -> str:
    """ "focal_plane" with no eyepiece, else the view: "eyepiece" or "eye"."""
    if inputs.get("eyepiece", NO_EYEPIECE) == NO_EYEPIECE:
        return FOCAL_PLANE
    return str(inputs.get("eyepiece_view", EYEPIECE_VIEW))


def eyepiece_of(inputs: Mapping[str, InstrumentInput]) -> Eyepiece | None:
    """The eyepiece the inputs choose, or None for none."""
    if view_of(inputs) == FOCAL_PLANE:
        return None
    return make_eyepiece(str(inputs["eyepiece"]), float(inputs["eyepiece_focal_length_mm"]))


def separate_optics_behind(inputs: Mapping[str, InstrumentInput]) -> int:
    """How many of an instrument's last elements are optics of their own, not part of the
    telescope in front: the eyepiece, and the eye in the eye view (0 for the focal plane, or
    an instrument with no eyepiece input). Their focal points are their own (``key_planes``)."""
    if "eyepiece" not in inputs or view_of(inputs) == FOCAL_PLANE:
        return 0
    return 2 if view_of(inputs) == EYE_VIEW else 1


def barrel_of(inputs: Mapping[str, InstrumentInput]) -> str:
    """The eyepiece barrel: the kind's own ``barrel`` input, else ``eyepiece_barrel``."""
    return str(inputs.get("barrel", inputs.get("eyepiece_barrel", BARRELS[0])))


def visible_field_stop_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """The diameter (mm) at the telescope's focus of the field seen: the eyepiece's field stop
    capped by the barrel's, or the barrel's alone with no eyepiece (the focal plane)."""
    barrel_stop_mm = BARREL_FIELD_STOPS_MM[barrel_of(inputs)]
    eyepiece = eyepiece_of(inputs)
    if eyepiece is None:
        return barrel_stop_mm
    return min(eyepiece.field_stop_mm, barrel_stop_mm)


# ------------------------------------------------------------------------- the build


@dataclass(frozen=True)
class _Assembled:
    """The telescope with its eyepiece (and eye) as built once for some inputs."""

    elements: list[AnyElement]
    focus_behind_mm: float
    exit_pupil_diameter_mm: float | None = None
    eye_relief_mm: float | None = None


def _exit_pupil(
    kind: InstrumentKind,
    elements: list[AnyElement],
    scope: TelescopeOptics,
    image_z_mm: float,
) -> tuple[float, float]:
    """Where the telescope's stop is imaged by everything behind it (z, mm) and the diameter of
    that exit pupil (mm), as the paraxial rays trace it."""
    assert kind.stop_index is not None
    bench = copy.deepcopy(elements)
    bench[kind.stop_index].is_stop = True
    state = OpticalState(
        elements=bench,
        source_z=bench[0].z,
        fields=[BeamField(diameter_mm=scope.aperture_mm, wavelength_nm=D_LINE_NM)],
        image_z=image_z_mm,
        fields_fill_stop=True,
    )
    pupil = compute_annotations(state).plane("exit_pupil")
    if pupil is None or pupil.radius_mm is None:
        raise ValueError("The eyepiece makes no exit pupil: its light cannot be traced")
    return pupil.z_mm, 2.0 * pupil.radius_mm


def _assemble(
    kind: InstrumentKind,
    inputs: Mapping[str, InstrumentInput],
    focus_problem: Callable[[Mapping[str, InstrumentInput]], str | None],
) -> _Assembled:
    """The telescope's elements with the eyepiece, and the eye in the eye view, behind them."""
    assert kind.focus_behind_mm is not None  # checked by ``with_eyepiece``
    elements = kind.build(inputs)
    focus_behind_mm = kind.focus_behind_mm(inputs)
    eyepiece = eyepiece_of(inputs)
    if eyepiece is None:
        return _Assembled(elements, focus_behind_mm)
    if kind.collimating_focus_behind_mm is not None:
        focus_behind_mm = kind.collimating_focus_behind_mm(inputs)
    problem = focus_problem(inputs)
    if problem:
        raise ValueError(f"No eyepiece can reach the focus: {problem}")
    focus_z = elements[-1].back_z + focus_behind_mm
    # The front focal point is ``front_focal_distance_mm`` in front of the first surface.
    front_z = float(focus_z + eyepiece.front_focal_distance_mm)
    if front_z < elements[-1].back_z + MIN_GAP_MM:
        raise ValueError(
            f"The {eyepiece.label()} does not fit: the telescope's focus is "
            f"{focus_behind_mm:.1f} mm behind its last element, and the eyepiece must start "
            f"{eyepiece.front_focal_distance_mm:.1f} mm behind the focus"
        )
    lens = eyepiece.placed_lens(front_z)
    elements.append(lens)
    scope = _telescope_optics(kind, inputs)
    pupil_z, pupil_diameter_mm = _exit_pupil(kind, elements, scope, lens.back_z + 1.0)
    relief_mm = pupil_z - lens.back_z
    if relief_mm < MIN_EYE_RELIEF_MM:
        raise ValueError(f"The exit pupil is {relief_mm:.1f} mm behind the eyepiece: no eye relief")
    if view_of(inputs) == EYEPIECE_VIEW:
        return _Assembled(elements, relief_mm, pupil_diameter_mm, relief_mm)
    eye = make_paraxial_lens(
        EYE_FOCAL_LENGTH_MM,
        pupil_z,
        diameter_mm=min(EYE_PUPIL_MARGIN * pupil_diameter_mm, LARGEST_EYE_PUPIL_MM),
    )
    eye.part_number = "Eye"
    elements.append(eye)
    return _Assembled(elements, EYE_FOCAL_LENGTH_MM, pupil_diameter_mm, relief_mm)


def _telescope_optics(
    kind: InstrumentKind, inputs: Mapping[str, InstrumentInput]
) -> TelescopeOptics:
    assert kind.telescope_optics is not None
    return kind.telescope_optics(inputs)


def _results(
    kind: InstrumentKind, inputs: Mapping[str, InstrumentInput], assembled: _Assembled
) -> list[InstrumentResult]:
    """The ``readout`` of the telescope the kind builds from ``inputs``."""
    return readout(_telescope_optics(kind, inputs), inputs, assembled.eye_relief_mm)


def readout(
    scope: TelescopeOptics,
    inputs: Mapping[str, InstrumentInput],
    eye_relief_mm: float | None = None,
) -> list[InstrumentResult]:
    """Eyepiece, magnification, true field and exit pupil of a telescope with the eyepiece the
    inputs choose, then the warnings; empty for the focal plane.

    Worked out from the scaled form alone (no build), so a dialog can show it as the user
    chooses. ``eye_relief_mm`` is the one the build uses (None: the form's).
    """
    eyepiece = eyepiece_of(inputs)
    if eyepiece is None:
        return []
    if eye_relief_mm is None:
        eye_relief_mm = eyepiece.eye_relief_mm
    power = magnification(scope.focal_length_mm, eyepiece.focal_length_mm)
    barrel_stop_mm = BARREL_FIELD_STOPS_MM[barrel_of(inputs)]
    field_stop_mm = visible_field_stop_mm(inputs)
    true_field_deg = math.degrees(2.0 * math.atan(0.5 * field_stop_mm / scope.focal_length_mm))
    pupil_mm = scope.aperture_mm / power
    results = [
        InstrumentResult(
            "eyepiece",
            "eyepiece",
            eyepiece.focal_length_mm,
            "mm",
            display=f"eyepiece {eyepiece.label()}, apparent field "
            f"{eyepiece.apparent_field_deg:g}°, eye relief {eye_relief_mm:.1f} mm",
        ),
        InstrumentResult("magnification", "magnification", power, "×"),
        InstrumentResult("true_field_deg", "true field", true_field_deg, "°"),
        InstrumentResult("exit_pupil_mm", "exit pupil", pupil_mm, "mm"),
    ]
    if pupil_mm > LARGEST_EYE_PUPIL_MM:
        results.append(
            InstrumentResult(
                "exit_pupil_too_large",
                "exit pupil too large",
                pupil_mm,
                "mm",
                display=f"exit pupil {pupil_mm:.1f} mm: over the eye's {LARGEST_EYE_PUPIL_MM:g} mm",
                warning=True,
            )
        )
    if eyepiece.field_stop_mm > barrel_stop_mm:
        results.append(
            InstrumentResult(
                "field_stop_exceeds_barrel",
                "field stop exceeds barrel",
                eyepiece.field_stop_mm,
                "mm",
                display=f"field stop {eyepiece.field_stop_mm:.1f} mm cut to the barrel's "
                f"{barrel_stop_mm:g} mm",
                warning=True,
            )
        )
    glass_mm = 2.0 * eyepiece.lens.semi_aperture
    barrel_mm = BARREL_DIAMETERS_MM[barrel_of(inputs)]
    if glass_mm > barrel_mm:
        results.append(
            InstrumentResult(
                "glass_exceeds_barrel",
                "glass exceeds barrel",
                glass_mm,
                "mm",
                display=f"glass {glass_mm:.1f} mm is wider than the barrel",
                warning=True,
            )
        )
    if scope.lit_field_mm is not None and field_stop_mm > scope.lit_field_mm:
        lit_deg = math.degrees(2.0 * math.atan(0.5 * scope.lit_field_mm / scope.focal_length_mm))
        results.append(
            InstrumentResult(
                "lit_field_deg",
                "fully lit field",
                lit_deg,
                "°",
                display=f"only {lit_deg:.2f}° of {true_field_deg:.2f}° visible: lit field "
                f"{scope.lit_field_mm:g} mm",
                warning=True,
            )
        )
    return results


def with_eyepiece(
    kind: InstrumentKind,
    focus_problem: Callable[[Mapping[str, InstrumentInput]], str | None] = lambda inputs: None,
) -> InstrumentKind:
    """The telescope ``kind`` with the shared eyepiece inputs (module docstring).

    The new kind builds the telescope and, with an eyepiece chosen, the eyepiece (and eye)
    behind it; its focus, results and summary follow. ``focus_problem(inputs)`` says why an
    eyepiece cannot reach the focus (e.g. it is inside the tube), None if it can. ``kind`` needs ``telescope_optics``,
    ``stop_index`` and ``focus_behind_mm``.
    """
    assert kind.telescope_optics and kind.stop_index is not None and kind.focus_behind_mm
    has_barrel = any(spec.name == "barrel" for spec in kind.inputs)
    inputs_added = eyepiece_inputs(include_barrel=not has_barrel)

    @functools.lru_cache(maxsize=64)
    def assembled(key: tuple) -> _Assembled:
        return _assemble(kind, dict(key), focus_problem)

    def assembled_for(inputs: Mapping[str, InstrumentInput]) -> _Assembled:
        full = {spec.name: spec.value_when_absent for spec in inputs_added}
        full.update(inputs)
        return assembled(tuple(sorted(full.items())))

    def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
        return copy.deepcopy(assembled_for(inputs).elements)

    def focus_behind_mm(inputs: Mapping[str, InstrumentInput]) -> float:
        return assembled_for(inputs).focus_behind_mm

    def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
        # The eyepiece's first: they are what changes as the user swaps eyepieces (#459).
        extra = _results(kind, inputs, assembled_for(inputs))
        return [*extra, *kind.results(inputs)]

    def summary(inputs: Mapping[str, InstrumentInput]) -> str:
        text = kind.summary(inputs) if kind.summary else kind.description
        extra = [result.text() for result in _results(kind, inputs, assembled_for(inputs))]
        return "\n".join([text, *extra])

    return replace(
        kind,
        inputs=(*kind.inputs, *inputs_added),
        build=build,
        results=results,
        focus_behind_mm=focus_behind_mm,
        summary=summary,
    )
