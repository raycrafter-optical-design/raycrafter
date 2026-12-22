"""The Seidel (third-order) aberration coefficients of the design, surface by surface (#229).

The five Seidel sums say how much of each third-order (primary) aberration the design has, and
the share of each surface says where it comes from, which is why they are taught: a design is
improved by changing the surfaces that contribute most. As in Zemax's "Seidel Coefficients" and
"Seidel Diagram", each surface has

- S1 spherical aberration, S2 coma, S3 astigmatism, S4 Petzval field curvature, S5 distortion
  (Welford's sums, in mm), and
- CL axial (longitudinal) colour and CT lateral (transverse) colour, between the shortest and
  longest wavelengths of the design's fields (both 0 with only one wavelength). Their sign is
  Zemax's, the opposite of Welford's: a simple positive lens has a negative CL (Rob 261222).

The wavefront aberration coefficients follow from the sums: W040 = S1 / 8 (spherical),
W131 = S2 / 2 (coma), W222 = S3 / 2 (astigmatism), W220 = (S3 + S4) / 4 (field curvature,
sagittal) and W311 = S5 / 2 (distortion); they are given in waves of the selected field. A
positive S1 is the undercorrected spherical aberration of a simple positive lens. The marginal
ray rises from the axis at the entrance pupil, as Welford's and Zemax's does, also where the stop
is an inverted image of the pupil (a stop behind an intermediate image).

They come from Optiland's paraxial marginal and chief rays (``optiland.aberrations``), in the
Optiland system set up with its own object, pupil and field (``optic_builder.build_optic_for_beam``
or ``build_optic_for_object``): the selected field's beam diameter or NA (or whatever fills a
filled stop), with the largest field of the design as the full field. Its stop is a filled stop,
else the front of the first lens: a beam's offset, a pivot in front of the first lens, vignetting
factors and fold mirrors' clipping play no part. Those change only coma, astigmatism, distortion
and lateral colour (they move the chief ray), not spherical aberration, Petzval curvature or
axial colour.

With a scanning mirror behind a lens (#388), the field is the fast scanner's angle, not one in
front of the lenses: the light arrives at the scanner along the axis, and its chief ray leaves
the scanner's centre at the largest scan angle. So the surfaces in front of the scanner have
only the terms with no field (S1 and CL), and those behind it have the terms of a stop at the
scanner. Every term is a polynomial in the chief ray, so they follow from Optiland's by the
stop-shift formulas (``_ScanShift``). With a second scanner the sums are for the line the fast
one scans. A fast scanner in front of the lenses needs none of this: its angle is a field angle.

At the evaluation plane (#249), given the design cut off there (``evaluation_plane.evaluated_state``),
the rows are the surfaces in front of the plane and the sums are over those only: the third-order
aberration the light has picked up on the way to the plane (a surface's coefficient does not
depend on the surfaces behind it). The paraxial rays, stop (also a filled stop behind the plane),
pupil and full field are those of the whole design, so with the plane behind the last lens they
are the design's own sums. They say nothing about where the plane is: the sums do not change as
it moves along a gap. The colour terms are between the same wavelengths.

An even asphere's r^4 term (A4, in mm^-3) is in Optiland's sums from 0.7.0 (#237): to third
order an A4 acts as a conic constant K + 8 A4 / C^3, so each surface has 8 A4 (n' - n) h^p hbar^q
in S1 (p, q = 4, 0), S2 (3, 1), S3 (2, 2) and S5 (1, 3), as in Welford and Zemax
(``test_seidel`` checks it against Zemax's table).

A curved mirror on the axis (#381) is traced unfolded (``mirror_optiland``), and Optiland's
sums see it as an ideal thin element. Its row is worked out here instead, from the same
paraxial rays: Welford's surface terms for a reflecting surface (n' = -n, and the slopes behind
it turned over, as in the real folded system), with its conic's contribution as for an
asphere (``_curved_mirror_terms``). Unfolding changes no other surface's terms, as every term is
unchanged when n, the slopes and the curvature all change sign. An off-axis parabola is not
symmetric about the path's axis and is refused.

An ideal (paraxial) lens has a row of its own (#232), named after it, with S1 to S5 all 0
(``_put_ideal_lens_terms``). Optiland traces it (as Zemax's Paraxial surface) as a ray map that
keeps a ray's height and changes its optical slope tangent linearly, n' tan u' = n tan u - y / f,
and the free space between surfaces is linear in heights and tangents too. A ray from any object
point, at any conjugate, therefore leaves the lens heading for one image point, with an image
height in proportion to the object's: no spherical aberration, coma, astigmatism, field curvature
or distortion, wherever the stop is. Its third-order terms are those that reproduce this trace:
0, so the sums are those of the real surfaces, mixed by the stop shift through the ideal lens's
paraxial rays. (Welford's thin-lens terms, "Aberrations of Optical Systems", ch. 7, are those of
a real lens of spherical faces, which no shape makes perfect: its Petzval term is H^2 phi / n
whatever its shape, so they would not describe this lens.) Optiland's own row for it would
treat it as a flat refracting surface, with a stray distortion term. Its colour is that of
the media on either side: with indices n and n' (in a medium, n' tan u' = n tan u - y / f
changes with the wavelength, so the focus moves), CL = h (dn u - dn' u') and
CT = h (dn ubar - dn' ubar'), with dn the index at the shortest wavelength less that at the
longest. These are h n' du' and h n' dubar', from the change of each ray's slope leaving the
lens between the wavelengths: the form Welford's refracting-surface terms take, with Zemax's
sign (minus Welford's, as for every surface here). In air they are 0.

A black box has no surfaces to give terms, so a design with one (or an off-axis parabola) in
front of the evaluation plane (or with no plane, where every lens is in front) is refused. A
paraxial lens with aberrations (#323) adds to its ideal lens's row the terms dialled on it, as
the design's paraxial rays meet it (``aberrated_lens.seidel_terms_mm``), so the stop shift mixes
them as it would a real surface's; the field is that of the light arriving, so the object
distance does not. Behind the plane they are not in the rows kept, and are allowed (#276). A
collimated output (an afocal design) has no image to measure the transverse terms in, so it is
refused too.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from raycrafter.core import scanners
from raycrafter.core.aberrated_lens import TERM_NAMES as WAVE_TERM_NAMES
from raycrafter.core.aberrated_lens import paraxial_field_slope, seidel_terms_mm
from raycrafter.core.availability import has_afocal_output
from raycrafter.core.cylinders import cylinder_reason
from raycrafter.core.evaluation_plane import evaluation_plane_text
from raycrafter.core.field_sweep import default_max_angle_deg, why_no_sweep
from raycrafter.core.fields import chief_ray_angle_deg, field_height_mm, source_to_lens_mm
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.optic_builder import build_optic_for_beam, build_optic_for_object
from raycrafter.core.plate_tilt import as_centred
from raycrafter.core.state import (
    BeamField,
    EvaluatedState,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)

NOTE_TOLERANCE = 0.02  # ``scale_note`` is silent within this of the set rim and full field
STOP_TOLERANCE = 0.05  # a chief ray this far (of the semi-aperture) off axis: not at the stop

# The names of the seven terms, in the order of ``SeidelResult.terms``.
TERM_NAMES = ("S1", "S2", "S3", "S4", "S5", "CL", "CT")
# The columns of the terms whose sign follows the marginal ray's (coma, distortion, lateral colour).
ODD_IN_MARGINAL_RAY = [1, 4, 6]
# The columns of the terms that are 0 on the axis: all but spherical aberration and axial colour.
FIELD_TERMS = [1, 2, 3, 4, 6]
# A beam narrower than this share of its widest at the scanner is at a focus (``_ScanShift``).
SMALLEST_BEAM_SHARE = 1e-6
TERM_TITLES = {
    "S1": "spherical",
    "S2": "coma",
    "S3": "astigmatism",
    "S4": "field curvature",
    "S5": "distortion",
    "CL": "axial colour",
    "CT": "lateral colour",
}
BLACK_BOX_REASON = "Seidel coefficients need real surfaces: this design has a black box"
SCANNER_AT_FOCUS_REASON = (
    "Seidel coefficients need the beam to have a width at the scanning mirror: it is at a focus"
)
OBJECTIVE_REASON = (
    "Seidel coefficients need real surfaces: this design has a datasheet objective (#355)"
)
AFOCAL_REASON = "Seidel coefficients need an image: this design's output is collimated"
# An off-axis parabola is not symmetric about the path's axis: no Seidel terms of its own (#381).
OFF_AXIS_MIRROR_REASON = "Seidel coefficients are not worked out for an off-axis parabola"
NO_LENS_REASON = "No lens on the bench"


@dataclass
class SeidelResult:
    """The Seidel coefficients of each surface of the design (mm), and their sums."""

    wavelength_nm: float  # the selected field's: the paraxial rays' wavelength
    # The two wavelengths the colour terms are between (equal with only one wavelength).
    colour_wavelengths_nm: tuple[float, float] = (float("nan"), float("nan"))
    full_field: str = ""  # what the chief ray's field is, in words (e.g. "5 deg")
    surface_labels: list[str] = field(default_factory=list)  # e.g. "L1 front"
    # One row per surface, one column per term (``TERM_NAMES``).
    terms: np.ndarray = field(default_factory=lambda: np.empty((0, len(TERM_NAMES))))
    unavailable_reason: str = ""
    # "at the evaluation plane, z = .. mm" while the rows stop there, else "".
    evaluation_plane: str = ""
    # For each paraxial lens with aberrations (by element index) whose set terms are not read as
    # set (the beam does not fill it, or the largest field is not its full field): its name and
    # a line saying how they read (``aberrated_lens.scale_note``).
    lens_notes: dict[int, tuple[str, str]] = field(default_factory=dict)
    # The same in a few words, for the window's aberrations panel (``brief_scale_note``).
    lens_brief_notes: dict[int, str] = field(default_factory=dict)

    @property
    def sums(self) -> np.ndarray:
        """The seven terms summed over all the surfaces."""
        return self.terms.sum(axis=0)

    @property
    def waves_by_surface(self) -> np.ndarray:
        """The wavefront aberration coefficients of each surface (waves at ``wavelength_nm``):
        one row per surface, one column per ``WAVE_TERM_NAMES`` (W040 ... W311). They are linear
        in the S, so the rows add up to ``wavefront_coefficients_waves``."""
        s1, s2, s3, s4, s5 = (self.terms[:, :5] / (self.wavelength_nm * 1e-6)).T
        return np.column_stack([s1 / 8.0, s2 / 2.0, s3 / 2.0, (s3 + s4) / 4.0, s5 / 2.0])

    @property
    def wavefront_coefficients_waves(self) -> dict[str, float]:
        """The wavefront aberration coefficients (waves at ``wavelength_nm``) of the sums."""
        sums = self.waves_by_surface.sum(axis=0)
        return {name: float(value) for name, value in zip(WAVE_TERM_NAMES, sums)}

    def lens_note_lines(self) -> list[str]:
        """The ``lens_notes``, each as one line starting with its lens's name."""
        return [f"{name}: {note}" for name, note in self.lens_notes.values()]

    def to_dict(self) -> dict:
        """The result as plain numbers and text, for agents: each surface's S1 to S5, CL and CT
        (mm) and W040 to W311 (waves at ``wavelength_nm``), the same for the sums, and the notes."""
        per_surface = [
            {"surface": label, **self._row(row, waves_row)}
            for label, row, waves_row in zip(self.surface_labels, self.terms, self.waves_by_surface)
        ]
        sums = self._row(self.sums, np.array(list(self.wavefront_coefficients_waves.values())))
        return {
            "wavelength_nm": self.wavelength_nm,
            "colour_wavelengths_nm": list(self.colour_wavelengths_nm),
            "full_field": self.full_field,
            "evaluation_plane": self.evaluation_plane,
            "surfaces": per_surface,
            "sums": sums,
            "lens_notes": self.lens_note_lines(),
            "note": self.unavailable_reason,
        }

    @staticmethod
    def _row(terms_mm: np.ndarray, terms_waves: np.ndarray) -> dict[str, float]:
        """One row of ``to_dict``: the seven terms in mm, then the five W in waves."""
        values = [*zip(TERM_NAMES, terms_mm), *zip(WAVE_TERM_NAMES, terms_waves)]
        return {name: float(value) for name, value in values}


def compute_seidel(state: OpticalState) -> SeidelResult:
    """The Seidel coefficients of every surface for the selected field's pupil and wavelength
    and the design's largest field (see the module docstring).

    The rows are the lens surfaces, from left to right. The flat air surfaces of set apertures
    and fold mirrors contribute nothing and are left out, so a mirror that clips nothing
    changes nothing here, as everywhere (agent_docs/analyses.md, "Fold mirrors").
    """
    cut = state if isinstance(state, EvaluatedState) else None
    if cut is not None and cut.whole_design is not None:
        state = cut.whole_design  # the paraxial rays, stop and pupil are the whole design's
    selected = state.selected_field
    result = SeidelResult(
        wavelength_nm=selected.wavelength_nm,
        evaluation_plane=evaluation_plane_text(cut) if cut is not None else "",
    )
    reason = (
        light_guide_reason(state, "seidel")
        or cylinder_reason(state, "seidel")
        or _unavailable_reason(state, cut)
    )
    if reason:
        result.unavailable_reason = reason
        return result

    optic, result.full_field = _paraxial_system(state)
    wavelengths_nm = sorted({light.wavelength_nm for light in state.fields})
    result.colour_wavelengths_nm = (wavelengths_nm[0], wavelengths_nm[-1])
    for wavelength_nm in wavelengths_nm:
        if wavelength_nm != selected.wavelength_nm:
            optic.wavelengths.add(wavelength_nm * 1e-3)

    # Optiland's transverse terms T give its sums as -2 n' u' T (its ``_sum_seidels``), and
    # the colour ones as -n' u' T, with n' u' the marginal ray's optical slope at the image.
    # Those sums are minus Welford's (and Zemax's): for a positive singlet they give S4 =
    # -H^2 phi / n, where Welford's is positive (``test_seidel``). So the signs of S1 to S5 are
    # turned round here: S = 2 n' u' T. The colour terms keep Optiland's sign, C = -n' u' T:
    # CL = -h^2 phi / V for a positive singlet, as Zemax prints it (Welford's is minus that;
    # the evaluation's Zemax runs agree surface by surface, #232).
    aberrations = optic.aberrations
    (tsc, _sc, cc, _tcc, tac, _ac, tpc, _pc, dc, tachc, _lchc, tchc, _sums) = (
        aberrations.third_order()
    )
    _heights, slopes = optic.paraxial.marginal_ray()
    image_index = float(np.abs(np.asarray(optic.surfaces.n(optic.primary_wavelength))[-1]))
    optical_slope = image_index * float(np.asarray(slopes).ravel()[-1])
    columns = [
        2.0 * optical_slope * np.asarray(values, dtype=float).ravel()
        for values in (tsc, cc, tac, tpc, dc)
    ] + [-optical_slope * np.asarray(values, dtype=float).ravel() for values in (tachc, tchc)]
    terms = np.column_stack(columns)
    _put_curved_mirror_terms(terms, optic, state)
    _put_ideal_lens_terms(terms, optic, state, result.colour_wavelengths_nm)
    if scanners.scanner_behind_lens(state):
        shift = _ScanShift.of(optic, state)
        if shift is None:
            result.unavailable_reason = SCANNER_AT_FOCUS_REASON
            return result
        shift.apply_to(terms)
    result.lens_notes, result.lens_brief_notes = _put_aberrated_lens_terms(terms, optic, state)
    # Optiland's marginal ray is positive at the stop. Welford's (and Zemax's) is positive at
    # the entrance pupil: they differ in sign where the stop is an inverted image of it (a stop
    # behind an intermediate image). The terms odd in the marginal ray (S2, S5, CT) follow it.
    if _marginal_ray_starts_below_axis(optic):
        terms[:, ODD_IN_MARGINAL_RAY] *= -1.0
    labels = surface_labels(state)
    if len(labels) != len(terms):  # a surface we did not expect: keep every row, unnamed
        labels = [f"surface {number + 1}" for number in range(len(terms))]
    in_front = surfaces_in_front(state, cut)
    on_lens = [label is not None and in_front[number] for number, label in enumerate(labels)]
    result.terms = terms[on_lens]
    result.surface_labels = [
        label for label, keep in zip(labels, on_lens) if keep and label is not None
    ]
    return result


def fill_fractions(
    aberrations,
    semi_aperture_mm: float,
    marginal: tuple[float, float],
    chief: tuple[float, float],
) -> tuple[float, float]:
    """How much of a paraxial lens with aberrations the design uses: (rho, H).

    The terms are set at the lens's rim (rho = 1) and full field (H = 1). The Seidel analysis
    sees the design's pupil and largest field instead: rho is the beam's marginal ray height over
    the semi-aperture and H the largest field's H at the lens (``aberrated_lens.paraxial_field_slope``
    over tan(full field)). ``marginal`` and ``chief`` are (height, slope arriving) at the lens, as
    for ``seidel_terms_mm``.
    """
    rho = abs(marginal[0]) / semi_aperture_mm
    tan_full_field = math.tan(math.radians(aberrations.full_field_deg))
    return rho, abs(paraxial_field_slope(marginal, chief)) / tan_full_field


def _reads_as_set(rho: float, field: float) -> bool:
    """True if the Seidel sums read the set terms as set (within ``NOTE_TOLERANCE``)."""
    return abs(rho - 1.0) < NOTE_TOLERANCE and abs(field - 1.0) < NOTE_TOLERANCE


def scale_note(
    aberrations,
    semi_aperture_mm: float,
    marginal: tuple[float, float],
    chief: tuple[float, float],
) -> str:
    """One line saying how the Seidel sums read this lens's terms ("" when they read them as set).

    With the lens as the stop the sums read W040 x rho^4, W131 x rho^3 H, W222 and W220 x
    rho^2 H^2 and W311 x rho H^3 (``fill_fractions``). Away from the stop these are the unmixed
    parts. Within 2 % of the set values there is nothing to say. The note starts in lower case,
    to follow the lens's name.
    """
    rho, field = fill_fractions(aberrations, semi_aperture_mm, marginal, chief)
    if _reads_as_set(rho, field):
        return ""
    factors = (rho**4, rho**3 * field, rho**2 * field**2, rho**2 * field**2, rho * field**3)
    reads = ", ".join(f"{name} × {factor:.2g}" for name, factor in zip(WAVE_TERM_NAMES, factors))
    away = abs(chief[0]) > STOP_TOLERANCE * semi_aperture_mm
    mixing = "; away from the stop they also mix" if away else ""
    return f"{_fill_reasons(rho, field, aberrations)}, so the sums are {reads} of the set terms{mixing}"


def brief_scale_note(
    aberrations,
    semi_aperture_mm: float,
    marginal: tuple[float, float],
    chief: tuple[float, float],
    fields_on_axis: bool = False,
) -> str:
    """A few words for the window's aberrations panel: how much of the lens and its full field
    the design uses, e.g. "Beam fills 20 % of the lens" or "Largest field 21.7° (full field
    5°)" ("" when the sums read the terms as set). The field is left out when every field is
    on the axis (``fields_on_axis``): the analysis then takes an angle of its own.
    """
    rho, field = fill_fractions(aberrations, semi_aperture_mm, marginal, chief)
    if _reads_as_set(rho, field):
        return ""
    full_deg = aberrations.full_field_deg
    field_deg = math.degrees(math.atan(field * math.tan(math.radians(full_deg))))
    field_off = not fields_on_axis and abs(field - 1.0) >= NOTE_TOLERANCE
    beam = beam_alone = ""
    if rho < 1.0 - NOTE_TOLERANCE:
        beam = f"Beam fills {rho * 100:.0f} %"
        beam_alone = f"{beam} of the lens"
    elif rho > 1.0 + NOTE_TOLERANCE:
        beam = beam_alone = f"Beam overfills the lens ({rho * 100:.0f} %)"
    if beam and field_off:
        return f"{beam}; largest field {field_deg:.1f}° (full {full_deg:g}°)"
    if beam:
        return beam_alone
    if field_off:
        return f"Largest field {field_deg:.1f}° (full field {full_deg:g}°)"
    return ""


def _fill_reasons(rho: float, field: float, aberrations) -> str:
    """Why the sums do not read the set terms, in words: the beam's fill and the field's."""
    reasons = []
    if rho < 1.0 - NOTE_TOLERANCE:
        reasons.append(f"the beam fills {rho * 100:.0f} % of the lens")
    elif rho > 1.0 + NOTE_TOLERANCE:
        reasons.append(f"the beam is {rho * 100:.0f} % of the lens's radius")
    if abs(field - 1.0) >= NOTE_TOLERANCE:
        full_deg = aberrations.full_field_deg
        field_deg = math.degrees(math.atan(field * math.tan(math.radians(full_deg))))
        reasons.append(
            f"the largest field is {field_deg:.1f}° at the lens (full field {full_deg:g}°)"
        )
    return " and ".join(reasons)


def field_angle_at_element_deg(state: OpticalState, element_index: int) -> float:
    """The field angle (degrees, from the axis) of the design's largest field at a paraxial lens,
    in the system the Seidel analysis sets up (its stop, pupil and largest field): the angle of
    the light seen from the lens's centre (``aberrated_lens.paraxial_field_slope``), which is the
    chief ray's at the stop; 0 if it has none. A lens's full field of this angle reads H = 1.
    """
    optic, _ = _paraxial_system(state)
    surface = state.surface_range(element_index)[0]  # the lens's one surface; the object is 0
    heights, slopes = _ray(optic.paraxial.marginal_ray())
    chief_heights, chief_slopes = _chief_ray(optic, state)
    field_slope = paraxial_field_slope(
        (heights[surface], slopes[surface - 1]), (chief_heights[surface], chief_slopes[surface - 1])
    )
    return float(np.degrees(np.arctan(abs(field_slope))))


def _ray(ray) -> tuple[np.ndarray, np.ndarray]:
    """A paraxial ray of Optiland's as plain arrays: its height at each surface and its slope
    behind it (the object is surface 0)."""
    heights, slopes = (np.asarray(each, dtype=float).ravel() for each in ray)
    return heights, slopes


def _chief_ray(optic, state: OpticalState) -> tuple[np.ndarray, np.ndarray]:
    """The chief ray's heights and slopes (``_ray``): Optiland's, or with the fast scanner
    behind a lens the scanned beam's (``_ScanShift``)."""
    shift = _ScanShift.of(optic, state) if scanners.scanner_behind_lens(state) else None
    return _ray(optic.paraxial.chief_ray()) if shift is None else shift.chief_ray(optic)


@dataclass(frozen=True)
class _ScanShift:
    """From the terms with Optiland's chief ray to those of the beam a scanner behind a lens
    turns (module docstring).

    Behind the scanner the scanned beam's chief ray (height, slope) is some
    ``field_scale * (chief + shift * marginal)``: any paraxial ray is a sum of the marginal and
    chief rays. It has height 0 and slope tan(largest scan angle) as it leaves the scanner, which
    gives the two numbers. In front of the scanner it is the axis.
    """

    scanner_surface: int  # its number in the Optiland system; the object is 0
    field_scale: float
    shift: float

    @classmethod
    def of(cls, optic, state: OpticalState) -> _ScanShift | None:
        """The shift for the design's fast scanner; None if the beam has no width there (the
        scanner is at a focus, where turning the beam does not move the image)."""
        mirror = scanners.fast_mirror(state)
        surface = state.surface_range(state.elements.index(mirror))[0]
        heights, slopes = _ray(optic.paraxial.marginal_ray())
        chief_heights, chief_slopes = _ray(optic.paraxial.chief_ray())
        height, slope = heights[surface], slopes[surface]
        if abs(height) < SMALLEST_BEAM_SHARE * np.abs(heights[1:]).max():
            return None
        shift = -chief_heights[surface] / height
        slope_now = chief_slopes[surface] + shift * slope
        scan_slope = math.tan(math.radians(default_max_angle_deg(state)))
        return cls(surface, float(scan_slope / slope_now), float(shift))

    def chief_ray(self, optic) -> tuple[np.ndarray, np.ndarray]:
        """The scanned beam's chief ray, as ``_ray``."""
        marginal, chief = _ray(optic.paraxial.marginal_ray()), _ray(optic.paraxial.chief_ray())
        heights, slopes = (
            self.field_scale * (of_chief + self.shift * of_marginal)
            for of_chief, of_marginal in zip(chief, marginal, strict=True)
        )
        heights[: self.scanner_surface + 1] = 0.0
        slopes[: self.scanner_surface] = 0.0
        return heights, slopes

    def apply_to(self, terms: np.ndarray) -> None:
        """Change the terms (a row per surface from surface 1, ``TERM_NAMES``) to the scanned
        beam's, by the stop-shift formulas (Welford, "Aberrations of Optical Systems", ch. 8)."""
        s1, s2, s3, s4, s5, axial, lateral = terms[self.scanner_surface :].T.copy()
        scale, shift = self.field_scale, self.shift
        terms[self.scanner_surface :] = np.column_stack(
            [
                s1,
                scale * (s2 + shift * s1),
                scale**2 * (s3 + 2.0 * shift * s2 + shift**2 * s1),
                scale**2 * s4,
                scale**3 * (s5 + shift * (3.0 * s3 + s4) + 3.0 * shift**2 * s2 + shift**3 * s1),
                axial,
                scale * (lateral + shift * axial),
            ]
        )
        terms[: self.scanner_surface, FIELD_TERMS] = 0.0


def _marginal_ray_starts_below_axis(optic) -> bool:
    """True if Optiland's paraxial marginal ray leaves the object heading below the axis: it
    is below at the first surface (a collimated beam's height, or a point's ray at a positive
    distance), or, with the object on the first surface, its slope there is negative."""
    heights, slopes = (
        np.asarray(each, dtype=float).ravel() for each in optic.paraxial.marginal_ray()
    )
    first = heights[1] if heights[1] != 0.0 else slopes[0]
    return bool(first < 0.0)


def _curved_mirror_terms(
    marginal: tuple[float, float, float],
    chief: tuple[float, float, float],
    index: float,
    curvature_per_mm: float,
    conic: float,
    invariant: float,
) -> np.ndarray:
    """The Seidel terms S1 to S5 (mm, Welford's sign) of a curved mirror (#381).

    ``marginal`` and ``chief`` are each ray's (height, slope arriving, slope leaving) in the
    unfolded system, ``index`` that of the medium the mirror is in, ``curvature_per_mm`` the
    face's as the light arriving sees it (Optiland's 1 / radius: negative for a concave
    mirror) and ``invariant`` Optiland's Lagrange invariant of the system.

    The real mirror is a surface with n' = -n behind which the slopes are turned over
    (u' = -u'_unfolded); in those terms, as for any surface (Welford, "Aberrations of Optical
    Systems", ch. 8), with A = n i, i = c h + u, and the same for the chief ray (Abar, ibar):

    - S1 = -A^2 h d(u/n), S2 = -A Abar h d(u/n), S3 = -Abar^2 h d(u/n), S4 = -H^2 c d(1/n);
    - S5 = n (n' - n) / n' hbar (ubar' + ibar) i ibar + H (ubar'^2 - ubar^2), the form of
      Optiland's own (it needs no division by A, which is 0 for a mirror seen from its
      centre of curvature);
    - the conic adds (n' - n) K c^3 h^p hbar^q to S1, S2, S3, S5 (p, q = 4 0, 3 1, 2 2, 1 3).

    For a mirror at its stop, light from infinity, S1 = -2 n c^3 h^4 (1 + K): 0 for a
    paraboloid, and W040 = S1 / 8 = h^4 / (4 R^3) for a sphere in air.
    """
    height, slope, unfolded_slope_after = marginal
    chief_height, chief_slope, unfolded_chief_slope_after = chief
    index_after = -index
    slope_after, chief_slope_after = -unfolded_slope_after, -unfolded_chief_slope_after
    incidence = curvature_per_mm * height + slope
    chief_incidence = curvature_per_mm * chief_height + chief_slope
    refraction = index * incidence
    chief_refraction = index * chief_incidence
    slope_step = slope_after / index_after - slope / index
    index_step = index_after - index
    conic_step = index_step * conic * curvature_per_mm**3
    s1 = -(refraction**2) * height * slope_step + conic_step * height**4
    s2 = (
        -refraction * chief_refraction * height * slope_step + conic_step * height**3 * chief_height
    )
    s3 = -(chief_refraction**2) * height * slope_step + conic_step * height**2 * chief_height**2
    s4 = -(invariant**2) * curvature_per_mm * (1.0 / index_after - 1.0 / index)
    s5 = (
        index
        * index_step
        / index_after
        * chief_height
        * (chief_slope_after + chief_incidence)
        * incidence
        * chief_incidence
        + invariant * (chief_slope_after**2 - chief_slope**2)
        + conic_step * height * chief_height**3
    )
    return np.array([s1, s2, s3, s4, s5])


def _put_curved_mirror_terms(terms: np.ndarray, optic, state: OpticalState) -> None:
    """Make the row of each curved mirror on the axis its own terms (``_curved_mirror_terms``),
    with no colour: Optiland's row for the unfolded thin element is meaningless."""
    marginal_heights, marginal_slopes = _ray(optic.paraxial.marginal_ray())
    chief_heights, chief_slopes = _ray(optic.paraxial.chief_ray())
    indices = np.abs(np.asarray(optic.surfaces.n(optic.primary_wavelength), dtype=float)).ravel()
    invariant = float(np.asarray(optic.paraxial.invariant()).ravel()[0])
    for element_index, element in enumerate(state.elements):
        if not (isinstance(element, PlacedMirror) and element.is_curved):
            continue
        surface = state.surface_range(element_index)[0]  # its one surface; the object is 0
        geometry = optic.surfaces.surfaces[surface].geometry
        terms[surface - 1, :] = 0.0
        terms[surface - 1, :5] = _curved_mirror_terms(
            (marginal_heights[surface], marginal_slopes[surface - 1], marginal_slopes[surface]),
            (chief_heights[surface], chief_slopes[surface - 1], chief_slopes[surface]),
            indices[surface - 1],
            1.0 / float(geometry.radius),
            float(geometry.k),
            invariant,
        )


def ideal_lens_colour_terms(
    marginal: tuple[float, float, float],
    chief: tuple[float, float, float],
    index_change: tuple[float, float],
) -> tuple[float, float]:
    """The axial and lateral colour (CL, CT, mm, Zemax's sign) of an ideal lens (#232).

    ``marginal`` and ``chief`` are each ray's (height, slope arriving, slope leaving) at the
    lens, at the primary wavelength; ``index_change`` is (dn, dn'): the index of the medium in
    front of and behind the lens at the shortest wavelength less that at the longest.

    The lens bends a ray as n' u' = n u - y / f, so between the wavelengths a ray arriving with
    the same slope leaves with its slope changed by n' du' = dn u - dn' u'. Welford's colour
    terms of a surface are -h n' du' (marginal ray) and -h n' dubar' (chief ray): for a
    refracting surface, where n' i' = n i, that is his h n i (dn'/n' - dn/n) and its chief-ray
    twin. Zemax's, used here, are minus those: CL = h (dn u - dn' u') and
    CT = h (dn ubar - dn' ubar'), 0 in air.
    """
    height, slope, slope_after = marginal
    _chief_height, chief_slope, chief_slope_after = chief
    index_step, index_step_after = index_change
    axial = height * (index_step * slope - index_step_after * slope_after)
    lateral = height * (index_step * chief_slope - index_step_after * chief_slope_after)
    return axial + 0.0, lateral + 0.0  # + 0.0: no "-0" in the tables


def _put_ideal_lens_terms(
    terms: np.ndarray, optic, state: OpticalState, colour_wavelengths_nm: tuple[float, float]
) -> None:
    """Make the row of each ideal (paraxial) lens its own terms (#232): S1 to S5 are 0, as it
    images every plane perfectly in the trace (module docstring), and the colour is that of the
    media on either side (``ideal_lens_colour_terms``). Optiland's row would treat it as a flat
    refracting surface (a stray distortion term, and the interface's terms in a medium)."""
    if not any(lens.is_ideal_thin_lens for lens in state.lenses):
        return
    marginal_heights, marginal_slopes = _ray(optic.paraxial.marginal_ray())
    chief_heights, chief_slopes = _ray(optic.paraxial.chief_ray())
    shortest_um, longest_um = (wavelength_nm * 1e-3 for wavelength_nm in colour_wavelengths_nm)
    index_steps = (
        np.abs(np.asarray(optic.surfaces.n(shortest_um), dtype=float)).ravel()
        - np.abs(np.asarray(optic.surfaces.n(longest_um), dtype=float)).ravel()
    )
    for element_index, element in enumerate(state.elements):
        if not (isinstance(element, PlacedLens) and element.is_ideal_thin_lens):
            continue
        surface = state.surface_range(element_index)[0]  # its one surface; the object is 0
        terms[surface - 1, :] = 0.0
        terms[surface - 1, 5:] = ideal_lens_colour_terms(
            (marginal_heights[surface], marginal_slopes[surface - 1], marginal_slopes[surface]),
            (chief_heights[surface], chief_slopes[surface - 1], chief_slopes[surface]),
            (index_steps[surface - 1], index_steps[surface]),
        )


def _put_aberrated_lens_terms(
    terms: np.ndarray, optic, state: OpticalState
) -> tuple[dict[int, tuple[str, str]], dict[int, str]]:
    """Add to the row of each paraxial lens with aberrations (#323) its dialled terms, as the
    design's paraxial rays meet it (``aberrated_lens.seidel_terms_mm``). The row is already its
    ideal lens's (``_put_ideal_lens_terms``): S1 to S5 are 0, so only the dialled ones count.

    Returns each lens's note on how its terms are read, at length and in a few words
    (``SeidelResult.lens_notes``, ``lens_brief_notes``).
    """
    marginal_heights, marginal_slopes = _ray(optic.paraxial.marginal_ray())
    chief_heights, chief_slopes = _chief_ray(optic, state)
    notes: dict[int, tuple[str, str]] = {}
    brief_notes: dict[int, str] = {}
    on_axis = all(chief_ray_angle_deg(state, light) == 0.0 for light in state.fields)
    for index, element in enumerate(state.elements):
        if not (isinstance(element, PlacedLens) and element.aberrations is not None):
            continue
        surface = state.surface_range(index)[0]  # its one surface; the object is surface 0
        marginal = (marginal_heights[surface], marginal_slopes[surface - 1])
        chief = (chief_heights[surface], chief_slopes[surface - 1])
        terms[surface - 1, :5] += seidel_terms_mm(
            element.aberrations, element.semi_aperture, marginal, chief
        )
        has_terms = any(element.aberrations.coefficients_um())
        note = scale_note(element.aberrations, element.semi_aperture, marginal, chief)
        if note and has_terms:  # a lens with every term 0 reads as set however it is filled
            notes[index] = (element.name, note)
            brief_notes[index] = brief_scale_note(
                element.aberrations, element.semi_aperture, marginal, chief, on_axis
            )
    return notes, brief_notes


def surfaces_in_front(state: OpticalState, cut: OpticalState | None) -> list[bool]:
    """For each surface ``surface_labels`` gives, whether it is in the design ``cut`` (the one
    cut off at the evaluation plane from ``state``); all True with no ``cut``."""
    kept = set() if cut is None else {id(element) for element in cut.elements}
    flags: list[bool] = []
    for element in state.elements:
        if element.surface_count:
            count = len(_element_labels(element))
            flags += [cut is None or id(element) in kept] * count
    return flags


def _unavailable_reason(state: OpticalState, cut: OpticalState | None = None) -> str:
    """Why the design has no Seidel coefficients ("" if it has). Only the lenses in front of
    the evaluation plane (in ``cut``) must have terms: a datasheet objective or a black box
    behind it does not matter to the rows kept (#276)."""
    if not state.focusing_elements:
        return NO_LENS_REASON
    kept = None if cut is None else {id(element) for element in cut.elements}
    in_front = [lens for lens in state.lenses if kept is None or id(lens) in kept]
    if any(lens.is_objective for lens in in_front):
        return OBJECTIVE_REASON
    if any(lens.is_black_box for lens in in_front):
        return BLACK_BOX_REASON
    if any(
        isinstance(element, PlacedMirror)
        and element.is_off_axis
        and (kept is None or id(element) in kept)
        for element in state.elements
    ):
        return OFF_AXIS_MIRROR_REASON
    if has_afocal_output(state):
        return AFOCAL_REASON
    return why_no_sweep(state)


def _paraxial_system(state: OpticalState):
    """The Optiland system with its own pupil and the design's largest field, and that field
    in words. Tilted plates count as straight, as in every paraxial value."""
    state = as_centred(state)
    selected = state.selected_field
    largest_deg = default_max_angle_deg(state)
    if isinstance(selected, BeamField):
        return build_optic_for_beam(state, selected, field_angles=[largest_deg]), (
            f"{largest_deg:g} deg"
        )
    assert isinstance(selected, ObjectPoint)
    heights_mm = [field_height_mm(light) for light in state.fields]
    largest_mm = max(heights_mm)
    if largest_mm == 0.0:  # every point on the axis: the default angle, as the sweeps
        largest_mm = source_to_lens_mm(state) * float(np.tan(np.radians(largest_deg)))
    optic = build_optic_for_object(state, selected, field_heights_mm=[largest_mm])
    return optic, f"{largest_mm:.3g} mm object height"


def surface_labels(state: OpticalState) -> list[str | None]:
    """A label for each surface of the Optiland system between the object and the image, as
    ``optic_builder`` adds them: the lens's name and which surface it is, a curved mirror's
    name, or None for the flat air surface of a set aperture, obstruction or fold mirror."""
    labels: list[str | None] = []
    for element in state.elements:
        if element.surface_count:  # an open aperture is left out of the system
            labels += _element_labels(element)
    return labels


def _element_labels(element) -> list[str | None]:
    """The labels of one element's surfaces (see ``surface_labels``)."""
    if isinstance(element, PlacedMirror) and element.is_curved:
        return [element.name]
    if isinstance(element, (PlacedAperture, PlacedMirror, PlacedObstruction)):
        return [None]
    if isinstance(element, PlacedCubeSection):
        return [None] * element.surface_count  # a cage cube's openings (#450)
    if element.is_paraxial:
        return [element.name]
    assert isinstance(element, PlacedLens)
    count = len(element.surfaces_in_use())
    if count == 2:
        return [f"{element.name} front", f"{element.name} back"]
    return [f"{element.name} s{number + 1}" for number in range(count)]
