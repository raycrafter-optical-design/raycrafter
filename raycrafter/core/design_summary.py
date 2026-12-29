"""The summary of a design: its first-order properties and the size of its spots.

One function, ``compute_design_summary``, so that ``Bench.summary`` (the Python API) and the
MCP tool ``get_summary`` cannot disagree (#520). It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from raycrafter.core import analysis, availability, focusing
from raycrafter.core.arm_clashes import clash_warnings
from raycrafter.core.beam_profile import airy_name, airy_note
from raycrafter.core.black_box_notes import black_box_warnings
from raycrafter.core.clear_aperture import light_outside
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.detector_parts import housing_warnings
from raycrafter.core.evaluation_plane import evaluated_state, evaluation_z
from raycrafter.core.glass_path import extrapolated_index_warnings
from raycrafter.core.immersion import immersion_warnings
from raycrafter.core.light_guide_image import compute_core_image
from raycrafter.core.plot_geometry import outside_clear_warnings
from raycrafter.core.polarisation import polarisation_warnings
from raycrafter.core.scanner_parts import scanner_warnings
from raycrafter.core.spots import airy_ring, drawn_rays_launched, single_airy_radius
from raycrafter.core.state import OpticalState


@dataclass(frozen=True)
class DesignSummary:
    """First-order properties and spot sizes of the design, as returned by ``Bench.summary``.

    With a light guide (#330) there are no spots of single points, which are emitters of one
    source and no fields of their own: the per-field lists are empty, and
    ``core_image_rms_radius_um`` and ``core_image_centroid_mm`` give the image of its whole
    core (``light_guide_image``).

    A value is NaN when it cannot be computed because no light gets through, and the
    first-order values are None when there are no lenses.

    The first-order properties and the f-number are those of the whole design; with a
    cylindrical lens, those of its y-z section alone (``OpticalModel.compute_section_summaries``
    gives both sections, #365). The spot sizes and the chief ray are those of the evaluation
    plane while it is separate from the image plane (``evaluation_plane_z_mm``), as for the
    spots and every other image-plane analysis (#282); otherwise of the image plane.

    Attributes
    ----------
    effective_focal_length_mm, back_focal_length_mm : float or None
        Of the whole lens train; the back focal length is measured from the last vertex.
        Both are infinite for an afocal system, such as a beam expander, or one that is
        afocal but for a small error in its spacing.
    magnification : float or None
        Paraxial magnification from the object plane to the image plane, for a finite
        object; None for beams (an object at infinity).
    f_number : float or None
        Focal length over the width of the beam that gets through every lens, for the
        selected field; None for a finite object or an afocal system. Where nothing clips
        the beam, it is Zemax's image-space F/# (EFL over the entrance pupil, for an object
        at infinity), not the working F/# (1 / (2 n' sin theta')), which differs for a beam
        with vergence or a large aperture. A lens rim, aperture or fold mirror that clips the
        beam makes it larger (the clipped beam counts as the round beam of the same area),
        whereas Zemax takes the whole beam and ignores apertures unless Float By Stop Size is
        on. See the `clipped_negative_lens` page of the evaluation:
        https://raycrafter.org/evaluation/designs/from_raycrafter/clipped_negative_lens/HTML_summary/index.html
    transmitted_beam_diameter_mm : float or None
        How much of the selected field's beam gets through every lens; None as for the
        f-number.
    beam_is_clipped : bool or None
        True if a lens rim cuts the selected field's beam; None as for the f-number.
    image_z_mm : float
        Where the image plane is.
    rms_spot_radius_um : list of float
        RMS spot radius at the evaluation plane (the image plane unless
        ``evaluation_plane_z_mm`` is given), one per field.
    airy_radius_um : list of float or None
        Airy disc radius, one per field; with Gaussian light (#139) the *equivalent* Airy
        radius, ``airy_radius_name``: that of an evenly lit pupil whose spot is as wide (FWHM) as
        the Gaussian pupil's, that pupil being the light that gets through (#506;
        ``beam_profile.airy_scale``; aberrations and obstructions ignored). None for a field that is not focused
        (parallel light reaching the evaluation plane), and for every field of a design with a cylindrical lens, whose
        Airy ring is an ellipse (``airy_half_widths_um``).
    airy_half_widths_um : list of tuple of float, or None
        The half widths (x, y) of each field's first dark ring, which is an ellipse with a
        cylindrical lens (#477) and a circle (x = y = ``airy_radius_um``) otherwise; None as
        for ``airy_radius_um`` where a section is not focused.
    airy_radius_name : str
        "Airy radius", or "Equivalent Airy radius" with Gaussian light.
    chief_ray_image_mm : list of tuple of float
        Where each field's chief ray meets the evaluation plane (the image plane unless
        ``evaluation_plane_z_mm`` is given), (x, y): the real image height. NaN if the chief
        ray is blocked.
    warnings : list of str
        For each field with rays outside the beam a black box (a Whitebox part) was fitted to,
        a sentence saying so: those rays are not traced on, so they are missing from the spot,
        though the lens itself may pass them; and for each immersion objective whose front's
        gap holds another medium than its design's, a sentence saying so (#318). And for each
        lens with 1 % or more of a field's light outside the clear aperture its vendor states,
        how much: it is traced on, but a mount may block it (#145). And for each element that
        stands inside the housing of a named detector, how far (#593).
    evaluation_plane_z_mm : float or None
        z of the evaluation plane while it is separate from the image plane (``image_z_mm``),
        where the spot sizes and the chief ray are taken; None while it is the image plane.
    rays_transmitted : list of int
        How many rays of each field's drawn pattern get through.
    rays_launched : list of int
        How many of them were part of the beam: fewer than the whole pattern where a scanner's
        face cuts the beam to its own outline, as rays that pass beside it are no light lost.
    core_image_rms_radius_um : float or None
        With a light guide, the RMS radius of the image of its core (at the evaluation plane
        while that is separate), NaN with no light; None without a light guide.
    core_image_centroid_mm : tuple of float, or None
        That image's centroid (x, y); None without a light guide.
    """

    effective_focal_length_mm: float | None
    back_focal_length_mm: float | None
    magnification: float | None
    f_number: float | None
    transmitted_beam_diameter_mm: float | None
    beam_is_clipped: bool | None
    image_z_mm: float
    rms_spot_radius_um: list[float]
    airy_radius_um: list[float | None]
    chief_ray_image_mm: list[tuple[float, float]]
    warnings: list[str] = field(default_factory=list)
    evaluation_plane_z_mm: float | None = None
    airy_half_widths_um: list[tuple[float, float] | None] = field(default_factory=list)
    airy_radius_name: str = "Airy radius"  # "Equivalent Airy radius" with Gaussian light
    rays_transmitted: list[int] = field(default_factory=list)
    rays_launched: list[int] = field(default_factory=list)
    core_image_rms_radius_um: float | None = None
    core_image_centroid_mm: tuple[float, float] | None = None


def compute_design_summary(
    state: OpticalState,
    fast_trace: analysis.FastTrace | None = None,
    evaluated_trace: analysis.FastTrace | None = None,
) -> DesignSummary:
    """The summary of a design (``DesignSummary`` says what each value is).

    The first-order properties are those of the whole design; the spots, chief rays and core
    image follow the evaluation plane (#282). ``fast_trace`` and ``evaluated_trace`` are
    traces already made of the design and of it cut at the evaluation plane
    (``evaluated_state``), to spare tracing them again.
    """
    if fast_trace is None:
        fast_trace = analysis.trace_fast(state)
    first_order, f_number = availability.first_order(
        state, fast_trace.summary, compute_collimation(state)
    )
    # The one trace above while the evaluation plane is the image plane, else that of the
    # design cut off at it.
    evaluated = evaluated_state(state)
    if evaluated is state:
        evaluated_trace = fast_trace
    elif evaluated_trace is None:
        evaluated_trace = analysis.trace_fast(evaluated)

    # A light guide's points are no fields of their own: its core image stands in (#331).
    guide = state.light_guide is not None
    spots = [] if guide else evaluated_trace.spots
    chief_rays = [] if guide else evaluated_trace.chief_ray_image_points
    core_image = compute_core_image(evaluated) if guide else None

    # Collimated light that comes to no focus has an NA of almost 0, so 0.61 lambda / NA would
    # give a meaningless ring tens of mm wide (a beam expander's output, #562): no ring.
    focused = [
        not focusing.is_collimated(spot) or focusing.real_focus_z(evaluated, spot) is not None
        for spot in spots
    ]
    airy_radii_mm = [
        single_airy_radius(state, spot) if is_focused else None
        for spot, is_focused in zip(spots, focused)
    ]
    airy_rings = [  # an ellipse with a cylinder (#477)
        airy_ring(state, spot) if is_focused else None for spot, is_focused in zip(spots, focused)
    ]

    def plain(value) -> float | None:  # NumPy scalars print badly; None stays None
        return None if value is None else float(value)

    return DesignSummary(
        effective_focal_length_mm=plain(first_order and first_order.effective_focal_length),
        back_focal_length_mm=plain(first_order and first_order.back_focal_length),
        magnification=plain(first_order and first_order.magnification),
        f_number=plain(f_number and f_number.f_number),
        transmitted_beam_diameter_mm=plain(f_number and f_number.transmitted_beam_diameter),
        beam_is_clipped=None if f_number is None else bool(f_number.beam_is_clipped),
        image_z_mm=float(state.image_z),
        rms_spot_radius_um=[float(spot.rms_radius) * 1000.0 for spot in spots],
        airy_radius_um=[plain(radius and radius * 1000.0) for radius in airy_radii_mm],
        chief_ray_image_mm=[(float(x), float(y)) for x, y in chief_rays],
        warnings=black_box_warnings(evaluated)
        + immersion_warnings(state)
        + scanner_warnings(state)
        + extrapolated_index_warnings(state)
        + clash_warnings(state)
        + housing_warnings(state)
        + polarisation_warnings(evaluated)
        + outside_clear_warnings(
            state, light_outside(state) if fast_trace.lit_outside_clear else []
        ),
        evaluation_plane_z_mm=plain(evaluation_z(state)),
        airy_half_widths_um=[
            None if ring is None else (ring.x_mm * 1000.0, ring.y_mm * 1000.0)
            for ring in airy_rings
        ],
        airy_radius_name=airy_name(airy_note(state)),
        rays_transmitted=[int(spot.pattern_rays_through) for spot in spots],
        rays_launched=[]
        if guide
        else [drawn_rays_launched(state, light) for light in state.fields],
        core_image_rms_radius_um=None if core_image is None else core_image.rms_radius_um,
        core_image_centroid_mm=None
        if core_image is None
        else (core_image.centroid_x_mm, core_image.centroid_y_mm),
    )
