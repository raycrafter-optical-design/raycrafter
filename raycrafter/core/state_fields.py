"""The fields of the bench state: beams, object points, their colours and profile, and the light
guide (a fibre's end) that stands in for them. Re-exported by ``raycrafter.core.state``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import NamedTuple

DEFAULT_WAVELENGTH_NM = 555.0  # green, where the eye is most sensitive


class PolarisationKind(StrEnum):
    """How the light leaves the source (``raycrafter.core.polarisation``, #592)."""

    UNPOLARISED = "unpolarised"
    LINEAR = "linear"
    RIGHT_CIRCULAR = "right_circular"  # clockwise, as seen looking back at the source
    LEFT_CIRCULAR = "left_circular"


@dataclass(frozen=True)
class SourcePolarisation:
    """The polarisation of the light of every field (#592). It changes how much light goes where,
    not where the rays go.

    Attributes
    ----------
    kind : PolarisationKind
        Unpolarised, the default, for every design that says nothing else.
    angle_deg : float
        Of linear light: the direction its electric field swings along, from +x towards +y, 0 up
        to 180 (90, the default, is up in the side view). Always 90 for the other kinds.
    """

    kind: PolarisationKind = PolarisationKind.UNPOLARISED
    angle_deg: float = 90.0


class BeamProfile(StrEnum):
    """How bright a beam is across itself (see ``raycrafter.core.beam_profile``)."""

    UNIFORM = "uniform"
    GAUSSIAN = "gaussian"


class ColourRule(StrEnum):
    """How the fields are coloured (see ``raycrafter.core.field_colours``)."""

    WAVELENGTH = "wavelength"
    ANGLE = "angle"  # for object points: their position
    OFFSET = "offset"  # beams only
    CUSTOM = "custom"  # each field's own colour


class _FieldWavelength:
    """What both kinds of field share about their wavelength.

    Mixed into ``BeamField`` and ``ObjectPoint``, which each have ``wavelength_nm``.
    """

    wavelength_nm: float

    @property
    def wavelength_um(self) -> float:
        """Wavelength in micrometres, as Optiland wants it."""
        return self.wavelength_nm / 1000.0


@dataclass(frozen=True)
class VignettingFactors:
    """Zemax's vignetting factors of one field: which part of the pupil its rays are taken from.

    Zemax maps the normalised pupil coordinates (px, py) of a field to the entrance pupil as
    compressed by ``compress_x`` and ``compress_y`` (0: not at all, 0.25: a quarter narrower),
    rotated by ``angle_deg`` and then moved by ``decenter_x`` and ``decenter_y`` (in pupil
    radii): px' = ``decenter_x`` + (1 - ``compress_x``) px, py' likewise. The designer of a file
    sets them to the light that gets through, as a shortcut for tracing it; RayCrafter finds
    that light itself (``raycrafter.core.pupil_fit``), so it only keeps them for a design
    that came with them (a ZMX file) and so reproduces the pupil the file's own numbers are
    for. The default does nothing. See ``field_launch.vignetted_pupil``.

    Attributes
    ----------
    decenter_x, decenter_y : float
        Zemax's VDX and VDY.
    compress_x, compress_y : float
        Zemax's VCX and VCY.
    angle_deg : float
        Zemax's VAN (degrees), the tilt of the compression's axes: not checked in Zemax.
    """

    decenter_x: float = 0.0
    decenter_y: float = 0.0
    compress_x: float = 0.0
    compress_y: float = 0.0
    angle_deg: float = 0.0

    @property
    def is_default(self) -> bool:
        """True if every factor is 0: the whole pupil, as Zemax does without them."""
        return not any(
            (self.decenter_x, self.decenter_y, self.compress_x, self.compress_y, self.angle_deg)
        )


@dataclass
class BeamField(_FieldWavelength):
    """One beam of light entering the bench from the left (a "field").

    The beam is defined where it crosses the source plane (``OpticalState.source_z``): there
    it is ``diameter_mm`` wide, its centre is ``offset_mm`` above the axis (and ``offset_x_mm``
    to the side), and it travels at ``angle_deg`` (and ``angle_x_deg``) with
    ``vergence_dioptres``. By default the source plane is at the first lens's front vertex and
    moves with it.

    Attributes
    ----------
    diameter_mm : float
        Beam diameter at the source plane.
    angle_deg : float
        Angle of the beam's central ray in y, in degrees (positive rises). With ``angle_x_deg``
        0 this is its angle to the axis. The slopes in y and x are tan(``angle_deg``) and
        tan(``angle_x_deg``), as Zemax's field angles are, so the direction is
        (tan(``angle_x_deg``), tan(``angle_deg``), 1) normalised.
    angle_x_deg : float
        The same in x, out of the side view (positive goes to +x). A galvo imported from a ZMX
        file sets it (#210: a tilted mirror's beams leave sideways too, which bows the scan
        line), or a script (``Bench.set_field``); 0 for any other beam. Analyses that swing or
        compare angles use the angle to the axis (``angle_to_axis_deg``).
    vergence_dioptres : float
        Dioptres (1/m): positive is converging, negative diverging, zero collimated.
    offset_mm : float
        Height of the beam centre above the axis at the source plane.
    offset_x_mm : float
        Its position to the side (x) at the source plane; with ``angle_x_deg``, what a beam
        that pivots on a mirror off the axis needs.
    wavelength_nm : float
        Wavelength the beam is traced at.
    colour : str or None
        The user's own hex colour for the beam, or None for the colour of its wavelength.
        Used only under ``ColourRule.CUSTOM``.
    round_across_beam : bool
        False (the default): the beam is round in the source plane, so a tilted beam is cos(angle)
        narrower across itself in y, as when a round iris at right angles to the axis cuts it
        (and as Zemax treats an ordinary field angle). True: the beam is round across itself,
        as a laser beam stays after a mirror: ``diameter_mm`` is measured at right angles to
        the beam, so in the source plane the rays fill an ellipse about the beam's centre,
        ``diameter_mm`` wide across the tilt's projection on the plane and
        ``diameter_mm`` / cos(angle to the axis) along it. It has no
        effect while the fields fill the stop (``OpticalState.fields_fill_stop``): the stop then
        sets the beam.
    vignetting : VignettingFactors
        Which part of the pupil the beam's rays fill (#222): Zemax's vignetting factors, kept
        for a design imported from a ZMX file; the default is the whole pupil. Not editable
        in the window.
    pivot_z_mm : float or None
        Where (z, mm) the beam's central ray crosses the axis, for a beam aimed to pass
        through a point such as Zemax's entrance pupil (``offset_mm`` is then
        -(``pivot_z_mm`` - source z) tan(angle)). ``fields.swung_to_angle`` keeps it, so a
        sweep of angles pivots there (#224). None (the default): the offset is kept as it is.
        Editing the offset clears it.
    scan_angles_deg : tuple of float
        The optical angle (degrees) of each scanning mirror part way along the path for this
        field (#375), in the order the light meets them (``scanners.scanning_mirrors``); empty
        without one. Made by ``scanners``, as is every field while there is a scanner.
    """

    diameter_mm: float = 10.0
    angle_deg: float = 0.0
    vergence_dioptres: float = 0.0
    offset_mm: float = 0.0
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM
    colour: str | None = None
    round_across_beam: bool = False
    angle_x_deg: float = 0.0
    offset_x_mm: float = 0.0
    vignetting: VignettingFactors = field(default_factory=VignettingFactors)
    pivot_z_mm: float | None = None
    scan_angles_deg: tuple[float, ...] = ()

    @property
    def angle_to_axis_deg(self) -> float:
        """The angle (0 to 90 degrees) between the central ray and the axis, whichever way it
        leans: tan of it is the hypotenuse of the slopes in x and y."""
        return math.degrees(
            math.atan(
                math.hypot(
                    math.tan(math.radians(self.angle_x_deg)), math.tan(math.radians(self.angle_deg))
                )
            )
        )


class SetAsideSource(NamedTuple):
    """The source plane before and after switching to object points moved it."""

    z: float
    locked: bool
    gap_mm: float  # to the first lens, before the move
    moved_z: float
    moved_locked: bool


@dataclass(frozen=True)
class PointInTissue:
    """Where an object point of a tissue phantom's emitter really is: inside the tissue, whose
    top its light is refracted at (``emitter_points``). Its rays are launched on the source plane,
    where they are above the tissue (``field_launch``).

    Attributes
    ----------
    depth_mm : float
        How far below the source plane the point is.
    index : float
        The tissue's refractive index.
    cone_about_axis : bool
        Whether the point's cone is about the axis, as an objective takes it, rather than about
        the direction to the middle of the first lens.
    """

    depth_mm: float
    index: float
    cone_about_axis: bool = False

    def apparent_depth_mm(self, index_above: float) -> float:
        """How deep it looks, near the axis, from a medium of this index above the tissue."""
        return self.depth_mm * index_above / self.index


@dataclass
class ObjectPoint(_FieldWavelength):
    """One point of a finite object, at the source plane, lighting the lenses (a "field").

    This is the other kind of field: the point at ``height_x_mm``, ``height_y_mm`` on the
    source plane (``OpticalState.source_z``, which is then the object plane) sends out a cone
    of rays whose on-axis marginal ray has half-angle asin(``numerical_aperture`` / n), n being
    the index of the medium the point is in (air: 1; see ``raycrafter.core.media``). The rays
    are launched as Zemax does: each goes to a point of the entrance pupil, the plane of the
    first lens's front, which they fill evenly in height (``field_launch.launch_from_point``). The
    chief ray is aimed at the centre of the first lens. A design has either beams or object points, never
    both (``OpticalState.has_finite_object``).

    Attributes
    ----------
    height_x_mm, height_y_mm : float
        Position of the point on the object plane, from the axis (positive y is up in the
        side view; x is out of it).
    numerical_aperture : float
        Object-space NA, n times the sine of the half-angle of the on-axis cone; above 0 and
        below n.
    wavelength_nm : float
        Wavelength the rays are traced at.
    colour : str or None
        The user's own hex colour for the point's rays, or None for the colour of their
        wavelength. Used only under ``ColourRule.CUSTOM``.
    scan_angles_deg : dict
        As for ``BeamField``.
    in_tissue : PointInTissue or None
        How deep below the source plane the point is in a tissue phantom, and in what index; None
        (the default) for a point on the source plane. Made from the emitter, so not saved.
    """

    height_x_mm: float = 0.0
    height_y_mm: float = 0.0
    numerical_aperture: float = 0.1
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM
    colour: str | None = None
    scan_angles_deg: tuple[float, ...] = ()
    in_tissue: PointInTissue | None = None


# Either kind of field. Every field of one design is of the same kind.
AnyField = BeamField | ObjectPoint


@dataclass(frozen=True)
class LightBeforeGuide:
    """The user's own light, kept while a light guide stands in for it, so that switching the
    guide off puts it back as it was (Rob, 261209; ``light_guide.clear_light_guide``).

    Attributes
    ----------
    fields : tuple of BeamField or ObjectPoint
        The user's fields.
    selected_field_index : int
        Which of them was selected.
    beam_profile : BeamProfile
        Their profile (a guide starts Gaussian).
    source_z : float
        Where the source plane was (z, mm): a guide may move it forward, as object points do.
    source_gap_locked : bool
        Whether the source gap was locked (moving the source plane unlocks it).
    fields_fill_stop : bool
        Whether the fields filled the stop (never with a guide on, ``stop.fill_refusal``).
    """

    fields: tuple[AnyField, ...]
    selected_field_index: int
    beam_profile: BeamProfile
    source_z: float
    source_gap_locked: bool
    fields_fill_stop: bool = False


class GuideRays(StrEnum):
    """Which rays a light guide draws (a display choice: the light delivered does not change).

    POINTS: each of three points of the core (its centre and rim) sends out its cone, as the
    core's points do. DIRECTIONS: three beams, each from across the whole core, one straight
    ahead and two at the cone's edge, up and down. Rays of one beam run parallel, so the lenses
    focus each beam to a point where the core's cones overlap: the image of the plane that the
    lamp's light is a pupil of (Köhler: the field diaphragm) shows as three points.
    """

    POINTS = "points"
    DIRECTIONS = "directions"


@dataclass(frozen=True)
class LightGuide:
    """The end of a light guide (an optical fibre, a fibre bundle or a liquid light guide) on
    the source plane, as the design's light (#330; see ``raycrafter.core.light_guide``).

    While a design has one, it makes the fields: object points across its core, each sending
    out a cone of NA ``numerical_aperture``, Gaussian or uniform as the beam profile says. They
    are its emitters, not the user's fields, which it keeps aside (``light_before``).

    Attributes
    ----------
    diameter_mm : float
        Diameter of the core (the light-emitting face), centred on the axis.
    numerical_aperture : float
        NA of the light leaving it, n sin(theta) in the medium it is in; where the profile is
        Gaussian, the edge the fill factor is taken against.
    light_before : LightBeforeGuide | None
        The user's light, put back when the guide is switched off; None if there is none to put
        back (then its centre points stay, one at each wavelength).
    rays : GuideRays
        Which rays are drawn: a cone from each of three points, or three beams across the core.
    """

    diameter_mm: float = 0.2
    numerical_aperture: float = 0.22
    light_before: LightBeforeGuide | None = None
    rays: GuideRays = GuideRays.POINTS
