"""The elements of the bench state other than lenses: apertures, mirrors (fold, curved, off-axis
and scanning), obstructions and the sections of cage cubes, with the ids every element is named
by, the detector on the image plane, and the coating a lens may be given. Re-exported by ``raycrafter.core.state``.
"""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass, field, replace
from enum import StrEnum

from raycrafter.core import mirror_outline

# How a script or agent names an element: its index along the axis, or its id.
ElementRef = int | str


def new_element_id() -> str:
    """A new id for an element, e.g. ``"e3f9a1c2"``.

    An id names one element wherever it is moved to. It is random, so that an id kept from
    another session does not match a different element, and starts with a letter, so that it
    cannot be taken for an index. Ids are not saved in files.
    """
    return f"e{secrets.token_hex(4)}"


def plain_reference(element: ElementRef) -> ElementRef:
    """An element reference ready to send to another process: an id as it is, and an index
    (which may be a NumPy integer) as an ``int``."""
    return element if isinstance(element, str) else int(element)


class PolarisationPlateKind(StrEnum):
    """What a polarisation plate is (``raycrafter.core.polarisation_plates``, #592)."""

    HALF_WAVE = "half_wave_plate"
    QUARTER_WAVE = "quarter_wave_plate"
    POLARISER = "linear_polariser"


@dataclass(frozen=True)
class PolarisationPlate:
    """What makes a round window a wave plate or a polariser (#592): what it does to the
    polarisation of the light (``raycrafter.core.polarisation``). It bends no ray.

    Attributes
    ----------
    kind : PolarisationPlateKind
        A half-wave plate, a quarter-wave plate or a linear polariser.
    axis_deg : float
        A wave plate's fast axis, or the direction a polariser passes, from +x towards +y, 0 up to
        180. x and y are the same directions in space when light comes back through it, so it is
        the same number on both passes (``raycrafter.core.return_pass``).
    design_wavelength_nm : float
        Where a wave plate is exactly a half or a quarter of a wave. Unused by a polariser.
    extinction_ratio : float
        Of a polariser: the light it passes along its axis over what it passes across it.
        Unused by a wave plate.
    waves : float or None
        By how many waves in all a wave plate delays its slow axis at its design wavelength, e.g.
        14.25 of a multi-order quarter-wave plate. None: a half or a quarter.
    crystal : str
        The birefringent crystal it is made of (``materials.CRYSTALS``), whose dispersion its
        retardance follows; empty if unknown, and the retardance goes as 1 / wavelength.
    achromatic_nm : tuple of float or None
        The wavelengths (nm) over which an achromatic plate keeps its half or quarter of a wave.
    """

    kind: PolarisationPlateKind
    axis_deg: float
    design_wavelength_nm: float
    extinction_ratio: float
    waves: float | None = None
    crystal: str = ""
    achromatic_nm: tuple[float, float] | None = None

    def turned_round(self) -> PolarisationPlate:
        """The plate turned round about the vertical (y): its axis is mirrored in x."""
        return replace(self, axis_deg=(180.0 - self.axis_deg) % 180.0)


@dataclass(frozen=True)
class LensCoating:
    """The coating the user gave a lens, on all its faces against air (#316;
    ``raycrafter.core.lens_coating`` has the choices and the physics).

    Attributes
    ----------
    kind : str
        "Uncoated", a key of ``windows.WINDOW_COATINGS``, "MgF2" or "Fixed reflectance".
    design_wavelength_nm : float or None
        Of "MgF2" only: the wavelength at which the film is a quarter wave thick.
    reflectance_percent : float or None
        Of "Fixed reflectance" only: the share of the light each face reflects, in percent.
    """

    kind: str
    design_wavelength_nm: float | None = None
    reflectance_percent: float | None = None


@dataclass
class PlacedAperture:
    """A variable aperture (an iris) on the axis: a flat stop that blocks rays outside it.

    An open aperture follows the rays: it is drawn a little wider than they are where it
    stands, and never blocks any of them (so it is not part of the optical system at all). A
    set aperture keeps its size and blocks whatever falls outside it: a circle
    (``diameter_mm``) or a rectangle (``rectangle_mm``, #23), never both. It shares the
    sequence of elements with the lenses, so it is moved, locked and put in assemblies as
    they are (see ``raycrafter.core.apertures``).

    Attributes
    ----------
    z : float
        Its position (mm).
    diameter_mm : float or None
        The diameter of a round opening, 0 for totally closed; None (the default) while open,
        and for a rectangular one.
    rectangle_mm : tuple of float or None
        The width along x and the height along y of a rectangular opening, centred on the
        axis; None for any other.
    assembly_id : int or None
        As for ``PlacedLens``.
    locked_to_next : bool
        As for ``PlacedLens``.
    is_stop : bool
        As for ``PlacedLens``; an aperture that is the stop has a set diameter.
    is_back_aperture : bool
        As for ``PlacedLens``.
    element_id : str
        As for ``PlacedLens``.
    medium_after : str
        As for ``PlacedLens``.
    label : str
        As for ``PlacedLens``, e.g. "Field iris".
    """

    z: float
    diameter_mm: float | None = None
    assembly_id: int | None = None
    locked_to_next: bool = False
    is_stop: bool = False
    is_back_aperture: bool = False
    element_id: str = field(default_factory=new_element_id, compare=False)
    medium_after: str = "air"
    label: str = ""
    rectangle_mm: tuple[float, float] | None = None

    @property
    def is_open(self) -> bool:
        """True while the aperture follows the rays and blocks none of them."""
        return self.diameter_mm is None and self.rectangle_mm is None

    @property
    def size_text(self) -> str:
        """The opening's size in words, e.g. "\u00d86 mm" or "12 \u00d7 6 mm"; "open" while open."""
        if self.rectangle_mm is not None:
            width_mm, height_mm = self.rectangle_mm
            return f"{width_mm:g} \u00d7 {height_mm:g} mm"
        return "open" if self.diameter_mm is None else f"\u00d8{self.diameter_mm:g} mm"

    @property
    def name(self) -> str:
        """What the aperture is called on the bench: the user's name for it, else
        ``usual_name``."""
        return self.label or self.usual_name

    @property
    def usual_name(self) -> str:
        """What the aperture is called when the user has not named it: "Aperture" and its
        size."""
        return "Aperture (open)" if self.is_open else f"Aperture {self.size_text}"

    @property
    def surface_count(self) -> int:
        """How many surfaces it adds to the optical system: none while open."""
        return 0 if self.is_open else 1

    @property
    def thickness(self) -> float:
        """Zero: an aperture is flat."""
        return 0.0

    @property
    def back_z(self) -> float:
        """The same as ``z``, as it has no thickness (mm)."""
        return self.z


class MirrorShape(StrEnum):
    """The outline of a fold mirror's face."""

    ROUND = "round"
    RECTANGLE = "rectangle"
    ELLIPSE = "ellipse"  # made for 45 degrees: seen along the beam there, it is round
    # An ellipse with its own width (across the tilt) and length (along it) (#451).
    ELLIPSE_FREE = "ellipse_free"
    # A convex polygon, ``PlacedMirror.outline_mm``: a scanner's plate (#451). Only parts make one.
    POLYGON = "polygon"


@dataclass(frozen=True)
class ScannerPart:
    """Which mirror of which catalogue scanner a scanning mirror is (#451).

    Attributes
    ----------
    maker, part_number : str
        The part, as ``lenscatalog.scanners.find_scanner`` finds it.
    mirror_index : int
        0 for the part's only or first mirror (in beam order), 1 for the second of a pair.
    """

    maker: str
    part_number: str
    mirror_index: int = 0


@dataclass(frozen=True)
class OapPart:
    """Which catalogue part a mirror is: an off-axis parabola (OAP, #481), which were the first
    to have one and gave this its name, or a curved mirror used on axis (#534).

    Attributes
    ----------
    vendor, part_number : str
        The part, as ``vendors.load_catalog().find(part_number, vendor)`` finds it.
    """

    vendor: str
    part_number: str


@dataclass(frozen=True)
class MirrorScan:
    """How a flat fold mirror scans: a galvo or resonant scanner part way along the path (#375).

    The mirror turns about the line in its face across the tilt, so it scans in its own plane of
    incidence: unfolded, the light after it turns towards the mirror's ``turn_deg`` direction (up
    in the side view for a mirror that turns the light to +y). The scan's angles are carried by
    the fields (``BeamField.scan_angles_deg``), which ``scanners`` makes.

    Attributes
    ----------
    max_angle_deg : float
        The scan reaches this optical angle (the light's, twice the mirror's turn) to each side.
    angle_count : int
        How many angles the scan has, from -``max_angle_deg`` to +``max_angle_deg``.
    pivot_depth_mm : float
        How far behind the face the mirror turns (mm); 0 puts the pivot on the face.
    part : ScannerPart or None
        The catalogue part this mirror is, or None for a plain scanning mirror (made with the
        Mirror tool). A mirror of a part is bound by the part's limits (``scanner_parts``).
    """

    max_angle_deg: float = 5.0
    angle_count: int = 3
    pivot_depth_mm: float = 0.0
    part: ScannerPart | None = None


class ScanPattern(StrEnum):
    """Which combinations of the angles of two or more scanners are made fields (#375)."""

    LINES_AND_CORNERS = "lines_and_corners"  # each scanner swept alone, and the corners
    LINES_AND_OUTLINE = "lines_and_outline"  # each swept alone, and the edges of the scan
    GRID = "grid"  # every combination


@dataclass
class PlacedMirror:
    """A mirror on the light path, perfectly reflecting: a flat fold mirror (#150), a curved
    mirror (#373) or an off-axis parabola (#376).

    The design stays a straight path: z is distance along the light, and the mirror has no
    thickness along it. It is traced unfolded: a flat mirror as a tilted flat surface in air that
    blocks rays outside its outline, a curved one as a conic surface in air that reflects each
    ray at the real face and then mirrors it through the vertex plane (``mirror_optiland``).
    ``fold_path`` says where the folded path is in space.

    "Fold mirror" in RayCrafter means a flat one (``is_fold_mirror``), at 5 to 85 degrees of
    incidence or exactly 0 (``is_normal_incidence``, #421: the light goes straight back; the mirror
    is then round, centred and does not scan, and ``turn_deg`` has no effect unless it is tilted,
    below). A curved mirror
    is, for now, at normal incidence only (``incidence_deg`` 0), so it sends the light back along the
    axis; a tilted one needs a paraxial trace with two sections (#365).

    A flat mirror at normal incidence may be **tilted** a little (``tilt_deg``, towards
    ``turn_deg``, #588), as one on a bench is to part the light coming back from the light going
    in. That is not a fold: the axis still goes straight back, along the lenses it came through,
    and the light leaves it by twice the tilt (``mirror_optiland.give_tilted_mirror``).

    The exception is an off-axis parabola (OAP, ``off_axis_deg`` > 0): a piece of a concave
    paraboloid cut away from its parent's axis (``off_axis_parabola``). ``radius_mm`` is then
    the parent's vertex radius (twice the parent focal length) and ``conic`` -1. It turns the
    path by the off-axis angle theta, as a fold mirror at ``incidence_deg`` = theta / 2 would,
    towards ``turn_deg``; ``z`` is where the axis meets its face. It focuses collimated light
    that arrives along the parent's axis (or, with ``collimates``, sends light from its focus
    out along that axis) at its reflected focal length 2 f_p / (1 + cos theta), which is its
    ``focal_length_mm`` both in real rays and in the paraxial trace.

    The sign of ``radius_mm`` (the one place it is defined): positive for a **concave** mirror,
    which makes light converge, as a positive lens does. In the unfolded path its centre of
    curvature is on the side the light goes on to (+z), as for ``OpticalState``'s image radii;
    its focal length is ``radius_mm / 2``. Negative is convex. Zemax and Optiland, with the light
    along +z, write a concave mirror's radius as negative: ``-radius_mm``.

    Light meets the mirror along +z and is turned towards the transverse direction
    t = (cos(turn), sin(turn)) in x and y. With angle of incidence i, the mirror's unit normal is
    sin(i) t - cos(i) z, and unfolded x, y and z after it are the mirror images of the axes in
    front of it.

    Attributes
    ----------
    z : float
        Where the axis meets the face (mm, along the path).
    incidence_deg : float
        Angle between the axis and the face's normal. The path turns by 180 - 2 x this.
    turn_deg : float
        The direction the light turns towards, seen in the axes just in front of the mirror:
        0 is +x, 90 is +y (up in the side view), 180 is -x and 270 is -y.
    shape : MirrorShape
        The outline of the face.
    diameter_mm : float
        Of a round face; of an elliptical one, the minor diameter, across the tilt. Along the
        tilt an ellipse is the square root of 2 times as long.
    width_mm, length_mm : float
        Of a rectangular or free elliptical face: across the tilt and along it. The sizes of
        the other shapes are kept, so that changing back restores them.
    outline_mm : tuple of (u, v) or None
        The corners of a polygon face (``MirrorShape.POLYGON``; None for any other shape): mm in
        the face's own axes, u across the tilt and v along it, the origin where the path's axis
        meets the face at rest (``mirror_outline`` has the details). Convex, and need not be
        centred on the origin.
    radius_mm : float or None
        The radius of curvature at the vertex (mm; sign as above); None for a flat mirror.
    conic : float
        The conic constant of a curved face: 0 a sphere, -1 a paraboloid, below -1 a
        hyperboloid, between -1 and 0 a prolate ellipsoid, above 0 an oblate one. 0 if flat.
    offset_mm : float
        How far the centre of a flat mirror's face is from where the axis meets it (mm), along
        the tilt: positive moves it back towards the light coming in and away from the side
        the light turns to, as a Newtonian's diagonal is offset (#369). 0 for a centred face,
        and always 0 for a curved or scanning mirror.
    label : str
        As for ``PlacedLens``: the user's name for the mirror, or "".
    assembly_id, locked_to_next, element_id, medium_after
        As for ``PlacedLens``.
    is_stop : bool
        True if it is the aperture stop: only a curved mirror may be (``stop.set_stop``).
    is_back_aperture : bool
        Always False: a mirror is never the back aperture. Here so that every element has it.
    scan : MirrorScan or None
        Set for a flat mirror that scans (a galvo part way along the path, #375); None for
        one that stands still.
    off_axis_deg : float
        The off-axis angle of an off-axis parabola (degrees): the angle between its parent's
        axis and the light it sends to (or takes from) its focus. 0 for any other mirror.
    collimates : bool
        For an off-axis parabola: True if its parent focus is on the side the light comes
        from, so it collimates light from there (the second mirror of a pair); False (the
        default) if it focuses a collimated beam. Always False for other mirrors.
    tilt_deg : float
        How far a flat mirror at normal incidence is turned from square to the axis (degrees,
        0 to ``fold_mirrors.TILT_RANGE_DEG``), towards ``turn_deg``. 0 for any other mirror.
    oap_part : OapPart or None
        The catalogue mirror this one is, off axis (#481) or on (#534), or None for a mirror
        made by hand. Its geometry cannot be edited (``fold_mirrors.set_mirror`` refuses).
    """

    z: float
    incidence_deg: float = 45.0
    turn_deg: float = 90.0
    shape: MirrorShape = MirrorShape.ELLIPSE
    diameter_mm: float = 25.4
    width_mm: float = 25.4
    length_mm: float = 36.0
    radius_mm: float | None = None
    conic: float = 0.0
    offset_mm: float = 0.0
    label: str = ""
    assembly_id: int | None = None
    locked_to_next: bool = False
    is_stop: bool = False
    is_back_aperture: bool = False
    element_id: str = field(default_factory=new_element_id, compare=False)
    medium_after: str = "air"
    scan: MirrorScan | None = None
    outline_mm: tuple[tuple[float, float], ...] | None = None
    off_axis_deg: float = 0.0
    collimates: bool = False
    oap_part: OapPart | None = None
    tilt_deg: float = 0.0

    @property
    def name(self) -> str:
        """What the mirror is called on the bench: the user's name for it, else
        ``usual_name``."""
        return self.label or self.usual_name

    @property
    def usual_name(self) -> str:
        """What the mirror is called when the user has not named it: "Fold mirror" ("Scanning
        mirror" if it scans, "Flat mirror" at normal incidence), or for a
        curved one its kind and focal length, e.g. "Parabolic mirror f 500 mm"; an off-axis
        parabola its angle and reflected focal length, e.g. "Off-axis parabola 90° RFL 50.8 mm",
        or, if it is a catalogue part, its vendor and number, e.g. "Thorlabs MPD129-P01"."""
        if self.oap_part is not None:
            return f"{self.oap_part.vendor} {self.oap_part.part_number}"
        if self.radius_mm is None:
            if self.scan is not None:
                return "Scanning mirror"
            return "Flat mirror" if self.incidence_deg == 0.0 else "Fold mirror"
        if self.is_off_axis:
            return (
                f"Off-axis parabola {self.off_axis_deg:g}\u00b0 RFL {self.focal_length_mm:.4g} mm"
            )
        if self.conic == -1.0:
            kind = "Parabolic"
        elif self.conic != 0.0:
            kind = "Conic"
        else:
            kind = "Concave" if self.radius_mm > 0 else "Convex"
        return f"{kind} mirror f {self.focal_length_mm:g} mm"

    @property
    def is_curved(self) -> bool:
        """True for a curved mirror (a radius is set), False for a flat fold mirror."""
        return self.radius_mm is not None

    @property
    def is_normal_incidence(self) -> bool:
        """True for a flat mirror at normal incidence (#421): it sends the light straight back."""
        return self.radius_mm is None and self.incidence_deg == 0.0

    @property
    def is_tilted(self) -> bool:
        """True for a flat mirror at normal incidence that is tilted (``tilt_deg``): it turns the
        light away from the axis, which no other flat mirror does."""
        return self.tilt_deg != 0.0

    @property
    def face_angle_deg(self) -> float:
        """The angle between the axis and the normal of a flat face (degrees): a fold's angle of
        incidence, or the tilt of a mirror at normal incidence."""
        return self.incidence_deg + self.tilt_deg

    @property
    def is_off_axis(self) -> bool:
        """True for an off-axis parabola (#376)."""
        return self.radius_mm is not None and self.off_axis_deg != 0.0

    @property
    def parent_focal_length_mm(self) -> float:
        """The focal length of the parent mirror (mm): ``radius_mm / 2``; infinite if flat.
        For a mirror on axis it is its ``focal_length_mm``."""
        return math.inf if self.radius_mm is None else 0.5 * self.radius_mm

    @property
    def focal_length_mm(self) -> float:
        """Its focal length (mm): ``radius_mm / 2``, positive for a concave mirror; infinite
        for a flat one. For an off-axis parabola its reflected focal length (RFL), from the
        face to the focus: 2 f_p / (1 + cos theta) with f_p the parent focal length."""
        if self.radius_mm is None:
            return math.inf
        if self.is_off_axis:
            return self.radius_mm / (1.0 + math.cos(math.radians(self.off_axis_deg)))
        return 0.5 * self.radius_mm

    @property
    def surface_count(self) -> int:
        """How many surfaces it adds to the optical system: one."""
        return 1

    @property
    def thickness(self) -> float:
        """Zero: along the path, only its face counts."""
        return 0.0

    @property
    def back_z(self) -> float:
        """The same as ``z``, as it has no thickness (mm)."""
        return self.z

    @property
    def half_width_mm(self) -> float:
        """Half the face's size across the tilt. Of a polygon, how far it reaches from the
        axis point that way (``mirror_outline.half_extents_mm``)."""
        if self.shape == MirrorShape.POLYGON:
            return mirror_outline.half_extents_mm(self.outline_mm or ())[0]
        rectangular = self.shape in (MirrorShape.RECTANGLE, MirrorShape.ELLIPSE_FREE)
        return 0.5 * (self.width_mm if rectangular else self.diameter_mm)

    @property
    def half_length_mm(self) -> float:
        """Half the face's size along the tilt. Of a polygon, how far it reaches from the axis
        point that way."""
        if self.shape == MirrorShape.POLYGON:
            return mirror_outline.half_extents_mm(self.outline_mm or ())[1]
        if self.shape in (MirrorShape.RECTANGLE, MirrorShape.ELLIPSE_FREE):
            return 0.5 * self.length_mm
        stretch = math.sqrt(2.0) if self.shape == MirrorShape.ELLIPSE else 1.0
        return 0.5 * self.diameter_mm * stretch


class ObstructionShape(StrEnum):
    """The outline of an obstruction's body."""

    ROUND = "round"
    ELLIPSE = "ellipse"
    RECTANGLE = "rectangle"


DEFAULT_VANE_COUNT = 4  # spider vanes of a new obstruction (Rob, #374)
DEFAULT_VANE_WIDTH_MM = 1.0
# A new obstruction's vanes make an "x", not a "+", so that the ray fans along x and y run between
# them and are not hidden.
DEFAULT_VANE_ANGLE_DEG = 45.0


@dataclass
class PlacedObstruction:
    """An opaque obstruction across the beam: a body (a disc, an ellipse or a rectangle),
    perhaps off the axis, held by spider vanes (#374).

    It blocks the rays that meet it and lets the rest through: a telescope's secondary mirror
    or a Newtonian's diagonal seen from the front (its shadow), with the vanes that hold it. It
    is flat and has no thickness, and is placed and moved as an aperture is
    (``is_thin_insert``). It is never the stop or the back aperture. Rules and geometry:
    ``raycrafter.core.obstructions``.

    Each vane is a straight strip of width ``vane_width_mm`` that runs from the body's centre
    outwards without end (as far as the tube, which is not modelled). The first runs at
    ``vane_angle_deg`` from +x towards +y, and the others are spread evenly round.

    Attributes
    ----------
    z : float
        Its position (mm).
    shape : ObstructionShape
        The outline of the body.
    diameter_mm : float
        Of a round body; 0 for none (vanes alone).
    width_mm, height_mm : float
        Of an elliptical or rectangular body: across x and across y. The sizes of the other
        shapes are kept, so that changing back restores them.
    centre_x_mm, centre_y_mm : float
        Where the body's centre is (mm from the axis), and where the vanes meet.
    vane_count : int
        How many spider vanes hold it; 0 for none.
    vane_width_mm : float
        The width of each vane (mm).
    vane_angle_deg : float
        The direction of the first vane, from +x towards +y (degrees).
    label, assembly_id, locked_to_next, element_id, medium_after
        As for ``PlacedLens``.
    is_stop, is_back_aperture : bool
        Always False: an obstruction is neither. Here so that every element has them.
    """

    z: float
    shape: ObstructionShape = ObstructionShape.ROUND
    diameter_mm: float = 3.0
    width_mm: float = 3.0
    height_mm: float = 3.0
    centre_x_mm: float = 0.0
    centre_y_mm: float = 0.0
    vane_count: int = DEFAULT_VANE_COUNT
    vane_width_mm: float = DEFAULT_VANE_WIDTH_MM
    vane_angle_deg: float = DEFAULT_VANE_ANGLE_DEG
    label: str = ""
    assembly_id: int | None = None
    locked_to_next: bool = False
    is_stop: bool = False
    is_back_aperture: bool = False
    element_id: str = field(default_factory=new_element_id, compare=False)
    medium_after: str = "air"

    @property
    def name(self) -> str:
        """What the obstruction is called on the bench: the user's name for it, else
        ``usual_name``."""
        return self.label or self.usual_name

    @property
    def usual_name(self) -> str:
        """What it is called when the user has not named it, e.g. "Obstruction \u00d83 mm"."""
        if self.shape == ObstructionShape.ROUND:
            size = f"\u00d8{self.diameter_mm:g} mm"
        else:
            size = f"{self.width_mm:g} \u00d7 {self.height_mm:g} mm"
        return f"Obstruction {size}"

    @property
    def half_width_mm(self) -> float:
        """Half the body's size across x (mm)."""
        return 0.5 * (self.diameter_mm if self.shape == ObstructionShape.ROUND else self.width_mm)

    @property
    def half_height_mm(self) -> float:
        """Half the body's size across y (mm)."""
        return 0.5 * (self.diameter_mm if self.shape == ObstructionShape.ROUND else self.height_mm)

    @property
    def has_body(self) -> bool:
        """True if the body blocks any light (it has an area)."""
        return self.half_width_mm > 0.0 and self.half_height_mm > 0.0

    @property
    def has_vanes(self) -> bool:
        """True if there are vanes and they have a width."""
        return self.vane_count > 0 and self.vane_width_mm > 0.0

    @property
    def blocks_nothing(self) -> bool:
        """True if it blocks no light: no body and no vanes. It then has no surface."""
        return not self.has_body and not self.has_vanes

    @property
    def surface_count(self) -> int:
        """How many surfaces it adds to the optical system: one, none if it blocks nothing."""
        return 0 if self.blocks_nothing else 1

    @property
    def thickness(self) -> float:
        """Zero: an obstruction is flat."""
        return 0.0

    @property
    def back_z(self) -> float:
        """The same as ``z``, as it has no thickness (mm)."""
        return self.z


@dataclass
class PlacedCubeSection:
    """Part of a cage cube on the light's path (#450): its openings over a length of the path.

    A cage cube is a live instrument (``raycrafter.core.cage_cubes``): a front section, then
    the optic it holds (a fold mirror or a tilted dichroic, or none), then a back section.
    A section bends no light; it only blocks what meets the cube's metal, at each opening the
    light passes along its length, as the cube's packaged part says (``raycrafter.optomech``).

    The section is the stretch from ``from_mm`` to ``to_mm`` of one of the part's channels,
    measured from the face the light enters (unfolded past a turn). ``z`` is where that
    stretch starts on the bench.

    Attributes
    ----------
    z : float
        Where the section starts (mm).
    part_number : str
        The cube's part, e.g. "DFM1/M" (``raycrafter.optomech.load_part``).
    entry_face : str
        The cube's face the light enters, in the part's own axes, e.g. "-x".
    roll : int
        How far the cube is turned about the light's axis, in quarter turns (0 to 3); see
        ``cage_cubes.bench_rotation``.
    holder : str
        What the channel holds: ``raycrafter.optomech.EMPTY`` or ``OPTIC``.
    turned : bool
        True if the channel is turned by the cube's optic.
    from_mm, to_mm : float
        The stretch of the channel the section covers (mm from the entry face).
    label, assembly_id, locked_to_next, element_id, medium_after
        As for ``PlacedLens``.
    is_stop, is_back_aperture : bool
        Always False: a section is neither. Here so that every element has them.
    """

    z: float
    part_number: str
    entry_face: str
    roll: int
    holder: str
    turned: bool
    from_mm: float
    to_mm: float
    label: str = ""
    assembly_id: int | None = None
    locked_to_next: bool = False
    is_stop: bool = False
    is_back_aperture: bool = False
    element_id: str = field(default_factory=new_element_id, compare=False)
    medium_after: str = "air"

    @property
    def name(self) -> str:
        """What the section is called on the bench: the user's name for it, else
        ``usual_name``."""
        return self.label or self.usual_name

    @property
    def usual_name(self) -> str:
        """Its cube's part number, e.g. "DFM1/M"."""
        return self.part_number

    @property
    def surface_count(self) -> int:
        """How many surfaces it adds to the optical system: one at its front, one for each
        opening plane, and one at its back where a medium other than air begins
        (``optic_builder``)."""
        from raycrafter.core import cage_cubes  # it reads the packaged part

        return 1 + len(cage_cubes.section_planes(self)) + self.has_exit_surface

    @property
    def has_exit_surface(self) -> bool:
        """True if a medium other than air follows it: inside the cube is air, so that medium
        begins at its back face, which is then a surface of its own."""
        return self.medium_after != "air"

    @property
    def thickness(self) -> float:
        """The length of the stretch it covers (mm)."""
        return self.to_mm - self.from_mm

    @property
    def back_z(self) -> float:
        """Where the section ends (mm)."""
        return self.z + self.thickness


@dataclass(frozen=True)
class ReturnPass:
    """Light sent back by a mirror at incidence 0 through the elements in front of it (#588).

    It is a rule, not elements: the elements met on the way back are ordinary ones in
    ``OpticalState.elements``, just behind the mirror, made again as the mirror images of the
    first pass after every edit (``raycrafter.core.return_pass``, which has the rules).

    Attributes
    ----------
    mirror_id : str
        The ``element_id`` of the mirror that sends the light back.
    element_count : int
        How many elements in front of the mirror are met again.
    """

    mirror_id: str
    element_count: int


class DetectorShape(StrEnum):
    """The shape of a detector's active area."""

    ROUND = "round"
    RECTANGLE = "rectangle"


@dataclass(frozen=True)
class HousingOpening:
    """A round hole about the axis: from one depth behind the housing's front to another."""

    from_mm: float
    to_mm: float
    diameter_mm: float


@dataclass(frozen=True)
class HousingWindow:
    """A round, flat window in a detector's housing: where its front is behind the housing's, its size,
    glass and coating (as ``WindowSpec``)."""

    from_mm: float
    thickness_mm: float
    diameter_mm: float
    material: str
    coating: str


@dataclass(frozen=True)
class DetectorHousing:
    """The housing the user gave a detector of their own (see ``detector_parts``).

    Attributes
    ----------
    active_depth_mm : float
        How far behind the housing's front the active area is.
    front_width_mm : float
        How wide the front is drawn.
    openings : tuple of HousingOpening
        From the front to the active area; the light must pass through each.
    window : HousingWindow or None
        The detector's own window. Only the searches for light on it count it (``detector_window``).
    """

    active_depth_mm: float
    front_width_mm: float
    openings: tuple[HousingOpening, ...]
    window: HousingWindow | None = None


@dataclass(frozen=True)
class Detector:
    """A sensor's active area on the image plane, centred on the axis (see ``detector``).

    Attributes
    ----------
    shape : DetectorShape
        Round, or a rectangle with its sides along x and y.
    diameter_mm : float
        Of a round detector.
    width_mm, height_mm : float
        Of a rectangular one: along x and along y. The sizes of the other shape are kept,
        so that changing back restores them.
    acceptance_na : float or None
        The largest NA it takes light at, n sin(theta) with theta the ray's angle to the axis
        in the image medium, as a fibre's face at the image does; None (the default): light
        at any angle (``detector.accepted``).
    acceptance_half_angle_deg : float or None
        The largest angle between a ray and the detector's normal (the image-plane axis,
        pointing back at the light) it takes light at, as a recessed photocathode does; a ray
        travelling away from the detector never counts. None (the default): any angle. It adds
        to ``acceptance_na``: a ray must pass both.
    part_number : str or None
        A named detector of the packaged list (``detector_parts``): its shape and size are the
        part's, and the openings of its housing clip the light. None: a custom one.
    housing : DetectorHousing or None
        Of a custom one: its openings clip the light as a named one's do. None: it has none.
    label : str
        What the user calls a custom one; empty for its usual name.
    """

    shape: DetectorShape = DetectorShape.ROUND
    diameter_mm: float = 10.0
    width_mm: float = 10.0
    height_mm: float = 10.0
    acceptance_na: float | None = None
    acceptance_half_angle_deg: float | None = None
    part_number: str | None = None
    housing: DetectorHousing | None = None
    label: str = ""

    @property
    def name(self) -> str:
        """What it is called: its part number, the user's name for it, or that it is custom."""
        return self.part_number or self.label or "Custom detector"

    @property
    def half_width_mm(self) -> float:
        """How far the active area reaches from the axis along x."""
        return 0.5 * (self.diameter_mm if self.shape == DetectorShape.ROUND else self.width_mm)

    @property
    def half_height_mm(self) -> float:
        """How far the active area reaches from the axis along y."""
        return 0.5 * (self.diameter_mm if self.shape == DetectorShape.ROUND else self.height_mm)

    @property
    def size_text(self) -> str:
        """The size for display, e.g. "Ø10 mm" or "13.3 x 8 mm" (width by height), with
        ", NA 0.22" and ", \u00b122\u00b0" after it where it has an acceptance NA and half-angle,
        and in front a named detector's part number, or the name of one with a housing."""
        size = (
            f"Ø{self.diameter_mm:g} mm"
            if self.shape == DetectorShape.ROUND
            else f"{self.width_mm:g} \u00d7 {self.height_mm:g} mm"
        )
        if self.acceptance_na is not None:
            size += f", NA {self.acceptance_na:g}"
        if self.acceptance_half_angle_deg is not None:
            size += f", \u00b1{self.acceptance_half_angle_deg:g}\u00b0"
        has_name = self.part_number is not None or self.housing is not None or self.label
        return f"{self.name}, {size}" if has_name else size
