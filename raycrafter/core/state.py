"""The state of the lens bench: what is on the axis, the fields and the image plane.

All z positions are absolute positions along the optical axis, in mm. The beams come from
the left (negative z). These classes hold data only; editing is done by ``OpticalModel``
(``raycrafter.core.model``) and optics by ``raycrafter.core.optic_builder`` and
``raycrafter.core.analysis``. ``state_to_dict`` and ``state_from_dict`` copy a state between
processes (a script and the RayCrafter window).
"""

from __future__ import annotations

import base64
import copy
import hashlib
import math
import secrets
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from typing import NamedTuple

import raycrafter
from raycrafter.core import mirror_outline
from raycrafter.core.objective import OBJECTIVE_PROVENANCE, AplanaticObjective
from raycrafter.core.prescription import LensSurface, flipped_prescription, lens_thickness
from raycrafter.core.tissue_scattering import Emitter, TissuePhantom
from raycrafter.core.tolerance_set import ToleranceSet, tolerance_set_from_dict

AXIS_START_Z = 0.0  # mm, where the beams start
DEFAULT_WAVELENGTH_NM = 555.0  # green, where the eye is most sensitive
# Rays drawn across each field in the side view and the report's ray diagram. The count is
# odd, so that one of them is the field's central ray.
DEFAULT_RAYS_PER_FIELD = 5
MIN_RAYS_PER_FIELD = 3
MAX_RAYS_PER_FIELD = 31  # more rays only clutter the drawing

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


@dataclass
class WindowSpec:
    """What makes a lens a window: a flat, parallel plate (see ``raycrafter.core.windows``).

    Its diameter is the lens's (``PlacedLens.semi_aperture``) and its surfaces follow from
    these; the spec is kept so the window can be shown and edited as a window.

    Attributes
    ----------
    material : str
        The glass, as a surface names it (``raycrafter.core.materials``).
    thickness_mm : float
        Centre thickness, in mm.
    coating : str
        The coating of both faces (a key of ``windows.WINDOW_COATINGS``), or
        ``windows.UNCOATED``.
    """

    material: str
    thickness_mm: float
    coating: str


@dataclass
class LensAberrations:
    """What makes a paraxial lens a "paraxial lens with aberrations" (#323): the five Seidel
    wavefront terms it adds to a perfect thin lens (see ``raycrafter.core.aberrated_lens``).

    Each coefficient is the optical path difference (um) at the edge of the lens's clear
    aperture (rho = 1) and at its full field (H = 1), in Welford's (and Zemax's) sign: a
    positive W040 is the undercorrected spherical aberration of a simple positive lens. It is a
    fixed length, so in waves it is smaller at longer wavelengths.

    Attributes
    ----------
    full_field_deg : float
        The field angle at which H = 1 (degrees, above 0 and below 90): the angle of the
        arriving light seen from the lens's centre (``raycrafter.core.aberrated_lens``).
    w040_um, w131_um, w222_um, w220_um, w311_um : float
        Spherical aberration, coma, astigmatism, field curvature (sagittal, with the Petzval
        part in it) and distortion, um.
    """

    full_field_deg: float = 5.0
    w040_um: float = 0.0
    w131_um: float = 0.0
    w222_um: float = 0.0
    w220_um: float = 0.0
    w311_um: float = 0.0

    def coefficients_um(self) -> tuple[float, float, float, float, float]:
        """W040, W131, W222, W220 and W311 (um), in that order."""
        return (self.w040_um, self.w131_um, self.w222_um, self.w220_um, self.w311_um)


@dataclass
class PlacedLens:
    """One lens on the optical axis: its prescription, position, orientation and size.

    A lens is also the "part" that is bought and mounted: a contiguous run of surfaces (see
    ``OpticalState.surface_range``) with a vendor, part number, mount type and clear
    aperture.

    Attributes
    ----------
    part_number : str
        Catalogue part number, e.g. ``"ACT508-200-A"``.
    surfaces : list of LensSurface
        The prescription in the catalogue orientation (see ``surfaces_in_use`` for the
        current one).
    semi_aperture : float
        Half the clear diameter, in mm. Where surfaces have their own
        (``surface_semi_apertures_mm``), the widest: what the lens is listed and labelled by.
        Of a rectangular lens (``rectangle_mm``), half its height.
    z : float
        z of the front vertex, in mm.
    flipped : bool
        True if the lens is turned around relative to the catalogue.
    assembly_id : int or None
        Lenses that share an id form an assembly (``OpticalState.assembly_names``): a run of
        neighbouring lenses that moves and flips as one, such as a Plossl pair. The gaps
        inside an assembly are always locked.
    locked_to_next : bool
        True if the air gap behind this lens, to the next lens, is locked: the two keep
        their spacing and move as one (see ``raycrafter.core.gaps``). Always False for the
        last lens; the gap behind it, to the image plane, is ``OpticalState.image_gap_locked``.
    is_negative : bool
        True for a diverging lens (negative focal length). These cannot form a Plossl pair.
    paraxial_focal_length_mm : float or None
        Set only for a paraxial lens: an ideal thin lens of this focal length, with no
        surfaces (``surfaces`` is empty) and zero thickness. It cannot be flipped or paired.
    vendor : str or None
        Who makes the lens, e.g. ``"Thorlabs"``; None if unknown (an imported or paraxial
        lens).
    mount_type : str or None
        How the lens is mounted, e.g. ``"Unmounted"``; None if unknown.
    is_stop : bool
        True if the lens is the aperture stop (see ``raycrafter.core.stop``); at most one
        element is.
    is_back_aperture : bool
        True if the beams are looked at on this element (see
        ``raycrafter.core.back_aperture``); at most one element is. It changes no optics.
    element_id : str
        Names this element however it is moved (see ``new_element_id``). Not compared: two
        benches that differ only in ids are the same design.
    window : WindowSpec or None
        Set only for a window, a flat plate RayCrafter makes itself (#185).
    black_box : str or None
        Set only for a black-box lens (#266): the part number of its packaged surrogate
        (``raycrafter.lenscatalog.whitebox``). Its two surfaces are flat and in air, the front
        of its body and its output plane; the box itself bends the rays (``core.black_box``).
    medium_after : str
        What fills the gap behind this element, up to the next one or the image plane: "air"
        (the default), or a medium such as water (see ``raycrafter.core.media``, #186).
    label : str
        The user's name for the lens, e.g. "Scan lens", or "" (#109). Shown in place of the
        part number (``name``); changes no optics.
    aberrations : LensAberrations or None
        Set only for a paraxial lens with aberrations (#323): the Seidel terms it adds to the
        perfect thin lens. None for every other lens, a plain paraxial lens included.
    objective : AplanaticObjective or None
        Set only for a datasheet objective (#355): the aplanatic virtual objective
        (``raycrafter.core.objective``). It is also a paraxial lens, of the objective's focal
        length at its principal plane (``z``, zero thickness, no surfaces), whose rays are
        bent by the objective's own mapping (``raycrafter.core.objective_optiland``). It cannot
        be flipped, have aberrations or be paired.
    rotation_deg : float
        How far the lens is turned about the optical axis, in degrees, from +x towards +y (the
        sense of ``PlacedMirror.turn_deg``); 0 as made. It matters only to a lens that is not
        round: one with cylinders (``is_cylindrical``, #365) or a rectangular outline. A
        cylinder made with its power in its own y (as ``singlet_design`` makes one) has it
        along 90 + ``rotation_deg`` degrees.
    rectangle_mm : tuple of float or None
        The width and height (mm) of a rectangular lens, along its own x and y (for a cylinder
        made with its power in y: along the cylinder's axis, and across it, in the power
        section); None for a round lens. Each surface is clipped to it, turned with the lens;
        ``semi_aperture`` is half the height.
    tilt_x_deg, tilt_y_deg : float
        How far a flat plate (a dichroic, filter or window) is tilted, in degrees: about the
        bench's x axis, then about its y axis, each by the right-hand rule (#425). It turns
        about its centre, the middle of its thickness on the axis, as in a cube or holder;
        the elements behind stay on the axis, and only the light is shifted and aberrated.
        Only a flat plate is tilted (``plate_tilt``); 0 for every other lens.
    """

    part_number: str
    surfaces: list[LensSurface]
    semi_aperture: float
    z: float
    flipped: bool = False
    assembly_id: int | None = None
    locked_to_next: bool = False
    is_negative: bool = False
    paraxial_focal_length_mm: float | None = None
    vendor: str | None = None
    mount_type: str | None = None
    is_stop: bool = False
    is_back_aperture: bool = False
    element_id: str = field(default_factory=new_element_id, compare=False)
    window: WindowSpec | None = None
    black_box: str | None = None
    medium_after: str = "air"
    label: str = ""
    aberrations: LensAberrations | None = None
    objective: AplanaticObjective | None = None
    rotation_deg: float = 0.0
    rectangle_mm: tuple[float, float] | None = None
    tilt_x_deg: float = 0.0
    tilt_y_deg: float = 0.0

    @property
    def is_tilted(self) -> bool:
        """True for a flat plate that is tilted (``tilt_x_deg``, ``tilt_y_deg``, #425)."""
        return self.tilt_x_deg != 0.0 or self.tilt_y_deg != 0.0

    @property
    def is_cylindrical(self) -> bool:
        """True for a lens with a cylindrical surface (#365): its power differs between its
        two sections."""
        return any(surface.is_cylinder for surface in self.surfaces)

    @property
    def is_paraxial(self) -> bool:
        """True for an ideal thin (paraxial) lens rather than a catalogue lens, with or without
        aberrations (``aberrations``). A datasheet objective (``is_objective``) is one too, to
        what only needs its focal length; what draws or traces an ideal lens as Optiland's thin
        lens must ask ``is_ideal_thin_lens``."""
        return self.paraxial_focal_length_mm is not None

    @property
    def is_objective(self) -> bool:
        """True for a datasheet objective, the aplanatic virtual objective (#355)."""
        return self.objective is not None

    @property
    def provenance(self) -> str:
        """How far the part can be trusted, as the catalogue's tiers say it
        (``lenscatalog.catalog.PROVENANCE_MEANINGS``): "datasheet-only" for a datasheet
        objective, else "" (a placed lens keeps no catalogue provenance)."""
        return OBJECTIVE_PROVENANCE if self.objective is not None else ""

    @property
    def is_ideal_thin_lens(self) -> bool:
        """True for a paraxial lens that is not a datasheet objective (with aberrations or
        not): the thin lens Optiland draws and bends rays through, as an arrow on the axis."""
        return self.is_paraxial and self.objective is None

    @property
    def is_black_box(self) -> bool:
        """True for a vendor's black-box lens, traced by a fitted surrogate (#266)."""
        return self.black_box is not None

    @property
    def name(self) -> str:
        """What the lens is called on the bench: the user's name for it, else its part
        number."""
        return self.label or self.usual_name

    @property
    def usual_name(self) -> str:
        """What the lens is called when the user has not named it: its part number."""
        return self.part_number

    @property
    def surface_count(self) -> int:
        """How many surfaces the lens adds to the optical system (1 for a paraxial lens)."""
        return 1 if self.is_paraxial else len(self.surfaces)

    def surfaces_in_use(self) -> list[LensSurface]:
        """The surfaces in the current orientation."""
        return flipped_prescription(self.surfaces) if self.flipped else self.surfaces

    def surface_semi_apertures_mm(self) -> list[float]:
        """Half the clear diameter (mm) of each surface, front to back in the current
        orientation: its own where it has one, else the lens's. One for a paraxial lens."""
        if self.is_paraxial:
            return [self.semi_aperture]
        return [
            self.semi_aperture if surface.semi_aperture_mm is None else surface.semi_aperture_mm
            for surface in self.surfaces_in_use()
        ]

    def positive_element_is_first(self) -> bool:
        """True if, in the catalogue orientation, the front glass element is the stronger one.

        Each element's power is approximated by 1/R_front - 1/R_back (the glass index factor
        is positive for both, so it does not change which is larger). For a positive doublet
        the stronger element is the crown.
        """
        glass_surface_indices = [
            index
            for index, surface in enumerate(self.surfaces[:-1])
            if surface.material_after != "air"
        ]
        powers = []
        for index in (glass_surface_indices[0], glass_surface_indices[-1]):
            front, back = self.surfaces[index], self.surfaces[index + 1]
            powers.append(1.0 / front.radius - 1.0 / back.radius)
        return powers[0] > powers[1]

    @property
    def thickness(self) -> float:
        """Front-vertex to back-vertex distance (mm); zero for a paraxial lens."""
        return lens_thickness(self.surfaces)

    @property
    def back_z(self) -> float:
        """z of the back vertex (mm)."""
        return self.z + self.thickness


@dataclass
class PlacedAperture:
    """A variable aperture (an iris) on the axis: a flat stop that blocks rays outside it.

    An open aperture follows the rays: it is drawn a little wider than they are where it
    stands, and never blocks any of them (so it is not part of the optical system at all). A
    set aperture keeps its diameter and blocks whatever falls outside it. It shares the
    sequence of elements with the lenses, so it is moved, locked and put in assemblies as
    they are (see ``raycrafter.core.apertures``).

    Attributes
    ----------
    z : float
        Its position (mm).
    diameter_mm : float or None
        The diameter of the opening; None (the default) while open, 0 for totally closed.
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

    @property
    def is_open(self) -> bool:
        """True while the aperture follows the rays and blocks none of them."""
        return self.diameter_mm is None

    @property
    def name(self) -> str:
        """What the aperture is called on the bench: the user's name for it, else
        ``usual_name``."""
        return self.label or self.usual_name

    @property
    def usual_name(self) -> str:
        """What the aperture is called when the user has not named it: "Aperture" and its
        size."""
        if self.diameter_mm is None:
            return "Aperture (open)"
        return f"Aperture \u00d8{self.diameter_mm:g} mm"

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
    """Which catalogue off-axis parabola a mirror is (#481).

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
    is then round, centred and does not scan, and ``turn_deg`` has no effect). A curved mirror
    is, for now, at normal incidence only (``incidence_deg`` 0), so it sends the light back along the
    axis; a tilted one needs a paraxial trace with two sections (#365).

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
    oap_part : OapPart or None
        The catalogue off-axis parabola this mirror is (#481), or None for a mirror made by
        hand. Dropped when its shape is edited (``fold_mirrors.set_mirror``): it is then no
        longer that part.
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


# Anything that stands on the axis between the source plane and the image plane.
AnyElement = PlacedLens | PlacedAperture | PlacedMirror | PlacedObstruction | PlacedCubeSection


def is_fold_mirror(element: AnyElement) -> bool:
    """True for a flat fold mirror, which bends no light: it only folds the path (and may
    block light outside its outline). False for a curved mirror, which focuses."""
    return isinstance(element, PlacedMirror) and element.radius_mm is None


def bends_nothing(element: AnyElement) -> bool:
    """True for a flat fold mirror, an obstruction or a cage cube's section: elements that do
    nothing to the light but block some of it, so that what lies behind them is seen from the
    lens in front."""
    return is_fold_mirror(element) or isinstance(element, (PlacedObstruction, PlacedCubeSection))


def is_focusing(element: AnyElement) -> bool:
    """True for an element that focuses light: a lens or a curved mirror."""
    return isinstance(element, PlacedLens) or (
        isinstance(element, PlacedMirror) and element.radius_mm is not None
    )


def is_thin_insert(element: AnyElement) -> bool:
    """True for an element with no thickness that bends no light: an aperture, an obstruction
    or a flat fold mirror.

    Unlike a lens it may be put into a locked gap or an assembly, and taken out again, without
    disturbing what is around it (see ``placement`` and ``moving``). A curved mirror focuses,
    so it is placed as a (paraxial) lens is.
    """
    return isinstance(element, (PlacedAperture, PlacedObstruction)) or is_fold_mirror(element)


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
        effect while the fields fill the stop (``OpticalState.fields_fill_stop``), or while
        the scan mirror is on: the stop or the mirror then sets the beam.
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
    """

    height_x_mm: float = 0.0
    height_y_mm: float = 0.0
    numerical_aperture: float = 0.1
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM
    colour: str | None = None
    scan_angles_deg: tuple[float, ...] = ()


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
    scan_mirror_enabled : bool
        Whether the scan mirror made them (a guide switches it off).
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
    scan_mirror_enabled: bool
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


def raycrafter_version() -> str:
    """This program and its version, e.g. ``"RayCrafter 0.0.3"``, as recorded in files."""
    return f"RayCrafter {getattr(raycrafter, '__version__', 'unknown')}"


@dataclass(frozen=True)
class ImportedSource:
    """The file a design was imported from, kept as a record of where it came from.

    Importing is lossy and the importer keeps improving, so the original file is kept with
    the design (and in its project file): the design can then be imported again later, and
    import problems can be reproduced. It is never loaded in place of the design.

    Once the bench has been edited, the file no longer describes it. So the bench exactly as
    the importer made it is kept too (``imported_design``). Comparing the current bench with
    it tells whether the user has changed anything (``OpticalState.modified_since_import``),
    and comparing a fresh import of the file with it shows what a newer importer does
    differently.

    Attributes
    ----------
    file_format : str
        The kind of file, e.g. ``"zmx"``.
    file_name : str
        The file's name when it was imported, without its folder.
    content_base64 : str
        The file's exact bytes, base64-encoded (ZMX files may be UTF-16), so that the state
        stays plain JSON-ready data.
    sha256 : str
        Hex SHA-256 of the bytes, to check the copy is intact.
    imported_by : str
        The RayCrafter version that imported it, e.g. ``"RayCrafter 0.0.3"``.
    imported_design : OpticalState
        The bench as the importer made it, before any edits (its own ``imported_from`` is
        None).
    notes : tuple of str
        The notes on what the import simplified, as the user was shown them.
    """

    file_format: str
    file_name: str
    content_base64: str
    sha256: str
    imported_by: str
    imported_design: OpticalState
    notes: tuple[str, ...] = ()

    @classmethod
    def from_bytes(
        cls,
        file_format: str,
        file_name: str,
        content: bytes,
        imported_by: str,
        imported_design: OpticalState,
        notes: list[str] | tuple[str, ...] = (),
    ) -> ImportedSource:
        """Make the record from the file's bytes, encoding them and computing the hash.

        ``imported_design`` is copied, so later edits to the bench do not change it.
        """
        return cls(
            file_format=file_format,
            file_name=file_name,
            content_base64=base64.b64encode(content).decode("ascii"),
            sha256=hashlib.sha256(content).hexdigest(),
            imported_by=imported_by,
            imported_design=copy.deepcopy(replace(imported_design, imported_from=None)),
            notes=tuple(notes),
        )

    def content(self) -> bytes:
        """The file's original bytes."""
        return base64.b64decode(self.content_base64)


class DetectorShape(StrEnum):
    """The shape of a detector's active area."""

    ROUND = "round"
    RECTANGLE = "rectangle"


@dataclass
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
    """

    shape: DetectorShape = DetectorShape.ROUND
    diameter_mm: float = 10.0
    width_mm: float = 10.0
    height_mm: float = 10.0
    acceptance_na: float | None = None
    acceptance_half_angle_deg: float | None = None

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
        """The size for display, e.g. "\u2300 10 mm" or "13.3 x 8 mm" (width by height), with
        ", NA 0.22" and ", \u00b122\u00b0" after it where it has an acceptance NA and half-angle."""
        size = (
            f"\u2300 {self.diameter_mm:g} mm"
            if self.shape == DetectorShape.ROUND
            else f"{self.width_mm:g} \u00d7 {self.height_mm:g} mm"
        )
        if self.acceptance_na is not None:
            size += f", NA {self.acceptance_na:g}"
        if self.acceptance_half_angle_deg is not None:
            size += f", \u00b1{self.acceptance_half_angle_deg:g}\u00b0"
        return size


# The value of one input of an instrument: a number, or the name of a choice.
InstrumentInput = float | str


@dataclass
class Instrument:
    """A live instrument (#377): the recipe of an assembly that rebuilds when its inputs change.

    The elements it made are an ordinary assembly on the bench; ``OpticalState.instruments``
    holds this recipe under that assembly's id. Its elements change only through its inputs
    (``raycrafter.core.instruments``, which has the rules); moving the whole assembly is
    allowed, and detaching it leaves a plain assembly.

    Attributes
    ----------
    kind : str
        Which builder made it, a key of ``instruments.KINDS`` (e.g. "relay_4f").
    inputs : dict of str to float or str
        The value of each of the kind's inputs, by name (numbers in the units the kind gives).
    """

    kind: str
    inputs: dict[str, InstrumentInput] = field(default_factory=dict)


@dataclass
class ScanMirror:
    """The scan mirror on the source plane, over- or underfilled by the laser (see ``scan_mirror``).

    While it is enabled the fields are the beams of its scan.

    Attributes
    ----------
    enabled : bool
        Whether there is one. Without it each beam is as its field describes it, and keeps
        its footprint on the source plane at every angle.
    minor_diameter_mm : float
        Width of the elliptical face across its short axis. Along its tilt it is the square
        root of 2 times as long, so that at rest a beam off it is round.
    thickness_mm : float
        The mirror turns about an axis half of this behind its face; 0 puts it on the face.
    max_scan_angle_deg : float
        The scan's beams reach this angle to each side of the axis: the optical angle, twice
        the mirror's turn.
    angle_count : int
        How many angles the scan has.
    underfilled : bool
        False: the laser overfills the face, whose outline sets each beam. True: the laser is
        narrower than the face (``laser_diameter_mm`` across, round across itself at every
        angle) and the face clips it only where it is too small.
    laser_diameter_mm : float
        The underfilled laser beam's diameter, across the beam. Unused while overfilled.
    """

    enabled: bool = False
    minor_diameter_mm: float = 10.0
    thickness_mm: float = 0.0
    max_scan_angle_deg: float = 5.0
    angle_count: int = 3
    underfilled: bool = False
    laser_diameter_mm: float = 4.0


@dataclass
class OpticalState:
    """Everything the user can change: the lenses, the beams and the image plane.

    Attributes
    ----------
    elements : list of PlacedLens, PlacedAperture, PlacedMirror or PlacedObstruction
        What is on the bench, ordered left to right along the axis. ``lenses`` gives only
        the lenses.
    next_assembly_id : int
        The id the next assembly will get.
    assembly_names : dict of int to str
        The name of each assembly, by id, e.g. ``{1: "Plossl pair"}``.
    fields : list of BeamField, or list of ObjectPoint
        The light entering the bench: beams (an object at infinity), or the points of an
        object at the source plane. There is always at least one, and all are of one kind.
    selected_field_index : int
        The field that autofocus and the single-field analyses (through-focus, MTF, ray
        fan, field curvature, distortion, f-number) use. The spot diagram and side view show
        every field.
    image_z : float
        z of the image plane, in mm.
    image_gap_locked : bool
        True if the gap from the last lens to the image plane is locked: the image plane then
        moves with the last lens, and cannot be moved on its own (e.g. by autofocus).
    source_z : float
        z of the source plane, where every field is defined (see ``BeamField``), in mm. It
        could be a light source, a scan mirror or a stop. It is never behind the first lens
        or in front of the start of the axis. With beams, apertures may stand in front of
        it; with object points, nothing may, as it is the object plane.
    source_gap_locked : bool
        True (the default) if the gap from the source plane to the first lens is locked:
        the source plane then stays that far in front of whichever lens is first, and moves
        with it. With the gap at 0 mm, the beams are defined at the first lens.
    imported_from : ImportedSource or None
        The file the design was imported from, if it was; editing leaves it unchanged.
    rays_per_field : int
        How many rays are drawn across each field in the side view and the report's ray
        diagram: odd, from MIN_RAYS_PER_FIELD to MAX_RAYS_PER_FIELD. The analyses trace
        their own rays and are not affected.
    colour_rule : ColourRule
        How the fields are coloured (see ``raycrafter.core.field_colours``).
    colour_rule_automatic : bool
        True (the default for a new design) while the colour rule follows the fields: by angle
        with one wavelength and several angles, by wavelength otherwise. It is switched off for
        good once the bench has several wavelengths and several angles (by wavelength), and by the user's own
        choice of a rule or a colour (#284, ``raycrafter.core.field_colours``). It changes no
        optics.
    detector : Detector or None
        The sensor on the image plane, if there is one (see ``raycrafter.core.detector``).
    fields_fill_stop : bool
        True if every field's rays are aimed to fill the aperture stop, rather than being
        launched as the field describes them. Has no effect without a stop (see
        ``raycrafter.core.stop``).
    stop_fill_fraction : float
        While the fields fill the stop, their rays fill this fraction (0.05 to 1) of the stop's
        radius: 1 fills it, less underfills it, as Zemax does with a smaller pupil. Unused
        otherwise (``raycrafter.core.stop.set_stop_fill_fraction``).
    scan_mirror : ScanMirror
        The scan mirror on the source plane. While it is enabled it makes the fields, which
        are then beams that do not fill the stop.
    beam_profile : BeamProfile
        Whether the beams are uniform or Gaussian (see ``raycrafter.core.beam_profile``).
    gaussian_fill_factor : float
        For Gaussian beams, the 1/e^2 diameter of the light over the diameter of the edge that
        cuts it: 1 (the default) cuts at the 1/e^2 radius, above 1 overfills the edge (see
        ``raycrafter.core.beam_profile``).
    source_medium : str
        What fills the gap from the source plane to the first element: "air" (the default) or
        a medium such as water, in which the fields are then defined (see
        ``raycrafter.core.media``). Each other gap's is ``medium_after`` of the element in
        front of it.
    evaluation_plane_separate : bool
        True if the image-plane analyses are worked out at the evaluation plane
        (``evaluation_z``) instead of the image plane (#245, ``raycrafter.core.evaluation_plane``).
        False (the default): the evaluation plane is the image plane.
    evaluation_z : float or None
        z of the evaluation plane chosen by the user, in mm; None if one was never chosen. It
        is kept while the plane is not separate, so that separating it again puts it back.
        Where it is in use is ``evaluation_plane.evaluation_z``, which moves it out of the way
        of the lenses.
    tolerances : ToleranceSet
        How far a real build may be off, and how its tolerance analysis is run (#252,
        ``raycrafter.core.tolerance_set``). It changes no optics.
    tissue_phantom : TissuePhantom or None
        The scattering tissue whose top is the source plane (or a coverslip on it), for the
        tissue-phantom analyses; None (the default) if there is none
        (``raycrafter.core.phantom_settings``). It changes no optics.
    emitter : Emitter or None
        Where in the phantom the light starts; None (the default) for a disc as wide as the
        object field (``phantom_settings.default_emitter``). It changes no optics.
    source_medium_before_phantom : str or None
        The source gap's medium before ``phantom_settings.set_tissue_phantom`` filled it with
        the tissue (under a coverslip), so that clearing the phantom puts it back; None if the
        phantom did not change it.
    source_gap_tissue : str or None
        The medium ``phantom_settings.set_tissue_phantom`` put in the source gap as the tissue
        (under a coverslip); the gap holds the tissue while its medium is still this one
        (``scattered_collection.source_gap_holds_tissue``). None if it put none there.
    light_guide : LightGuide or None
        The end of a light guide on the source plane, which then makes the fields (object
        points across its core, ``raycrafter.core.light_guide``); None (the default) if the
        fields are the user's own.
    scan_pattern : ScanPattern
        Which combinations of the angles of two or more scanning mirrors are fields (#375,
        ``scanners``); unused with fewer.
    fast_scanner_id : str or None
        The ``element_id`` of the scanning mirror the user chose as the design's fast axis (the
        one sweeps and plots against scan angle turn); None, or the id of a mirror that is gone
        or no longer scans, leaves it to ``scanners.fast_number``'s rules.
    instruments : dict of int to Instrument
        The live instruments (#377), by the id of the assembly of the elements each made
        (``raycrafter.core.instruments``). An assembly that is not here is a plain one.
    """

    elements: list[AnyElement] = field(default_factory=list)
    next_assembly_id: int = 1
    assembly_names: dict[int, str] = field(default_factory=dict)
    fields: list[AnyField] = field(default_factory=lambda: [BeamField()])
    selected_field_index: int = 0
    image_z: float = 310.0
    # Radii of the image surface at its vertex, in the y-z and x-z planes
    # (``c.image_surface``); inf is flat.
    image_tangential_radius_mm: float = math.inf
    image_sagittal_radius_mm: float = math.inf
    # Radius of the round, centred clear opening in the image surface (a sensor, a field stop at
    # the image, a pinhole, a fibre core); rays outside it are stopped. None: none (#225).
    image_semi_aperture_mm: float | None = None
    image_gap_locked: bool = False
    source_z: float = AXIS_START_Z
    source_gap_locked: bool = True
    imported_from: ImportedSource | None = None
    # The fields as they were before the last switch between beams and object points, so that
    # switching back restores what the other kind cannot hold (``fields.set_finite_object``).
    # Not saved in files.
    set_aside_fields: tuple[AnyField, ...] = field(default=(), compare=False)
    # Where the source plane was before switching to object points moved it, and where it was
    # moved to (``fields.set_finite_object``). Not saved either.
    set_aside_source: SetAsideSource | None = field(default=None, compare=False)
    rays_per_field: int = DEFAULT_RAYS_PER_FIELD
    colour_rule: ColourRule = ColourRule.WAVELENGTH
    colour_rule_automatic: bool = True
    detector: Detector | None = None
    fields_fill_stop: bool = False
    stop_fill_fraction: float = 1.0
    scan_mirror: ScanMirror = field(default_factory=ScanMirror)
    beam_profile: BeamProfile = BeamProfile.UNIFORM
    gaussian_fill_factor: float = 1.0
    source_medium: str = "air"
    evaluation_plane_separate: bool = False
    evaluation_z: float | None = None
    tolerances: ToleranceSet = field(default_factory=ToleranceSet)
    tissue_phantom: TissuePhantom | None = None
    emitter: Emitter | None = None
    source_medium_before_phantom: str | None = None
    source_gap_tissue: str | None = None
    light_guide: LightGuide | None = None
    scan_pattern: ScanPattern = ScanPattern.LINES_AND_CORNERS  # the cheapest (Rob, 261220)
    fast_scanner_id: str | None = None
    instruments: dict[int, Instrument] = field(default_factory=dict)

    @property
    def selected_field(self) -> AnyField:
        """The field the single-field analyses use."""
        return self.fields[self.selected_field_index]

    @property
    def has_finite_object(self) -> bool:
        """True if the fields are points of an object at the source plane, not beams."""
        return isinstance(self.fields[0], ObjectPoint)

    @property
    def lenses(self) -> list[PlacedLens]:
        """The lenses among the elements, left to right (a new list: do not edit it)."""
        return [element for element in self.elements if isinstance(element, PlacedLens)]

    @property
    def focusing_elements(self) -> list[PlacedLens | PlacedMirror]:
        """The elements that focus light (``is_focusing``): the lenses and the curved mirrors,
        left to right (a new list). The same as ``lenses`` on a bench with no curved mirror.

        The rules about "the first lens" (the source gap, object points aimed at it) and the
        analyses that need something to focus the light use these, so that a curved mirror
        alone (a telescope's primary, #373) is a design to analyse.
        """
        return [
            element
            for element in self.elements
            if isinstance(element, PlacedLens)
            or (isinstance(element, PlacedMirror) and element.radius_mm is not None)
        ]

    def medium_behind(self, element_index: int) -> str:
        """What fills the gap behind an element (``medium_after``); for -1 (the gap from the
        source plane, ``gaps.SOURCE_GAP_INDEX``) or an empty bench, ``source_medium``."""
        if element_index < 0 or not self.elements:
            return self.source_medium
        return self.elements[element_index].medium_after

    def medium_at_source(self) -> str:
        """What the source plane is in: the medium of the gap it lies in. With beams an
        aperture may stand in front of it; the gap behind that aperture is then the one."""
        in_front = [
            index
            for index, element in enumerate(self.elements)
            if element.back_z <= self.source_z + 1e-9
        ]
        return self.medium_behind(in_front[-1] if in_front else -1)

    def image_medium(self) -> str:
        """What the image plane is in: the medium of the gap behind the last element."""
        return self.medium_behind(len(self.elements) - 1)

    def last_back_z(self) -> float:
        """z of the back of the rightmost element (0 if the bench is empty)."""
        return self.elements[-1].back_z if self.elements else AXIS_START_Z

    def last_back_z_ignoring_mirrors(self) -> float:
        """z of the back of the rightmost element that is not a (flat) fold mirror (0 if none).

        A fold mirror bends nothing and the design is traced unfolded, so the light is straight
        behind the last lens, as seen from there and not from a mirror behind it. The same as
        ``last_back_z`` on a bench with no fold mirror. A curved mirror counts: it focuses. An
        obstruction (#374), which bends nothing either, is passed over too.
        """
        flat = [element for element in self.elements if not bends_nothing(element)]
        return flat[-1].back_z if flat else AXIS_START_Z

    def first_surface_z_ignoring_mirrors(self) -> float:
        """z of the front of the leftmost element with a surface that is not a fold mirror (the
        start of the axis if none): where the light first meets something that is not a fold.
        ``first_surface_z`` on a bench with no fold mirror. A curved mirror counts; an
        obstruction (#374) does not."""
        for element in self.elements:
            if element.surface_count and not bends_nothing(element):
                return element.z
        return AXIS_START_Z

    def element_index(self, element: ElementRef) -> int:
        """Where an element is in ``elements``, given its index or its id.

        Raises
        ------
        ValueError
            If there is no such element.
        """
        if isinstance(element, str):
            for index, candidate in enumerate(self.elements):
                if candidate.element_id == element:
                    return index
            raise ValueError(
                f"There is no element with id {element!r}: it may have been removed, or the "
                "design opened again. (An index is given as a number, not as text.)"
            )
        if not 0 <= element < len(self.elements):
            raise ValueError(
                f"There is no element {element}; the bench has {len(self.elements)} element(s)"
            )
        return int(element)

    def surface_range(self, element_index: int) -> tuple[int, int]:
        """The numbers of the first and last surface of one element.

        Surfaces are numbered as in the optical system: the object is surface 0 and the others
        follow from 1, left to right. An open aperture has none, so its last number is one
        less than its first. An exported ZMX file may number them higher (a surface for the
        stop at the source plane or a virtual stop, fold mirrors' breaks; see ``zmx_export``).
        """
        first = 1 + sum(lens.surface_count for lens in self.elements[:element_index])
        return first, first + self.elements[element_index].surface_count - 1

    def modified_since_import(self) -> bool | None:
        """True if the bench differs from the one imported; None if it was not imported.

        Which field is selected, how many rays are drawn, whether the colour rule is automatic,
        the detector, which element is the back aperture, the evaluation plane, the tolerances,
        the tissue phantom and its emitter, the names of elements and assemblies and the
        instruments' recipes (not the elements they made) do not count, as none of them changes
        the optics.
        """
        if self.imported_from is None:
            return None

        def optics(state: OpticalState) -> OpticalState:
            return replace(
                state,
                elements=[
                    replace(element, is_back_aperture=False, label="") for element in state.elements
                ],
                assembly_names={},
                instruments={},  # the recipes: the elements they made are compared
                imported_from=None,
                selected_field_index=0,
                rays_per_field=DEFAULT_RAYS_PER_FIELD,
                detector=None,
                colour_rule_automatic=True,
                evaluation_plane_separate=False,
                evaluation_z=None,
                tolerances=ToleranceSet(),
                tissue_phantom=None,
                emitter=None,
                source_medium_before_phantom=None,
                source_gap_tissue=None,
                fast_scanner_id=None,  # which scan a sweep turns changes no optics
                # The size of a mirror that is switched off changes nothing.
                scan_mirror=state.scan_mirror if state.scan_mirror.enabled else ScanMirror(),
                # Nor does the fill factor of beams that are uniform.
                gaussian_fill_factor=state.gaussian_fill_factor
                if state.beam_profile == BeamProfile.GAUSSIAN
                else 1.0,
            )

        return optics(self) != optics(self.imported_from.imported_design)

    def beam_reference_z(self) -> float:
        """z of the plane where each field is defined (mm): the source plane."""
        return self.source_z

    def first_lens_z(self) -> float:
        """z of the front vertex of the first lens or curved mirror (``focusing_elements``),
        in mm, or the start of the axis with none.

        Object points are aimed at it, and the source plane keeps its gap to it.
        """
        focusing = self.focusing_elements
        return focusing[0].z if focusing else AXIS_START_Z

    def first_surface_z(self) -> float:
        """z of the optical system's first surface (mm), where Optiland's z is anchored.

        This is the first lens or set aperture, or the start of the axis if there is
        neither (see ``optic_builder``).
        """
        for element in self.elements:
            if element.surface_count:
                return element.z
        return AXIS_START_Z


# An element whose back is this close in front of the evaluation plane, or a lens face this close
# to it, counts as being on it (mm; ``raycrafter.core.evaluation_plane``).
ON_PLANE_TOLERANCE_MM = 1e-9


@dataclass
class EvaluatedState(OpticalState):
    """A design cut off at its evaluation plane: what the image-plane analyses are given while
    the evaluation plane is separate (``raycrafter.core.evaluation_plane.evaluated_state``).

    Its image plane is the evaluation plane, and it holds only the elements in front of it.

    Attributes
    ----------
    whole_design : OpticalState or None
        The design it was cut from. Its stop, which may lie behind the plane, still sets the
        pupil: while the fields fill a stop that is not in the cut-off design, they are aimed
        by the whole design (``raycrafter.core.stop.aiming_design``). Not compared.
    whole_optic : object or None
        The Optiland system of ``whole_design`` once built for aiming (``ray_launch``), kept so
        that it is built once. Not compared.
    """

    whole_design: OpticalState | None = field(default=None, compare=False, repr=False)
    whole_optic: object | None = field(default=None, compare=False, repr=False)


def state_to_dict(state: OpticalState) -> dict:
    """The whole state as nested dictionaries and lists, ready to send as JSON.

    A flat surface has an infinite radius. Python's ``json`` module writes and reads that as
    ``Infinity``, which is enough for RayCrafter talking to itself (``state_from_dict``).
    ``set_aside_fields`` and ``set_aside_source`` are left out: they belong to the session,
    not the design.
    """
    data = asdict(replace(state, set_aside_fields=(), set_aside_source=None))
    del data["set_aside_fields"], data["set_aside_source"]
    return data


def _element_from_dict(data: dict) -> AnyElement:
    """One element of ``state_to_dict`` output, whose kind its keys tell."""
    if "incidence_deg" in data:
        scan = data.get("scan")
        outline = data.get("outline_mm")
        if scan is not None and scan.get("part") is not None:
            scan = {**scan, "part": ScannerPart(**scan["part"])}
        oap_part = data.get("oap_part")
        return PlacedMirror(
            **{
                **data,
                "oap_part": None if oap_part is None else OapPart(**oap_part),
                "shape": MirrorShape(data["shape"]),
                "scan": None if scan is None else MirrorScan(**scan),
                "outline_mm": None if outline is None else tuple(tuple(pair) for pair in outline),
            }
        )
    if "entry_face" in data:
        return PlacedCubeSection(**data)
    if "vane_count" in data:
        return PlacedObstruction(**{**data, "shape": ObstructionShape(data["shape"])})
    if "diameter_mm" in data:
        return PlacedAperture(**data)
    surfaces = [LensSurface(**surface) for surface in data["surfaces"]]
    window = None if data.get("window") is None else WindowSpec(**data["window"])
    aberrations = data.get("aberrations")
    aberrations = None if aberrations is None else LensAberrations(**aberrations)
    objective = data.get("objective")
    objective = None if objective is None else AplanaticObjective.from_dict(objective)
    return PlacedLens(
        **{
            **data,
            "surfaces": surfaces,
            "window": window,
            "aberrations": aberrations,
            "objective": objective,
        }
    )


def _beam_from_dict(data: dict) -> BeamField:
    """A ``BeamField`` from ``asdict`` output, whose vignetting factors are a nested dict."""
    return BeamField(
        **{
            **data,
            "vignetting": VignettingFactors(**data["vignetting"]),
            "scan_angles_deg": tuple(data.get("scan_angles_deg", ())),
        }
    )


def _field_from_dict(data: dict) -> AnyField:
    """A field from ``asdict`` output: it does not record the class, but only an object point
    has an NA."""
    if "numerical_aperture" in data:
        return ObjectPoint(**{**data, "scan_angles_deg": tuple(data.get("scan_angles_deg", ()))})
    return _beam_from_dict(data)


def _light_guide_from_dict(data: dict) -> LightGuide:
    """A ``LightGuide`` from ``asdict`` output, with the light it keeps aside."""
    before = data.get("light_before")
    if before is not None:
        before = LightBeforeGuide(
            **{
                **before,
                "fields": tuple(_field_from_dict(each) for each in before["fields"]),
                "beam_profile": BeamProfile(before["beam_profile"]),
            }
        )
    return LightGuide(
        **{**data, "light_before": before, "rays": GuideRays(data.get("rays", "points"))}
    )


def state_from_dict(data: dict) -> OpticalState:
    """Rebuild an ``OpticalState`` from ``state_to_dict`` output."""
    elements = [_element_from_dict(element_data) for element_data in data["elements"]]
    fields = [_field_from_dict(field_data) for field_data in data["fields"]]
    # JSON turns the assembly ids, which are dictionary keys, into text.
    assembly_names = {int(key): name for key, name in data["assembly_names"].items()}
    source_data = data.get("imported_from")
    imported_from = None
    if source_data is not None:
        imported_from = ImportedSource(
            **{
                **source_data,
                "imported_design": state_from_dict(source_data["imported_design"]),
                "notes": tuple(source_data["notes"]),
            }
        )
    detector_data = data.get("detector")
    detector = None
    if detector_data is not None:
        shape = DetectorShape(detector_data["shape"])
        detector = Detector(**{**detector_data, "shape": shape})
    phantom_data = data.get("tissue_phantom")
    phantom = None
    if phantom_data is not None:
        phantom = TissuePhantom(**{**phantom_data, "box_mm": tuple(phantom_data["box_mm"])})
    emitter_data = data.get("emitter")
    guide_data = data.get("light_guide")
    return OpticalState(
        **{
            **data,
            "light_guide": None if guide_data is None else _light_guide_from_dict(guide_data),
            "tissue_phantom": phantom,
            "emitter": None if emitter_data is None else Emitter(**emitter_data),
            "detector": detector,
            "scan_mirror": ScanMirror(**data["scan_mirror"]),
            "beam_profile": BeamProfile(data["beam_profile"]),
            "elements": elements,
            "fields": fields,
            "assembly_names": assembly_names,
            "imported_from": imported_from,
            "colour_rule": ColourRule(data["colour_rule"]),
            "tolerances": tolerance_set_from_dict(data["tolerances"]),
            "scan_pattern": ScanPattern(data.get("scan_pattern", ScanPattern.LINES_AND_CORNERS)),
            # JSON turns the assembly ids into text, as for the names.
            "instruments": {
                int(key): Instrument(**recipe)
                for key, recipe in data.get("instruments", {}).items()
            },
        },
    )
