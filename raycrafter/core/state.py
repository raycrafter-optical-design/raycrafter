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
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum

import raycrafter
from raycrafter.core.objective import OBJECTIVE_PROVENANCE, AplanaticObjective
from raycrafter.core.prescription import (
    LensSurface,
    flipped_prescription,
    lens_thickness,
    surfaces_in_air,
)

# The element and field types have modules of their own; the rest of RayCrafter imports them
# from here.
from raycrafter.core.state_elements import (  # noqa: F401 (re-exported)
    DEFAULT_VANE_ANGLE_DEG,
    DEFAULT_VANE_COUNT,
    DEFAULT_VANE_WIDTH_MM,
    Detector,
    DetectorHousing,
    DetectorShape,
    ElementRef,
    HousingOpening,
    HousingWindow,
    LensCoating,
    MirrorScan,
    MirrorShape,
    OapPart,
    ObstructionShape,
    PlacedAperture,
    PlacedCubeSection,
    PlacedMirror,
    PlacedObstruction,
    PolarisationPlate,
    PolarisationPlateKind,
    ReturnPass,
    ScannerPart,
    ScanPattern,
    new_element_id,
    plain_reference,
)
from raycrafter.core.state_fields import (  # noqa: F401 (re-exported)
    DEFAULT_WAVELENGTH_NM,
    AnyField,
    BeamField,
    BeamProfile,
    ColourRule,
    GuideRays,
    LightBeforeGuide,
    LightGuide,
    ObjectPoint,
    PointInTissue,
    PolarisationKind,
    SetAsideSource,
    SourcePolarisation,
    VignettingFactors,
)
from raycrafter.core.tissue_scattering import Emitter, TissuePhantom
from raycrafter.core.tolerance_set import ToleranceSet, tolerance_set_from_dict

AXIS_START_Z = 0.0  # mm, where the beams start
# Rays drawn across each field in the side view and the report's ray diagram. The count is
# odd, so that one of them is the field's central ray.
DEFAULT_RAYS_PER_FIELD = 5
MIN_RAYS_PER_FIELD = 3
MAX_RAYS_PER_FIELD = 31  # more rays only clutter the drawing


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


class CubeKind(StrEnum):
    """How a beam splitter cube's diagonal shares the light (#592)."""

    SPLIT = "split"
    POLARISING = "polarising"


@dataclass(frozen=True)
class BeamSplitterCube:
    """What makes a square window a beam splitter cube (#592): its 45-degree diagonal, and which way
    the light goes there (see ``raycrafter.core.beam_splitter_cube``, which has the rules).

    Attributes
    ----------
    turn_deg : float
        The direction light on this pass is turned towards by the diagonal, or would be: 0 (+x),
        90 (+y), 180 (-x) or 270 (-y), as ``PlacedMirror.turn_deg``. Light coming back the other
        way is turned the opposite way.
    turns : bool
        True if the diagonal turns the light on the pass this element stands for; False if the
        light goes straight through.
    turns_back : bool
        The same for light coming back the other way.
    kind : CubeKind
        How the diagonal shares the light between the two ways (``raycrafter.core.polarisation``):
        the same share for any polarisation, or a polarising one, which lets p (along the side it
        turns to) straight on and turns s. It loses none: what is not let through is turned.
    turned_share : float
        Of a split: the share of the light turned, 0 to 1.
    straight_share : float or None
        Of a split that absorbs light, as a maker's does: the share let straight on. None: all the
        rest.
    p_transmitted, s_turned : float
        Of a polarising cube: the share of p light let straight on (Tp) and of s light turned (Rs).
    p_turned, s_transmitted : float or None
        Of a polarising cube that absorbs light, as one with a wire grid does: the share of p light
        turned (Rp) and of s light let straight on (Ts). None: all the rest.
    """

    turn_deg: float
    turns: bool
    turns_back: bool
    kind: CubeKind = CubeKind.SPLIT
    turned_share: float = 0.5
    # Typical of a broadband polarising cube, and no vendor's: a user puts in the maker's own
    p_transmitted: float = 0.95
    s_turned: float = 0.995
    p_turned: float | None = None
    s_transmitted: float | None = None
    straight_share: float | None = None

    @property
    def has_makers_shares(self) -> bool:
        """Whether both ways are given, as of a catalogue cube, and so may not add up to 1."""
        return self.s_transmitted is not None or self.straight_share is not None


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
        True if the lens is turned around relative to the catalogue. Of a datasheet objective:
        its sample is behind it, so light goes to the sample (#648), not from it.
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
        bent by the objective's own mapping (``raycrafter.core.objective_optiland``). It can be
        ``flipped``, but not have aberrations or be paired.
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
    outside_diameter_mm : float or None
        The outside diameter of the glass (mm), where it is larger than what lets light through
        (#145): light stops at ``semi_aperture``, and the lens is drawn, spaced, labelled and
        made into a solid at this size (``whole_glass``). None if ``semi_aperture`` is the size
        for both: a lens whose whole glass is clear (nearly all of Thorlabs'), one whose vendor
        states one size only, a rectangular one, or one saved before #145.
    tilt_x_deg, tilt_y_deg : float
        How far a flat plate (a dichroic, filter or window) is tilted, in degrees: about the
        bench's x axis, then about its y axis, each by the right-hand rule (#425). It turns
        about its centre, the middle of its thickness on the axis, as in a cube or holder;
        the elements behind stay on the axis, and only the light is shifted and aberrated.
        Only a flat plate is tilted (``plate_tilt``); 0 for every other lens.
    coating : LensCoating or None
        The coating the user gave the lens (#316, ``raycrafter.core.lens_coating``); None (the
        default) if they gave none. It counts only where the catalogue does not state the
        lens's coating, and changes how much light passes, not where the rays go. A window's
        is in ``window``.
    cube : BeamSplitterCube or None
        Set only for a beam splitter cube (#592), which is also a (square) ``window``: which way
        its diagonal sends the light.
    polarisation : PolarisationPlate or None
        Set only for a wave plate or a polariser (#592), which is also a (round) ``window``.
    sine_condition : bool
        True for an ideal lens that sends light to a sample as an objective does
        (``raycrafter.core.sine_lens``, #593): a paraxial lens but for its real rays.
    both_ways : bool
        Of an ideal lens with ``sine_condition``: it obeys it for light from either side and of any
        vergence (``sine_lens.FourierLens``, #605), so it can be part of a relay or met again.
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
    coating: LensCoating | None = None
    outside_diameter_mm: float | None = None
    cube: BeamSplitterCube | None = None
    polarisation: PolarisationPlate | None = None
    sine_condition: bool = False
    both_ways: bool = False

    @property
    def has_outside_size(self) -> bool:
        """True if the glass has a size of its own, beyond where light stops (#145)."""
        return self.outside_diameter_mm is not None

    @property
    def outside_semi_diameter_mm(self) -> float:
        """How far the glass reaches from the axis (mm): half its outside diameter; the
        ``semi_aperture`` (of a rectangular lens, half its height) where that is the size for both."""
        if self.outside_diameter_mm is not None:
            return 0.5 * self.outside_diameter_mm
        return self.semi_aperture

    def whole_glass(self) -> PlacedLens:
        """The lens as a piece of glass, for whatever draws, spaces or makes it rather than
        tracing light through it (#145): a copy whose one size is the outside one, with every
        face curved out to it. The lens itself if it has no separate outside size."""
        if not self.has_outside_size:
            return self
        in_air = {number for number, _z in surfaces_in_air(self.surfaces)}
        return replace(
            self,
            surfaces=[
                surface if number in in_air else replace(surface, semi_aperture_mm=None)
                for number, surface in enumerate(self.surfaces)
            ],
            semi_aperture=self.outside_semi_diameter_mm,
            outside_diameter_mm=None,
        )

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
    def is_objective_to_sample(self) -> bool:
        """True for a datasheet objective whose light goes to the sample: it is ``flipped`` (#648)."""
        return self.objective is not None and self.flipped

    @property
    def has_two_sides(self) -> bool:
        """True for a lens that turning round changes: any but an ideal thin one."""
        return not self.is_ideal_thin_lens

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


# Anything that stands on the axis between the source plane and the image plane.
AnyElement = PlacedLens | PlacedAperture | PlacedMirror | PlacedObstruction | PlacedCubeSection


def is_fold_mirror(element: AnyElement) -> bool:
    """True for a flat fold mirror, which bends no light: it only folds the path (and may
    block light outside its outline). False for a curved mirror, which focuses."""
    return isinstance(element, PlacedMirror) and element.radius_mm is None


def is_beam_splitter_cube(element: AnyElement) -> bool:
    """True for a beam splitter cube (#592, ``raycrafter.core.beam_splitter_cube``)."""
    return isinstance(element, PlacedLens) and element.cube is not None


def _bends_the_light_alone(lens: PlacedLens) -> PlacedLens:
    """A copy with what does not change the path of the light set to its default
    (``OpticalState.optics_alone``)."""
    plain = replace(lens, is_back_aperture=False, label="", coating=None)
    if lens.cube is not None:
        way = lens.cube
        plain.cube = BeamSplitterCube(way.turn_deg, way.turns, way.turns_back)
    if lens.polarisation is not None:
        plain.polarisation = None
        plain.part_number = ""  # it says what the plate does and for which wavelength
    return plain


def is_polarisation_plate(element: AnyElement) -> bool:
    """True for a wave plate or polariser (#592, ``raycrafter.core.polarisation_plates``)."""
    return isinstance(element, PlacedLens) and element.polarisation is not None


def turns_light(element: AnyElement) -> bool:
    """True for a beam splitter cube whose diagonal turns the light on the pass this element
    stands for: the path folds at its middle (``fold_path``)."""
    return isinstance(element, PlacedLens) and element.cube is not None and element.cube.turns


def parts_light(element: AnyElement) -> bool:
    """True for a beam splitter cube that sends light coming back another way than it came: that
    light meets nothing in front of the cube again (``return_pass``)."""
    if not isinstance(element, PlacedLens) or element.cube is None:
        return False
    return element.cube.turns != element.cube.turns_back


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


def is_plain_fold(element: AnyElement) -> bool:
    """True for a flat mirror that does nothing to the light but block what misses its face, so that
    the unfolded design may be traced without it: any but one that sends the light back tilted
    (``PlacedMirror.tilt_deg``, #588), which turns it."""
    return isinstance(element, PlacedMirror) and is_fold_mirror(element) and not element.is_tilted


def is_thin_insert(element: AnyElement) -> bool:
    """True for an element with no thickness that bends no light: an aperture, an obstruction
    or a flat fold mirror.

    Unlike a lens it may be put into a locked gap or an assembly, and taken out again, without
    disturbing what is around it (see ``placement`` and ``moving``). A curved mirror focuses,
    so it is placed as a (paraxial) lens is.
    """
    return isinstance(element, (PlacedAperture, PlacedObstruction)) or is_fold_mirror(element)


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
    configuration : int or None
        The file's configuration that was imported (from 1, #524); None for the one its
        surfaces are saved in. A re-import takes the same one.
    """

    file_format: str
    file_name: str
    content_base64: str
    sha256: str
    imported_by: str
    imported_design: OpticalState
    notes: tuple[str, ...] = ()
    configuration: int | None = None

    @classmethod
    def from_bytes(
        cls,
        file_format: str,
        file_name: str,
        content: bytes,
        imported_by: str,
        imported_design: OpticalState,
        notes: list[str] | tuple[str, ...] = (),
        configuration: int | None = None,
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
            configuration=configuration,
        )

    def content(self) -> bytes:
        """The file's original bytes."""
        return base64.b64decode(self.content_base64)


# The value of one input of an instrument: a number, or the name of a choice.
InstrumentInput = float | str


@dataclass
class Instrument:
    """A live instrument (#377): the recipe of an assembly that rebuilds when its inputs change.

    The elements it made are an ordinary assembly on the bench; ``OpticalState.instruments``
    holds this recipe under that assembly's id. Its elements change only through its inputs
    (``raycrafter.core.instruments``, which has the rules); moving the whole assembly is
    allowed, and detaching it leaves single elements.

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
        could be a light source or a stop. It is never behind the first lens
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
        (``raycrafter.core.phantom_settings``). With one, its emitter sets the fields.
    emitter : Emitter or None
        Where in the phantom the light starts; None (the default) for
        ``phantom_settings.default_emitter``. The fields are object points at its middle and
        edge.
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
    ignore_field_curvature : bool or None
        Whether each point of the field is judged at its own best focus, so that field curvature and
        tilt do not count as blur (#646); None (the default) until the user chooses: they do not
        where mirrors scan (``own_focus.ignores_field_curvature``).
    instruments : dict of int to Instrument
        The live instruments (#377), by the id of the assembly of the elements each made
        (``raycrafter.core.instruments``). An assembly that is not here is a plain one.
    return_passes : list of ReturnPass
        The mirrors that send the light back through elements it has passed (#588); at most
        one for now (``raycrafter.core.return_pass``).
    source_polarisation : SourcePolarisation
        The polarisation of every field's light, unpolarised by default (#592,
        ``raycrafter.core.polarisation``). It changes no ray.
    source_power_mw : float or None
        The power of each beam as it leaves the source plane, e.g. a laser's (#592); None, the
        default, if it is not given. It only turns the light on the detector into mW
        (``raycrafter.core.light_on_target``).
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
    # Its conic constant and its even aspheric terms (of r^2, r^4, ...), which only an image with
    # equal radii has (#195).
    image_conic: float = 0.0
    image_aspheric_coefficients: tuple[float, ...] = ()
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
    # The object points before a tissue phantom's emitter took their place, which
    # ``phantom_settings.clear_tissue_phantom`` puts back. Not saved in files.
    fields_before_phantom: tuple[AnyField, ...] = field(default=(), compare=False)
    # Where the source plane was before switching to object points moved it, and where it was
    # moved to (``fields.set_finite_object``). Not saved either.
    set_aside_source: SetAsideSource | None = field(default=None, compare=False)
    rays_per_field: int = DEFAULT_RAYS_PER_FIELD
    colour_rule: ColourRule = ColourRule.WAVELENGTH
    colour_rule_automatic: bool = True
    detector: Detector | None = None
    fields_fill_stop: bool = False
    stop_fill_fraction: float = 1.0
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
    ignore_field_curvature: bool | None = None
    instruments: dict[int, Instrument] = field(default_factory=dict)
    return_passes: list[ReturnPass] = field(default_factory=list)
    source_polarisation: SourcePolarisation = SourcePolarisation()
    source_power_mw: float | None = None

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
        """What the source plane is in: the medium of the gap it lies in (``gap_at_source``)."""
        return self.medium_behind(self.gap_at_source())

    def gap_at_source(self) -> int:
        """The gap the source plane lies in, by the element in front of it: -1
        (``gaps.SOURCE_GAP_INDEX``) if there is none. With beams an aperture may stand in front
        of it; the gap behind that aperture is then the one."""
        in_front = [
            index
            for index, element in enumerate(self.elements)
            if self.is_in_front_of_source(element)
        ]
        return in_front[-1] if in_front else -1

    def is_in_front_of_source(self, element: AnyElement) -> bool:
        """True if the light starts behind an element: the element ends at or in front of the
        source plane. A thin lens right on the source plane, whose back is its front, is not
        in front of it: it bends the light, which reaches it from the gap in front (#521)."""
        if element.back_z > self.source_z + 1e-9:
            return False
        return not (isinstance(element, PlacedLens) and element.z >= self.source_z - 1e-9)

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

        Only what changes the path of the light counts (``optics_alone``).
        """
        if self.imported_from is None:
            return None
        return self.optics_alone() != self.imported_from.imported_design.optics_alone()

    def optics_alone(self) -> OpticalState:
        """A copy with what does not change the path of the light set to its default.

        Which field is selected, how many rays are drawn, whether the colour rule is automatic,
        the detector, which element is the back aperture, the evaluation plane, the tolerances,
        the tissue phantom and its emitter, the names of elements and assemblies, the coatings
        given to lenses, the polarisation and power of the light, the axis of a wave plate or polariser and
        how a beam splitter cube shares the light (#592), the instruments' recipes and the return
        pass's rule (not the elements either made) are so.
        """
        return replace(
            self,
            elements=[
                _bends_the_light_alone(element)
                if isinstance(element, PlacedLens)
                else replace(element, is_back_aperture=False, label="")
                for element in self.elements
            ],
            assembly_names={},
            instruments={},  # the recipes: the elements they made are kept
            return_passes=[],  # likewise the rule: the elements it made are kept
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
            source_polarisation=SourcePolarisation(),  # it moves no ray (#592)
            source_power_mw=None,
            fast_scanner_id=None,  # which scan a sweep turns changes no optics
            ignore_field_curvature=None,  # nor does how the image is judged
            # Nor does the fill factor of beams that are uniform.
            gaussian_fill_factor=self.gaussian_fill_factor
            if self.beam_profile == BeamProfile.GAUSSIAN
            else 1.0,
        )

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

    def first_lens_behind_windows(self) -> PlacedLens | PlacedMirror | None:
        """The first lens or curved mirror that is not a window; None if there is none. It is what
        the rays of a tissue phantom's emitter are aimed at, through a coverslip."""
        return next(
            (
                element
                for element in self.focusing_elements
                if not (isinstance(element, PlacedLens) and element.window is not None)
            ),
            None,
        )

    @property
    def has_points_in_tissue(self) -> bool:
        """Whether the fields are the unscattered rays of a tissue phantom's emitter
        (``emitter_points``), which start inside the tissue."""
        light = self.fields[0] if self.fields else None
        return isinstance(light, ObjectPoint) and light.in_tissue is not None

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
    ``set_aside_fields``, ``set_aside_source`` and ``fields_before_phantom`` are left out: they
    belong to the session, not the design.
    """
    data = asdict(
        replace(state, set_aside_fields=(), set_aside_source=None, fields_before_phantom=())
    )
    del data["set_aside_fields"], data["set_aside_source"], data["fields_before_phantom"]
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
        rectangle = data.get("rectangle_mm")
        return PlacedAperture(
            **{**data, "rectangle_mm": None if rectangle is None else tuple(rectangle)}
        )
    surfaces = [LensSurface(**surface) for surface in data["surfaces"]]
    window = None if data.get("window") is None else WindowSpec(**data["window"])
    cube = data.get("cube")
    if cube is not None:
        cube = BeamSplitterCube(**{**cube, "kind": CubeKind(cube.get("kind", CubeKind.SPLIT))})
    plate = data.get("polarisation")
    if plate is not None:
        achromatic = plate.get("achromatic_nm")
        plate = PolarisationPlate(
            **{
                **plate,
                "kind": PolarisationPlateKind(plate["kind"]),
                "achromatic_nm": None if achromatic is None else tuple(achromatic),
            }
        )
    aberrations = data.get("aberrations")
    aberrations = None if aberrations is None else LensAberrations(**aberrations)
    coating = data.get("coating")
    coating = None if coating is None else LensCoating(**coating)
    objective = data.get("objective")
    objective = None if objective is None else AplanaticObjective.from_dict(objective)
    rectangle = data.get("rectangle_mm")
    return PlacedLens(
        **{
            **data,
            "surfaces": surfaces,
            "rectangle_mm": None if rectangle is None else tuple(rectangle),
            "window": window,
            "cube": cube,
            "polarisation": plate,
            "aberrations": aberrations,
            "objective": objective,
            "coating": coating,
        }
    )


def detector_from_dict(data: dict) -> Detector:
    """A detector from ``asdict`` output, whose housing is a nested dict."""
    housing = data.get("housing")
    if housing is not None:
        openings = tuple(HousingOpening(**opening) for opening in housing["openings"])
        window = housing.get("window")
        window = None if window is None else HousingWindow(**window)
        housing = DetectorHousing(**{**housing, "openings": openings, "window": window})
    return Detector(**{**data, "shape": DetectorShape(data["shape"]), "housing": housing})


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
        in_tissue = data.get("in_tissue")
        return ObjectPoint(
            **{
                **data,
                "scan_angles_deg": tuple(data.get("scan_angles_deg", ())),
                "in_tissue": None if in_tissue is None else PointInTissue(**in_tissue),
            }
        )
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


def _source_polarisation_from_dict(data: dict | None) -> SourcePolarisation:
    """A ``SourcePolarisation`` from ``asdict`` output; unpolarised if there is none."""
    if data is None:
        return SourcePolarisation()
    return SourcePolarisation(PolarisationKind(data["kind"]), data["angle_deg"])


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
    detector = None if detector_data is None else detector_from_dict(detector_data)
    phantom_data = data.get("tissue_phantom")
    phantom = None
    if phantom_data is not None:
        phantom = TissuePhantom(**{**phantom_data, "box_mm": tuple(phantom_data["box_mm"])})
    emitter_data = data.get("emitter")
    guide_data = data.get("light_guide")
    return OpticalState(
        **{
            **data,
            "image_aspheric_coefficients": tuple(data.get("image_aspheric_coefficients", ())),
            "light_guide": None if guide_data is None else _light_guide_from_dict(guide_data),
            "tissue_phantom": phantom,
            "emitter": None if emitter_data is None else Emitter(**emitter_data),
            "detector": detector,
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
            "return_passes": [ReturnPass(**each) for each in data.get("return_passes", [])],
            "source_polarisation": _source_polarisation_from_dict(data.get("source_polarisation")),
        },
    )
