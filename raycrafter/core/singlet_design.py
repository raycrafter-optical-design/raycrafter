"""Designing a glass singlet from its focal length and diameter, to be saved as a user part (#368).

The user gives the focal length (positive or negative), the diameter, the glass, the
wavelength the focal length is meant at, and the shape (``SHAPES``). The lens is designed for
an object at infinity, in air, with its front face towards the light.

Shape
-----
The bending of a lens is its Coddington shape factor q = (R2 + R1) / (R2 - R1) =
(c1 + c2) / (c1 - c2), with c = 1 / R and R > 0 for a centre of curvature behind the face:

- plano (plano-convex or plano-concave): q = +1, the curved face first, towards the light
  (the way round with the less spherical aberration for a collimated beam);
- equi (biconvex or biconcave): q = 0;
- best form: the bending with the least spherical aberration of a thin lens for an object at
  infinity, q = 2 (n^2 - 1) / (n + 2) (Hecht, "Optics", 5th ed., sec. 6.3.1; Smith, "Modern
  Optical Engineering"), 0.71 for n = 1.5; the same for a negative lens;
- meniscus: any q with |q| > 1, given by the user.

Thickness and radii
-------------------
For a centre thickness t the radii that give the focal length f at index n come from the
thick-lens formula 1/f = (n - 1)(c1 - c2) + (n - 1)^2 t c1 c2 / n, with c1 and c2 in the ratio
the shape factor sets (``curvatures_for``). The centre thickness is set so that the glass is
nowhere thinner than a minimum (``default_min_thickness_mm`` unless given): at the rim of a
positive lens, at the centre of a negative one. The radii and the thickness depend on each
other, so the two are worked out in turn until they agree. A centre thickness may be given
instead.

Asphere
-------
With ``asphere`` "conic", the front face is a conic, and with "even" a conic with h^4, h^6
and h^8 terms (``prescription``), solved by least squares so that rays parallel to the axis,
across the full diameter, all meet at the paraxial focus: no spherical aberration on axis for
an object at infinity, as a catalogue asphere is made. The vertex radii, so the focal length,
are those of the spherical lens. The solve uses an exact meridional ray trace of the two
faces written here (``_ray_errors_mm``), as it is quicker than building an Optiland system for
each step; the tests check its result by RayCrafter's own trace.

Cylinder and rectangle
----------------------
With ``cylinder`` True the faces are cylinders (#365): the same curves, in the lens's own y-z
section only, so the focal length is that of the power section, along the lens's own y, and
there is none along x. Everything above holds in that section. A cylinder is designed in the
same way; its "diameter" is its height across the cylinder's axis. With ``width_mm`` given the
lens is rectangular, that wide along its own x (the cylinder's axis) and ``diameter_mm`` high.

The lens is an ordinary ``PlacedLens`` with two surfaces, so it is placed, traced, saved in
files and exported as a catalogue lens is. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from raycrafter.core import optic_builder
from raycrafter.core.materials import AIR, material_label, named_material
from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import PlacedLens
from raycrafter.core.user_parts import UserPart, UserPartError, part_from_elements, save_part
from raycrafter.lenscatalog.catalog import LensCatalog

PLANO = "plano"
EQUI = "equi"
BEST_FORM = "best form"
MENISCUS = "meniscus"
SHAPES = (PLANO, EQUI, BEST_FORM, MENISCUS)
SHAPE_LABELS = {
    PLANO: "Plano-convex / plano-concave",
    EQUI: "Biconvex / biconcave",
    BEST_FORM: "Best form (object at infinity)",
    MENISCUS: "Meniscus",
}

NO_ASPHERE = "none"
CONIC = "conic"
EVEN_ASPHERE = "even"
ASPHERES = (NO_ASPHERE, CONIC, EVEN_ASPHERE)
ASPHERE_LABELS = {NO_ASPHERE: "None", CONIC: "Conic", EVEN_ASPHERE: "Conic + h⁴, h⁶, h⁸"}

# Glasses offered by the dialog, those vendors make singlets of; scripts may name any glass.
SINGLET_GLASSES = ("N-BK7", "SILICA", "N-SF11", "N-LASF9", "N-SF6", "CAF2", "ZNSE")

DEFAULT_GLASS = "N-BK7"
DEFAULT_WAVELENGTH_NM = 587.6  # the d line, where glass data sheets give the index
DEFAULT_MENISCUS_SHAPE_FACTOR = 2.0
# The default minimum thickness is this share of the diameter, but never under the floor: 2 mm
# for a 25.4 mm lens, about what catalogue singlets of that size have at their thinnest.
MIN_THICKNESS_SHARE = 0.08
MIN_THICKNESS_FLOOR_MM = 1.0

_THICKNESS_TOLERANCE_MM = 1e-9
_ASPHERE_THICKNESS_TOLERANCE_MM = 1e-6  # each asphere solve may end a hair from the last
_MAX_THICKNESS_ITERATIONS = 100
_PROFILE_SAMPLES = 200  # heights at which the thickness across the lens is looked at
_SOLVE_RAY_COUNT = 64  # rays across the pupil, in rings of equal area, for the asphere solve
_BAD_RAY_ERROR_MM = 10.0  # the solve's error for a ray that misses a face or is totally reflected
_MAX_SOLVE_STEPS = 60  # trials of the asphere solve: enough to bring the errors to nanometres
_EVEN_ASPHERE_ORDERS = (2, 3, 4)  # the h^4, h^6 and h^8 terms (a_i multiplies h^(2i))


@dataclass(frozen=True)
class SingletSpec:
    """What the user asks of a singlet.

    Attributes
    ----------
    focal_length_mm : float
        Effective focal length at ``wavelength_nm``: positive for a converging lens, negative
        for a diverging one.
    diameter_mm : float
        The clear diameter.
    glass : str
        A glass name the catalogues know ("N-BK7", "SILICA", ...), a material's label ("UV
        fused silica") or a model glass (``prescription.model_glass_name``).
    wavelength_nm : float
        Where the focal length is meant.
    shape : str
        One of ``SHAPES``.
    shape_factor : float or None
        The shape factor of a meniscus (|q| > 1); None for the other shapes.
    asphere : str
        One of ``ASPHERES``: the front face spherical, a conic, or a conic with even terms.
    min_thickness_mm : float or None
        The thinnest the glass may be anywhere across the diameter; None for
        ``default_min_thickness_mm``. Not used if ``centre_thickness_mm`` is given.
    centre_thickness_mm : float or None
        The centre thickness, given; None to set it by the minimum thickness.
    cylinder : bool
        True for a cylindrical lens, with its power in its own y (module docstring).
    width_mm : float or None
        The width of a rectangular lens, along its own x; ``diameter_mm`` is then its height.
        None for a round lens.
    """

    focal_length_mm: float
    diameter_mm: float
    glass: str = DEFAULT_GLASS
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM
    shape: str = BEST_FORM
    shape_factor: float | None = None
    asphere: str = NO_ASPHERE
    min_thickness_mm: float | None = None
    centre_thickness_mm: float | None = None
    cylinder: bool = False
    width_mm: float | None = None


@dataclass(frozen=True)
class SingletDesign:
    """A designed singlet: its surfaces and what they give.

    Attributes
    ----------
    spec : SingletSpec
        What was asked for, its glass given by its name.
    refractive_index : float
        The glass's index at the design wavelength.
    shape_factor : float
        Coddington's q of the vertex radii.
    surfaces : list of LensSurface
        Front and back, for ``PlacedLens.surfaces``.
    centre_thickness_mm, edge_thickness_mm, thinnest_mm : float
        The glass's thickness on the axis, at the rim and at its thinnest.
    back_focal_length_mm : float
        Paraxial, from the back vertex to the focus (negative: a virtual focus in front).
    rms_spot_um : float
        The on-axis RMS spot radius at the paraxial focus, of a beam from infinity filling the
        diameter, by the trace used to solve the asphere; NaN if some of those rays miss the
        back face or are totally reflected (a lens too strong for its diameter).
    """

    spec: SingletSpec
    refractive_index: float
    shape_factor: float
    surfaces: list[LensSurface] = field(default_factory=list)
    centre_thickness_mm: float = 0.0
    edge_thickness_mm: float = 0.0
    thinnest_mm: float = 0.0
    back_focal_length_mm: float = 0.0
    rms_spot_um: float = 0.0

    @property
    def name(self) -> str:
        """A name for the part, e.g. "N-BK7 f=100 Ø25.4 best form, conic" or, rectangular
        (width x height), "N-BK7 f=50 30x25 plano cylinder"."""
        spec = self.spec
        asphere = "" if spec.asphere == NO_ASPHERE else f", {spec.asphere} asphere"
        size = (
            f"Ø{spec.diameter_mm:g}"
            if spec.width_mm is None
            else f"{spec.width_mm:g}x{spec.diameter_mm:g}"
        )
        cylinder = " cylinder" if spec.cylinder else ""
        return (
            f"{material_label(spec.glass)} f={spec.focal_length_mm:g} {size} "
            f"{spec.shape}{cylinder}{asphere}"
        )

    def lens(self, z: float = 0.0) -> PlacedLens:
        """The singlet as a lens with its front vertex at ``z``, called ``name``."""
        spec = self.spec
        return PlacedLens(
            part_number=self.name,
            surfaces=[
                replace(LensSurface(**vars(surface)), is_cylinder=spec.cylinder)
                for surface in self.surfaces
            ],
            semi_aperture=spec.diameter_mm / 2.0,
            z=z,
            is_negative=spec.focal_length_mm < 0.0,
            rectangle_mm=None if spec.width_mm is None else (spec.width_mm, spec.diameter_mm),
        )


def best_form_shape_factor(refractive_index: float) -> float:
    """The shape factor of the thin lens with the least spherical aberration for an object at
    infinity: q = 2 (n^2 - 1) / (n + 2)."""
    n = refractive_index
    return 2.0 * (n * n - 1.0) / (n + 2.0)


def default_min_thickness_mm(diameter_mm: float) -> float:
    """The thinnest a lens of this diameter is made by default (``MIN_THICKNESS_SHARE``)."""
    return max(MIN_THICKNESS_FLOOR_MM, MIN_THICKNESS_SHARE * diameter_mm)


def curvatures_for(
    focal_length_mm: float, refractive_index: float, thickness_mm: float, shape_factor: float
) -> tuple[float, float]:
    """The vertex curvatures (1/mm) of the front and back faces of a lens in air of this focal
    length, index, centre thickness and shape factor.

    With c1 = K (q + 1) / 2 and c2 = K (q - 1) / 2, the thick-lens formula is the quadratic
    (n - 1)^2 t (q^2 - 1) / (4 n) K^2 + (n - 1) K - 1/f = 0, whose root that tends to the thin
    lens's K = 1 / ((n - 1) f) as t goes to 0 is taken.

    Raises
    ------
    ValueError
        If no lens of this thickness and shape has the focal length.
    """
    n, power = refractive_index, 1.0 / focal_length_mm
    quadratic = (n - 1.0) ** 2 * thickness_mm * (shape_factor**2 - 1.0) / (4.0 * n)
    linear = n - 1.0
    discriminant = linear * linear + 4.0 * quadratic * power
    if discriminant < 0.0:
        raise ValueError(
            "No lens of this thickness and shape has that focal length: make it thinner or "
            "choose another shape"
        )
    # The stable form of the root: no cancellation when ``quadratic`` is small.
    curvature_difference = 2.0 * power / (linear + math.sqrt(discriminant))
    return (
        curvature_difference * (shape_factor + 1.0) / 2.0,
        curvature_difference * (shape_factor - 1.0) / 2.0,
    )


def design_singlet(spec: SingletSpec) -> SingletDesign:
    """Design the singlet ``spec`` asks for, as the module docstring describes.

    Raises
    ------
    ValueError
        If a number is out of range, the glass is unknown, the shape or asphere is not one
        offered, or no such lens can be made (too strong for its diameter, faces that would
        cross).
    """
    glass = _checked_glass(spec)
    spec = replace(spec, glass=glass)
    n = float(optic_builder.glass(glass).n(spec.wavelength_nm / 1000.0)[0])
    shape_factor = _shape_factor(spec, n)
    semi_aperture_mm = spec.diameter_mm / 2.0

    if spec.centre_thickness_mm is not None:
        thickness_mm = spec.centre_thickness_mm
        front, back = _spherical_faces(spec, n, shape_factor, thickness_mm)
        if spec.asphere != NO_ASPHERE:
            front, _ = _solve_asphere(spec, front, back, n, thickness_mm)
        profile = _thickness_profile(front, back, thickness_mm, semi_aperture_mm)
        if profile.min() <= 0.0:
            raise ValueError("At this centre thickness the faces would cross: make it thicker")
    else:
        min_thickness_mm = (
            default_min_thickness_mm(spec.diameter_mm)
            if spec.min_thickness_mm is None
            else spec.min_thickness_mm
        )
        # First with spherical faces, then, as the asphere changes the sag at the rim a
        # little, again with the asphere solved (each time from the last solution).
        thickness_mm = min_thickness_mm
        solved_terms = None
        passes = (False, True) if spec.asphere != NO_ASPHERE else (False,)
        for with_asphere in passes:
            for _ in range(_MAX_THICKNESS_ITERATIONS):
                front, back = _spherical_faces(spec, n, shape_factor, thickness_mm)
                if with_asphere:
                    front, solved_terms = _solve_asphere(
                        spec, front, back, n, thickness_mm, solved_terms
                    )
                profile = _thickness_profile(front, back, thickness_mm, semi_aperture_mm)
                change_mm = min_thickness_mm - float(profile.min())
                tolerance_mm = (
                    _ASPHERE_THICKNESS_TOLERANCE_MM if with_asphere else _THICKNESS_TOLERANCE_MM
                )
                if abs(change_mm) < tolerance_mm:
                    break
                thickness_mm += change_mm
            else:
                raise ValueError("The lens's thickness could not be settled: try another shape")

    front.thickness_after = thickness_mm
    back_focal_length_mm = _paraxial_focus(front, back, n, thickness_mm)[1]
    errors_mm = _ray_errors_mm(front, back, n, thickness_mm, semi_aperture_mm)
    return SingletDesign(
        spec=spec,
        refractive_index=n,
        shape_factor=shape_factor,
        surfaces=[front, back],
        centre_thickness_mm=thickness_mm,
        edge_thickness_mm=float(profile[-1]),
        thinnest_mm=float(profile.min()),
        back_focal_length_mm=back_focal_length_mm,
        rms_spot_um=1000.0 * float(np.sqrt(np.mean(errors_mm**2))),
    )


def save_singlet_part(
    spec: SingletSpec,
    folder: Path,
    name: str | None = None,
    overwrite: bool = False,
    catalog: LensCatalog | None = None,
) -> tuple[SingletDesign, UserPart]:
    """Design a singlet and save it as a user part in ``folder``; the design and the part
    (whose ``file_path`` is set).

    ``name`` names the part and the lens on the bench (its part number); None or blank gives
    the design's own (``SingletDesign.name``). It may not be the part number of a lens in
    ``catalog``, if one is given: a lens is looked up by its number (``user_parts``).

    Raises
    ------
    ValueError
        As ``design_singlet``, or ``user_parts.UserPartError`` if a part of that name exists
        and ``overwrite`` is False, or the name is a catalogue lens's number.
    """
    design = design_singlet(spec)
    lens = design.lens()
    part_name = (name or "").strip() or design.name
    if catalog is not None and catalog.get(part_name) is not None:
        raise UserPartError(
            f"{part_name!r} is the number of a lens in the catalogue: name it otherwise"
        )
    lens.part_number = part_name
    part = part_from_elements(part_name, [lens])
    save_part(part, folder, overwrite)
    return design, part


# ---------------------------------------------------------------- the checks and the shape


def _checked_glass(spec: SingletSpec) -> str:
    """The glass's name, after checking the numbers of ``spec`` and that the glass exists."""
    if not (math.isfinite(spec.focal_length_mm) and spec.focal_length_mm != 0.0):
        raise ValueError("A singlet needs a focal length other than 0")
    if not spec.diameter_mm > 0.0:
        raise ValueError("A singlet needs a diameter greater than 0 mm")
    if spec.width_mm is not None and not (math.isfinite(spec.width_mm) and spec.width_mm > 0.0):
        raise ValueError("A rectangular singlet needs a width greater than 0 mm")
    if not spec.wavelength_nm > 0.0:
        raise ValueError("The design wavelength must be greater than 0 nm")
    if spec.shape not in SHAPES:
        raise ValueError(f"The shape must be one of {', '.join(SHAPES)}, not {spec.shape!r}")
    if spec.asphere not in ASPHERES:
        raise ValueError(f"The asphere must be one of {', '.join(ASPHERES)}, not {spec.asphere!r}")
    if spec.min_thickness_mm is not None and not spec.min_thickness_mm > 0.0:
        raise ValueError("The minimum thickness must be greater than 0 mm")
    if spec.centre_thickness_mm is not None and not spec.centre_thickness_mm > 0.0:
        raise ValueError("The centre thickness must be greater than 0 mm")
    glass = named_material(spec.glass)
    if glass.casefold() == AIR:
        raise ValueError("A singlet must be made of glass, not air")
    optic_builder.glass(glass)  # raises ValueError for a glass no catalogue has
    return glass


def _shape_factor(spec: SingletSpec, refractive_index: float) -> float:
    """Coddington's q for the shape asked for."""
    if spec.shape == MENISCUS:
        if spec.shape_factor is None or not abs(spec.shape_factor) > 1.0:
            raise ValueError("A meniscus needs a shape factor q with |q| > 1")
        return spec.shape_factor
    if spec.shape_factor is not None:
        raise ValueError("A shape factor is given only for a meniscus")
    if spec.shape == PLANO:
        return 1.0
    if spec.shape == EQUI:
        return 0.0
    return best_form_shape_factor(refractive_index)


def _spherical_faces(
    spec: SingletSpec, refractive_index: float, shape_factor: float, thickness_mm: float
) -> tuple[LensSurface, LensSurface]:
    """The front and back faces, spherical, for this centre thickness.

    Raises
    ------
    ValueError
        If a face cannot reach the rim.
    """
    front_curvature, back_curvature = curvatures_for(
        spec.focal_length_mm, refractive_index, thickness_mm, shape_factor
    )
    front = LensSurface(
        radius=_radius(front_curvature), thickness_after=thickness_mm, material_after=spec.glass
    )
    back = LensSurface(radius=_radius(back_curvature), thickness_after=0.0, material_after=AIR)
    for face in (front, back):
        if not math.isfinite(surface_sag_mm(face, np.array([spec.diameter_mm / 2.0]))[0]):
            raise ValueError(
                f"A face of radius {abs(face.radius):.3g} mm cannot reach the rim of a "
                f"{spec.diameter_mm:g} mm lens: make the lens weaker or smaller"
            )
    return front, back


def _radius(curvature: float) -> float:
    """The radius (mm) of a curvature (1/mm); infinite for a flat."""
    return math.inf if curvature == 0.0 else 1.0 / curvature


def _thickness_profile(
    front: LensSurface, back: LensSurface, thickness_mm: float, semi_aperture_mm: float
) -> np.ndarray:
    """The glass's thickness (mm) at heights from the axis to the rim."""
    heights = np.linspace(0.0, semi_aperture_mm, _PROFILE_SAMPLES)
    return thickness_mm - surface_sag_mm(front, heights) + surface_sag_mm(back, heights)


# ---------------------------------------------------------------- the trace


def surface_sag_mm(surface: LensSurface, heights: np.ndarray) -> np.ndarray:
    """The sag (``prescription``'s formula); NaN where the surface does not exist."""
    sag, _ = _sag_and_slope(surface, heights)
    return sag


def _sag_and_slope(surface: LensSurface, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The sag (mm) and its slope dz/dh at these heights; NaN where the surface does not
    exist."""
    curvature = 0.0 if math.isinf(surface.radius) else 1.0 / surface.radius
    with np.errstate(invalid="ignore"):
        root = np.sqrt(1.0 - (1.0 + surface.conic) * curvature**2 * heights**2)
        sag = curvature * heights**2 / (1.0 + root)
        slope = curvature * heights / root
    for order, coefficient in enumerate(surface.aspheric_coefficients, start=1):
        sag = sag + coefficient * heights ** (2 * order)
        slope = slope + 2 * order * coefficient * heights ** (2 * order - 1)
    return sag, slope


def _paraxial_focus(
    front: LensSurface, back: LensSurface, refractive_index: float, thickness_mm: float
) -> tuple[float, float]:
    """The effective focal length and the back focal length (mm), by a paraxial y-nu trace
    of a ray parallel to the axis at height 1."""
    n = refractive_index
    front_power = (n - 1.0) / front.radius
    back_power = (1.0 - n) / back.radius
    angle_in_glass = -front_power / n  # n u' = n u - y phi, with u = 0 and y = 1
    height_at_back = 1.0 + thickness_mm * angle_in_glass
    angle_out = n * angle_in_glass - height_at_back * back_power
    return -1.0 / angle_out, -height_at_back / angle_out


def _ray_errors_mm(
    front: LensSurface,
    back: LensSurface,
    refractive_index: float,
    thickness_mm: float,
    semi_aperture_mm: float,
) -> np.ndarray:
    """Where rays parallel to the axis meet the paraxial focal plane (mm from the axis).

    An exact trace in the meridional plane of rays at heights in rings of equal area over the
    full diameter, so their RMS is that of the spot. NaN for a ray that misses a face or is
    totally reflected.
    """
    n = refractive_index
    heights = semi_aperture_mm * np.sqrt((np.arange(_SOLVE_RAY_COUNT) + 0.5) / _SOLVE_RAY_COUNT)
    focus_z = thickness_mm + _paraxial_focus(front, back, n, thickness_mm)[1]

    # The front face: each ray meets it at its own height.
    front_sag, front_slope = _sag_and_slope(front, heights)
    direction_y, direction_z = _refract(
        np.zeros_like(heights), np.ones_like(heights), front_slope, 1.0 / n
    )

    # The back face: Newton's method on the distance along the ray.
    distance = (thickness_mm - front_sag) / direction_z
    for _ in range(30):
        y = heights + distance * direction_y
        z = front_sag + distance * direction_z
        back_sag, back_slope = _sag_and_slope(back, y)
        mismatch = z - thickness_mm - back_sag
        distance = distance - mismatch / (direction_z - back_slope * direction_y)
    y = heights + distance * direction_y
    z = front_sag + distance * direction_z
    _, back_slope = _sag_and_slope(back, y)
    direction_y, direction_z = _refract(direction_y, direction_z, back_slope, n)

    with np.errstate(invalid="ignore", divide="ignore"):
        errors = y + (focus_z - z) * direction_y / direction_z
    return np.where(np.isfinite(errors), errors, np.nan)


def _refract(
    direction_y: np.ndarray, direction_z: np.ndarray, slope: np.ndarray, index_ratio: float
) -> tuple[np.ndarray, np.ndarray]:
    """Snell's law in vector form: the new unit direction of rays going towards +z through a
    face of this slope dz/dh, ``index_ratio`` being n before / n after. NaN where a ray is
    totally reflected."""
    normal_norm = np.sqrt(1.0 + slope**2)
    normal_y, normal_z = -slope / normal_norm, 1.0 / normal_norm  # points along +z
    cos_in = direction_y * normal_y + direction_z * normal_z
    with np.errstate(invalid="ignore"):
        cos_out = np.sqrt(1.0 - index_ratio**2 * (1.0 - cos_in**2))
    factor = cos_out - index_ratio * cos_in
    return (
        index_ratio * direction_y + factor * normal_y,
        index_ratio * direction_z + factor * normal_z,
    )


def _solve_asphere(
    spec: SingletSpec,
    front: LensSurface,
    back: LensSurface,
    refractive_index: float,
    thickness_mm: float,
    start: np.ndarray | None = None,
) -> tuple[LensSurface, np.ndarray]:
    """The front face with the conic (and, for ``EVEN_ASPHERE``, the h^4 to h^8 terms) that
    bring rays parallel to the axis to the paraxial focus, by least squares; and the solved
    unknowns, to start the next solve from.

    The aspheric terms are solved as the sag each adds at the rim (mm), so that the unknowns
    are of a size.

    Raises
    ------
    ValueError
        If the solved face does not reach the rim.
    """
    semi_aperture_mm = spec.diameter_mm / 2.0
    orders = _EVEN_ASPHERE_ORDERS if spec.asphere == EVEN_ASPHERE else ()

    def face(unknowns: np.ndarray) -> LensSurface:
        coefficients = [0.0] * max(orders, default=0)
        for order, rim_sag_mm in zip(orders, unknowns[1:]):
            coefficients[order - 1] = rim_sag_mm / semi_aperture_mm ** (2 * order)
        return LensSurface(
            radius=front.radius,
            thickness_after=thickness_mm,
            material_after=front.material_after,
            conic=float(unknowns[0]),
            aspheric_coefficients=tuple(coefficients),
        )

    def errors(unknowns: np.ndarray) -> np.ndarray:
        errors_mm = _ray_errors_mm(
            face(unknowns), back, refractive_index, thickness_mm, semi_aperture_mm
        )
        return np.nan_to_num(errors_mm, nan=_BAD_RAY_ERROR_MM)

    if start is None:
        # The conic alone first: the terms then only finish the job, which is much quicker
        # than solving for all from nothing (the conic and the h^4 term do much the same).
        conic = 0.0
        if orders:
            conic = _solve_asphere(
                replace(spec, asphere=CONIC), front, back, refractive_index, thickness_mm
            )[1][0]
        start = np.array([conic] + [0.0] * len(orders))
    solution = least_squares(errors, start, method="lm", max_nfev=_MAX_SOLVE_STEPS)
    solved_face = face(solution.x)
    if not math.isfinite(surface_sag_mm(solved_face, np.array([semi_aperture_mm]))[0]):
        raise ValueError("No aspheric front face reaching the rim was found")
    return solved_face, solution.x
