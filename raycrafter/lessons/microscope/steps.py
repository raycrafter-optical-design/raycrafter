"""The steps of the lesson on the infinity-corrected microscope (#102).

A finite object on the source plane, at z = 70 mm: points on the axis, 0.5 mm and 1 mm from it.
An objective of 30 mm stands one focal length behind it and a tube lens of 200 mm further on,
with the image plane at the tube lens's focus. An aperture in the objective's back focal plane
is the aperture stop. The first four steps use ideal lenses, the last two real ones.
"""

import math

from raycrafter.lessons.lesson import Check, Step

OBJECT_Z_MM = 70.0
OBJECTIVE_F_MM = 30.0
TUBE_F_MM = 200.0
OBJECTIVE_Z_MM = OBJECT_Z_MM + OBJECTIVE_F_MM
TUBE_Z_MM = OBJECTIVE_Z_MM + 180.0
STOP_Z_MM = OBJECTIVE_Z_MM + OBJECTIVE_F_MM  # the objective's back focal plane
STOP_DIAMETER_MM = 12.0
FIELD_STOP_DIAMETER_MM = 10.0
POINT_HEIGHTS_MM = (0.0, 0.5, 1.0)
NUMERICAL_APERTURE = 0.2
LENS_DIAMETER_MM = 25.4
COLOURS = ("#2f9e44", "#d62728", "#1c62d6")


def object_points(bench) -> None:
    """The three points of the object."""
    bench.set_finite_object()
    bench.lock_source_gap(False)
    bench.set_source_z(OBJECT_Z_MM)
    bench.set_field(0, height_y_mm=POINT_HEIGHTS_MM[0], numerical_aperture=NUMERICAL_APERTURE)
    for height_mm in POINT_HEIGHTS_MM[1:]:
        bench.add_field(height_y_mm=height_mm)
    for number, colour in enumerate(COLOURS):
        bench.set_field(number, colour=colour)
    bench.select_field(2)


def objective_alone(bench) -> None:
    """The object and an ideal objective."""
    bench.add_paraxial_lens(OBJECTIVE_F_MM, OBJECTIVE_Z_MM, diameter_mm=LENS_DIAMETER_MM)
    object_points(bench)
    bench.set_image_z(TUBE_Z_MM)


def ideal_microscope(bench) -> None:
    """Objective, tube lens and the image."""
    bench.add_paraxial_lens(OBJECTIVE_F_MM, OBJECTIVE_Z_MM, diameter_mm=LENS_DIAMETER_MM)
    bench.add_paraxial_lens(TUBE_F_MM, TUBE_Z_MM, diameter_mm=LENS_DIAMETER_MM * 2)
    object_points(bench)
    bench.set_image_z(TUBE_Z_MM + TUBE_F_MM)


def add_stop(bench) -> None:
    """The aperture stop in the objective's back focal plane, filled by every point."""
    stop = bench.add_aperture(STOP_Z_MM, diameter_mm=STOP_DIAMETER_MM)
    bench.set_stop(stop.index)
    bench.set_fields_fill_stop(True)


def telecentric(bench) -> None:
    """The ideal microscope with its aperture stop."""
    ideal_microscope(bench)
    add_stop(bench)


def field_stop(bench) -> None:
    """A field stop just in front of the image plane."""
    telecentric(bench)
    bench.add_aperture(TUBE_Z_MM + TUBE_F_MM - 1.0, diameter_mm=FIELD_STOP_DIAMETER_MM)


def real_microscope(bench, objective_part: str, tube_part: str, flip: bool) -> None:
    """A microscope of two catalogue lenses with the stop, focused on the point on the axis."""
    bench.add_lens(objective_part, OBJECTIVE_Z_MM)
    if flip:
        bench.flip_lens(0)  # the face that suits parallel light towards the tube lens
    # The objective alone, so far: the stop goes in its back focal plane.
    back_focal_z = bench.teaching_overlays().point("focal_rear").z_mm
    bench.add_lens(tube_part, TUBE_Z_MM)
    object_points(bench)
    stop = bench.add_aperture(back_focal_z, diameter_mm=STOP_DIAMETER_MM)
    bench.set_stop(stop.index)
    bench.set_fields_fill_stop(True)
    bench.set_image_z(TUBE_Z_MM + TUBE_F_MM)
    # Focus the microscope as a user would: collimate the infinity space with the object
    # distance, then put the camera at the focus behind the tube lens.
    bench.select_field(0)
    bench.optimise_gap(-1, "collimate", measure_after_element_index=0)
    bench.autofocus()


def single_lenses(bench) -> None:
    """Biconvex lenses: LB1757 (30 mm) as the objective and LB1945 (200 mm) as the tube lens."""
    real_microscope(bench, "LB1757", "LB1945", flip=False)


def achromats(bench) -> None:
    """Achromats: AC254-030-A as the objective and AC254-200-A as the tube lens."""
    real_microscope(bench, "AC254-030-A", "AC254-200-A", flip=True)


# ------------------------------------------------------------------------ measurements


def image_height_mm(field_number: int):
    """A measurement of how far from the axis (mm) a point's chief ray meets the image."""
    return lambda bench: abs(bench.summary().chief_ray_image_mm[field_number][1])


def infinity_beam_diameter_mm(bench) -> float:
    """The width (mm) of the beam from the point on the axis, behind the objective."""
    return bench.collimation(0).output_diameter_mm


def beam_angle_deg(_bench) -> float:
    """The angle (degrees) of the parallel beam from the 1 mm point behind the objective."""
    return math.degrees(math.atan(POINT_HEIGHTS_MM[2] / OBJECTIVE_F_MM))


def magnification(bench) -> float:
    """How many times larger the image is than the object."""
    return image_height_mm(2)(bench) / POINT_HEIGHTS_MM[2]


def height_with_object_moved(shift_mm: float):
    """A measurement of the 1 mm point's image height (mm) with the object plane moved along
    the axis and the camera left where it is."""

    def measure(bench) -> float:
        source_z = bench.source_z_mm
        bench.set_source_z(source_z + shift_mm)
        height_mm = image_height_mm(2)(bench)
        bench.set_source_z(source_z)  # put the step's design back as it was
        return height_mm

    return measure


def numerical_aperture(bench) -> float:
    """The object-space NA that the stop gives: the sine of the half-angle of the cone."""
    half_width_mm = 0.5 * infinity_beam_diameter_mm(bench)
    return math.sin(math.atan(half_width_mm / OBJECTIVE_F_MM))


def field_of_view_mm(bench) -> float:
    """The width (mm) of specimen that the field stop lets the camera see."""
    return FIELD_STOP_DIAMETER_MM / magnification(telecentric_copy(bench))


def telecentric_copy(bench):
    """The ideal microscope with its stop but no field stop, on a bench of its own."""
    trial = type(bench)(empty=True)
    telecentric(trial)
    return trial


def rms_um(field_number: int):
    """A measurement of one point's RMS spot radius (µm) on the camera."""
    return lambda bench: bench.summary().rms_spot_radius_um[field_number]


def airy_um(bench) -> float:
    """The Airy radius (µm) on the camera for the point on the axis."""
    return bench.summary().airy_radius_um[0]


def spot_checks(on_axis: str, middle: str, edge: str) -> tuple[Check, ...]:
    """Checks of the three RMS spot radii a step quotes."""
    return (Check(rms_um(0), on_axis), Check(rms_um(1), middle), Check(rms_um(2), edge))


STEPS = [
    Step(
        build=objective_alone,
        plots=("ray_diagram",),
        checks=(
            Check(infinity_beam_diameter_mm, "12.2 mm"),
            Check(beam_angle_deg, "1.91°"),
        ),
    ),
    Step(
        build=ideal_microscope,
        plots=("spot_diagram", "grid_distortion"),
        checks=(
            Check(image_height_mm(2), "6.67 mm"),
            Check(magnification, "6.67 times"),
            Check(airy_um, "11.1 µm"),
            Check(height_with_object_moved(-0.5), "6.56 mm"),
            Check(height_with_object_moved(0.5), "6.78 mm"),
        ),
    ),
    Step(
        build=telecentric,
        plots=("ray_diagram",),
        overlays=("rays", "pupils"),
        checks=(
            Check(numerical_aperture, "0.196"),
            Check(height_with_object_moved(-0.5), "6.67 mm"),
            Check(height_with_object_moved(0.5), "6.67 mm"),
        ),
    ),
    Step(
        build=field_stop,
        plots=("footprint", "ray_diagram"),
        checks=(Check(field_of_view_mm, "1.5 mm"),),
    ),
    Step(
        build=single_lenses,
        plots=("spot_diagram", "focal_rays"),
        checks=(*spot_checks("553 µm", "581 µm", "673 µm"), Check(airy_um, "10.8 µm")),
    ),
    Step(
        build=achromats,
        plots=("spot_diagram",),
        checks=spot_checks("107 µm", "115 µm", "155 µm"),
    ),
]
