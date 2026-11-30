"""The steps of the lesson on 4f scan systems (#100).

A scan mirror stands on the source plane at z = 50 mm, and three 3 mm beams leave it, at 0 and
5 degrees up and down. An objective of 20 mm has a 13 mm back aperture 20 mm in front of it
(its back focal plane). The steps first aim the scanner straight at the objective, then build a
relay of two ideal lenses, 50 and 200 mm, between them, and last move the objective out of
place. Every lens is ideal (paraxial).
"""

import math

import numpy as np

from raycrafter.lessons.lesson import Check, Step

SCANNER_Z_MM = 50.0
BEAM_DIAMETER_MM = 3.0
SCAN_ANGLE_DEG = 5.0
SCAN_F_MM = 50.0
TUBE_F_MM = 200.0
OBJECTIVE_F_MM = 20.0
BACK_APERTURE_MM = 13.0
RELAY_DIAMETER_MM = 50.0

SCAN_LENS_Z_MM = SCANNER_Z_MM + SCAN_F_MM
TUBE_LENS_Z_MM = SCAN_LENS_Z_MM + SCAN_F_MM + TUBE_F_MM
PUPIL_Z_MM = TUBE_LENS_Z_MM + TUBE_F_MM  # where the scanner is imaged
MISPLACED_BY_MM = 100.0

CENTRE, UP, DOWN = 0, 1, 2  # field numbers
COLOURS = ("#2f9e44", "#d62728", "#1c62d6")


def beams(bench) -> None:
    """The three beams leaving the scanner: straight, 5 degrees up and 5 degrees down."""
    bench.lock_source_gap(False)
    bench.set_source_z(SCANNER_Z_MM)
    bench.set_field(0, diameter_mm=BEAM_DIAMETER_MM)
    for angle_deg in (SCAN_ANGLE_DEG, -SCAN_ANGLE_DEG):
        bench.add_field(angle_deg=angle_deg)
    for number, colour in enumerate(COLOURS):
        bench.set_field(number, colour=colour)
    bench.select_field(UP)


def objective(bench, back_aperture_z_mm: float) -> None:
    """The objective with its back aperture, marked as the one to watch, the two locked
    together, and the image plane in the objective's front focal plane."""
    aperture = bench.add_aperture(back_aperture_z_mm, diameter_mm=BACK_APERTURE_MM)
    lens = bench.add_paraxial_lens(
        OBJECTIVE_F_MM, back_aperture_z_mm + OBJECTIVE_F_MM, diameter_mm=25.4
    )
    bench.set_back_aperture(aperture.index)
    bench.lock_gap(aperture.index)  # dragging the objective takes its back aperture along
    bench.set_image_z(lens.front_z_mm + OBJECTIVE_F_MM)


def scanner_and_objective(bench) -> None:
    """No relay: the scanner stands 300 mm in front of the back aperture."""
    # A lens must be there first, as the source plane is placed relative to it.
    objective(bench, SCANNER_Z_MM + 300.0)
    beams(bench)


def scan_lens(bench) -> None:
    """The first relay lens, one focal length behind the scanner."""
    bench.add_paraxial_lens(SCAN_F_MM, SCAN_LENS_Z_MM, diameter_mm=RELAY_DIAMETER_MM)
    beams(bench)
    bench.set_image_z(SCAN_LENS_Z_MM + SCAN_F_MM)


def relay(bench) -> None:
    """Both relay lenses, and the image plane where they image the scanner."""
    bench.add_paraxial_lens(SCAN_F_MM, SCAN_LENS_Z_MM, diameter_mm=RELAY_DIAMETER_MM)
    bench.add_paraxial_lens(TUBE_F_MM, TUBE_LENS_Z_MM, diameter_mm=RELAY_DIAMETER_MM)
    beams(bench)
    bench.set_image_z(PUPIL_Z_MM)


def whole_system(bench, misplaced_by_mm: float = 0.0) -> None:
    """The relay, with the objective's back aperture where the scanner is imaged (or
    ``misplaced_by_mm`` behind it)."""
    bench.add_paraxial_lens(SCAN_F_MM, SCAN_LENS_Z_MM, diameter_mm=RELAY_DIAMETER_MM)
    bench.add_paraxial_lens(TUBE_F_MM, TUBE_LENS_Z_MM, diameter_mm=RELAY_DIAMETER_MM)
    objective(bench, PUPIL_Z_MM + misplaced_by_mm)
    beams(bench)


def microscope(bench) -> None:
    """The whole scanning system, in place."""
    whole_system(bench)


def misplaced(bench) -> None:
    """The objective 100 mm too far from the tube lens."""
    whole_system(bench, MISPLACED_BY_MM)


# ------------------------------------------------------------------------ measurements


def landing_height_mm(bench) -> float:
    """How far from the axis (mm) the scanned beam's centre meets the image plane."""
    return abs(bench.summary().chief_ray_image_mm[UP][1])


def walk_mm(bench) -> float:
    """How far (mm) the beam moves across the back aperture from 0 to 5 degrees."""
    result = bench.back_aperture_footprint(max_angle_deg=SCAN_ANGLE_DEG)
    return float(result.max_walk_mm)


def share_inside_percent(bench) -> float:
    """How much of the scanned beam (percent) passes the back aperture."""
    result = bench.back_aperture_footprint()
    return 100.0 * result.field_footprints[UP].fraction_inside


def pupil_beam_width_mm(bench) -> float:
    """The width (mm) of the straight beam on the back aperture, or on the image plane."""
    spot = bench.spots()[CENTRE]
    return float(2.0 * np.max(np.hypot(spot.position_x, spot.position_y)))


def output_beam_width_mm(bench) -> float:
    """The width (mm) of the beam that leaves the relay."""
    return bench.collimation(CENTRE).output_diameter_mm


def output_angle_deg(bench) -> float:
    """The scan angle (degrees) behind the relay."""
    magnification = bench.collimation(CENTRE).angular_magnification
    tangent = abs(magnification) * math.tan(math.radians(SCAN_ANGLE_DEG))
    return math.degrees(math.atan(tangent))


def chief_angle_deg(bench) -> float:
    """The angle (degrees) to the axis of the scanned beam's centre as it meets the image
    plane: how much its landing point moves as the image plane is moved a little."""
    step_mm = 0.1
    image_z = bench.image_z_mm
    here = bench.summary().chief_ray_image_mm[UP][1]
    bench.set_image_z(image_z + step_mm)
    there = bench.summary().chief_ray_image_mm[UP][1]
    bench.set_image_z(image_z)  # put the step's design back as it was
    return math.degrees(math.atan(abs(there - here) / step_mm))


STEPS = [
    Step(
        build=scanner_and_objective,
        plots=("back_aperture", "ray_diagram"),
        checks=(Check(walk_mm, "26.2 mm"), Check(share_inside_percent, "0%")),
    ),
    Step(
        build=scan_lens,
        plots=("spot_diagram", "ray_diagram"),
        checks=(Check(landing_height_mm, "4.37 mm"),),
    ),
    Step(
        build=relay,
        plots=("footprint", "ray_diagram"),
        checks=(
            Check(output_beam_width_mm, "12.0 mm"),
            Check(output_angle_deg, "1.25°"),
        ),
    ),
    Step(
        build=microscope,
        plots=("back_aperture", "pupil_walk"),
        checks=(
            Check(share_inside_percent, "100%"),
            Check(landing_height_mm, "0.437 mm"),
            Check(chief_angle_deg, "0.0°"),
        ),
    ),
    Step(
        build=misplaced,
        plots=("back_aperture", "pupil_walk"),
        checks=(
            Check(walk_mm, "2.19 mm"),
            Check(share_inside_percent, "84%"),
            Check(chief_angle_deg, "6.2°"),
        ),
    ),
]
