"""The steps of the lesson on camera lenses and focal length (#98).

Each step is an ideal (paraxial) lens with two 10 mm beams, one along the axis and one at 2
degrees, the image plane at the focus, and the same sensor there. Only the focal length
changes.
"""

import math

from raycrafter.lessons.lesson import Check, Step

LENS_Z_MM = 100.0
BEAM_DIAMETER_MM = 10.0
# A little wider than the beams, so that the lens, which is what limits them, matches them.
LENS_DIAMETER_MM = 12.0
FIELD_ANGLE_DEG = 2.0
SENSOR_WIDTH_MM = 13.2  # a "1 inch" camera sensor
SENSOR_HEIGHT_MM = 8.8


def camera(bench, focal_length_mm: float) -> None:
    """An ideal lens of this focal length, the two beams, and a sensor at the focus."""
    bench.add_paraxial_lens(focal_length_mm, LENS_Z_MM, diameter_mm=LENS_DIAMETER_MM)
    bench.set_field(0, diameter_mm=BEAM_DIAMETER_MM)
    bench.add_field(diameter_mm=BEAM_DIAMETER_MM, angle_deg=FIELD_ANGLE_DEG)
    bench.set_colour_rule("angle")  # the two beams in different colours
    bench.select_field(0)
    bench.autofocus()
    bench.set_detector("rectangle", width_mm=SENSOR_WIDTH_MM, height_mm=SENSOR_HEIGHT_MM)
    bench.select_field(1)  # the teaching overlay draws the tilted beam's chief ray


def short_lens(bench) -> None:
    """A 50 mm lens."""
    camera(bench, 50.0)


def long_lens(bench) -> None:
    """A 250 mm lens."""
    camera(bench, 250.0)


def landing_height_mm(bench) -> float:
    """How far from the axis (mm) the tilted beam's chief ray lands."""
    return bench.summary().chief_ray_image_mm[1][1]


def airy_radius_um(bench) -> float:
    """The Airy radius (µm) of the beam on the axis."""
    return bench.summary().airy_radius_um[0]


def f_number(bench) -> float:
    """The focal length over the beam diameter."""
    return bench.summary().effective_focal_length_mm / BEAM_DIAMETER_MM


def half_view_angle_deg(bench) -> float:
    """The largest field angle (degrees) whose beam still lands on the sensor, up or down."""
    focal_length_mm = bench.summary().effective_focal_length_mm
    return math.degrees(math.atan(0.5 * SENSOR_HEIGHT_MM / focal_length_mm))


def view_angle_deg(bench) -> float:
    """The field of view from the bottom of the sensor to its top, in degrees."""
    return 2.0 * half_view_angle_deg(bench)


def short_lens_view_deg(_bench) -> float:
    """The field of view of the 50 mm lens, for the comparison made in the last step."""
    return 2.0 * math.degrees(math.atan(0.5 * SENSOR_HEIGHT_MM / 50.0))


STEPS = [
    Step(
        build=short_lens,
        plots=("detector", "footprint"),
        overlays=("rays",),
        checks=(
            Check(landing_height_mm, "1.746 mm"),
            Check(f_number, "f/5"),
            Check(airy_radius_um, "3.4 µm"),
        ),
    ),
    Step(
        build=long_lens,
        plots=("detector", "footprint"),
        overlays=("rays",),
        checks=(
            Check(landing_height_mm, "8.730 mm"),
            Check(f_number, "f/25"),
            Check(airy_radius_um, "16.9 µm"),
        ),
    ),
    Step(
        build=long_lens,
        plots=("footprint", "spot_diagram"),
        checks=(
            Check(short_lens_view_deg, "10.1°"),
            Check(view_angle_deg, "2.0°"),
            Check(half_view_angle_deg, "±1.0°"),
        ),
    ),
]
