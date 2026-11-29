"""The steps of the lesson on camera lenses and focal length (#98).

Each step is an ideal (paraxial) lens with two 10 mm beams, one along the axis and one at 2
degrees, and the image plane at the focus. Only the focal length changes.
"""

from raycrafter.lessons.lesson import Check, Step

LENS_Z_MM = 100.0
BEAM_DIAMETER_MM = 10.0
# A little wider than the beams, so that the stop, which the lens is, matches them.
LENS_DIAMETER_MM = 12.0
FIELD_ANGLE_DEG = 2.0


def camera(bench, focal_length_mm: float) -> None:
    """An ideal lens of this focal length, the two beams, and the image plane at the focus."""
    bench.add_paraxial_lens(focal_length_mm, LENS_Z_MM, diameter_mm=LENS_DIAMETER_MM)
    bench.set_field(0, diameter_mm=BEAM_DIAMETER_MM)
    bench.add_field(diameter_mm=BEAM_DIAMETER_MM, angle_deg=FIELD_ANGLE_DEG)
    bench.set_colour_rule("angle")  # the two beams in different colours
    bench.select_field(0)
    bench.autofocus()


def short_lens(bench) -> None:
    """A 50 mm lens."""
    camera(bench, 50.0)


def long_lens(bench) -> None:
    """A 250 mm lens."""
    camera(bench, 250.0)


def landing_height_mm(bench) -> float:
    """How far from the axis (mm) the tilted beam's chief ray lands."""
    return float(bench.footprint().field_chief_ray_points[1][1])


def airy_radius_um(bench) -> float:
    """The Airy radius (µm) of the beam on the axis."""
    return bench.summary().airy_radius_um[0]


def field_of_view_mm(bench) -> float:
    """The width (mm) of the image plane the beams cover between -2 and +2 degrees."""
    return bench.footprint(max_angle_deg=FIELD_ANGLE_DEG).field_of_view_y_mm


STEPS = [
    Step(
        build=short_lens,
        plots=("ray_diagram", "footprint", "spot_diagram"),
        overlays=("rays",),
        checks=(Check(landing_height_mm, "1.746 mm"), Check(airy_radius_um, "3.4 µm")),
    ),
    Step(
        build=long_lens,
        plots=("ray_diagram", "footprint", "spot_diagram"),
        overlays=("rays",),
        checks=(Check(landing_height_mm, "8.730 mm"), Check(airy_radius_um, "16.9 µm")),
    ),
    Step(
        build=long_lens,
        plots=("footprint",),
        checks=(Check(field_of_view_mm, "17.46 mm"),),
    ),
]
