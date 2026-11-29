"""The steps of the lesson on Koehler illumination (#103).

A lamp filament on the source plane at z = 20 mm, three points of it 0, 1 and 2 mm from the
axis. A collector (30 mm) images it onto the aperture diaphragm, in the front focal plane of
the condenser (30 mm). The field diaphragm, just behind the collector, is the aperture stop of
the traced rays, and the condenser images it onto the specimen. An objective (20 mm) and a tube
lens (100 mm) image the specimen onto the camera. Every lens is ideal (paraxial).
"""

import numpy as np

from raycrafter.lessons.lesson import Check, Step

LAMP_Z_MM = 20.0
COLLECTOR_Z_MM = 60.0
COLLECTOR_F_MM = 30.0
FIELD_DIAPHRAGM_Z_MM = 65.0
LAMP_TO_COLLECTOR_MM = COLLECTOR_Z_MM - LAMP_Z_MM
# Where the collector images the lamp, by the thin lens equation.
LAMP_IMAGE_Z_MM = COLLECTOR_Z_MM + 1.0 / (1.0 / COLLECTOR_F_MM - 1.0 / LAMP_TO_COLLECTOR_MM)
CONDENSER_F_MM = 30.0
CONDENSER_Z_MM = LAMP_IMAGE_Z_MM + CONDENSER_F_MM
# Where the condenser images the field diaphragm: the specimen.
SPECIMEN_Z_MM = CONDENSER_Z_MM + 1.0 / (
    1.0 / CONDENSER_F_MM - 1.0 / (CONDENSER_Z_MM - FIELD_DIAPHRAGM_Z_MM)
)
OBJECTIVE_F_MM = 20.0
OBJECTIVE_Z_MM = SPECIMEN_Z_MM + OBJECTIVE_F_MM
TUBE_F_MM = 100.0
TUBE_Z_MM = OBJECTIVE_Z_MM + 80.0
CAMERA_Z_MM = TUBE_Z_MM + TUBE_F_MM

FIELD_OPEN_MM, FIELD_CLOSED_MM = 8.0, 4.0
APERTURE_OPEN_MM, APERTURE_CLOSED_MM = 14.0, 8.0
LAMP_POINTS_MM = (0.0, 1.0, 2.0)
LAMP_NA = 0.2
COLOURS = ("#2f9e44", "#d62728", "#1c62d6")
LENS_DIAMETER_MM = 40.0


def lamp(bench, height_values: tuple = LAMP_POINTS_MM, z_mm: float = LAMP_Z_MM) -> None:
    """Points on the source plane, each a source of light."""
    bench.set_finite_object()
    bench.lock_source_gap(False)
    bench.set_source_z(z_mm)
    bench.set_field(0, height_y_mm=height_values[0], numerical_aperture=LAMP_NA)
    for height_mm in height_values[1:]:
        bench.add_field(height_y_mm=height_mm)
    for number, colour in enumerate(COLOURS[: len(height_values)]):
        bench.set_field(number, colour=colour)


def field_diaphragm(bench, diameter_mm: float) -> None:
    """The field diaphragm, which every lamp point's cone of light fills."""
    iris = bench.add_aperture(FIELD_DIAPHRAGM_Z_MM, diameter_mm=diameter_mm)
    bench.set_stop(iris.index)
    bench.set_fields_fill_stop(True)


def lens(bench, focal_length_mm: float, z_mm: float):
    return bench.add_paraxial_lens(focal_length_mm, z_mm, diameter_mm=LENS_DIAMETER_MM)


def collector(bench, field_mm: float = FIELD_OPEN_MM) -> None:
    """The lamp, the collector and the field diaphragm; the image plane at the lamp's image."""
    lens(bench, COLLECTOR_F_MM, COLLECTOR_Z_MM)
    lamp(bench)
    field_diaphragm(bench, field_mm)
    bench.set_image_z(LAMP_IMAGE_Z_MM)


def illuminator(bench, field_mm: float = FIELD_OPEN_MM, aperture_mm: float = APERTURE_OPEN_MM):
    """Up to the specimen: collector, both diaphragms and condenser."""
    lens(bench, COLLECTOR_F_MM, COLLECTOR_Z_MM)
    lamp(bench)
    field_diaphragm(bench, field_mm)
    bench.add_aperture(LAMP_IMAGE_Z_MM, diameter_mm=aperture_mm)
    lens(bench, CONDENSER_F_MM, CONDENSER_Z_MM)
    bench.set_image_z(SPECIMEN_Z_MM)


def whole(bench, field_mm: float = FIELD_OPEN_MM, aperture_mm: float = APERTURE_OPEN_MM):
    """The whole microscope, to the camera."""
    illuminator(bench, field_mm, aperture_mm)
    bench.set_image_z(CAMERA_Z_MM + 10.0)
    lens(bench, OBJECTIVE_F_MM, OBJECTIVE_Z_MM)
    lens(bench, TUBE_F_MM, TUBE_Z_MM)
    bench.add_aperture(SPECIMEN_Z_MM)  # open: it only marks where the specimen is
    bench.set_image_z(CAMERA_Z_MM)


def microscope(bench) -> None:
    whole(bench)


def field_closed(bench) -> None:
    whole(bench, field_mm=FIELD_CLOSED_MM)


def aperture_closed(bench) -> None:
    whole(bench, aperture_mm=APERTURE_CLOSED_MM)


def imaging_planes(bench) -> None:
    """The other family of conjugate planes: light starting at points of the field diaphragm,
    traced through the condenser, the specimen, the objective and the tube lens."""
    lens(bench, CONDENSER_F_MM, CONDENSER_Z_MM)
    lamp(bench, (0.0, 0.5 * FIELD_OPEN_MM / 2, FIELD_OPEN_MM / 2), FIELD_DIAPHRAGM_Z_MM)
    aperture = bench.add_aperture(LAMP_IMAGE_Z_MM, diameter_mm=APERTURE_CLOSED_MM)
    bench.set_stop(aperture.index)
    bench.set_fields_fill_stop(True)
    bench.set_image_z(CAMERA_Z_MM + 10.0)
    lens(bench, OBJECTIVE_F_MM, OBJECTIVE_Z_MM)
    lens(bench, TUBE_F_MM, TUBE_Z_MM)
    bench.add_aperture(SPECIMEN_Z_MM)
    bench.set_image_z(CAMERA_Z_MM)


# ------------------------------------------------------------------------ measurements


def landing_height_mm(field_number: int):
    """A measurement of how far from the axis (mm) a point's chief ray meets the image
    plane."""
    return lambda bench: abs(bench.summary().chief_ray_image_mm[field_number][1])


def image_width_mm(bench) -> float:
    """The width (mm) the light of the point on the axis covers on the image plane."""
    return float(np.ptp(bench.spots()[0].position_y))


def element_at(bench, z_mm: float) -> int:
    """The index of the element that stands at ``z_mm``."""
    return next(each.index for each in bench.elements if abs(each.front_z_mm - z_mm) < 1e-6)


def on_element(bench, z_mm: float):
    """Each point's light where it crosses the element at ``z_mm``."""
    return bench.back_aperture_footprint(element_index=element_at(bench, z_mm)).field_footprints


def width_at_diaphragm_mm(bench) -> float:
    """The width (mm) of a lamp point's light at the field diaphragm."""
    return float(np.ptp(on_element(bench, FIELD_DIAPHRAGM_Z_MM)[0].rim_y))


def specimen_width_mm(bench) -> float:
    """The width (mm) of specimen that a lamp point lights."""
    return float(np.ptp(on_element(bench, SPECIMEN_Z_MM)[0].rim_y))


def illumination_angle_deg(field_number: int):
    """A measurement of the angle (degrees) at which a lamp point's light crosses the
    specimen: from where its middle is there and on the objective."""

    def measure(bench) -> float:
        at_specimen = on_element(bench, SPECIMEN_Z_MM)[field_number].centre[1]
        at_objective = on_element(bench, OBJECTIVE_Z_MM)[field_number].centre[1]
        slope = (at_objective - at_specimen) / (OBJECTIVE_Z_MM - SPECIMEN_Z_MM)
        return abs(float(np.degrees(np.arctan(slope))))

    return measure


def back_focal_plane_height_mm(field_number: int):
    """A measurement of where (mm from the axis) a lamp point comes to a focus in the
    objective's back focal plane, on a copy of the bench cut off there."""

    def measure(bench) -> float:
        trial = type(bench)(empty=True)
        illuminator(trial)
        lens(trial, OBJECTIVE_F_MM, OBJECTIVE_Z_MM)
        trial.set_image_z(OBJECTIVE_Z_MM + OBJECTIVE_F_MM)
        return landing_height_mm(field_number)(trial)

    return measure


def specimen_height_mm(field_number: int):
    """A measurement of where on the specimen (mm from the axis) a point of the field
    diaphragm is imaged."""

    def measure(bench) -> float:
        return abs(float(on_element(bench, SPECIMEN_Z_MM)[field_number].centre[1]))

    return measure


def camera_magnification(bench) -> float:
    """How many times larger than at the specimen an image is on the camera."""
    return landing_height_mm(2)(bench) / specimen_height_mm(2)(bench)


STEPS = [
    Step(
        build=collector,
        plots=("ray_diagram", "spot_diagram"),
        checks=(
            Check(landing_height_mm(1), "3.0 mm"),
            Check(landing_height_mm(2), "6.0 mm"),
            Check(width_at_diaphragm_mm, "8.0 mm"),
        ),
    ),
    Step(
        build=illuminator,
        plots=("ray_diagram",),
        checks=(Check(image_width_mm, "2.09 mm"),),
    ),
    Step(
        build=microscope,
        plots=("ray_diagram",),
        checks=(
            Check(illumination_angle_deg(1), "5.7°"),
            Check(illumination_angle_deg(2), "11.3°"),
            Check(back_focal_plane_height_mm(1), "2.0 mm"),
            Check(back_focal_plane_height_mm(2), "4.0 mm"),
            Check(image_width_mm, "10.4 mm"),
        ),
    ),
    Step(
        build=imaging_planes,
        plots=("ray_diagram", "spot_diagram"),
        checks=(
            Check(specimen_height_mm(2), "1.04 mm"),
            Check(landing_height_mm(2), "5.22 mm"),
            Check(camera_magnification, "5.0 times"),
        ),
    ),
    Step(
        build=field_closed,
        plots=("ray_diagram",),
        checks=(
            Check(specimen_width_mm, "1.04 mm"),
            Check(image_width_mm, "5.2 mm"),
            Check(illumination_angle_deg(2), "11.3°"),
        ),
    ),
    Step(
        build=aperture_closed,
        plots=("ray_diagram",),
        checks=(
            Check(specimen_width_mm, "2.09 mm"),
            Check(illumination_angle_deg(1), "5.7°"),
        ),
    ),
]
