"""The steps of the lesson on afocal systems and telescopes (#101).

A Keplerian telescope of about 10x: an objective of 300 mm, its front at z = 100 mm, and an
eyepiece of about 30 mm, the gap between them collimating the output. Two 30 mm beams enter,
along the axis and at 2 degrees, both centred on the front of the objective. In the later
steps an ideal 17 mm lens stands for the eye, at the exit pupil, with the image plane as its
retina. The first four steps use ideal lenses, the last two real ones.
"""

import math
from dataclasses import replace

from raycrafter.core.collimation import compute_collimation
from raycrafter.lessons.lesson import Check, Step

OBJECTIVE_Z_MM = 100.0
OBJECTIVE_F_MM = 300.0
EYEPIECE_F_MM = 30.0
EYEPIECE_DIAMETER_MM = 30.0
EYE_F_MM = 17.0
EYE_DIAMETER_MM = 12.0  # wider than a real pupil, so that it hides little
BEAM_DIAMETER_MM = 30.0
FIELD_ANGLE_DEG = 2.0
ON_AXIS, TILTED = 0, 1  # field numbers
ON_AXIS_COLOUR, TILTED_COLOUR = "#d62728", "#1c62d6"
WAVELENGTH_NM = 588.0


def beams(bench) -> None:
    """The two beams: red along the axis, blue at 2 degrees."""
    bench.set_field(0, diameter_mm=BEAM_DIAMETER_MM, wavelength_nm=WAVELENGTH_NM)
    bench.add_field(angle_deg=FIELD_ANGLE_DEG)
    bench.set_field(ON_AXIS, colour=ON_AXIS_COLOUR)
    bench.set_field(TILTED, colour=TILTED_COLOUR)
    bench.select_field(ON_AXIS)


def objective_alone(bench) -> None:
    """An ideal objective, with the image plane at its focus."""
    bench.add_paraxial_lens(OBJECTIVE_F_MM, OBJECTIVE_Z_MM, diameter_mm=BEAM_DIAMETER_MM)
    beams(bench)
    bench.autofocus()
    bench.select_field(TILTED)


def paraxial_telescope(bench) -> None:
    """The objective, and an ideal eyepiece one focal length behind its focus."""
    bench.add_paraxial_lens(OBJECTIVE_F_MM, OBJECTIVE_Z_MM, diameter_mm=BEAM_DIAMETER_MM)
    eyepiece_z = OBJECTIVE_Z_MM + OBJECTIVE_F_MM + EYEPIECE_F_MM
    bench.add_paraxial_lens(EYEPIECE_F_MM, eyepiece_z, diameter_mm=EYEPIECE_DIAMETER_MM)
    beams(bench)
    bench.set_image_z(eyepiece_z + 80.0)
    bench.select_field(TILTED)


def pupils(bench) -> None:
    """The telescope, with its objective marked as the aperture stop."""
    paraxial_telescope(bench)
    bench.set_stop(0)


def add_eye(bench) -> None:
    """An ideal eye at the exit pupil (the image of the objective), and its retina."""
    bench.set_stop(0)
    exit_pupil = bench.teaching_overlays(TILTED).plane("exit_pupil")
    eye = bench.add_paraxial_lens(EYE_F_MM, exit_pupil.z_mm, diameter_mm=EYE_DIAMETER_MM)
    bench.set_image_z(eye.front_z_mm + EYE_F_MM)
    bench.set_stop(None)
    bench.select_field(TILTED)


def paraxial_with_eye(bench) -> None:
    """The ideal telescope and an eye."""
    paraxial_telescope(bench)
    add_eye(bench)


def collimate(bench, last_telescope_element: int) -> None:
    """Set the gap behind the objective so that the light leaves the eyepiece parallel."""
    bench.select_field(ON_AXIS)
    bench.optimise_gap(
        0, "collimate", lock=True, measure_after_element_index=last_telescope_element
    )


def single_lenses(bench) -> None:
    """Biconvex lenses, LB1917 (300 mm) and LB1757 (30 mm), and an eye."""
    bench.add_lens("LB1917", OBJECTIVE_Z_MM)
    bench.add_lens("LB1757", OBJECTIVE_Z_MM + 330.0)
    beams(bench)
    collimate(bench, 1)
    add_eye(bench)


def achromat_and_plossl(bench) -> None:
    """An achromatic objective (ACT508-300-A), a Plossl eyepiece (two AC254-060-A), an eye."""
    bench.add_lens("ACT508-300-A", OBJECTIVE_Z_MM)
    bench.add_lens("AC254-060-A", OBJECTIVE_Z_MM + 330.0)
    bench.make_plossl(1)
    beams(bench)
    collimate(bench, 2)
    add_eye(bench)


# ------------------------------------------------------------------------ measurements


def tilted_focus_height_mm(bench) -> float:
    """How far from the axis (mm) the tilted beam comes to its focus."""
    return bench.summary().chief_ray_image_mm[TILTED][1]


def telescope_only(bench):
    """A copy of the bench without the eye, if it has one."""
    trial = type(bench)(empty=True)
    paraxial_telescope(trial)
    return trial


def output_diameter_mm(bench) -> float:
    """The width (mm) of the beam leaving the eyepiece."""
    return bench.collimation(ON_AXIS).output_diameter_mm


def angular_magnification(bench) -> float:
    """How many times steeper a beam leaves than it arrives, near the axis (a positive
    number: the Keplerian telescope turns the image upside down)."""
    return abs(bench.collimation(ON_AXIS).angular_magnification)


def output_angle_deg(bench) -> float:
    """The angle (degrees) at which the 2 degree beam leaves the ideal telescope."""
    chief = next(ray for ray in bench.teaching_overlays(TILTED).rays if ray.kind == "chief")
    behind_z, behind_y = chief.z[-2:], chief.y[-2:]  # the last surface and the image plane
    return abs(math.degrees(math.atan((behind_y[1] - behind_y[0]) / (behind_z[1] - behind_z[0]))))


def eye_relief_mm(bench) -> float:
    """From the back of the eyepiece to the eye (or to the exit pupil, with no eye)."""
    elements = bench.elements
    if len(elements) > 2 and elements[-1].is_paraxial:
        return elements[-1].front_z_mm - elements[-2].back_z_mm
    exit_pupil = bench.teaching_overlays().plane("exit_pupil")
    return exit_pupil.z_mm - elements[-1].back_z_mm


def exit_pupil_diameter_mm(bench) -> float:
    """The width (mm) of the exit pupil."""
    return 2.0 * bench.teaching_overlays().plane("exit_pupil").radius_mm


def retina_height_mm(bench) -> float:
    """How far from the axis (mm) the tilted beam lands on the retina."""
    return abs(bench.summary().chief_ray_image_mm[TILTED][1])


def retina_rms_um(field_number: int):
    """A measurement of one beam's RMS spot radius on the retina (µm)."""
    return lambda bench: bench.summary().rms_spot_radius_um[field_number]


def airy_um(bench) -> float:
    """The Airy radius (µm) on the retina for the beam on the axis."""
    return bench.summary().airy_radius_um[ON_AXIS]


def naked_eye_height_mm(_bench) -> float:
    """Where the 2 degree beam would land on the retina with no telescope: f tan(angle)."""
    return EYE_F_MM * math.tan(math.radians(FIELD_ANGLE_DEG))


def without_eye(bench):
    """The bench's design with its last element, the eye, taken away."""
    state = bench.state()
    return replace(state, elements=state.elements[:-1], selected_field_index=ON_AXIS)


def divergence_urad(bench) -> float:
    """The RMS angle (µrad) between the rays of the on-axis beam as it leaves the eyepiece."""
    return compute_collimation(without_eye(bench)).divergence_urad


def real_magnification(bench) -> float:
    """The angular magnification near the axis of a telescope with an eye behind it."""
    return abs(compute_collimation(without_eye(bench)).angular_magnification)


def lost_percent(bench) -> float:
    """How much of the tilted beam (percent of its rays) never reaches the retina."""
    spots = bench.spots()
    return 100.0 * (1.0 - spots[TILTED].x.size / spots[ON_AXIS].x.size)


STEPS = [
    Step(
        build=objective_alone,
        plots=("spot_diagram", "ray_diagram"),
        checks=(Check(tilted_focus_height_mm, "10.48 mm"),),
    ),
    Step(
        build=paraxial_telescope,
        plots=("ray_diagram",),
        overlays=("rays",),
        checks=(
            Check(output_diameter_mm, "3.0 mm"),
            Check(angular_magnification, "10.0 times"),
            Check(output_angle_deg, "19.25°"),
        ),
    ),
    Step(
        build=pupils,
        plots=("ray_diagram",),
        overlays=("rays", "pupils"),
        checks=(
            Check(exit_pupil_diameter_mm, "3.0 mm"),
            Check(eye_relief_mm, "33.0 mm"),
        ),
    ),
    Step(
        build=paraxial_with_eye,
        plots=("spot_diagram", "detector"),
        checks=(
            Check(retina_height_mm, "5.94 mm"),
            Check(naked_eye_height_mm, "0.59 mm"),
            Check(airy_um, "4.1 µm"),
        ),
    ),
    Step(
        build=single_lenses,
        plots=("spot_diagram", "ray_fan"),
        checks=(
            Check(retina_rms_um(ON_AXIS), "7.5 µm"),
            Check(retina_rms_um(TILTED), "399 µm"),
            Check(retina_height_mm, "7.86 mm"),
            Check(divergence_urad, "444 µrad"),
            Check(eye_relief_mm, "30.2 mm"),
            Check(lost_percent, "10%"),
        ),
    ),
    Step(
        build=achromat_and_plossl,
        plots=("spot_diagram", "ray_fan"),
        checks=(
            Check(retina_rms_um(ON_AXIS), "0.5 µm"),
            Check(retina_rms_um(TILTED), "28 µm"),
            Check(retina_height_mm, "6.09 mm"),
            Check(divergence_urad, "28 µrad"),
            Check(real_magnification, "9.8 times"),
            Check(eye_relief_mm, "26.8 mm"),
            Check(lost_percent, "4%"),
        ),
    ),
]
