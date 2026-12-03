"""The steps of the lesson on real lenses against paraxial lenses (#99).

Each step has a lens (or a pair) of about 50 mm focal length, its front at z = 100 mm, with
10 mm beams at 0, 5 and 10 degrees centred on it, and the image plane at the focus of the
beam on the axis at 588 nm. The beam on the axis is there in blue, yellow and red (486, 588
and 656 nm) to show colour errors. Only the lens changes.
"""

import numpy as np

from raycrafter.lessons.lesson import Check, Step

LENS_Z_MM = 100.0
BEAM_DIAMETER_MM = 10.0
MAIN_NM = 588.0  # the wavelength the designs are focused and compared at

# The fields, in order, with the colour each is drawn in: (angle, wavelength, colour). Those on
# the axis have the colours the "Focus rays" plot gives their wavelengths.
FIELDS = (
    (0.0, 486.0, "#00bccc"),
    (0.0, 656.0, "#c40000"),
    (0.0, MAIN_NM, "#ccb300"),  # drawn after the other two, so that it lies on top
    (5.0, MAIN_NM, "#2f9e44"),
    (10.0, MAIN_NM, "#7048e8"),
)
ON_AXIS_BLUE, ON_AXIS, AT_5_DEG, AT_10_DEG = 0, 2, 3, 4  # field numbers
STOP_AHEAD_MM = 15.0  # how far in front of the single lens the last step puts a stop


def beams(bench) -> None:
    """The five beams, and the image plane at the focus of the one on the axis (588 nm)."""
    for number, (angle_deg, wavelength_nm, colour) in enumerate(FIELDS):
        change = bench.set_field if number == 0 else bench.add_field
        which = {"field_index": 0} if number == 0 else {}
        change(
            **which,
            diameter_mm=BEAM_DIAMETER_MM,
            angle_deg=angle_deg,
            wavelength_nm=wavelength_nm,
            colour=colour,
        )
    bench.set_colour_rule("custom")
    bench.select_field(ON_AXIS)
    bench.autofocus()


def paraxial(bench) -> None:
    """An ideal lens of 50 mm."""
    bench.add_paraxial_lens(50.0, LENS_Z_MM, diameter_mm=25.4)
    beams(bench)


def singlet(bench) -> None:
    """Thorlabs LB1471, a biconvex lens of 50 mm."""
    bench.add_lens("LB1471", LENS_Z_MM)
    beams(bench)


def achromat(bench) -> None:
    """Thorlabs AC254-050-A, an achromatic doublet of 50 mm."""
    bench.add_lens("AC254-050-A", LENS_Z_MM)
    beams(bench)


def plossl(bench) -> None:
    """Two AC254-100-A achromats as a Plossl pair, about 50 mm together."""
    bench.add_lens("AC254-100-A", LENS_Z_MM)
    bench.make_plossl(0)
    beams(bench)


# ------------------------------------------------------------------------ measurements


def rms_um(field_number: int):
    """A measurement of one field's RMS spot radius (µm)."""
    return lambda bench: bench.summary().rms_spot_radius_um[field_number]


def airy_um(bench) -> float:
    """The Airy radius (µm) of the beam on the axis."""
    return bench.summary().airy_radius_um[ON_AXIS]


def colour_shift_mm(bench) -> float:
    """How much further from the lens red (656 nm) focuses than blue (486 nm), on the axis."""
    foci = {
        each.wavelength_nm: each.best_focus_mm
        for each in bench.rays_through_focus(ON_AXIS).wavelengths
    }
    return foci[656.0] - foci[486.0]


def depth_of_focus_mm(bench) -> float:
    """Wavelength / NA², the scale over which a focus stays sharp (mm)."""
    numerical_aperture = 0.61 * MAIN_NM * 1e-3 / airy_um(bench)
    return MAIN_NM * 1e-6 / numerical_aperture**2


def spherical_um(bench) -> float:
    """How far (µm) from the central ray the edge ray of the beam on the axis lands."""
    return abs(bench.ray_fan(ON_AXIS).tangential_error[-1]) * 1000.0


def edge_ray_um(end: int):
    """A measurement of how far (µm) from the chief ray an edge ray of the 10° beam lands:
    ``end`` -1 for the top of the beam, 0 for the bottom."""
    return lambda bench: abs(bench.ray_fan(AT_10_DEG).tangential_error[end]) * 1000.0


def tangential_focus_mm(bench) -> float:
    """How far in front of the image plane (mm) rays close to the chief ray, in the plane of the
    diagram, focus at 10°."""
    return -float(bench.field_curvature(ON_AXIS).tangential_shift[-1])


def sagittal_focus_mm(bench) -> float:
    """How far in front of the image plane (mm) rays close to the chief ray, across the diagram,
    focus at 10°."""
    return -float(bench.field_curvature(ON_AXIS).sagittal_shift[-1])


def refocused_rms_um(bench) -> float:
    """The 10° beam's RMS radius (µm) with the image plane moved to its own best focus."""
    image_z = bench.image_z_mm
    bench.select_field(AT_10_DEG)
    bench.autofocus()
    radius_um = bench.summary().rms_spot_radius_um[AT_10_DEG]
    bench.select_field(ON_AXIS)  # put the step's design back as it was
    bench.set_image_z(image_z)
    return radius_um


def distortion_percent(bench) -> float:
    """The largest distortion of a grid of field angles reaching 10° at its corners (%)."""
    return float(np.nanmax(np.abs(bench.distortion(AT_10_DEG).f_tan_percent)))


def stopped_singlet_rms_um(field_number: int):
    """A measurement of the single lens with an aperture stop in front of it (the "try it" of
    the last step), built on a bench of its own."""

    def measure(bench) -> float:
        trial = type(bench)(empty=True)
        singlet(trial)
        trial.add_aperture(LENS_Z_MM - STOP_AHEAD_MM, diameter_mm=BEAM_DIAMETER_MM)
        trial.set_stop(0)
        trial.set_fields_fill_stop(True)
        trial.autofocus()
        return trial.summary().rms_spot_radius_um[field_number]

    return measure


def spot_checks(on_axis: str, at_5: str, at_10: str) -> tuple[Check, ...]:
    """Checks of the three RMS spot radii a step quotes."""
    return (
        Check(rms_um(ON_AXIS), on_axis),
        Check(rms_um(AT_5_DEG), at_5),
        Check(rms_um(AT_10_DEG), at_10),
    )


def off_axis_checks(tangential: str, sagittal: str, refocused: str) -> tuple[Check, ...]:
    """Checks of the field curvature a step quotes."""
    return (
        Check(tangential_focus_mm, tangential),
        Check(sagittal_focus_mm, sagittal),
        Check(refocused_rms_um, refocused),
    )


STEPS = [
    Step(
        build=paraxial,
        plots=("spot_diagram", "field_curvature"),
        checks=(Check(airy_um, "3.6 µm"), Check(depth_of_focus_mm, "0.06 mm")),
    ),
    Step(
        build=singlet,
        plots=("spot_diagram", "ray_fan", "field_curvature"),
        checks=(
            *spot_checks("13.2 µm", "41.8 µm", "145.6 µm"),
            Check(spherical_um, "27 µm"),
            Check(colour_shift_mm, "0.75 mm"),
            Check(rms_um(ON_AXIS_BLUE), "40.1 µm"),
            *off_axis_checks("1.81 mm", "0.60 mm", "63.2 µm"),
            Check(edge_ray_um(-1), "123 µm"),
            Check(edge_ray_um(0), "442 µm"),
            Check(distortion_percent, "0.21%"),
        ),
    ),
    Step(
        build=achromat,
        plots=("focal_rays", "ray_fan", "field_curvature"),
        checks=(
            *spot_checks("2.1 µm", "35.9 µm", "146.4 µm"),
            Check(colour_shift_mm, "0.12 mm"),
            *off_axis_checks("2.43 mm", "1.08 mm", "49.7 µm"),
            Check(edge_ray_um(-1), "272 µm"),
            Check(edge_ray_um(0), "272 µm"),
            Check(distortion_percent, "0.16%"),
        ),
    ),
    Step(
        build=plossl,
        plots=("focal_rays", "ray_fan", "field_curvature"),
        checks=(
            *spot_checks("4.6 µm", "37.8 µm", "133.4 µm"),
            Check(colour_shift_mm, "0.04 mm"),
            *off_axis_checks("1.97 mm", "0.92 mm", "57.9 µm"),
            Check(distortion_percent, "0.53%"),
        ),
    ),
    Step(
        build=plossl,
        plots=("spot_diagram", "field_curvature"),
        checks=(
            Check(stopped_singlet_rms_um(ON_AXIS), "13.2 µm"),
            Check(stopped_singlet_rms_um(AT_5_DEG), "25.9 µm"),
            Check(stopped_singlet_rms_um(AT_10_DEG), "90.3 µm"),
        ),
    ),
]
