"""Every kind of light source a bench can start from, each as a function that sets it up on an
empty ``OpticalModel`` (#300). Tests that must hold for any source iterate over ``SOURCE_KINDS``;
a test checks that it covers every field kind, beam profile and the scan mirror, so a new kind
of source has to be added here."""

from raycrafter.core.model import OpticalModel
from raycrafter.core.state import BeamProfile


def _angles(model: OpticalModel) -> None:
    model.add_field()
    model.add_field()
    for index, angle in enumerate([0.0, 2.0, 4.0]):
        model.set_field_value(index, "angle_deg", angle)


SOURCE_KINDS = {
    "collimated beam": lambda model: None,
    "tilted collimated beam": lambda model: model.set_field_value(0, "angle_deg", 3.0),
    "Gaussian beam": lambda model: model.set_beam_profile(BeamProfile.GAUSSIAN),
    "beams at several angles": _angles,
    "scanner": lambda model: model.set_scan_mirror(enabled=True),
    "diverging beam (point source)": lambda model: model.set_field_value(
        0, "vergence_dioptres", -2.0
    ),
    "converging beam": lambda model: model.set_field_value(0, "vergence_dioptres", 2.0),
    "object points": lambda model: model.set_finite_object(True),
}
