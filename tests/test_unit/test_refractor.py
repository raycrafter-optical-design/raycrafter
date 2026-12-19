"""The refractor telescope instrument (#420): ``raycrafter.core.objective_design`` and
``raycrafter.core.refractor``.

Physics, checked by RayCrafter's own trace (Optiland), not the designer's: the focal length and
aperture against the inputs, the C and F foci together, the achromat's secondary spectrum of
about f / 2000 and the apochromats' much smaller one, the spherical aberration and coma
corrected, and the on-axis Strehl ratio at the default focal ratios for a few apertures. Then
the instrument's rules: the stop, the image at the focus, rebuilding, and a project file.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import instruments, objective_design, refractor
from raycrafter.core.model import OpticalModel
from raycrafter.core.objective_design import (
    ACHROMAT,
    C_LINE_NM,
    D_LINE_NM,
    ED_DOUBLET,
    F_LINE_NM,
    OBJECTIVE_TYPES,
    TRIPLET,
    design_objective,
)
from raycrafter.core.state import PlacedLens

REFRACTOR = refractor.KIND.name
MM_PER_INCH = 25.4


def bench(objective: str, aperture_in: float, focal_ratio: float) -> Bench:
    """An empty bench with a refractor on it, its beam at the d line."""
    telescope = Bench(empty=True)
    telescope.add_instrument(
        REFRACTOR, objective=objective, aperture_in=aperture_in, focal_ratio=focal_ratio
    )
    telescope.set_field_wavelengths([D_LINE_NM])
    return telescope


def back_focal_length_mm(telescope: Bench, wavelength_nm: float) -> float:
    """The paraxial back focal length at one wavelength, by RayCrafter's trace."""
    telescope.set_field_wavelengths([wavelength_nm])
    focus_mm = telescope.summary().back_focal_length_mm
    telescope.set_field_wavelengths([D_LINE_NM])
    return focus_mm


@pytest.mark.parametrize(
    ("objective", "aperture_in", "focal_ratio"),
    [(ACHROMAT, 4, 10), (ACHROMAT, 12, 4), (ED_DOUBLET, 2, 7), (TRIPLET, 6, 5.5)],
)
def test_the_focal_length_and_aperture_are_the_inputs(objective, aperture_in, focal_ratio):
    telescope = bench(objective, aperture_in, focal_ratio)
    summary = telescope.summary()
    diameter_mm = aperture_in * MM_PER_INCH
    assert summary.effective_focal_length_mm == pytest.approx(diameter_mm * focal_ratio, rel=1e-4)
    # The first element is the stop, filled: the beam is the aperture, and nothing behind it
    # clips it (the triplet's last element is made wider for that).
    assert summary.transmitted_beam_diameter_mm == pytest.approx(diameter_mm, rel=1e-6)
    assert not summary.beam_is_clipped
    assert summary.f_number == pytest.approx(focal_ratio, rel=1e-4)


@pytest.mark.parametrize("objective", list(OBJECTIVE_TYPES))
def test_the_c_and_f_lines_share_one_focus(objective):
    telescope = bench(objective, 4, OBJECTIVE_TYPES[objective].default_focal_ratio)
    shift_mm = back_focal_length_mm(telescope, C_LINE_NM) - back_focal_length_mm(
        telescope, F_LINE_NM
    )
    assert abs(shift_mm) < 1e-4


def test_the_achromats_secondary_spectrum_is_about_f_over_2000():
    telescope = bench(ACHROMAT, 4, 10)
    focal_length_mm = 1016.0
    colour_focus_mm = 0.5 * (
        back_focal_length_mm(telescope, C_LINE_NM) + back_focal_length_mm(telescope, F_LINE_NM)
    )
    secondary_mm = back_focal_length_mm(telescope, D_LINE_NM) - colour_focus_mm
    # Ordinary glasses: d focuses in front of C and F, about f / 2000 away.
    assert -focal_length_mm / 1800 < secondary_mm < -focal_length_mm / 2200
    design = design_objective(ACHROMAT, 4 * MM_PER_INCH, 10.0)
    assert design.secondary_spectrum_mm == pytest.approx(secondary_mm, abs=1e-4)


@pytest.mark.parametrize("objective", [ED_DOUBLET, TRIPLET])
def test_the_apochromats_secondary_spectrum_is_far_smaller(objective):
    achromat = design_objective(ACHROMAT, 4 * MM_PER_INCH, 7.0)
    apochromat = design_objective(objective, 4 * MM_PER_INCH, 7.0)
    assert abs(apochromat.secondary_spectrum_mm) < abs(achromat.secondary_spectrum_mm) / 20


# The on-axis Strehl ratio at the d line, at the image the instrument puts at the d line's best
# focus, at each type's default focal ratio (f/10 achromat, f/7 apochromats). The residual
# spherical aberration grows with the aperture at a given focal ratio.
STREHL_AT_DEFAULT_RATIO = {
    (ACHROMAT, 4): 0.995,
    (ACHROMAT, 12): 0.955,
    (ED_DOUBLET, 4): 0.985,
    (ED_DOUBLET, 12): 0.871,
    (TRIPLET, 4): 0.996,
    (TRIPLET, 12): 0.966,
}


@pytest.mark.parametrize(("objective", "aperture_in"), list(STREHL_AT_DEFAULT_RATIO))
def test_the_strehl_ratio_on_the_axis_at_the_default_focal_ratio(objective, aperture_in):
    telescope = bench(objective, aperture_in, OBJECTIVE_TYPES[objective].default_focal_ratio)
    strehl = telescope.psf().strehl
    assert strehl == pytest.approx(STREHL_AT_DEFAULT_RATIO[(objective, aperture_in)], abs=0.01)


def test_the_image_is_at_the_d_lines_best_focus():
    """Autofocusing on the d line's spot moves the image by nothing to speak of: the spherical
    aberration is corrected, and the image put where the d line is sharpest."""
    telescope = bench(ACHROMAT, 4, 10)
    image_z = telescope.summary().image_z_mm
    telescope.autofocus("spot")
    assert telescope.summary().image_z_mm == pytest.approx(image_z, abs=0.02)


@pytest.mark.parametrize("objective", list(OBJECTIVE_TYPES))
def test_the_coma_is_corrected(objective):
    """Half a degree off the axis, the coma of the real rays (the part of the tangential ray
    fan that is the same either side of the chief ray: defocus, astigmatism and spherical
    aberration are opposite either side) is under a twentieth of a paraboloid's of the same
    focal ratio, whose tangential coma is 3 theta f / (16 N^2) (the Newtonian's, #369)."""
    focal_ratio = OBJECTIVE_TYPES[objective].default_focal_ratio
    telescope = bench(objective, 4, focal_ratio)
    angle_deg = 0.5
    telescope.set_field(0, angle_deg=angle_deg)
    errors_mm = telescope.ray_fan().tangential_error
    coma_mm = np.nanmax(np.abs(0.5 * (errors_mm + errors_mm[::-1])))
    focal_length_mm = 4 * MM_PER_INCH * focal_ratio
    paraboloid_mm = 3 * np.radians(angle_deg) * focal_length_mm / (16 * focal_ratio**2)
    assert coma_mm < paraboloid_mm / 20


def test_the_build_is_the_designed_lenses_with_the_first_as_stop():
    model = OpticalModel(empty=True)
    model.add_instrument(REFRACTOR, {"objective": TRIPLET})
    lenses = model.state.elements
    assert len(lenses) == 3 and all(isinstance(lens, PlacedLens) for lens in lenses)
    assert lenses[0].is_stop
    assert [lens.surfaces[0].material_after for lens in lenses] == list(
        OBJECTIVE_TYPES[TRIPLET].glasses
    )
    design = design_objective(TRIPLET, 4 * MM_PER_INCH, 10.0)
    assert lenses[1].z - lenses[0].z == pytest.approx(
        design.thicknesses_mm[0] + design.air_gaps_mm[0]
    )
    last = lenses[-1]
    assert model.state.image_z - (last.z + design.thicknesses_mm[-1]) == pytest.approx(
        design.back_focus_mm
    )


def test_a_rebuild_follows_each_input():
    model = OpticalModel(empty=True)
    model.add_instrument(REFRACTOR, {})
    for changes in ({"objective": ED_DOUBLET}, {"aperture_in": 6.0}, {"focal_ratio": 8.0}):
        model.set_instrument_inputs(0, changes)
        inputs = model.state.instruments[instruments.instrument_id(model.state, 0)].inputs
        design = refractor.objective(inputs)
        assert model.state.elements[0].surfaces[0].radius == pytest.approx(design.radii_mm[0])
    shown = {result.name: result.value for result in instruments.instrument_results(model.state, 0)}
    assert shown["focal_length_mm"] == pytest.approx(6 * MM_PER_INCH * 8.0, rel=1e-4)
    assert shown["aperture_mm"] == pytest.approx(6 * MM_PER_INCH)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"aperture_in": 13.0}, "Aperture must be from 2 to 12 in"),
        ({"focal_ratio": 3.0}, "Focal ratio must be from 4 to 10"),
        ({"objective": "maksutov"}, "Objective must be one of"),
    ],
)
def test_inputs_out_of_range_are_refused(changes, message):
    model = OpticalModel(empty=True)
    with pytest.raises(ValueError, match=message):
        model.add_instrument(REFRACTOR, changes)


def test_a_project_file_keeps_it(tmp_path):
    model = OpticalModel(empty=True)
    model.add_instrument(REFRACTOR, {"objective": ED_DOUBLET, "aperture_in": 3.5})
    path = tmp_path / "refractor.raycrafter"
    model.save_project(path)
    data = json.loads(path.read_text())
    assert "refractor" in json.dumps(data)
    reopened = OpticalModel(empty=True)
    reopened.load_project(path)
    assert [lens.surfaces[0].radius for lens in reopened.state.elements] == pytest.approx(
        [lens.surfaces[0].radius for lens in model.state.elements]
    )


def test_a_stored_start_gives_as_good_a_design_as_the_thin_lens_start():
    """The stored starting points only save time: from them the solve ends as low in its merit
    as from the thin-lens start (``objective_starts.json`` is up to date). The curvatures may
    differ a little where the merit is flat, as in the triplet."""
    for type_name in OBJECTIVE_TYPES:
        merit = objective_design._Merit(OBJECTIVE_TYPES[type_name], 3 * MM_PER_INCH, 6.25)
        stored = objective_design.stored_start(type_name, 6.25)
        assert stored is not None
        costs = []
        for start in (stored, merit.start()):
            unknowns = objective_design.solve(merit, start)
            costs.append(float(np.sum(merit.residuals(unknowns) ** 2)))
        assert costs[0] <= 1.01 * costs[1]


def test_the_summary_names_the_glasses():
    text = refractor.summary(refractor.KIND.checked_inputs({"objective": TRIPLET}))
    assert "S-FPL53 / N-KZFS2 / S-FPL53" in text and "Focal length 1016 mm" in text
