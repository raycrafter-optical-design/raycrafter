"""The third-order guess of what errors of mounting add to a design (``mounting_loss``)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core.fast_trace import Light
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.mount_presets import DEFAULT_MOUNT
from raycrafter.core.mounting_loss import mounting_loss_waves
from raycrafter.core.oriented_lenses import lenses_for_search
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.searched_design import PlacedPart, build_design
from raycrafter.core.zernike import compute_zernike
from tests.small_scan_lens_table import small_scan_catalog

FIRST_WITHOUT_TILT = 3  # Noll's 4th term: piston and tilt move the image, and do not blur it


def coefficients(state, errors):
    """The wavefront of the full field as Zernike terms, with these errors of the lenses."""
    build = perturbed(state, errors) if errors else state
    build.selected_field_index = len(state.fields) - 1
    result = compute_zernike(build)
    assert not result.unavailable_reason
    return np.asarray(result.coefficients_waves)[FIRST_WITHOUT_TILT:]


@pytest.mark.parametrize("error", ["decentre", "tilt"])
def test_it_is_what_raycrafter_finds_for_each_error_added_as_squares(error):
    """A narrow beam and a small field, where the third order is nearly all there is."""
    catalog = small_scan_catalog()
    light = Light(1.25, 5.0, (980.0,))
    parts = [
        PlacedPart("Thorlabs", "LD1170-B"),
        PlacedPart("Edmund Optics", "65439", True),
        PlacedPart("Edmund Optics", "48790"),
    ]
    gaps_mm = [6.246, 1.125]
    state = build_design(catalog, parts, gaps_mm, 19.36, light, 59.6)
    if error == "decentre":
        size, names = DEFAULT_MOUNT.decentre_mm, ("decentre_x_mm", "decentre_y_mm")
        mount = replace(DEFAULT_MOUNT, tilt_deg=0.0)
    else:
        size, names = DEFAULT_MOUNT.tilt_deg, ("tilt_x_deg", "tilt_y_deg")
        mount = replace(DEFAULT_MOUNT, decentre_mm=0.0)

    perfect = coefficients(state, {})
    added = [
        coefficients(state, {index: ElementErrors(**{name: size})}) - perfect
        for index in range(len(parts))
        for name in names
    ]
    # An error of any size up to its largest: on average a third of its square
    expected = math.sqrt(sum((each**2).sum() for each in added) / 3.0)

    lenses = lenses_for_search(LensShapeTable(catalog), (980.0,), lambda part: None, 10.0)
    oriented, numbers = lenses.oriented, [part.part_number for part in lenses.parts]
    shapes = [numbers.index(part.part_number) for part in parts]
    turned = [part.reversed for part in parts]
    combination = np.array(
        [
            [
                np.flatnonzero((oriented.shape_index == shape) & (oriented.reversed == way))[0]
                for shape, way in zip(shapes, turned, strict=True)
            ]
        ]
    )
    guess = mounting_loss_waves(oriented, combination, np.array([gaps_mm]), 19.36, light, mount)
    assert guess[0] == pytest.approx(expected, rel=0.1)
