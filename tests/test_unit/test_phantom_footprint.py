"""A tissue phantom's photons on one surface, as a density image (``core.phantom_footprint``),
on the hand-worked 4f relay of ``test_collection``."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import scattered_collection
from raycrafter.core.footprint_diagram import footprint_surfaces
from raycrafter.core.phantom_footprint import (
    density_image,
    phantom_on_surface,
    view_half_width_mm,
)
from raycrafter.core.scattered_collection import IMAGE_PLANE, OBA, compute_scattered_collection
from raycrafter.core.state import Detector, DetectorShape
from raycrafter.core.tissue_scattering import ZINTER_2011_LS100, Emitter
from tests.test_unit.test_collection import BACK_APERTURE_RADIUS_MM, FOCAL_LENGTH_MM, relay
from tests.test_unit.test_scattered_collection import IN_AIR, POINT

SAMPLING = {"photons": 16_384, "replicates": 2}
SMALL_DISC = Emitter("disc", radius_um=50.0, depth_um=300.0)


@pytest.fixture(autouse=True)
def nothing_kept():
    scattered_collection._kept.clear()


def surface(state, label_start):
    """The relay's surface whose label starts so (the first if several)."""
    return next(each for each in footprint_surfaces(state) if each.label.startswith(label_start))


def share_in_cone(tan_half_angle: float) -> float:
    """The share of the light of an isotropic point inside a cone about the axis."""
    return 0.5 * (1.0 - math.cos(math.atan(tan_half_angle)))


def test_a_point_in_air_fills_each_aperture_as_its_cone():
    # Nothing scatters: the objective (Ø40 at f 50) and the back aperture (radius 10 at 2f,
    # the back focal plane: tan theta = r / f) each take the light of their cone.
    state = relay()
    objective = phantom_on_surface(state, IN_AIR, POINT, surface(state, "Paraxial"), **SAMPLING)
    back = phantom_on_surface(state, IN_AIR, POINT, surface(state, "Aperture"), **SAMPLING)
    assert objective.fraction_inside == pytest.approx(share_in_cone(20 / 50), rel=0.01)
    assert back.fraction_inside == pytest.approx(
        share_in_cone(BACK_APERTURE_RADIUS_MM / FOCAL_LENGTH_MM), rel=0.02
    )
    assert back.fraction_arriving == pytest.approx(objective.fraction_inside)
    image = phantom_on_surface(state, IN_AIR, POINT, surface(state, "Image plane"), **SAMPLING)
    assert np.hypot(image.x_mm, image.y_mm).max() < 1e-6  # a perfect relay images the point


def test_the_shares_are_those_of_the_scattered_collection():
    state = relay(source_medium="WATER", detector=Detector(DetectorShape.ROUND, diameter_mm=2.0))
    collection = compute_scattered_collection(
        state, ZINTER_2011_LS100, SMALL_DISC, **SAMPLING
    ).depths[0]
    back = phantom_on_surface(
        state, ZINTER_2011_LS100, SMALL_DISC, surface(state, "Aperture"), **SAMPLING
    )
    image = phantom_on_surface(
        state, ZINTER_2011_LS100, SMALL_DISC, surface(state, "Image plane"), **SAMPLING
    )
    assert back.fraction_inside == pytest.approx(collection.place(OBA).fraction_of_emitted)
    assert image.fraction_inside == pytest.approx(collection.place(IMAGE_PLANE).fraction_of_emitted)
    assert image.fraction_delivered == pytest.approx(
        collection.place(scattered_collection.DETECTOR).fraction_of_emitted
    )
    assert image.fraction_delivered < image.fraction_inside  # the detector misses the halo


def test_the_density_image_adds_up_to_the_share_arriving():
    state = relay(source_medium="WATER")
    result = phantom_on_surface(
        state, ZINTER_2011_LS100, SMALL_DISC, surface(state, "Aperture"), **SAMPLING
    )
    reach = np.hypot(result.x_mm, result.y_mm).max()
    image = density_image(result.x_mm, result.y_mm, result.photons, 1.01 * reach)
    assert image.shares.sum() == pytest.approx(result.fraction_arriving)
    assert image.shares.shape[0] == image.shares.shape[1]
    # A smaller view leaves some out; the view reaches past the aperture, not to every stray
    half_width = view_half_width_mm(result.radius_mm, result.x_mm, result.y_mm)
    assert result.radius_mm < half_width <= 2.5 * result.radius_mm
    assert (
        density_image(result.x_mm, result.y_mm, result.photons, half_width).shares.sum()
        < result.fraction_arriving
    )


def test_a_shorter_scattering_length_spreads_the_image_of_the_emitter():
    # The relay in air images the tissue top: a small emitter 300 um down is a halo whose
    # width grows as the light scatters more. (In water the relay is far out of focus.) The
    # width is that of the core, the radius holding a tenth of the photons: the far halo is cut
    # off by the field the objective takes in.
    state = relay()
    image_plane = surface(state, "Image plane")
    spreads = []
    for length_um in (1000.0, 100.0, 30.0):
        phantom = replace(ZINTER_2011_LS100, scattering_length_um=length_um)
        result = phantom_on_surface(state, phantom, SMALL_DISC, image_plane, **SAMPLING)
        spreads.append(float(np.percentile(np.hypot(result.x_mm, result.y_mm), 10)))
    assert spreads[0] < spreads[1] < spreads[2]
    assert spreads[2] > 3 * spreads[0]


def test_a_design_with_no_objective_says_why():
    state = relay(source_medium="WATER")
    state.fields = []
    result = phantom_on_surface(state, ZINTER_2011_LS100, SMALL_DISC, surface(state, "Image"))
    assert result.unavailable_reason and result.x_mm.size == 0
    assert math.isnan(result.fraction_arriving)


def test_a_rectangular_back_aperture_takes_its_own_share():
    """#23: the photons inside are those in the rectangle, not in a circle; with nothing
    scattered, the solid angle of a rectangle seen from the point: 4 atan(a b / (d sqrt(a^2 +
    b^2 + d^2))) of half sides a, b at a distance d (here f, behind an ideal lens whose
    rays leave at heights f tan(theta))."""
    state = relay()
    iris = next(each for each in state.elements if each.name.startswith("Aperture"))
    iris.diameter_mm, iris.rectangle_mm = None, (16.0, 8.0)
    back = phantom_on_surface(state, IN_AIR, POINT, surface(state, "Aperture"), **SAMPLING)
    distance, a, b = FOCAL_LENGTH_MM, 8.0, 4.0
    solid_angle = 4.0 * math.atan(a * b / (distance * math.sqrt(a**2 + b**2 + distance**2)))
    assert back.fraction_inside == pytest.approx(solid_angle / (4.0 * math.pi), rel=0.03)
    assert back.rectangle_half_sides_mm == (8.0, 4.0) and back.opening_reach_mm == 8.0
