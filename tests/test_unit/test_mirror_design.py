"""Unit tests for the custom mirror designed from focal length and diameter (#368,
``raycrafter.core.mirror_design``): the mirror's numbers, its name, the part's round trip, and
traced checks on the bench (a paraboloid's perfect focus, a sphere's spherical aberration
against the third-order value, a convex mirror, an off-axis parabola's focus at its reflected
focal length)."""

import math

import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core.mirror_design import (
    CONIC,
    OFF_AXIS,
    PARABOLA,
    SPHERE,
    MirrorSpec,
    design_mirror,
    mirror_name,
    parent_focal_length_mm,
    rim_sag_mm,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import BeamField, PlacedMirror
from raycrafter.core.user_parts import UserPartError

FOCAL_LENGTH_MM = 200.0
DIAMETER_MM = 50.0
MIRROR_Z_MM = 100.0


@pytest.mark.parametrize(
    ("face", "conic", "expected_conic"),
    [(SPHERE, 5.0, 0.0), (PARABOLA, 5.0, -1.0), (CONIC, -2.5, -2.5)],
)
def test_the_radius_is_twice_the_focal_length_and_the_face_sets_the_conic(
    face, conic, expected_conic
):
    for focal_length_mm in (FOCAL_LENGTH_MM, -FOCAL_LENGTH_MM):
        mirror = design_mirror(MirrorSpec(focal_length_mm, DIAMETER_MM, face, conic=conic))
        assert mirror.radius_mm == 2 * focal_length_mm
        assert mirror.conic == expected_conic
        assert mirror.focal_length_mm == focal_length_mm
        assert (mirror.incidence_deg, mirror.diameter_mm, mirror.z) == (0.0, DIAMETER_MM, 0.0)


def test_a_sphere_s_rim_sag_is_the_exact_value():
    """A sphere of radius R is R - sqrt(R^2 - h^2) deep at height h."""
    mirror = design_mirror(MirrorSpec(FOCAL_LENGTH_MM, DIAMETER_MM))
    radius = 2 * FOCAL_LENGTH_MM
    height = DIAMETER_MM / 2
    assert rim_sag_mm(mirror) == pytest.approx(radius - math.sqrt(radius**2 - height**2))


def test_an_off_axis_parabola_has_its_reflected_focal_length_and_parent():
    """RFL = 2 f_p / (1 + cos theta): at 90 degrees the parent's f is half the RFL."""
    mirror = design_mirror(MirrorSpec(50.8, 25.4, OFF_AXIS, off_axis_deg=90.0))
    assert mirror.is_off_axis and mirror.conic == -1.0
    assert mirror.focal_length_mm == pytest.approx(50.8)
    assert parent_focal_length_mm(mirror) == pytest.approx(25.4)
    assert mirror.incidence_deg == 45.0 and not mirror.collimates
    collimating = design_mirror(
        MirrorSpec(50.8, 25.4, OFF_AXIS, off_axis_deg=30.0, collimates=True)
    )
    assert collimating.collimates
    assert parent_focal_length_mm(collimating) == pytest.approx(
        25.4 * (1 + math.cos(math.radians(30)))
    )


def test_the_names_say_what_the_mirror_is():
    assert mirror_name(MirrorSpec(100.0, 25.4, PARABOLA)) == "Concave paraboloid f=100 Ø25.4"
    assert mirror_name(MirrorSpec(-50.0, 25.4)) == "Convex sphere f=50 Ø25.4"
    assert (
        mirror_name(MirrorSpec(100.0, 25.4, CONIC, conic=-2.0)) == "Concave conic K=-2 f=100 Ø25.4"
    )
    assert (
        mirror_name(MirrorSpec(50.8, 25.4, OFF_AXIS, off_axis_deg=90.0)) == "OAP 90° RFL=50.8 Ø25.4"
    )
    assert mirror_name(
        MirrorSpec(50.8, 25.4, OFF_AXIS, off_axis_deg=90.0, collimates=True)
    ).endswith(", collimating")


@pytest.mark.parametrize(
    ("spec", "words"),
    [
        (MirrorSpec(0.0, 25.4), "other than 0"),
        (MirrorSpec(math.nan, 25.4), "other than 0"),
        (MirrorSpec(5.0, 25.4), "does not reach"),  # the rim beyond the centre of curvature
        (MirrorSpec(-50.0, 25.4, OFF_AXIS), "concave"),
        (MirrorSpec(50.0, 25.4, "ellipse"), "face is one of"),
        (MirrorSpec(50.0, 25.4, OFF_AXIS, off_axis_deg=170.0), "from 0.5 to 150 degrees"),
        (MirrorSpec(50.0, 0.0), "diameter"),
        (MirrorSpec(50.0, math.nan), "diameter must be above 0"),
        (MirrorSpec(50.0, -10.0), "diameter must be above 0"),
    ],
)
def test_a_mirror_that_cannot_be_made_is_refused_with_the_reason(spec, words):
    with pytest.raises(ValueError, match=words):
        design_mirror(spec)


def test_the_part_is_saved_read_and_named(tmp_path):
    model = OpticalModel(empty=True)
    model.parts_folder = tmp_path
    mirror, part = model.make_mirror_part(MirrorSpec(FOCAL_LENGTH_MM, DIAMETER_MM, PARABOLA))
    assert part.name == mirror.label == "Concave paraboloid f=200 Ø50"
    (read,) = model.user_parts()
    (element,) = read.elements
    assert isinstance(element, PlacedMirror)
    assert (element.radius_mm, element.conic, element.label) == (400.0, -1.0, part.name)

    with pytest.raises(UserPartError, match="already"):
        model.make_mirror_part(MirrorSpec(FOCAL_LENGTH_MM, DIAMETER_MM, PARABOLA))
    _mirror, renamed = model.make_mirror_part(
        MirrorSpec(FOCAL_LENGTH_MM, DIAMETER_MM, PARABOLA), name=" Primary ", overwrite=False
    )
    assert renamed.name == "Primary" and renamed.elements[0].label == "Primary"


# ------------------------------------------------------------------ traced on the bench


def bench_with_part(tmp_path, spec: MirrorSpec) -> OpticalModel:
    """A collimated beam filling the custom mirror, placed from its saved part, with the
    image plane at the mirror's focus."""
    model = OpticalModel(empty=True)
    model.parts_folder = tmp_path
    _mirror, part = model.make_mirror_part(spec)
    model.insert_elements(model.user_part(part.name).elements_at(MIRROR_Z_MM))
    state = model.state
    state.source_gap_locked = False
    state.source_z = MIRROR_Z_MM - 50.0
    state.image_z = MIRROR_Z_MM + spec.focal_length_mm
    state.fields = [BeamField(diameter_mm=DIAMETER_MM, wavelength_nm=550.0)]
    return model


def test_a_placed_paraboloid_focuses_a_beam_to_a_point_at_f(tmp_path):
    model = bench_with_part(tmp_path, MirrorSpec(FOCAL_LENGTH_MM, DIAMETER_MM, PARABOLA))
    summary = DesignTools(model).get_summary()
    assert summary["effective_focal_length_mm"] == pytest.approx(FOCAL_LENGTH_MM, abs=1e-6)
    assert summary["spots"][0]["rms_radius_um"] < 1e-3


def test_a_placed_sphere_shows_the_spherical_aberration_of_a_mirror(tmp_path):
    """Third order, a sphere's ray at height h misses the paraxial focus by h^3 / (2 R^2); over
    a uniformly filled pupil the RMS of that is half its value at the rim, h^3 / (4 R^2)."""
    model = bench_with_part(tmp_path, MirrorSpec(FOCAL_LENGTH_MM, DIAMETER_MM, SPHERE))
    summary = DesignTools(model).get_summary()
    assert summary["effective_focal_length_mm"] == pytest.approx(FOCAL_LENGTH_MM, abs=1e-6)
    radius = 2 * FOCAL_LENGTH_MM
    third_order_rms_um = 1e3 * (DIAMETER_MM / 2) ** 3 / (4 * radius**2)
    assert summary["spots"][0]["rms_radius_um"] == pytest.approx(third_order_rms_um, rel=0.03)


def test_a_placed_convex_mirror_diverges_the_beam(tmp_path):
    model = bench_with_part(tmp_path, MirrorSpec(-FOCAL_LENGTH_MM, DIAMETER_MM, SPHERE))
    model.state.image_z = MIRROR_Z_MM + 50.0
    summary = DesignTools(model).get_summary()
    assert summary["effective_focal_length_mm"] == pytest.approx(-FOCAL_LENGTH_MM, abs=1e-6)


def test_a_placed_off_axis_parabola_focuses_at_its_reflected_focal_length(tmp_path):
    """A collimated beam along the parent's axis comes to a perfect focus at the RFL."""
    spec = MirrorSpec(50.8, 25.4, OFF_AXIS, off_axis_deg=90.0)
    model = bench_with_part(tmp_path, spec)
    model.state.fields = [BeamField(diameter_mm=10.0, wavelength_nm=550.0)]
    summary = DesignTools(model).get_summary()
    assert summary["effective_focal_length_mm"] == pytest.approx(50.8, abs=1e-6)
    assert summary["spots"][0]["rms_radius_um"] < 1e-3


def test_bench_and_agent_tool_make_a_mirror_part(tmp_path):
    bench = Bench(empty=True)
    bench._tools.model.parts_folder = tmp_path
    name = bench.make_mirror_part(100.0, 25.4, face="parabola")
    assert name == "Concave paraboloid f=100 Ø25.4"
    result = bench._tools.make_mirror_part(50.8, 25.4, face="off-axis parabola", name="OAP")
    assert result["mirror"]["focal_length_mm"] == pytest.approx(50.8)
    assert result["mirror"]["off_axis_deg"] == 90.0 and result["mirror"]["rim_sag_mm"] == 0.0
    assert {part["name"] for part in result["user_parts"]} == {name, "OAP"}
    (placed,) = bench.insert_user_part("OAP", 50.0)
    assert placed.kind != "lens"
    with pytest.raises(ValueError, match="concave"):
        bench.make_mirror_part(-50.0, 25.4, face="off-axis parabola")
