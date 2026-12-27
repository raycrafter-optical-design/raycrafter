"""How much of a beam lands on the detector (#592), against closed formulas written out here: each
loss is in the number once, whatever causes it."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import light_on_target, project_file
from raycrafter.core.collection import compute_collection, with_polarisation
from raycrafter.core.light_on_target import (
    compute_light_on_target,
    follow_polarisation,
    readout_text,
    says_something,
    share_rows,
    share_text,
)
from raycrafter.core.source_power import power_text
from raycrafter.core.state import state_from_dict, state_to_dict
from tests.test_unit.test_polarisation import double_pass

P_TRANSMITTED, S_TURNED = 0.95, 0.995  # the shares of the cube that is added by default
WAVELENGTH_NM = 633.0
SAMPLING = 0.004  # what the number of rays over the beam makes of a share


def example(
    from_light_deg: float = 0.0, coating: str = "Uncoated", diameter_mm: float = 3.0, **cube
) -> Bench:
    """The operator's: linear light, a half-wave plate, a cube the light goes straight through, and
    a detector 10 mm across."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=diameter_mm, wavelength_nm=WAVELENGTH_NM)
    bench.set_source_polarisation("linear", 90.0)
    bench.add_polarisation_plate(
        "half_wave_plate",
        axis_deg=90.0 + from_light_deg,
        design_wavelength_nm=WAVELENGTH_NM,
        front_z_mm=40.0,
        coating=coating,
    )
    cube = {"kind": "polarising", "coating": coating, **cube}
    bench.add_beam_splitter_cube(front_z_mm=80.0, **cube)
    bench.set_detector(width_mm=10.0)
    bench.set_image_z(160.0)
    return bench


def by_malus(from_light_deg: float) -> float:
    """What the plate and the cube let through: the plate turns the light by twice its angle."""
    along_p = math.cos(math.radians(2.0 * from_light_deg)) ** 2
    return along_p * P_TRANSMITTED + (1.0 - along_p) * (1.0 - S_TURNED)


def sellmeier(wavelength_nm: float, terms: tuple[tuple[float, float], ...]) -> float:
    square = (wavelength_nm / 1000.0) ** 2
    return math.sqrt(1.0 + sum(b * square / (square - c) for b, c in terms))


BK7 = ((1.03961212, 0.00600069867), (0.231792344, 0.0200179144), (1.01046945, 103.560653))


SILICA = ((0.6961663, 0.0684043**2), (0.4079426, 0.1162414**2), (0.8974794, 9.896161**2))


def through_two_faces(index: float) -> float:
    return (1.0 - ((index - 1.0) / (index + 1.0)) ** 2) ** 2


# ------------------------------------------------------------------------- the number


@pytest.mark.parametrize("angle_deg", [0.0, 11.25, 22.5, 33.75, 45.0])
def test_turning_the_plate_changes_the_light_by_malus_law(angle_deg: float) -> None:
    light = example(angle_deg).light_on_target()
    assert light.polarisation == pytest.approx(by_malus(angle_deg), abs=1e-9)
    assert light.arrives == 1.0
    assert light.share == pytest.approx(light.glass * by_malus(angle_deg), abs=1e-9)


def test_bare_faces_of_the_cube_and_plate_lose_what_fresnel_says_once() -> None:
    # Each part has two faces; an inch of N-BK7 itself takes about 0.6% of red light (Schott), silica less
    faces = through_two_faces(sellmeier(WAVELENGTH_NM, BK7))
    faces *= through_two_faces(sellmeier(WAVELENGTH_NM, SILICA))
    glass = example().light_on_target().glass
    assert faces - 0.007 < glass < faces


def test_coated_faces_pass_more() -> None:
    bare, coated = example().light_on_target(), example(coating="Thorlabs A").light_on_target()
    assert bare.glass < 0.87 and 0.96 < coated.glass < 1.0
    assert coated.polarisation == bare.polarisation


def test_a_detector_smaller_than_the_spot_takes_its_part_of_the_area() -> None:
    bench = example(diameter_mm=5.0)
    bench.set_detector(width_mm=2.0, height_mm=2.0)
    light = bench.light_on_target()
    assert light.arrives == pytest.approx(4.0 / (math.pi * 2.5**2), abs=SAMPLING)
    assert light.lost == (("beside the detector", pytest.approx(1.0 - light.arrives)),)
    assert light.share == pytest.approx(light.arrives * light.glass * P_TRANSMITTED)


def test_a_rim_that_cuts_the_beam_takes_its_part_of_the_area() -> None:
    bench = example(diameter_mm=5.0)
    bench.add_aperture(front_z_mm=60.0, diameter_mm=3.0)
    light = bench.light_on_target()
    assert light.arrives == pytest.approx((3.0 / 5.0) ** 2, abs=SAMPLING)
    ((_place, lost),) = light.lost
    assert lost == pytest.approx(1.0 - light.arrives)


def test_a_gaussian_beam_is_weighed_by_its_profile() -> None:
    bench = example(diameter_mm=5.0)
    bench.set_beam_profile("gaussian")
    bench.add_aperture(front_z_mm=60.0, diameter_mm=3.0)

    def inside(radius_mm: float) -> float:
        return 1.0 - math.exp(-2.0 * (radius_mm / 2.5) ** 2)

    light = bench.light_on_target()
    assert light.arrives == pytest.approx(inside(1.5) / inside(2.5), abs=SAMPLING)
    assert any("Gaussian" in note for note in light.notes)


@pytest.mark.parametrize("profile", ["uniform", "gaussian"])
def test_what_misses_the_first_scan_mirror_is_lost(profile: str) -> None:
    """A round mirror 5 mm across that stands at 45 degrees, in a beam 8 mm wide, against the
    beam's brightness summed over the ellipse that the mirror is as the beam sees it."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=8.0, wavelength_nm=920.0)
    bench.add_mirror(z_mm=50.0, diameter_mm=5.0, shape="round")
    bench.set_mirror_scan(0, max_angle_deg=2.0)
    bench.set_beam_profile(profile)  # after the scan, which makes it Gaussian
    bench.set_image_z(150.0)
    bench.set_source_power(100.0)

    x, y = np.meshgrid(np.linspace(-9.0, 9.0, 3601), np.linspace(-9.0, 9.0, 3601))
    radius = np.hypot(x, y)
    bright = np.exp(-2.0 * (radius / 4.0) ** 2) if profile == "gaussian" else 1.0 * (radius <= 4.0)
    on_mirror = np.hypot(x / 2.5, y / (2.5 * math.cos(math.radians(45.0)))) <= 1.0
    expected = float(bright[on_mirror].sum() / bright.sum())

    light = bench.light_on_target()
    assert expected < 0.6
    assert light.arrives == pytest.approx(expected, abs=SAMPLING)
    ((place, lost),) = light.lost
    assert place == bench.state().elements[0].name
    assert lost == pytest.approx(1.0 - light.arrives)
    assert light.power_mw == pytest.approx(100.0 * light.share)
    assert not any("Gaussian" in note for note in light.notes)  # all of the beam is counted


def test_the_return_pass_and_a_plain_split() -> None:
    light = double_pass(30.0).light_on_target()
    assert light.polarisation == pytest.approx(math.sin(math.radians(60.0)) ** 2)
    assert light.target == "the image plane"
    assert light.share == pytest.approx(light.arrives * light.glass * light.polarisation)
    assert example(17.0, kind="split").light_on_target().polarisation == pytest.approx(0.5)


def test_a_return_mirror_that_sends_the_light_aside_leaves_none() -> None:
    bench = double_pass(45.0)
    bench.set_gap(2, 97.14)  # 10 degrees over this distance is 17 mm: past the lens's rim
    bench.set_mirror(3, tilt_deg=5.0)
    light = bench.light_on_target()
    assert light.arrives == light.share == 0.0
    assert bench.polarisation()[0].share > 0.9  # of the light along the path, if any took it
    assert readout_text(light) == "At the image 0%"


def test_object_points_are_told_where_to_look() -> None:
    bench = example()
    bench.set_finite_object()
    light = bench.light_on_target()
    assert math.isnan(light.share) and "light delivered" in light.unavailable_reason
    assert not says_something(bench._tools.model.state)


# ------------------------------------------------------------------------- without a trace


def test_a_turn_of_the_plate_needs_no_trace(monkeypatch) -> None:
    bench = example(0.0)
    before = compute_light_on_target(bench._tools.model.state)
    bench.set_polarisation_plate(0, axis_deg=112.5)
    monkeypatch.setattr(light_on_target, "build_optic", None)  # a trace would fail
    turned = bench._tools.model.state
    after = follow_polarisation(turned)
    assert after is not None
    assert after.share == pytest.approx(before.share * by_malus(22.5) / by_malus(0.0))
    turned.elements[1].z += 1.0  # anything else needs one
    assert follow_polarisation(turned) is None


@pytest.mark.parametrize("change", ["detector", "coating", "field"])
def test_what_moves_the_light_is_not_mistaken_for_polarisation(change: str) -> None:
    bench = example(diameter_mm=5.0)
    before = bench.light_on_target().share
    if change == "detector":
        bench.set_detector(width_mm=2.0)
    elif change == "coating":
        bench.set_beam_splitter_cube(1, coating="Thorlabs A")
    else:
        bench.set_field(0, diameter_mm=14.0)
    assert follow_polarisation(bench._tools.model.state) is None
    assert bench.light_on_target().share != pytest.approx(before, abs=1e-3)


def test_light_delivered_follows_the_polarisation_without_a_trace() -> None:
    bench = Bench(empty=True)
    bench.add_lens("AC254-050-A", front_z_mm=50.0)
    bench.set_finite_object()
    bench.set_source_polarisation("linear", 90.0)
    plate = bench.add_polarisation_plate("half_wave_plate", axis_deg=90.0)
    bench.add_beam_splitter_cube(kind="polarising")
    state = bench._tools.model.state
    before = compute_collection(state, replicates=1)
    bench.set_polarisation_plate(plate.index, axis_deg=110.0)
    scaled = with_polarisation(before, bench._tools.model.state)
    traced = compute_collection(bench._tools.model.state, replicates=1)
    assert scaled is not None
    assert scaled.delivered == pytest.approx(traced.delivered, rel=1e-9)
    assert scaled.delivered < 0.8 * before.delivered


# ------------------------------------------------------------------------- the power, the words


def test_the_power_is_kept_with_the_design_and_gives_the_milliwatts() -> None:
    bench = example(22.5)
    share = bench.light_on_target().share

    def saved() -> dict:
        return project_file.project_to_dict(bench._tools.model.state)

    assert "source_power_mw" not in saved()  # an older RayCrafter can open the file
    bench.set_source_power(100.0)
    light = bench.light_on_target()
    assert light.share == share and light.power_mw == pytest.approx(100.0 * share)
    state = bench._tools.model.state
    assert state_from_dict(json.loads(json.dumps(state_to_dict(state)))) == state
    data = json.loads(json.dumps(saved()))
    assert project_file.project_from_dict(data).source_power_mw == 100.0
    data["source_power_mw"] = -3.0
    with pytest.raises(project_file.ProjectFileError, match="source_power_mw"):
        project_file.project_from_dict(data)
    for wrong in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="power"):
            bench.set_source_power(wrong)
    bench.set_source_power(None)
    assert bench.source_power_mw is None and bench.light_on_target().power_mw is None


def test_the_shares_in_words() -> None:
    assert [share_text(each) for each in (0.0, 0.0002, 0.004, 0.0774, 0.774, 0.998, 1.0)] == [
        "0%",
        "<0.1%",
        "0.4%",
        "7.7%",
        "77%",
        ">99%",
        "100%",
    ]
    assert [power_text(each) for each in (1234.0, 38.42, 0.1204, 0.00005, 999.99, 0.0)] == [
        "1.23 W",
        "38.4 mW",
        "120 µW",
        "50.0 nW",
        "1.00 W",
        "0 mW",
    ]
    light = example(22.5).light_on_target()
    names = [name for name, _text in share_rows(light)]
    assert names[-1] == "Light that lands" and len(names) == 4
    shares = [float(text.rstrip("%")) / 100.0 for _name, text in share_rows(light)]
    assert np.prod(shares[:-1]) == pytest.approx(shares[-1], abs=1e-3)


def test_the_top_of_the_report_counts_polarisation_in_one_figure_only() -> None:
    """ "Glass and coatings" there had the share left by polarisation in it, unlike the window."""
    from raycrafter.report.report_header import transmission_indicator

    crossed, open_ = example(45.0).transmission(), example(0.0).transmission()
    assert crossed.total < 0.01 < open_.total
    assert transmission_indicator(crossed) == transmission_indicator(open_)
