"""Tests for Jupiter and its moons in the eyepiece view (#417): ``core.jupiter`` against
Meeus's worked examples, and ``core.jupiter_view``'s light and notes."""

import dataclasses
import io
import json
import math
import urllib.error
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from raycrafter.core import jupiter as jupiter_module
from raycrafter.core.eyepiece_sky import JUPITER, compute_eyepiece_view, target_names
from raycrafter.core.eyepiece_view import NO_TELESCOPE_REASON
from raycrafter.core.jupiter import MOONS, _moon_now, jupiter_at, jupiter_now
from raycrafter.core.jupiter_view import jupiter_object, moon_notes
from raycrafter.core.model import OpticalModel

# J. Meeus, Astronomical Algorithms (2nd ed.), examples 43.a, 43.b and 44.a: 1992 December 16
# at 0h dynamical time.
MEEUS_JDE = 2448972.50068
MEEUS_MOONS = {  # example 44.a, in Jupiter's radii
    "Io": (-3.44, 0.21),
    "Europa": (7.44, 0.25),
    "Ganymede": (1.24, 0.65),
    "Callisto": (7.08, 1.10),
}


def test_the_moons_are_where_meeus_puts_them():
    jupiter = jupiter_at(MEEUS_JDE)
    for moon in jupiter.moons:
        x, y = MEEUS_MOONS[moon.moon.name]
        assert moon.x == pytest.approx(x, abs=0.006)
        assert moon.y == pytest.approx(y, abs=0.006)


def test_jupiters_tilt_and_axis_are_meeuss():
    jupiter = jupiter_at(MEEUS_JDE)
    # Example 43.b, the accurate method: DE = -2.48 degrees, P = 24.80 degrees. The low-accuracy
    # DE is good to a few hundredths; P comes from Standish's elements here.
    assert jupiter.earth_latitude_deg == pytest.approx(-2.48, abs=0.03)
    assert jupiter.axis_angle_deg == pytest.approx(24.80, abs=0.1)
    assert jupiter.semi_diameter_arcsec == pytest.approx(98.44 / jupiter.distance_au)


def test_the_middle_of_the_disc_turns_as_meeus_says():
    # Example 43.a: omega 2 = 72.74 degrees (with the phase's correction).
    assert jupiter_at(MEEUS_JDE).central_meridian_deg == pytest.approx(72.74, abs=0.1)


def test_the_red_spot_drifts_from_its_tracked_longitude_and_is_drawn_there():
    track = jupiter_module.red_spot_track()
    longitude, drift_per_day = track.longitude_deg, track.drift_deg_per_day
    on_the_day = datetime(track.on.year, track.on.month, track.on.day, tzinfo=UTC)
    assert jupiter_module.red_spot_longitude_deg(on_the_day) == pytest.approx(longitude)
    later = on_the_day + timedelta(days=100)
    assert jupiter_module.red_spot_longitude_deg(later) == pytest.approx(
        longitude + 100 * drift_per_day
    )
    # With the spot on the middle of the disc it is there, darker and redder than beside it.
    jupiter = dataclasses.replace(
        jupiter_now(on_the_day), central_meridian_deg=longitude, earth_latitude_deg=0.0
    )
    latitude = math.radians(jupiter_module.RED_SPOT_LATITUDE_DEG)
    y = (1.0 - jupiter_module.FLATTENING) * math.sin(
        math.atan(math.tan(latitude) * (1 - jupiter_module.FLATTENING) ** 2)
    )
    places = np.array([0.0, 0.5])  # on the spot, and well west of it
    brightness, tint = jupiter_module.disc_light(jupiter, places, np.full(2, y))
    assert brightness[0] < 0.9 * brightness[1]
    assert tint[0, 0] / tint[0, 2] > 1.3 * tint[1, 0] / tint[1, 2]
    assert "Great Red Spot facing us" in jupiter_module.red_spot_note(jupiter)
    far = dataclasses.replace(jupiter, central_meridian_deg=longitude + 180.0)
    assert "far side" in jupiter_module.red_spot_note(far)


def test_a_moon_behind_in_front_or_in_the_shadow():
    io = MOONS[0]
    args = dict(radius=5.9, psi_deg=10.0, earth_latitude_deg=0.0, sun_au=5.2, distance_au=4.5)
    behind = _moon_now(io, 180.0, **args)
    assert behind.hidden_by == "behind Jupiter"
    crossing = _moon_now(io, 3.0, **args)
    assert crossing.crossing and not crossing.hidden_by
    # The Sun is 10 degrees from the Earth's direction: the shadow falls beside the moon.
    assert crossing.shadow is not None and crossing.shadow[0] < crossing.x
    # Opposite the Sun, the moon is in the shadow though clear of the disc as seen from here.
    eclipsed = _moon_now(io, 190.0, **args)
    assert abs(eclipsed.x) > 1.0 and eclipsed.hidden_by == "in Jupiter's shadow"


def test_jupiters_disc_keeps_its_light_with_coarse_or_fine_pixels():
    jupiter = jupiter_at(MEEUS_JDE)
    whole = 10 ** (-0.4 * jupiter.magnitude)
    for pixel, count in ((2.0, 60), (0.1, 600)):  # summed over points in a pixel, or not
        assert 2.2 * jupiter.semi_diameter_arcsec < pixel * count  # the whole disc is shown
        light = jupiter_object(jupiter, (656.3, 587.6, 486.1), pixel, count, count)
        places = (np.arange(count) - 0.5 * (count - 1)) * pixel
        x, y = jupiter.jovian_xy(*np.meshgrid(places, -places))
        on_disc = np.hypot(x, y) < 1.1
        assert light.mean(axis=2)[on_disc].sum() == pytest.approx(whole, rel=0.02)


def test_an_animations_frames_reuse_jupiters_picture(monkeypatch):
    from raycrafter.core import eyepiece_sky

    model = OpticalModel(empty=True)
    model.add_instrument("newtonian", {"eyepiece": "plossl", "eyepiece_focal_length_mm": 10.0})
    made = []
    real = eyepiece_sky.jupiter_object
    monkeypatch.setattr(eyepiece_sky, "jupiter_object", lambda *a: made.append(1) or real(*a))
    cache = eyepiece_sky.EyepieceViewCache()
    when = datetime(2026, 12, 20, 0, 5, tzinfo=UTC)
    for frame in range(3):
        compute_eyepiece_view(model.state, JUPITER, 6, 16.0, frame=frame, cache=cache, when=when)
    assert made == [1]
    compute_eyepiece_view(model.state, JUPITER, 6, 8.0, cache=cache, when=when)
    assert made == [1, 1]  # a new zoom, a new picture


def test_jupiters_light_is_its_magnitudes_and_a_moon_is_as_bright_as_its_surface():
    jupiter = jupiter_at(MEEUS_JDE)
    pixel = 0.25
    light = jupiter_object(jupiter, (656.3, 587.6, 486.1), pixel, 600, 600)
    places = (np.arange(600) - 299.5) * pixel
    x, y = jupiter.jovian_xy(*np.meshgrid(places, -places))
    on_disc = np.hypot(x, y) < 1.1  # Ganymede, the nearest moon, is 1.4 radii out
    assert light.mean(axis=2)[on_disc].sum() == pytest.approx(
        10 ** (-0.4 * jupiter.magnitude), rel=0.01
    )
    # A moon covering whole pixels: its light per area is its magnitude over its disc.
    ganymede = jupiter.moons[2]
    west, north = jupiter.sky_offset_arcsec(ganymede.x, ganymede.y)
    column, row = round(west / pixel + 299.5), round(-north / pixel + 299.5)
    radius = (
        ganymede.moon.radius_km / jupiter_module.JUPITER_RADIUS_KM * jupiter.semi_diameter_arcsec
    )
    surface = 10 ** (-0.4 * ganymede.magnitude) / (math.pi * radius**2) * pixel**2
    assert light[row, column].mean() == pytest.approx(surface, rel=0.05)


def test_the_notes_list_the_moons_from_left_to_right():
    notes = moon_notes(jupiter_at(MEEUS_JDE))
    # West is to the right: Io (x = -3.44) is left of Jupiter, the others right of it.
    assert notes[0] == "left to right: Io, Jupiter, Ganymede, Callisto, Europa"


def test_jupiter_is_a_target_shown_at_a_moment():
    assert (JUPITER, "Jupiter") in target_names()
    model = OpticalModel(empty=True)
    model.add_instrument("newtonian", {"eyepiece": "plossl", "eyepiece_focal_length_mm": 10.0})
    when = datetime(2026, 12, 19, 22, 0, tzinfo=UTC)
    result = compute_eyepiece_view(model.state, JUPITER, 6, pixels=120, when=when)
    assert not result.unavailable_reason
    assert "2026-12-19 22:00 UTC" in result.corner_lines()
    assert result.notes[0].startswith("left to right:")
    assert any(note.startswith("Great Red Spot") for note in result.notes)
    shown = result.picture.shown
    rows, columns = shown.shape[:2]
    assert shown[rows // 2, columns // 2].min() > 0.5  # Jupiter in the middle
    # Now, by default: the moment is the time of the call.
    assert abs((jupiter_now().when - datetime.now(UTC)).total_seconds()) < 5.0
    assert np.isfinite(result.picture.light).all()


def test_scripts_see_the_eyepiece_view():
    from raycrafter import Bench

    bench = Bench(empty=True)
    bench.add_instrument("newtonian", eyepiece="plossl", eyepiece_focal_length_mm=10.0)
    result = bench.eyepiece_view("double_double", pickering=None, pixels=100)
    summary = result.summary()
    assert summary["magnification"] == pytest.approx(100.0)
    assert summary["target"] == "The Double Double (ε Lyr)" and not summary["unavailable_reason"]
    assert Bench(empty=True).eyepiece_view().unavailable_reason == NO_TELESCOPE_REASON


def test_a_fetched_red_spot_track_is_read_from_imcces_answer(monkeypatch):
    from raycrafter import red_spot_fetch

    answer = {"data": [{"GRS long": 359.0}, {"GRS long": 1.4}]}  # across 0: 2.4 deg in 30 days
    asked = []

    def answering(url, timeout):
        asked.append(url)
        return io.BytesIO(json.dumps(answer).encode())

    monkeypatch.setattr(red_spot_fetch.urllib.request, "urlopen", answering)
    track = red_spot_fetch.fetch_red_spot_track(today=date(2027, 3, 1))
    assert track.longitude_deg == 359.0 and track.on == date(2027, 3, 1)
    assert track.drift_deg_per_day == pytest.approx(2.4 / 30, abs=1e-4)
    assert "-ep=2027-03-01" in asked[0] and "-from=RayCrafter" in asked[0]

    def offline(url, timeout):
        raise OSError("no network")

    monkeypatch.setattr(red_spot_fetch.urllib.request, "urlopen", offline)
    assert red_spot_fetch.fetch_red_spot_track() is None


def test_a_refused_red_spot_request_closes_the_reply(monkeypatch):
    from raycrafter import red_spot_fetch

    refusal = urllib.error.HTTPError(red_spot_fetch.JGRS_URL, 404, "Not Found", {}, io.BytesIO())

    def refuse(*args, **kwargs):
        raise refusal

    monkeypatch.setattr(red_spot_fetch.urllib.request, "urlopen", refuse)
    assert red_spot_fetch.fetch_red_spot_track() is None and refusal.closed


def test_a_fresh_track_moves_the_red_spot(monkeypatch):
    monkeypatch.setattr(jupiter_module, "_red_spot_track", jupiter_module.STORED_RED_SPOT)
    fresh = jupiter_module.RedSpotTrack(10.0, date(2027, 1, 1), 0.0, "fetched")
    jupiter_module.use_red_spot_track(fresh)
    assert jupiter_module.red_spot_longitude_deg(datetime(2027, 5, 1, tzinfo=UTC)) == 10.0
    assert "from fetched" in jupiter_module.red_spot_note(jupiter_now())
