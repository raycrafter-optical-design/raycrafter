"""Jupiter and its four large moons as they are now, for the eyepiece view (#417).

Only published formulas are used, no ephemeris files:

- **Jupiter's distance, the tilt of its equator to us and the moons** are Meeus's low-accuracy
  theory (J. Meeus, *Astronomical Algorithms*, 2nd ed. 1998, chapter 43, "Ephemeris for physical
  observations of Jupiter", first method, and chapter 44, "Positions of the satellites of
  Jupiter", first method). The moons are good to a few hundredths of Jupiter's radius, a small
  fraction of an arcsecond, which is plenty at the eyepiece; ``jupiter_now`` is checked against
  Meeus's worked example 44.a.
- **Where Jupiter's axis points on the sky** (its position angle, ``JupiterNow.axis_angle_deg``)
  needs Jupiter's right ascension and declination. These come from the Keplerian elements of
  E. M. Standish, "Keplerian elements for approximate positions of the major planets" (JPL,
  table 1, good from 1800 to 2050 to some arcminutes), and the IAU direction of Jupiter's pole.

Times are UTC; the dynamical time the formulas use is UTC plus ``TT_MINUS_UTC_S`` (its value
for the 2020s: a minute off changes nothing that can be seen).

**Positions** are in Jupiter's equatorial radii, as Meeus gives them: X along Jupiter's equator,
positive to the west, Y along its axis, positive to the north. ``sky_offset_arcsec`` turns them
into the view's x (west, right) and y (north, up).

**The disc** (``disc_light``) is a drawing, not a map of today's clouds: the belts and zones
Jupiter usually shows, at their usual latitudes, with its flattening, its limb darkening and the
tilt of its equator to us. The belts' changes from year to year are not drawn (there is no
offline source for them). The Great Red Spot is, where it is now: Jupiter turns under us as
Meeus's System II central meridian says (``JupiterNow.central_meridian_deg``), and the spot's
System II longitude is a ``RedSpotTrack``: its longitude on a date and its drift since
(``red_spot_longitude_deg``). The spot drifts unevenly (a few degrees about its average over
months), so the track is kept fresh: the window fetches one when Jupiter is first shown
(``raycrafter.red_spot_fetch``, from IMCCE's JGRS service, which follows JUPOS's measures) and
hands it to ``use_red_spot_track``; without a network the one stored here,
``STORED_RED_SPOT``, refreshed at each release (``scripts/update_red_spot.py``), is used.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, date, datetime

import numpy as np

TT_MINUS_UTC_S = 69.2  # dynamical time minus UTC in the 2020s
J2000_JD = 2451545.0
UNIX_EPOCH_JD = 2440587.5
LIGHT_DAYS_PER_AU = 0.0057755183

# Jupiter's size (IAU): its equatorial semi-diameter at 1 AU and its flattening.
SEMI_DIAMETER_AT_1_AU_ARCSEC = 98.44
FLATTENING = 0.06487
JUPITER_RADIUS_KM = 71492.0
OBLIQUITY_J2000_DEG = 23.43928

# Brightness: V(1, 0), the magnitude at 1 AU from the Sun and the Earth at zero phase, and B - V
# (Explanatory Supplement to the Astronomical Almanac, 1992, table 7.2; Jupiter, Mallama 2018).
JUPITER_V10 = -9.40
JUPITER_B_MINUS_V = 0.87


@dataclass(frozen=True)
class Moon:
    """One of the Galilean moons: its name, radius, brightness and colour."""

    name: str
    radius_km: float
    v10: float
    b_minus_v: float


MOONS = (
    Moon("Io", 1821.6, -1.68, 1.17),
    Moon("Europa", 1560.8, -1.41, 0.87),
    Moon("Ganymede", 2634.1, -2.09, 0.83),
    Moon("Callisto", 2410.3, -1.05, 0.86),
)


@dataclass(frozen=True)
class MoonNow:
    """A moon's place, seen from the Earth, in Jupiter's equatorial radii (see the module
    docstring).

    Attributes
    ----------
    moon : Moon
    x, y : float
        Its place against Jupiter's middle: x west along the equator, y north along the axis.
    in_front : bool
        True on the near side of its orbit (crossing the disc, if it is over it).
    hidden_by : str
        Why it is not seen: "behind Jupiter", "in Jupiter's shadow" (eclipsed), or "" if it is.
    shadow : tuple[float, float] | None
        Where its shadow falls on the disc (x, y as above), if it does.
    magnitude : float
    """

    moon: Moon
    x: float
    y: float
    in_front: bool
    hidden_by: str
    shadow: tuple[float, float] | None
    magnitude: float

    @property
    def crossing(self) -> bool:
        """True while it crosses the disc (in front of it)."""
        return self.in_front and self.x**2 + (self.y / (1.0 - FLATTENING)) ** 2 < 1.0


@dataclass(frozen=True)
class JupiterNow:
    """Jupiter and its moons at one moment.

    Attributes
    ----------
    when : datetime
        The moment (UTC).
    distance_au : float
        From the Earth.
    sun_distance_au : float
    semi_diameter_arcsec : float
        Its equatorial radius on the sky.
    earth_latitude_deg : float
        The Earth's latitude seen from Jupiter (Meeus's DE): the tilt of its equator to us.
    axis_angle_deg : float
        The position angle of its north pole on the sky, from north towards east.
    central_meridian_deg : float
        The System II longitude of the middle of the disc, as we see it (Meeus's omega 2).
    magnitude : float
    moons : tuple[MoonNow, ...]
    """

    when: datetime
    distance_au: float
    sun_distance_au: float
    semi_diameter_arcsec: float
    earth_latitude_deg: float
    axis_angle_deg: float
    central_meridian_deg: float
    magnitude: float
    moons: tuple[MoonNow, ...]

    def sky_offset_arcsec(self, x: np.ndarray | float, y: np.ndarray | float):
        """A place in Jupiter's radii (x west along its equator, y north along its axis) as
        the view's (x west, y north) in arcsec from Jupiter's middle."""
        angle = math.radians(self.axis_angle_deg)
        # The axis is at position angle P (from north towards east, east to the left): the
        # equator's west and the axis's north turned anticlockwise by P on the screen.
        scale = self.semi_diameter_arcsec
        west = scale * (np.multiply(x, math.cos(angle)) - np.multiply(y, math.sin(angle)))
        north = scale * (np.multiply(x, math.sin(angle)) + np.multiply(y, math.cos(angle)))
        return west, north

    def jovian_xy(self, west_arcsec: np.ndarray, north_arcsec: np.ndarray):
        """The inverse of ``sky_offset_arcsec``: view offsets to Jupiter's radii."""
        angle = math.radians(self.axis_angle_deg)
        scale = self.semi_diameter_arcsec
        x = (west_arcsec * math.cos(angle) + north_arcsec * math.sin(angle)) / scale
        y = (-west_arcsec * math.sin(angle) + north_arcsec * math.cos(angle)) / scale
        return x, y


def julian_day(when: datetime) -> float:
    """The Julian day of a moment (UTC, or naive meaning UTC)."""
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return UNIX_EPOCH_JD + when.timestamp() / 86400.0


def jupiter_now(when: datetime | None = None) -> JupiterNow:
    """Jupiter and its moons at ``when`` (UTC; None: now). See the module docstring."""
    when = datetime.now(UTC) if when is None else when
    jde = julian_day(when) + TT_MINUS_UTC_S / 86400.0
    return jupiter_at(jde, when)


def jupiter_at(jde: float, when: datetime | None = None) -> JupiterNow:
    """Jupiter and its moons at the Julian ephemeris day ``jde`` (Meeus chapters 43 and 44,
    first methods)."""
    d = jde - J2000_JD
    sin, cos, rad = math.sin, math.cos, math.radians
    v = 172.74 + 0.00111588 * d
    m = 357.529 + 0.9856003 * d
    n = 20.020 + 0.0830853 * d + 0.329 * sin(rad(v))
    j = 66.115 + 0.9025179 * d - 0.329 * sin(rad(v))
    a = 1.915 * sin(rad(m)) + 0.020 * sin(rad(2 * m))
    b = 5.555 * sin(rad(n)) + 0.168 * sin(rad(2 * n))
    k = j + a - b
    earth_sun_au = 1.00014 - 0.01671 * cos(rad(m)) - 0.00014 * cos(rad(2 * m))
    sun_au = 5.20872 - 0.25208 * cos(rad(n)) - 0.00611 * cos(rad(2 * n))
    distance_au = math.sqrt(sun_au**2 + earth_sun_au**2 - 2.0 * sun_au * earth_sun_au * cos(rad(k)))
    psi = math.degrees(math.asin(earth_sun_au / distance_au * sin(rad(k))))  # phase angle
    longitude = 34.35 + 0.083091 * d + 0.329 * sin(rad(v)) + b
    sun_latitude = 3.12 * sin(rad(longitude + 42.8))  # DS
    earth_latitude = (
        sun_latitude
        - 2.22 * sin(rad(psi)) * cos(rad(longitude + 22.0))
        - 1.30 * (sun_au - distance_au) / distance_au * sin(rad(longitude - 100.5))
    )  # DE

    # Chapter 44: the moons' angles from inferior conjunction, seen from the Earth.
    t = d - distance_au / 173.0  # light time
    u = [
        163.8069 + 203.4058646 * t + psi - b,
        358.4140 + 101.2916335 * t + psi - b,
        5.7176 + 50.2345180 * t + psi - b,
        224.8092 + 21.4879800 * t + psi - b,
    ]
    g = 331.18 + 50.310482 * t
    h = 87.45 + 21.569231 * t
    corrected = [
        u[0] + 0.473 * sin(rad(2 * (u[0] - u[1]))),
        u[1] + 1.065 * sin(rad(2 * (u[1] - u[2]))),
        u[2] + 0.165 * sin(rad(g)),
        u[3] + 0.843 * sin(rad(h)),
    ]
    radii = [
        5.9057 - 0.0244 * cos(rad(2 * (u[0] - u[1]))),
        9.3966 - 0.0882 * cos(rad(2 * (u[1] - u[2]))),
        14.9883 - 0.0216 * cos(rad(g)),
        26.3627 - 0.1939 * cos(rad(h)),
    ]
    # Chapter 43: the System II longitude of the disc's middle, for the light time and the
    # phase (the lit disc's middle is turned from ours by about 57.3 sin^2(psi / 2) degrees).
    phase_turn = -math.copysign(57.3 * sin(rad(psi / 2.0)) ** 2, psi)
    central_meridian = (187.23 + 870.1869088 * t + psi - b + phase_turn) % 360.0
    moons = tuple(
        _moon_now(moon, angle, radius, psi, earth_latitude, sun_au, distance_au)
        for moon, angle, radius in zip(MOONS, corrected, radii, strict=True)
    )
    return JupiterNow(
        when=when or datetime.fromtimestamp((jde - UNIX_EPOCH_JD) * 86400.0, UTC),
        distance_au=distance_au,
        sun_distance_au=sun_au,
        semi_diameter_arcsec=SEMI_DIAMETER_AT_1_AU_ARCSEC / distance_au,
        earth_latitude_deg=earth_latitude,
        axis_angle_deg=axis_position_angle_deg(jde),
        central_meridian_deg=central_meridian,
        magnitude=JUPITER_V10 + 5.0 * math.log10(sun_au * distance_au) + 0.005 * abs(psi),
        moons=moons,
    )


def _moon_now(
    moon: Moon,
    angle_deg: float,
    radius: float,
    psi_deg: float,
    earth_latitude_deg: float,
    sun_au: float,
    distance_au: float,
) -> MoonNow:
    """A moon's place (Meeus 44: X = r sin u, Y = -r cos u sin DE), whether it is hidden, and
    its shadow. The shadow is worked out in Jupiter's equatorial plane, with the Sun at the
    phase angle psi from the Earth's direction; the latitudes involved (a few degrees) move it
    by a few hundredths of a radius at most."""
    u = math.radians(angle_deg)
    tilt = math.sin(math.radians(earth_latitude_deg))
    x = radius * math.sin(u)
    y = -radius * math.cos(u) * tilt
    towards_earth = radius * math.cos(u)
    polar = 1.0 - FLATTENING
    behind_disc = towards_earth < 0.0 and x**2 + (y / polar) ** 2 < 1.0

    # From the Sun: its direction, in (west, towards the Earth), is turned by psi.
    psi = math.radians(psi_deg)
    sun = np.array([math.sin(psi), math.cos(psi)])
    place = np.array([x, towards_earth])
    along_sun = float(place @ sun)
    off_line = float(np.linalg.norm(place - along_sun * sun))
    in_shadow = along_sun < 0.0 and off_line < 1.0
    shadow = None
    if along_sun > 0.0 and off_line < 1.0:  # its shadow falls on Jupiter
        # The first point of the unit circle on the line from the moon away from the Sun.
        depth = along_sun - math.sqrt(along_sun**2 - (place @ place - 1.0))
        on_jupiter = place - depth * sun
        if on_jupiter[1] > 0.0:  # on the side we see
            shadow = (float(on_jupiter[0]), float(-on_jupiter[1] * tilt))
    return MoonNow(
        moon=moon,
        x=x,
        y=y,
        in_front=towards_earth > 0.0,
        hidden_by="behind Jupiter" if behind_disc else "in Jupiter's shadow" if in_shadow else "",
        shadow=shadow,
        magnitude=moon.v10 + 5.0 * math.log10(sun_au * distance_au),
    )


# Standish's table 1 (1800 to 2050): a (AU), e, I, L, long. of perihelion, long. of node (deg),
# each a value at J2000 and a rate per Julian century.
_STANDISH = {
    "earth": (
        (1.00000261, 0.00000562),
        (0.01671123, -0.00004392),
        (-0.00001531, -0.01294668),
        (100.46457166, 35999.37244981),
        (102.93768193, 0.32327364),
        (0.0, 0.0),
    ),
    "jupiter": (
        (5.20288700, -0.00011607),
        (0.04838624, -0.00013253),
        (1.30439695, -0.00183714),
        (34.39644051, 3034.74612775),
        (14.72847983, 0.21252668),
        (100.47390909, 0.20469106),
    ),
}


def _heliocentric_equatorial(planet: str, jde: float) -> np.ndarray:
    """A planet's place from the Sun (AU), in J2000 equatorial axes (Standish)."""
    centuries = (jde - J2000_JD) / 36525.0
    a, e, inclination, mean_longitude, perihelion, node = (
        value + rate * centuries for value, rate in _STANDISH[planet]
    )
    argument = math.radians(perihelion - node)
    anomaly = math.radians((mean_longitude - perihelion + 180.0) % 360.0 - 180.0)
    eccentric = anomaly
    for _ in range(30):  # Kepler's equation
        eccentric -= (eccentric - e * math.sin(eccentric) - anomaly) / (
            1.0 - e * math.cos(eccentric)
        )
    along = a * (math.cos(eccentric) - e)
    across = a * math.sqrt(1.0 - e * e) * math.sin(eccentric)
    cos_w, sin_w = math.cos(argument), math.sin(argument)
    cos_n, sin_n = math.cos(math.radians(node)), math.sin(math.radians(node))
    cos_i, sin_i = math.cos(math.radians(inclination)), math.sin(math.radians(inclination))
    ecliptic = np.array(
        [
            (cos_w * cos_n - sin_w * sin_n * cos_i) * along
            + (-sin_w * cos_n - cos_w * sin_n * cos_i) * across,
            (cos_w * sin_n + sin_w * cos_n * cos_i) * along
            + (-sin_w * sin_n + cos_w * cos_n * cos_i) * across,
            sin_w * sin_i * along + cos_w * sin_i * across,
        ]
    )
    obliquity = math.radians(OBLIQUITY_J2000_DEG)
    return np.array(
        [
            ecliptic[0],
            math.cos(obliquity) * ecliptic[1] - math.sin(obliquity) * ecliptic[2],
            math.sin(obliquity) * ecliptic[1] + math.cos(obliquity) * ecliptic[2],
        ]
    )


def axis_position_angle_deg(jde: float) -> float:
    """The position angle of Jupiter's north pole on the sky (from north towards east), from
    Jupiter's place seen from the Earth (Standish, with the light time) and the IAU pole."""
    earth = _heliocentric_equatorial("earth", jde)
    seen = _heliocentric_equatorial("jupiter", jde) - earth
    light_days = LIGHT_DAYS_PER_AU * float(np.linalg.norm(seen))
    seen = _heliocentric_equatorial("jupiter", jde - light_days) - earth
    right_ascension = math.atan2(seen[1], seen[0])
    declination = math.atan2(seen[2], math.hypot(seen[0], seen[1]))
    centuries = (jde - J2000_JD) / 36525.0
    pole_ra = math.radians(268.056595 - 0.006499 * centuries)
    pole_dec = math.radians(64.495303 + 0.002413 * centuries)
    return math.degrees(
        math.atan2(
            math.cos(pole_dec) * math.sin(pole_ra - right_ascension),
            math.sin(pole_dec) * math.cos(declination)
            - math.cos(pole_dec) * math.sin(declination) * math.cos(pole_ra - right_ascension),
        )
    )


# ------------------------------------------------------------------ the disc

LIMB_EXPONENT = 0.8  # brightness as (cos of the angle from the disc's middle) to this power
# Belts (dark) at their usual planetographic latitudes: middle (deg), half width (deg), darkness.
BELTS = (
    (0.0, 2.0, 0.10),  # the equatorial band
    (12.5, 5.5, 0.50),  # north equatorial belt
    (-14.0, 6.0, 0.45),  # south equatorial belt
    (24.5, 2.5, 0.28),  # north temperate belt
    (-29.0, 2.5, 0.25),  # south temperate belt
    (34.0, 2.0, 0.14),
    (-37.0, 2.0, 0.12),
)
POLAR_FROM_DEG = 42.0  # beyond this latitude the polar regions darken ...
POLAR_DARKNESS = 0.40  # ... to this at the poles
BELT_TINT = np.array([1.15, 0.97, 0.78])  # a belt's colour against the zones' (red, green, blue)
POLAR_TINT = np.array([0.96, 1.0, 1.04])


@dataclass(frozen=True)
class RedSpotTrack:
    """The Great Red Spot's System II longitude on a date, its drift since (degrees per day,
    to larger longitudes), and where they come from (for the note line)."""

    longitude_deg: float
    on: date
    drift_deg_per_day: float
    source: str


# From IMCCE's JGRS service (JUPOS's measures) on that date; ``scripts/update_red_spot.py``
# rewrites this line at each release.
STORED_RED_SPOT = RedSpotTrack(105.25, date(2026, 12, 23), 0.0531, "IMCCE JGRS, 2026-12-23")
_red_spot_track = STORED_RED_SPOT  # the one in use: the stored one until a fresh one comes


def use_red_spot_track(track: RedSpotTrack) -> None:
    """Draw the Red Spot from ``track`` from now on (a fresh one, fetched)."""
    global _red_spot_track
    _red_spot_track = track


def red_spot_track() -> RedSpotTrack:
    """The track the Red Spot is drawn from (``use_red_spot_track``)."""
    return _red_spot_track


RED_SPOT_LATITUDE_DEG = -22.5  # planetographic
RED_SPOT_HALF_LENGTH_DEG = 6.5  # of longitude
RED_SPOT_HALF_WIDTH_DEG = 4.5  # of latitude
RED_SPOT_DARKNESS = 0.3
RED_SPOT_TINT = np.array([1.3, 0.9, 0.7])


def red_spot_longitude_deg(when: datetime) -> float:
    """The Great Red Spot's System II longitude at ``when``: the track's longitude moved on by
    its drift (``red_spot_track``)."""
    track = red_spot_track()
    tracked = datetime(track.on.year, track.on.month, track.on.day, tzinfo=UTC)
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    days = (when - tracked).total_seconds() / 86400.0
    return (track.longitude_deg + track.drift_deg_per_day * days) % 360.0


def red_spot_note(jupiter: JupiterNow) -> str:
    """Where the Great Red Spot is, for the note line: on the side facing us or not."""
    longitude = red_spot_longitude_deg(jupiter.when)
    from_middle = (longitude - jupiter.central_meridian_deg + 180.0) % 360.0 - 180.0
    side = "facing us" if abs(from_middle) < 90.0 else "on the far side"
    return f"Great Red Spot {side} (System II {longitude:.0f}°, from {red_spot_track().source})"


def disc_light(jupiter: JupiterNow, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The brightness of the disc (1 at its middle, 0 off it) and its tint (red, green, blue
    factors) at places ``x`` (west) and ``y`` (north) in Jupiter's radii (see the module
    docstring)."""
    polar = 1.0 - FLATTENING
    squashed_y = y / polar
    on_disc = x**2 + squashed_y**2 < 1.0
    toward_us = np.sqrt(np.clip(1.0 - x**2 - squashed_y**2, 0.0, 1.0))
    # Latitude: the point on the (unit) sphere turned by the Earth's latitude DE.
    tilt = math.radians(jupiter.earth_latitude_deg)
    sin_latitude = np.clip(squashed_y * math.cos(tilt) + toward_us * math.sin(tilt), -1.0, 1.0)
    centric_deg = np.degrees(np.arcsin(sin_latitude))
    # Longitude from the disc's middle: the point turned back into Jupiter's equatorial frame.
    # West of the middle (x > 0) has crossed it already, so its System II longitude is less.
    toward_us_equatorial = -squashed_y * math.sin(tilt) + toward_us * math.cos(tilt)
    longitude_deg = jupiter.central_meridian_deg - np.degrees(np.arctan2(x, toward_us_equatorial))
    # Planetographic latitude (the belts' are), from the planetocentric.
    latitude_deg = np.degrees(np.arctan(np.tan(np.radians(centric_deg)) / polar**2))
    darkness = np.zeros_like(x)
    tint = np.ones((*x.shape, 3))
    for middle, half_width, depth in BELTS:
        share = depth * np.exp(-(((latitude_deg - middle) / half_width) ** 4))
        darkness = darkness + share
        # A belt's tint, in full where it is darkest (BELT_TINT is for a darkness of 0.4).
        tint = tint * (1.0 + share[..., None] / 0.4 * (BELT_TINT - 1.0))
    beyond = np.clip((np.abs(latitude_deg) - POLAR_FROM_DEG) / (90.0 - POLAR_FROM_DEG), 0.0, 1.0)
    darkness = darkness + POLAR_DARKNESS * np.sqrt(beyond)
    tint = tint * (1.0 + beyond[..., None] * (POLAR_TINT - 1.0))
    spot_longitude = red_spot_longitude_deg(jupiter.when)
    along = ((longitude_deg - spot_longitude + 180.0) % 360.0 - 180.0) / RED_SPOT_HALF_LENGTH_DEG
    across = (latitude_deg - RED_SPOT_LATITUDE_DEG) / RED_SPOT_HALF_WIDTH_DEG
    spot = np.exp(-((along**2 + across**2) ** 2))  # an oval with a soft edge
    darkness = darkness + RED_SPOT_DARKNESS * spot
    tint = tint * (1.0 + spot[..., None] * (RED_SPOT_TINT - 1.0))
    brightness = np.where(
        on_disc, (1.0 - np.clip(darkness, 0.0, 0.8)) * toward_us**LIMB_EXPONENT, 0.0
    )
    return brightness, tint
