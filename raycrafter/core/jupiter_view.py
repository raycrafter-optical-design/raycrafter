"""Jupiter and its moons as light in the eyepiece view's pixels (#417).

``jupiter_object`` lays out what ``core.jupiter`` says is there now, centred on Jupiter, before
the telescope and the seeing blur it (``sky_picture.render_object``): the disc
(``jupiter.disc_light``, its light summed over ``SUPER_SAMPLES`` squared points in each pixel
unless the pixels are fine),
the moons' shadows on it, and the moons as small uniform discs, those crossing the disc hiding
it behind them. Each body's light is its magnitude's (``sky_picture.SkyStar.light``: 1 for
magnitude 0), coloured by its B - V, so the moons are as bright beside Jupiter as they are.

The picture's pixels are coarser than the eye's: at 100 times the eye resolves about 0.6
arcsec, and the picture, a few hundred pixels across the field, 2 to 4 arcsec. Summed over such
a pixel, a moon (1 to 1.7 arcsec across) would be a faint grey speck, where the eye sees a small
bright disc. So a moon smaller than a pixel fills its pixel at its own surface brightness
(``jupiter_object``): its light is overstated, but it is seen as bright as it looks.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from raycrafter.core.jupiter import (
    JUPITER_B_MINUS_V,
    JUPITER_RADIUS_KM,
    JupiterNow,
    disc_light,
    red_spot_note,
)
from raycrafter.core.sky_picture import colour_weights

SUPER_SAMPLES = 3  # across each pixel of the disc, unless it is fine
FINE_PIXELS = 50  # a pixel is fine if this many fit across the disc's radius
TOTAL_POINTS_ACROSS_RADIUS = 200  # in summing the whole disc's light (_disc_total)
MOON_SAMPLES_ACROSS = 10  # points across a moon's disc at least
JUPITER_STRETCH = 1.5  # the arcsinh stretch of the picture: gentle, so the belts keep contrast
AUTO_MARGIN = 1.15  # an automatic view reaches this far beyond the farthest moon
AUTO_LEAST_RADII = 6.0  # and is at least this many of Jupiter's radii across


def jupiter_object(
    jupiter: JupiterNow,
    wavelengths_nm: Sequence[float],
    pixel_arcsec: float,
    columns: int,
    rows: int,
) -> np.ndarray:
    """The light of Jupiter and its moons in each pixel (rows x columns x colour), Jupiter in
    the middle, north up and east left (see the module docstring)."""
    across = (np.arange(columns) - 0.5 * (columns - 1)) * pixel_arcsec  # west
    down = -(np.arange(rows) - 0.5 * (rows - 1)) * pixel_arcsec  # north; rows go down
    light = np.zeros((rows, columns, len(wavelengths_nm)))
    _add_disc(light, jupiter, wavelengths_nm, pixel_arcsec, across, down)
    moon_radius = {
        moon.moon.name: moon.moon.radius_km / JUPITER_RADIUS_KM * jupiter.semi_diameter_arcsec
        for moon in jupiter.moons
    }
    for moon in jupiter.moons:  # shadows first: a moon may cross its own shadow
        if moon.shadow is not None:
            west, north = jupiter.sky_offset_arcsec(*moon.shadow)
            covered = _coverage(
                across, down, west, north, moon_radius[moon.moon.name], pixel_arcsec
            )
            if covered is not None:
                rows_in, columns_in, share = covered
                light[np.ix_(rows_in, columns_in)] *= 1.0 - share[..., None]
    for moon in jupiter.moons:
        if moon.hidden_by:
            continue
        west, north = jupiter.sky_offset_arcsec(moon.x, moon.y)
        covered = _coverage(across, down, west, north, moon_radius[moon.moon.name], pixel_arcsec)
        if covered is None:
            continue
        rows_in, columns_in, share = covered
        patch = light[np.ix_(rows_in, columns_in)]
        if moon.in_front:
            patch *= 1.0 - share[..., None]
        # A pixel the moon covers whole has its light per area; a moon smaller than a pixel
        # fills its pixel at that brightness (see the module docstring).
        radius = moon_radius[moon.moon.name]
        full_pixel = 10.0 ** (-0.4 * moon.magnitude) * pixel_arcsec**2 / (math.pi * radius**2)
        weights = colour_weights(moon.moon.b_minus_v, wavelengths_nm)
        patch += (full_pixel * share / share.max())[..., None] * weights / weights.mean()
        light[np.ix_(rows_in, columns_in)] = patch
    return light


def _add_disc(
    light: np.ndarray,
    jupiter: JupiterNow,
    wavelengths_nm: Sequence[float],
    pixel_arcsec: float,
    across: np.ndarray,
    down: np.ndarray,
) -> None:
    """Jupiter's disc, its light summed over points in each pixel, scaled to its magnitude."""
    reach = 1.01 * jupiter.semi_diameter_arcsec + pixel_arcsec
    columns_in = np.flatnonzero(np.abs(across) <= reach)
    rows_in = np.flatnonzero(np.abs(down) <= reach)
    if columns_in.size == 0 or rows_in.size == 0:
        return
    # Pixels much smaller than the disc (zoomed in) need no points within them: their light
    # changes little across them, and summing over points costs most of a zoomed-in view.
    samples = SUPER_SAMPLES if pixel_arcsec > jupiter.semi_diameter_arcsec / FINE_PIXELS else 1
    offsets = ((np.arange(samples) + 0.5) / samples - 0.5) * pixel_arcsec
    west = (across[columns_in][:, None] + offsets).ravel()
    north = (down[rows_in][:, None] - offsets).ravel()
    x, y = jupiter.jovian_xy(*np.meshgrid(west, north))
    brightness, tint = disc_light(jupiter, x, y)
    weights = colour_weights(JUPITER_B_MINUS_V, wavelengths_nm)
    sampled = brightness[..., None] * tint * (weights / weights.mean())
    channels = len(wavelengths_nm)
    patch = sampled.reshape(rows_in.size, samples, columns_in.size, samples, channels)
    patch = patch.mean(axis=(1, 3))
    total = 10.0 ** (-0.4 * jupiter.magnitude)
    # The whole disc's light, which may reach beyond the picture.
    whole = _disc_total(jupiter, pixel_arcsec)
    light[np.ix_(rows_in, columns_in)] = patch * total / whole


def _disc_total(jupiter: JupiterNow, pixel_arcsec: float) -> float:
    """The sum over pixels of ``disc_light``'s brightness for the whole disc (as ``_add_disc``
    sums it), so that the disc's light is its magnitude's even if the picture shows a part."""
    radius = jupiter.semi_diameter_arcsec
    step = radius / TOTAL_POINTS_ACROSS_RADIUS  # whatever the pixels: the same work at any zoom
    points = np.arange(-radius, radius + step, step)
    x, y = jupiter.jovian_xy(*np.meshgrid(points, points))
    brightness, _ = disc_light(jupiter, x, y)
    return float(brightness.sum() * (step / pixel_arcsec) ** 2)


def _coverage(
    across: np.ndarray,
    down: np.ndarray,
    west: float,
    north: float,
    radius_arcsec: float,
    pixel_arcsec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The share of each pixel near a small disc that it covers: the rows and columns, and the
    shares; None if it is beyond the picture."""
    reach = radius_arcsec + pixel_arcsec
    columns_in = np.flatnonzero(np.abs(across - west) <= reach)
    rows_in = np.flatnonzero(np.abs(down - north) <= reach)
    if columns_in.size == 0 or rows_in.size == 0:
        return None
    samples = int(
        np.clip(math.ceil(MOON_SAMPLES_ACROSS * pixel_arcsec / (2 * radius_arcsec)), 2, 64)
    )
    offsets = ((np.arange(samples) + 0.5) / samples - 0.5) * pixel_arcsec
    sample_west = (across[columns_in][:, None] + offsets).ravel() - west
    sample_north = (down[rows_in][:, None] - offsets).ravel() - north
    inside = np.hypot(*np.meshgrid(sample_west, sample_north)) <= radius_arcsec
    share = inside.reshape(rows_in.size, samples, columns_in.size, samples).mean(axis=(1, 3))
    if share.sum() == 0.0:
        return None
    return rows_in, columns_in, share


def view_extent_arcsec(jupiter: JupiterNow) -> float:
    """How far from Jupiter's middle the automatic view must reach: to the farthest moon."""
    farthest = max(math.hypot(*jupiter.sky_offset_arcsec(moon.x, moon.y)) for moon in jupiter.moons)
    return AUTO_MARGIN * max(farthest, 0.5 * AUTO_LEAST_RADII * jupiter.semi_diameter_arcsec)


def moon_notes(jupiter: JupiterNow) -> list[str]:
    """What the picture shows of the moons, for its note line: their order from left (east)
    to right (west), and which are hidden, crossing the disc, or casting a shadow on it."""
    seen: list[tuple[float, str]] = [(0.0, "Jupiter")]
    events = []
    for moon in jupiter.moons:
        name = moon.moon.name
        if moon.hidden_by:
            events.append(f"{name} {moon.hidden_by}")
        else:
            west, _ = jupiter.sky_offset_arcsec(moon.x, moon.y)
            seen.append((float(west), name))
            if moon.crossing:
                events.append(f"{name} crossing Jupiter")
        if moon.shadow is not None:
            events.append(f"{name}'s shadow on Jupiter")
    order = ", ".join(name for _, name in sorted(seen))
    return [f"left to right: {order}", *events, red_spot_note(jupiter)]
