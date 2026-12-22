"""Famous double stars for the eyepiece view (#417), from easy to below an arcsecond.

**Sources.** Separations, position angles and V magnitudes are the Washington Double Star
Catalog's (WDS, USNO, the summary of 2026-12-09: the year of the last measure, the angle to a
degree, the separation to 0.1"). For pairs that move noticeably, the place is the one the Sixth
Catalog of Orbits of Visual Binary Stars predicts for 2026.9 (``Component.source`` names the
orbit), interpolated between its 2026.0 and 2027.0 rows. B - V is from the catalogues where
one gives it for the star alone (cited in ``source``); where only the pair's combined value or
none is known, it is the usual value for the star's spectral type, and ``source`` says so.
Colours are for the picture: a tenth of a magnitude in B - V does not show.

**Positions.** Each component is placed from another (``relative_to``, the first star when
None) by the position angle (degrees from north through east) and separation (arcsec), as the
catalogues give them. ``sky_stars`` puts them in the view, north up and east left, centred on
the stars named by ``DoubleStar.centre_on``.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from raycrafter.core.sky_picture import SkyStar


@dataclass(frozen=True)
class Component:
    """One star of a double (or multiple) star.

    Attributes
    ----------
    name : str
        E.g. "A", "B", "Alcor".
    magnitude : float
        V.
    b_minus_v : float
        Colour index.
    position_angle_deg : float
        From ``relative_to`` (degrees from north through east); 0 for the first star.
    separation_arcsec : float
        From ``relative_to``; 0 for the first star.
    relative_to : int or None
        The index of the star it is placed from; None: the first.
    source : str
        Where its place and colour come from, where that is not the WDS's last measure.
    """

    name: str
    magnitude: float
    b_minus_v: float
    position_angle_deg: float = 0.0
    separation_arcsec: float = 0.0
    relative_to: int | None = None
    source: str = ""


@dataclass(frozen=True)
class DoubleStar:
    """A double star as the view shows it.

    Attributes
    ----------
    key : str
        Its name for scripts, e.g. "albireo".
    name : str
        For the window, e.g. "Albireo (β Cyg)".
    designation : str
        Its WDS number and discoverer code.
    components : tuple of Component
        The first is the brightest, the one the others are placed from.
    centre_on : tuple of int
        The stars the view is centred on (their midpoint).
    """

    key: str
    name: str
    designation: str
    components: tuple[Component, ...]
    centre_on: tuple[int, ...] = (0, 1)

    def offsets_arcsec(self) -> list[tuple[float, float]]:
        """Each star's place from the first: (west, north) in arcsec."""
        places: list[tuple[float, float]] = []
        for component in self.components:
            base = places[component.relative_to or 0] if places else (0.0, 0.0)
            angle = math.radians(component.position_angle_deg)
            places.append(
                (
                    base[0] - component.separation_arcsec * math.sin(angle),  # east is -x
                    base[1] + component.separation_arcsec * math.cos(angle),
                )
            )
        return places

    def separation_lines(self) -> list[str]:
        """Each pair's separation, as the catalogue gives it, e.g. "A–B 34.3″"."""
        lines = []
        for component in self.components[1:]:
            base = self.components[component.relative_to or 0]
            separation = component.separation_arcsec
            digits = 2 if separation < 10.0 else 1 if separation < 100.0 else 0
            lines.append(f"{base.name}–{component.name} {separation:.{digits}f}″")
        return lines

    def sky_stars(self) -> list[SkyStar]:
        """The stars, placed in the view (x west, y north, from its middle)."""
        places = self.offsets_arcsec()
        centre_x = sum(places[index][0] for index in self.centre_on) / len(self.centre_on)
        centre_y = sum(places[index][1] for index in self.centre_on) / len(self.centre_on)
        return [
            SkyStar(
                name=component.name,
                x_arcsec=x - centre_x,
                y_arcsec=y - centre_y,
                magnitude=component.magnitude,
                b_minus_v=component.b_minus_v,
            )
            for component, (x, y) in zip(self.components, places)
        ]

    @property
    def closest_arcsec(self) -> float:
        """The smallest separation between the stars it is centred on (the pair to resolve)."""
        places = self.offsets_arcsec()
        chosen = [places[index] for index in self.centre_on]
        return min(
            math.hypot(first[0] - second[0], first[1] - second[1])
            for number, first in enumerate(chosen)
            for second in chosen[number + 1 :]
        )


FROM_TYPE = "B - V from spectral type"

DOUBLE_STARS = (
    DoubleStar(
        "albireo",
        "Albireo (β Cyg)",
        "WDS 19307+2758 STFA 43AB",
        (
            Component("A", 3.19, 1.13, source="B - V Ducati 2002"),
            Component("B", 4.68, -0.10, 54.0, 34.3, source="B - V Ducati 2002"),
        ),
    ),
    DoubleStar(
        "mizar",
        "Mizar and Alcor (ζ UMa)",
        "WDS 13239+5456 STF 1744AB, AC",
        (
            Component("A", 2.23, 0.02),
            Component("B", 3.88, 0.13, 153.0, 14.4),
            Component("Alcor", 4.01, 0.16, 73.0, 715.5, source=f"last measure 2020; {FROM_TYPE}"),
        ),
    ),
    DoubleStar(
        "almach",
        "Almach (γ And)",
        "WDS 02039+4220 STF 205A,BC",
        (
            Component("A", 2.31, 1.37, source="B - V BSC"),
            Component("BC", 5.02, 0.03, 61.0, 8.3, source="B - V BSC, BC combined"),
        ),
    ),
    DoubleStar(
        "eta_cas",
        "η Cas",
        "WDS 00491+5749 STF 60AB",
        (
            Component("A", 3.52, 0.58, source="B - V Johnson 1966"),
            Component("B", 7.36, 1.39, 329.3, 13.58, source="orbit Sca2015c (2026.9)"),
        ),
    ),
    DoubleStar(
        "iota_cas",
        "ι Cas (triple)",
        "WDS 02291+6724 STF 262AB, AC",
        (
            Component("A", 4.63, 0.12, source=FROM_TYPE),
            Component("B", 6.92, 0.44, 230.0, 2.9, source=FROM_TYPE),
            Component("C", 9.05, 0.72, 117.0, 6.9, source="B - V Mermilliod 1986"),
        ),
    ),
    DoubleStar(
        "mesarthim",
        "Mesarthim (γ Ari)",
        "WDS 01535+1918 STF 180AB",
        (
            Component("A", 4.52, -0.03),
            Component("B", 4.58, -0.14, 359.0, 7.2),
        ),
    ),
    DoubleStar(
        "castor",
        "Castor (α Gem)",
        "WDS 07346+3153 STF 1110AB, AC",
        (
            Component("A", 1.93, 0.03, source="B - V Barrado y Navascués 1998"),
            Component("B", 2.97, 0.04, 48.9, 5.77, source="orbit CIA2022d (2026.9)"),
            Component("C (YY Gem)", 9.83, 1.49, 164.0, 69.6, source="last measure 2023"),
        ),
    ),
    DoubleStar(
        "izar",
        "Izar (ε Boo)",
        "WDS 14450+2704 STF 1877AB",
        (
            Component("A", 2.58, 0.97, source="B - V of the pair (Johnson 1966)"),
            Component("B", 4.81, 0.05, 345.0, 2.9, source=FROM_TYPE),
        ),
    ),
    DoubleStar(
        "delta_cyg",
        "δ Cyg",
        "WDS 19450+4508 STF 2579AB",
        (
            Component("A", 2.89, -0.07, source=FROM_TYPE),
            Component("B", 6.27, 0.33, 211.8, 2.83, source=f"orbit Izm2019 (2026.9); {FROM_TYPE}"),
        ),
    ),
    DoubleStar(
        "double_double",
        "The Double Double (ε Lyr)",
        "WDS 18443+3940 STF 2382AB, STF 2383CD, STFA 37",
        (
            Component("ε1 A", 5.15, 0.16, source="B - V of ε1 (Mermilliod 1986)"),
            Component("ε1 B", 6.10, 0.16, 342.0, 2.1, source="B - V of ε1 (Mermilliod 1986)"),
            Component("ε2 C", 5.25, 0.18, 172.0, 209.4, source="last measure 2021; B - V of ε2"),
            Component("ε2 D", 5.38, 0.18, 74.0, 2.4, relative_to=2, source="B - V of ε2"),
        ),
    ),
    DoubleStar(
        "zeta_her",
        "ζ Her",
        "WDS 16413+3136 STF 2084",
        (
            Component("A", 2.95, 0.60, source=FROM_TYPE),
            Component("B", 5.40, 0.75, 72.7, 1.544, source=f"orbit Izm2019 (2026.9); {FROM_TYPE}"),
        ),
    ),
    DoubleStar(
        "52_ori",
        "52 Ori",
        "WDS 05079+0830 STT 98",
        (
            Component("A", 5.76, 0.30, source=FROM_TYPE),
            Component("B", 6.67, 0.30, 273.0, 1.030, source=f"orbit Izm2019 (2026.9); {FROM_TYPE}"),
        ),
    ),
    DoubleStar(
        "lambda_cyg",
        "λ Cyg",
        "WDS 20474+3629 STT 413AB",
        (
            Component("A", 4.73, -0.15, source=FROM_TYPE),
            Component(
                "B", 6.26, -0.12, 357.8, 0.918, source=f"orbit Izm2019 (2026.9); {FROM_TYPE}"
            ),
        ),
    ),
    DoubleStar(
        "eta_crb",
        "η CrB",
        "WDS 15232+3017 STF 1937AB",
        (
            Component("A", 5.64, 0.53, source=FROM_TYPE),
            Component("B", 5.95, 0.58, 9.0, 0.844, source=f"orbit Mut2010b (2026.9); {FROM_TYPE}"),
        ),
    ),
)


def double_star(key: str) -> DoubleStar:
    """The double star of this key (see ``DOUBLE_STARS``).

    Raises
    ------
    ValueError
        If there is none.
    """
    for target in DOUBLE_STARS:
        if target.key == key:
            return target
    known = ", ".join(target.key for target in DOUBLE_STARS)
    raise ValueError(f"No double star {key!r}; the choices are {known}")
