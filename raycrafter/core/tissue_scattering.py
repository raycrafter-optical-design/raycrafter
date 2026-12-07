"""Monte Carlo photon transport in a scattering tissue phantom (Zinter & Levene 2011 style).

Stage A of the tissue-phantom plan: photons start in an emitter inside a box of scattering
tissue, random-walk with Henyey-Greenstein scattering, and those that leave through the **top**
surface are returned with their position, their direction *in the tissue* and the number of times
they scattered. Stage B (not here) traces them through the coverslip, immersion and objective.

Conventions:

- Depth ``z`` runs down from the top surface (``z = 0``) to the bottom (``z = box_mm[2]``).
  Direction cosines ``(L, M, N)`` are as in MCML, with ``N > 0`` pointing **up**, out of the tissue.
- ``x``, ``y`` are in mm, measured from the box centre, which is also the emitter's centre.
- Equal-weight photons. Absorption is an event (probability ``mu_a / (mu_a + mu_s)`` at each
  interaction), not a weight decay, so the escaped photons can be counted as rays.
- Top surface: analogue Fresnel (unpolarised, mean of s and p) against the medium above.
  Total internal reflection always applies: a photon past the critical angle goes back into the
  tissue. Its index is the lowest of the flat layers above (``lowest_index_above``: flat layers
  keep n sin(theta), so light beyond it is reflected in them and comes back).
  ``TissuePhantom.fresnel = False`` drops only the partial Fresnel reflection (every photon
  within the critical angle escapes). Mapping to Zemax NSC: ``fresnel=True`` is ray
  splitting ON with Use Polarization ON (reflected child rays are traced back into the tissue);
  ``fresnel=False`` is splitting OFF with Use Polarization OFF (full-weight transmission, TIR
  still applies). Splitting off with polarization on (transmitted weight T, reflection
  discarded) matches neither and is not used. The Z1 interface probe will confirm the mapping.
  The sides and the bottom of the box lose photons (a matched, absorbing exit, as in the paper).
- Random numbers: scrambled Sobol for the emission (position, direction), ``default_rng`` for
  the transport, both seeded from ``seed``, so equal seeds give identical output.

Every photon ends in exactly one fate: escaped through the top, left by a side, left by the
bottom, absorbed, or still travelling when the event cap was hit (which warns).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.stats import qmc

UM_PER_MM = 1000.0

# Photons with |N| above this (MCML's COSZERO) are rotated with the special case of the MCML
# update, because the general one divides by sqrt(1 - N^2).
_NEAR_AXIS = 1.0 - 1.0e-12

# With no scattering and no absorption there is no free path: a photon flies to the box wall.
# This path (mm) is longer than any box.
_NO_INTERACTION_PATH_MM = 1.0e6

# Below this |g| the Henyey-Greenstein inverse CDF is replaced by its g = 0 (isotropic) limit.
_ISOTROPIC_G = 1.0e-6

DEFAULT_MAX_EVENTS = 100_000


@dataclass(frozen=True)
class TissuePhantom:
    """A box of homogeneous scattering tissue.

    Parameters
    ----------
    name : str
        Label.
    scattering_length_um : float
        Mean free path to a scattering event, l_s (``inf`` for no scattering).
    anisotropy_g : float
        Henyey-Greenstein anisotropy, in (-1, 1).
    refractive_index : float
        Index of the tissue at ``wavelength_nm``.
    absorption_length_um : float
        Mean free path to an absorption event (``inf`` for none).
    box_mm : tuple of float
        Box size (x, y, z). The top face is at depth 0; ``z`` is the thickness.
    wavelength_nm : float
        Wavelength the properties apply to (recorded, not used by the transport).
    fresnel : bool
        Reflect photons at the top surface with the Fresnel probability (analogue). If False
        only total internal reflection reflects: every photon within the critical angle escapes.
    """

    name: str
    scattering_length_um: float
    anisotropy_g: float
    refractive_index: float
    absorption_length_um: float = math.inf
    box_mm: tuple[float, float, float] = (10.0, 10.0, 10.0)
    wavelength_nm: float = 520.0
    fresnel: bool = True

    def __post_init__(self) -> None:
        if not self.scattering_length_um > 0:
            raise ValueError("scattering_length_um must be positive (inf for none)")
        if not self.absorption_length_um > 0:
            raise ValueError("absorption_length_um must be positive (inf for none)")
        if not -1.0 < self.anisotropy_g < 1.0:
            raise ValueError("anisotropy_g must be between -1 and 1")
        if not self.refractive_index > 0:
            raise ValueError("refractive_index must be positive")
        if len(self.box_mm) != 3 or not all(size > 0 for size in self.box_mm):
            raise ValueError("box_mm must be three positive sizes")

    @property
    def scattering_coefficient_per_mm(self) -> float:
        """mu_s, 0 if there is no scattering."""
        return (
            0.0 if math.isinf(self.scattering_length_um) else UM_PER_MM / self.scattering_length_um
        )

    @property
    def absorption_coefficient_per_mm(self) -> float:
        """mu_a, 0 if there is no absorption."""
        return (
            0.0 if math.isinf(self.absorption_length_um) else UM_PER_MM / self.absorption_length_um
        )


@dataclass(frozen=True)
class Emitter:
    """Where photons start (all inside the box, centred laterally).

    Parameters
    ----------
    shape : {"box", "disc", "pencil"}
        ``box``: uniform in ``size_x_um`` by ``size_y_um``. ``disc``: uniform in a disc of
        ``radius_um``. Both are uniform over ``thickness_um`` and emit isotropically.
        ``pencil``: a test source on the axis, normal incidence, travelling down (into the
        tissue); ``thickness_um`` is not used.
    size_x_um, size_y_um, radius_um : float
        Lateral extent.
    thickness_um : float
        Thickness of a box or disc, below ``depth_um``.
    depth_um : float
        Depth of the emitter's **top face** below the tissue surface (0 puts it on the surface).
        A Zemax volume source is probably placed by its centre: for a 1 um thick emitter that
        is 0.5 um deeper (negligible, but allow for it when setting up a comparison).
    """

    shape: Literal["box", "disc", "pencil"] = "box"
    size_x_um: float = 100.0
    size_y_um: float = 100.0
    radius_um: float = 50.0
    thickness_um: float = 1.0
    depth_um: float = 0.0

    def __post_init__(self) -> None:
        if self.shape not in ("box", "disc", "pencil"):
            raise ValueError(f"unknown emitter shape {self.shape!r}")
        if self.depth_um < 0 or self.thickness_um < 0:
            raise ValueError("depth_um and thickness_um must not be negative")
        if self.shape == "box" and not (self.size_x_um > 0 and self.size_y_um > 0):
            raise ValueError("size_x_um and size_y_um must be positive")
        if self.shape == "disc" and not self.radius_um > 0:
            raise ValueError("radius_um must be positive")

    def lateral_half_extent_mm(self) -> tuple[float, float]:
        """Largest |x| and |y| the emitter reaches, in mm."""
        if self.shape == "box":
            return self.size_x_um / 2 / UM_PER_MM, self.size_y_um / 2 / UM_PER_MM
        if self.shape == "disc":
            return self.radius_um / UM_PER_MM, self.radius_um / UM_PER_MM
        return 0.0, 0.0

    def lowest_depth_um(self) -> float:
        """Depth of the emitter's bottom face, in um."""
        return self.depth_um if self.shape == "pencil" else self.depth_um + self.thickness_um


ZINTER_2011_LS50 = TissuePhantom("Zinter 2011 l_s 50", 48.95, 0.9254, 1.335)
ZINTER_2011_LS75 = TissuePhantom("Zinter 2011 l_s 75", 73.43, 0.9254, 1.335)
ZINTER_2011_LS100 = TissuePhantom("Zinter 2011 l_s 100", 97.90, 0.9254, 1.335)
NON_SCATTERING = TissuePhantom("Non-scattering", math.inf, 0.0, 1.335)


@dataclass
class EscapedPhotons:
    """Photons that left through the top surface, and what became of all the others.

    Attributes
    ----------
    x_mm, y_mm : ndarray
        Where each escaped photon crossed the top surface (mm, from the box centre).
    L, M, N : ndarray
        Its direction cosines in the tissue; ``N > 0`` points up, out of the tissue.
    scatter_count : ndarray
        How many times it scattered (0 = ballistic).
    emitted : int
        Photons started.
    escaped_top, lost_side, lost_bottom, absorbed, event_cap : int
        The fates. They add up to ``emitted`` (``escaped_top == len(x_mm)``). ``event_cap`` is the
        photons still travelling when ``max_events`` ran out (zero in a sound run).
    reflected_back : int
        Fresnel/TIR reflections at the top surface. Events, not photons: a photon can reflect
        many times, so this is not part of the fate sum.
    """

    x_mm: np.ndarray
    y_mm: np.ndarray
    L: np.ndarray
    M: np.ndarray
    N: np.ndarray
    scatter_count: np.ndarray
    emitted: int
    escaped_top: int
    lost_side: int
    lost_bottom: int
    absorbed: int
    event_cap: int
    reflected_back: int = 0
    fates: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.fates = {
            "escaped_top": self.escaped_top,
            "lost_side": self.lost_side,
            "lost_bottom": self.lost_bottom,
            "absorbed": self.absorbed,
            "event_cap": self.event_cap,
        }

    def fraction(self, fate: str) -> float:
        """The share of the emitted photons with this fate (a key of ``fates``)."""
        return self.fates[fate] / self.emitted

    def standard_error(self, fate: str) -> float:
        """Binomial standard error of ``fraction(fate)``, as for independent photons.

        With Sobol emission the true error is smaller, so this is roughly an upper bound; the
        plan's uncertainty is the spread of replicate seeds.
        """
        share = self.fraction(fate)
        return math.sqrt(share * (1.0 - share) / self.emitted)


def _sin_transmitted(cos_incident: np.ndarray, n_incident: float, n_transmitted: float):
    """Sine of the refracted angle (>= 1 where there is none)."""
    return n_incident / n_transmitted * np.sqrt(np.clip(1.0 - cos_incident**2, 0, 1))


def total_internal_reflection(
    cos_incident: np.ndarray, n_incident: float, n_transmitted: float
) -> np.ndarray:
    """True where the angle of incidence is at or beyond the critical angle (no refracted ray).

    Parameters
    ----------
    cos_incident : ndarray
        Cosine of the angle of incidence, in [0, 1].
    n_incident, n_transmitted : float
        Index on the side the light comes from and on the far side.
    """
    return _sin_transmitted(np.asarray(cos_incident, dtype=float), n_incident, n_transmitted) >= 1.0


def fresnel_reflectance(
    cos_incident: np.ndarray, n_incident: float, n_transmitted: float
) -> np.ndarray:
    """Unpolarised Fresnel reflectance (mean of s and p), 1 beyond the critical angle.

    Parameters
    ----------
    cos_incident : ndarray
        Cosine of the angle of incidence, in [0, 1].
    n_incident, n_transmitted : float
        Index on the side the light comes from and on the far side.

    Returns
    -------
    ndarray
        Reflected share of the power, same shape as ``cos_incident``.
    """
    cos_incident = np.asarray(cos_incident, dtype=float)
    sin_transmitted = _sin_transmitted(cos_incident, n_incident, n_transmitted)
    total_internal = sin_transmitted >= 1.0
    cos_transmitted = np.sqrt(np.clip(1.0 - sin_transmitted**2, 0, 1))
    a = n_incident * cos_incident
    b = n_transmitted * cos_transmitted
    c = n_transmitted * cos_incident
    d = n_incident * cos_transmitted
    with np.errstate(invalid="ignore", divide="ignore"):
        r_s = (a - b) / (a + b)
        r_p = (c - d) / (c + d)
        reflectance = 0.5 * (r_s**2 + r_p**2)
    return np.where(total_internal, 1.0, reflectance)


def free_path_mm(uniform: np.ndarray, mean_free_path_mm: float) -> np.ndarray:
    """Exponential free paths, ``-l ln(xi)`` with ``xi = 1 - uniform`` in (0, 1]."""
    return -mean_free_path_mm * np.log1p(-uniform)


def henyey_greenstein_cosine(g: float, uniform: np.ndarray) -> np.ndarray:
    """Sample the cosine of the scattering angle from the Henyey-Greenstein phase function.

    Inverse CDF, ``(1 + g^2 - ((1 - g^2) / (1 - g + 2 g xi))^2) / (2 g)``; isotropic for g ~ 0.
    """
    if abs(g) < _ISOTROPIC_G:
        return 2.0 * uniform - 1.0
    fraction = (1.0 - g * g) / (1.0 - g + 2.0 * g * uniform)
    return np.clip((1.0 + g * g - fraction**2) / (2.0 * g), -1.0, 1.0)


def scatter_direction(
    L: np.ndarray,
    M: np.ndarray,
    N: np.ndarray,
    cos_theta: np.ndarray,
    phi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate unit directions by a polar angle (cosine given) and azimuth, as MCML does.

    Directions within ``_NEAR_AXIS`` of the z axis use the special case that does not divide by
    ``sqrt(1 - N^2)``. The result is renormalised against round-off.
    """
    sin_theta = np.sqrt(np.clip(1.0 - cos_theta**2, 0.0, 1.0))
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    along_axis = np.abs(N) > _NEAR_AXIS
    transverse = np.sqrt(np.where(along_axis, 1.0, 1.0 - N * N))  # 1 where unused: no 0/0

    new_L = sin_theta * (L * N * cos_phi - M * sin_phi) / transverse + L * cos_theta
    new_M = sin_theta * (M * N * cos_phi + L * sin_phi) / transverse + M * cos_theta
    new_N = -sin_theta * cos_phi * transverse + N * cos_theta
    new_L = np.where(along_axis, sin_theta * cos_phi, new_L)
    new_M = np.where(along_axis, sin_theta * sin_phi, new_M)
    new_N = np.where(along_axis, np.sign(N) * cos_theta, new_N)

    norm = np.sqrt(new_L**2 + new_M**2 + new_N**2)
    return new_L / norm, new_M / norm, new_N / norm


def _check_emitter_fits(phantom: TissuePhantom, emitter: Emitter) -> None:
    """Raise ValueError if the emitter is not inside the phantom's box."""
    half_x, half_y = emitter.lateral_half_extent_mm()
    box_x, box_y, box_z = phantom.box_mm
    if half_x > box_x / 2 or half_y > box_y / 2:
        raise ValueError("emitter is wider than the phantom box")
    if emitter.lowest_depth_um() > box_z * UM_PER_MM:
        raise ValueError("emitter reaches below the phantom box")


def _emit(emitter: Emitter, photons: int, rng: np.random.Generator, sampler: str):
    """Start positions (x, y, depth in mm) and directions of the photons."""
    if sampler not in ("sobol", "random"):
        raise ValueError(f"sampler must be 'sobol' or 'random', not {sampler!r}")
    if emitter.shape == "pencil":
        # Each field gets its own array: the transport updates them in place.
        return (
            np.zeros(photons),
            np.zeros(photons),
            np.full(photons, emitter.depth_um / UM_PER_MM),
            np.zeros(photons),
            np.zeros(photons),
            -np.ones(photons),
        )

    # Five emission dimensions: two for position, one for depth, two for direction.
    if sampler == "sobol":
        generator = qmc.Sobol(d=5, scramble=True, seed=rng)
        power_of_two = max(1, math.ceil(math.log2(photons)))
        points = generator.random_base2(power_of_two)[:photons]
    else:
        points = rng.random((photons, 5))

    if emitter.shape == "box":
        x = (points[:, 0] - 0.5) * emitter.size_x_um / UM_PER_MM
        y = (points[:, 1] - 0.5) * emitter.size_y_um / UM_PER_MM
    else:
        radius = emitter.radius_um / UM_PER_MM * np.sqrt(points[:, 0])
        angle = 2.0 * np.pi * points[:, 1]
        x, y = radius * np.cos(angle), radius * np.sin(angle)
    depth = (emitter.depth_um + points[:, 2] * emitter.thickness_um) / UM_PER_MM

    cos_theta = 2.0 * points[:, 3] - 1.0
    sin_theta = np.sqrt(1.0 - cos_theta**2)
    azimuth = 2.0 * np.pi * points[:, 4]
    return x, y, depth, sin_theta * np.cos(azimuth), sin_theta * np.sin(azimuth), cos_theta


def _distance_to_walls(x, y, depth, L, M, N, box_mm):
    """Distance along each direction to the top, bottom, +-x, +-y faces, as columns (inf if away)."""
    box_x, box_y, box_z = box_mm
    with np.errstate(divide="ignore", invalid="ignore"):
        to_top = np.where(N > 0, depth / N, np.inf)
        to_bottom = np.where(N < 0, (box_z - depth) / -N, np.inf)
        to_x = np.where(L > 0, (box_x / 2 - x) / L, np.where(L < 0, (-box_x / 2 - x) / L, np.inf))
        to_y = np.where(M > 0, (box_y / 2 - y) / M, np.where(M < 0, (-box_y / 2 - y) / M, np.inf))
    return np.stack([to_top, to_bottom, to_x, to_y], axis=1)


def escaping_photons(
    phantom: TissuePhantom,
    emitter: Emitter,
    photons: int,
    *,
    medium_above_index: float,
    lowest_index_above: float | None = None,
    seed: int = 0,
    sampler: Literal["sobol", "random"] = "sobol",
    max_events: int = DEFAULT_MAX_EVENTS,
) -> EscapedPhotons:
    """Trace photons through the phantom and return those that escape through the top surface.

    Parameters
    ----------
    phantom, emitter : TissuePhantom, Emitter
        The tissue and where photons start. The emitter must fit in the box. For a slab of
        finite thickness (e.g. a transmission benchmark) set ``phantom.box_mm`` to
        ``(width, width, thickness)``: ``EscapedPhotons.lost_bottom`` is then the transmitted
        photons.
    photons : int
        Number of photons to emit.
    medium_above_index : float
        Index directly above the tissue (coverslip glass, or the immersion if there is none),
        for the partial Fresnel reflection at the top surface (if ``phantom.fresnel``), and for
        total internal reflection unless ``lowest_index_above`` is given.
    lowest_index_above : float, optional
        The lowest index of the flat layers above the tissue (a coverslip, then air, say). Flat
        layers keep n sin(theta), so a photon beyond n sin(theta) = this index is totally
        reflected in them and comes back into the tissue: it is reflected at the top surface
        here. ``medium_above_index`` if left out.
    seed : int
        Seeds both the emission (Sobol scramble) and the transport streams.
    sampler : {"sobol", "random"}
        Emission sampling; the transport is always pseudo-random.
    max_events : int
        Most interactions (scatters, absorptions, boundary reflections) one photon may have.
        Photons still travelling after that are counted in ``event_cap`` and a warning is raised.

    Returns
    -------
    EscapedPhotons
    """
    if photons < 1:
        raise ValueError("photons must be at least 1")
    _check_emitter_fits(phantom, emitter)

    emission_seed, transport_seed = np.random.SeedSequence(seed).spawn(2)
    x, y, depth, L, M, N = _emit(emitter, photons, np.random.default_rng(emission_seed), sampler)
    rng = np.random.default_rng(transport_seed)

    scatter_coefficient = phantom.scattering_coefficient_per_mm
    absorption_coefficient = phantom.absorption_coefficient_per_mm
    total_coefficient = scatter_coefficient + absorption_coefficient
    mean_free_path_mm = 1.0 / total_coefficient if total_coefficient > 0 else math.inf
    absorption_probability = absorption_coefficient / total_coefficient if total_coefficient else 0
    g = phantom.anisotropy_g
    box_z = phantom.box_mm[2]
    if lowest_index_above is None:
        lowest_index_above = medium_above_index

    counts = np.zeros(photons, dtype=np.int64)
    escaped: dict[str, list[np.ndarray]] = {name: [] for name in ("x", "y", "L", "M", "N", "count")}
    fates = {"lost_side": 0, "lost_bottom": 0, "absorbed": 0}
    reflections = 0

    events = 0
    while x.size and events < max_events:
        events += 1
        if total_coefficient > 0:
            path = free_path_mm(rng.random(x.size), mean_free_path_mm)
        else:
            path = np.full(x.size, _NO_INTERACTION_PATH_MM)

        new_depth = depth - path * N
        outside = (
            (new_depth < 0)
            | (new_depth > box_z)
            | (np.abs(x + path * L) > phantom.box_mm[0] / 2)
            | (np.abs(y + path * M) > phantom.box_mm[1] / 2)
        )
        keep = np.ones(x.size, dtype=bool)

        # Photons that reach a wall: find the first one they hit.
        wall_rows = np.flatnonzero(outside)
        if wall_rows.size:
            distances = _distance_to_walls(
                x[wall_rows], y[wall_rows], depth[wall_rows], L[wall_rows], M[wall_rows],
                N[wall_rows], phantom.box_mm,
            )  # fmt: skip
            wall = np.argmin(distances, axis=1)
            reach = distances[np.arange(wall_rows.size), wall]
            at_top = wall == 0
            fates["lost_bottom"] += int(np.sum(wall == 1))
            fates["lost_side"] += int(np.sum(wall >= 2))
            keep[wall_rows[~at_top]] = False

            top_rows = wall_rows[at_top]
            if top_rows.size:
                top_x = x[top_rows] + reach[at_top] * L[top_rows]
                top_y = y[top_rows] + reach[at_top] * M[top_rows]
                # Total internal reflection, in the layer of lowest index above
                reflected = total_internal_reflection(
                    N[top_rows], phantom.refractive_index, lowest_index_above
                )
                if phantom.fresnel:  # and the partial reflection at the face itself
                    reflectance = fresnel_reflectance(
                        N[top_rows], phantom.refractive_index, medium_above_index
                    )
                    reflected |= rng.random(top_rows.size) < reflectance
                leaving = top_rows[~reflected]
                escaped["x"].append(top_x[~reflected])
                escaped["y"].append(top_y[~reflected])
                escaped["L"].append(L[leaving])
                escaped["M"].append(M[leaving])
                escaped["N"].append(N[leaving])
                escaped["count"].append(counts[leaving])
                keep[leaving] = False

                # Reflected photons sit on the surface heading down. A fresh free path is drawn
                # next time round (exponential paths are memoryless).
                bounced = top_rows[reflected]
                reflections += bounced.size
                x[bounced] = top_x[reflected]
                y[bounced] = top_y[reflected]
                depth[bounced] = 0.0
                N[bounced] = -N[bounced]

        # Photons that stayed inside interact where they stopped.
        inside = np.flatnonzero(~outside)
        if inside.size:
            x[inside] += path[inside] * L[inside]
            y[inside] += path[inside] * M[inside]
            depth[inside] = new_depth[inside]
            if absorption_probability > 0:
                absorbed = rng.random(inside.size) < absorption_probability
                fates["absorbed"] += int(absorbed.sum())
                keep[inside[absorbed]] = False
                inside = inside[~absorbed]
            counts[inside] += 1
            cos_theta = henyey_greenstein_cosine(g, rng.random(inside.size))
            L[inside], M[inside], N[inside] = scatter_direction(
                L[inside], M[inside], N[inside], cos_theta, 2.0 * np.pi * rng.random(inside.size)
            )

        if not keep.all():
            x, y, depth, L, M, N, counts = (array[keep] for array in (x, y, depth, L, M, N, counts))

    event_cap = int(x.size)
    if event_cap:
        warnings.warn(
            f"{event_cap} of {photons} photons were still travelling after {max_events} events; "
            "they are counted in EscapedPhotons.event_cap (raise max_events or shrink the box)",
            stacklevel=2,
        )

    def joined(name: str, dtype=float) -> np.ndarray:
        return np.concatenate(escaped[name]) if escaped[name] else np.zeros(0, dtype)

    x_out = joined("x")
    return EscapedPhotons(
        x_mm=x_out,
        y_mm=joined("y"),
        L=joined("L"),
        M=joined("M"),
        N=joined("N"),
        scatter_count=joined("count", np.int64),
        emitted=photons,
        escaped_top=int(x_out.size),
        lost_side=fates["lost_side"],
        lost_bottom=fates["lost_bottom"],
        absorbed=fates["absorbed"],
        event_cap=event_cap,
        reflected_back=reflections,
    )
