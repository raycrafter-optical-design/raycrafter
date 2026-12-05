"""Zemax's model glass: a glass known only by its index, Abbe number and partial dispersion offset.

OpticStudio's "Model" glass (``GLAS ___BLANK 1 0 nd Vd dPgF`` in a ZMX file) estimates the
index at any wavelength from three numbers: the index ``nd`` at the d line (587.5618 nm), the
Abbe number ``Vd = (nd - 1) / (nF - nC)`` and the offset ``dPgF`` of the glass's partial
dispersion from the "normal line". Zemax does not publish the formula. This is it, found from
the indices OpticStudio 24.1.3 reports for model glasses (``glass_indices.csv`` of the
``evaluation`` repo, designs ``immersion_diamond_window``, ``immersion_achromat_into_water`` and
``paraxial_excitation_chamber``; the numbers are in ``tests/test_unit/test_model_glass.py``):

    n(lambda) = A + B / lambda + C / lambda^3.5            (lambda in um)

where A - 1, B and C are each linear in (nd - 1), (nd - 1) / Vd and dPgF (nd - 1) / Vd, with
the constants of ``_COEFFICIENTS``. It reproduces Zemax's index to 1e-15 at 4 to 7 wavelengths
for four different glasses, and at the d line for the eight glasses of US005899585 (Abbe
numbers 25.7 to 64.1). Zemax's own d-line index is not exactly ``nd``: it differs from it by
about 3.5e-6 (nd - 1), because Zemax fitted the constants and does not solve for ``nd``.

The offset's constants come from one glass with a non-zero ``dPgF`` (-9e-4, so a change of
about 1e-5 at the g line). They are round numbers, and the change they make keeps the index at
the d line and nF - nC (to 1e-9) while changing nG - nF by dPgF (nd - 1) / Vd (to 0.1 %), as
the definition of a partial dispersion says it should. They are not checked on a second glass.

It has no Qt code.
"""

from __future__ import annotations

import numpy as np
from optiland import backend as be
from optiland.materials.base import BaseMaterial
from scipy.optimize import fsolve

D_LINE_UM = 0.5875618
E_LINE_UM, F_PRIME_LINE_UM, C_PRIME_LINE_UM = 0.546074, 0.4799914, 0.6438469
F_LINE_UM, C_LINE_UM = 0.4861327, 0.6562725

# Rows: A - 1, B, C. Columns: the terms (nd - 1), (nd - 1) / Vd and dPgF (nd - 1) / Vd.
_COEFFICIENTS = (
    (0.98511546058, -1.431304222, 8.84931),
    (0.01163400714, 0.499823474, -6.91677),
    (-0.00076432603, 0.090308377, 0.454415),
)
_POWER_OF_THIRD_TERM = 3.5


def model_glass_index(
    index_d: float, abbe_d: float, partial_offset: float, wavelength_um: float | np.ndarray
) -> float | np.ndarray:
    """Zemax's index of a model glass.

    Parameters
    ----------
    index_d : float
        Index at the d line (587.5618 nm), above 1.
    abbe_d : float
        Abbe number at the d line, above 0.
    partial_offset : float
        Zemax's dPgF, the offset from the normal line; 0 for a glass given by two numbers.
    wavelength_um : float or ndarray
        Wavelength(s) in um (the formula was found for the visible and near infrared).
    """
    excess = index_d - 1.0
    terms = (excess, excess / abbe_d, partial_offset * excess / abbe_d)
    constant, reciprocal, third = (
        sum(coefficient * term for coefficient, term in zip(row, terms, strict=True))
        for row in _COEFFICIENTS
    )
    return 1.0 + constant + reciprocal / wavelength_um + third / wavelength_um**_POWER_OF_THIRD_TERM


def fit_model_glass(
    index_at, wavelengths_um, grid_um: tuple[float, float], weight: float = 1e4
) -> tuple[float, float, float]:
    """The (nd, Vd, dPgF) whose model glass index is nearest a material's, weighted to the
    wavelengths that matter (#241).

    A model glass has three numbers and so three degrees of freedom in its index
    (``A + B / lambda + C / lambda^3.5``): the index is fitted by least squares over a grid
    across ``grid_um``, the ``wavelengths_um`` weighted ``weight`` times, so that it is exact at
    up to three of them and close between.

    Parameters
    ----------
    index_at : callable
        ``index_at(wavelength_um)`` is the material's index (an array in, an array out).
    wavelengths_um : sequence of float
        The wavelengths the material is used at.
    grid_um : tuple of float
        The range (um) that is also fitted, at ``weight`` 1; wider if the wavelengths lie outside.
    weight : float
        How much more the ``wavelengths_um`` count than a point of the grid.
    """
    used = np.asarray(sorted(set(wavelengths_um)), dtype=float)
    low, high = min(grid_um[0], used.min()), max(grid_um[1], used.max())
    grid = np.linspace(low, high, 61)
    points = np.concatenate([grid, used])
    weights = np.concatenate([np.ones_like(grid), np.full_like(used, weight)])
    basis = np.stack([np.ones_like(points), 1.0 / points, points**-_POWER_OF_THIRD_TERM], axis=1)
    target = np.asarray(index_at(points), dtype=float).ravel()
    (constant, reciprocal, third), *_ = np.linalg.lstsq(
        basis * weights[:, None], target * weights, rcond=None
    )
    # (A - 1, B, C) = _COEFFICIENTS @ (nd - 1, (nd - 1) / Vd, dPgF (nd - 1) / Vd)
    excess, per_abbe, offset_per_abbe = np.linalg.solve(
        np.array(_COEFFICIENTS), np.array([constant - 1.0, reciprocal, third])
    )
    return 1.0 + excess, excess / per_abbe, offset_per_abbe / per_abbe


class ZemaxModelGlass(BaseMaterial):
    """A glass that has Zemax's model glass dispersion (``model_glass_index``).

    It does not absorb. Built by ``optic_builder.glass`` from the numbers in a model glass's
    name (``prescription.model_glass_name``).

    Attributes
    ----------
    index_d, abbe_d, partial_offset : float
        The three numbers that define it: nd, Vd and dPgF.
    """

    def __init__(self, index_d: float, abbe_d: float, partial_offset: float = 0.0):
        super().__init__()
        self.index_d = float(index_d)
        self.abbe_d = float(abbe_d)
        self.partial_offset = float(partial_offset)

    def _cache_state(self) -> tuple | None:
        return (self.index_d, self.abbe_d, self.partial_offset)

    def _calculate_n(self, wavelength, **kwargs):
        return model_glass_index(
            self.index_d, self.abbe_d, self.partial_offset, be.asarray(wavelength)
        )

    def _calculate_k(self, wavelength, **kwargs):
        return be.zeros_like(be.asarray(wavelength))

    def to_dict(self) -> dict:
        """The numbers that define it, as Optiland saves a material."""
        data = super().to_dict()
        data.update(index_d=self.index_d, abbe_d=self.abbe_d, partial_offset=self.partial_offset)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> ZemaxModelGlass:
        """The material ``to_dict`` saved."""
        return cls(data["index_d"], data["abbe_d"], data.get("partial_offset", 0.0))


def d_line_numbers_of_e_line_glass(
    index_e: float, abbe_e: float, partial_offset: float = 0.0
) -> tuple[float, float]:
    """The index and Abbe number at the d line of the model glass that has the index ``index_e``
    at the e line (546.07 nm) and the Abbe number ``abbe_e = (n_e - 1) / (n_F' - n_C')``.

    Immersion oil data sheets give a glass this way; Zemax's model glass is given at the d line.
    """

    def e_line_numbers(d_line_numbers: np.ndarray) -> np.ndarray:
        index_d, abbe_d = (float(number) for number in d_line_numbers)
        n_e, n_f, n_c = (
            float(model_glass_index(index_d, abbe_d, partial_offset, wavelength_um))
            for wavelength_um in (E_LINE_UM, F_PRIME_LINE_UM, C_PRIME_LINE_UM)
        )
        return np.array([n_e - index_e, (n_e - 1.0) / (n_f - n_c) - abbe_e])

    index_d, abbe_d = fsolve(e_line_numbers, [index_e, abbe_e], xtol=1e-12)
    return float(index_d), float(abbe_d)
