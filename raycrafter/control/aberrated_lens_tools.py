"""The agent tools for a paraxial lens with aberrations (#323).

``DesignTools`` (``raycrafter.control.tools``) inherits these. The lens is a paraxial (ideal
thin) lens plus five Seidel wavefront terms (``raycrafter.core.aberrated_lens``). Agents give
the terms in waves at a wavelength (the selected field's unless ``wavelength_nm`` is given);
they are kept as lengths (um), so in waves they shrink at longer wavelengths. A refused request
raises the core's ``ValueError``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from raycrafter.core.aberrated_lens import (
    TERM_NAMES,
    length_um,
    petzval_um,
    seidel_sums_mm,
    waves,
)
from raycrafter.core.model import INITIAL_LENS_Z, LENS_GAP_MM, OpticalModel
from raycrafter.core.state import AnyElement, LensAberrations, PlacedLens

DEFAULT_FULL_FIELD_DEG = LensAberrations().full_field_deg


def aberration_properties(element: AnyElement, wavelength_nm: float) -> dict | None:
    """A paraxial lens's aberrations as the agent sees them (None for any other element): the
    full field, each term in um and in waves at ``wavelength_nm``, the Petzval part of W220 and
    the lens's own Seidel sums S1 to S5 (mm, Zemax's)."""
    if not isinstance(element, PlacedLens) or element.aberrations is None:
        return None
    aberrations = element.aberrations
    lengths = dict(zip(TERM_NAMES, aberrations.coefficients_um()))
    return {
        "full_field_deg": aberrations.full_field_deg,
        "terms_um": lengths,
        "wavelength_nm": wavelength_nm,
        "terms_waves": {name: waves(value, wavelength_nm) for name, value in lengths.items()},
        "petzval_waves": waves(petzval_um(aberrations), wavelength_nm),
        "seidel_sums_mm": dict(zip(("S1", "S2", "S3", "S4", "S5"), seidel_sums_mm(aberrations))),
    }


class AberratedLensTools:
    """Adding a paraxial lens with aberrations and setting its terms, for ``DesignTools``."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

        def _place(self, new_element, front_z_mm: float, no_room_message: str) -> dict: ...

    def add_aberrated_lens(
        self,
        focal_length_mm: float,
        front_z_mm: float | None = None,
        diameter_mm: float | None = None,
        full_field_deg: float | None = None,
        w040_waves: float = 0.0,
        w131_waves: float = 0.0,
        w222_waves: float = 0.0,
        w220_waves: float = 0.0,
        w311_waves: float = 0.0,
        wavelength_nm: float | None = None,
        fill: bool = True,
    ) -> dict:
        """Place a paraxial lens with aberrations: an ideal thin lens plus the five Seidel
        wavefront terms, for teaching (#323).

        The lens adds W = W040 rho^4 + W131 H rho^3 cos(theta) + W222 H^2 rho^2 cos^2(theta) +
        W220 H^2 rho^2 + W311 H^3 rho cos(theta) and bends each ray by its gradient. rho is the
        height on the lens over its semi-aperture; H the tangent of the light's field angle over
        that of ``full_field_deg`` (seen from the lens's centre: a collimated beam's angle, or
        that of the point the light comes from or converges on, so the axial beam has H = 0);
        theta is measured from the field's direction. Each
        term is in waves at ``wavelength_nm`` (the selected field's if null) at rho = H = 1, in
        Zemax's signs (W040 > 0: the rim focuses short); W220 is the sagittal field curvature
        (the Petzval part is W220 - W222 / 2). All 0 gives exactly the plain paraxial lens.
        The terms add (W is their sum); spot size, RMS wavefront and Strehl ratio do not.

        The Seidel analysis reads the terms back exactly when this lens is the stop, the light
        fills the lens and the largest field is ``full_field_deg``; otherwise they mix (the stop
        shift). Two such lenses in contact with opposite terms cancel. So with ``fill`` (the
        default) the lens is made the aperture stop and the fields fill it (``set_stop``,
        ``set_fields_fill_stop``; any other stop is replaced), and ``full_field_deg``, if not
        given, is the largest field's angle at the lens (10 degrees when every field is on the
        axis, as the Seidel analysis takes it). Nothing is locked: the beams can be changed
        afterwards. ``fill`` is skipped while the scan mirror is on (``filled`` is false).
        Without ``fill``, ``full_field_deg`` is 5 degrees if not given. Clear diameter 2 inches
        unless ``diameter_mm`` is given; placed as ``add_paraxial_lens``. The result includes
        ``new_element_index`` and ``filled``.
        """
        aberrations = self._aberrations(
            DEFAULT_FULL_FIELD_DEG if full_field_deg is None else full_field_deg,
            [w040_waves, w131_waves, w222_waves, w220_waves, w311_waves],
            wavelength_nm,
        )
        settings = {} if diameter_mm is None else {"diameter_mm": diameter_mm}
        new_lens = self.model.make_paraxial_lens(
            focal_length_mm, aberrations=aberrations, **settings
        )
        if front_z_mm is None:
            elements = self.model.state.elements
            front_z_mm = elements[-1].back_z + LENS_GAP_MM if elements else INITIAL_LENS_Z
        placed = self._place(new_lens, front_z_mm, "A paraxial lens does not fit anywhere")
        filled = False
        if fill:
            filled = self._fit_beams(placed["new_element_index"], full_field_deg is None)
        return {
            **self.get_design(),
            "new_element_index": placed["new_element_index"],
            "filled": filled,
        }

    def set_lens_aberrations(
        self,
        element: int | str,
        full_field_deg: float | None = None,
        w040_waves: float | None = None,
        w131_waves: float | None = None,
        w222_waves: float | None = None,
        w220_waves: float | None = None,
        w311_waves: float | None = None,
        wavelength_nm: float | None = None,
        remove: bool = False,
        fill: bool | None = None,
    ) -> dict:
        """Set the aberrations of a paraxial lens; null keeps a setting (see
        ``add_aberrated_lens`` for their meaning).

        A plain paraxial lens becomes a paraxial lens with aberrations (terms not given are 0;
        full field 5 degrees unless given). ``remove`` makes it a plain paraxial lens again.
        Refused for any other element. ``get_design`` gives a lens's terms under
        ``aberrations`` (in um and in waves at the selected field's wavelength).

        ``fill`` fits the beams to the lens as ``add_aberrated_lens`` does (the lens becomes the
        stop, the fields fill it, and the full field, unless given, is the design's largest
        field angle). Null: only when the lens was a plain one, as ticking "Aberrations" in the
        window does; false never; true always (to fit the beams again after changing them).
        The result includes ``filled``.
        """
        element_index = self._element_index(element)
        if remove:
            self.model.set_lens_aberrations(element_index, None)
            return {**self.get_design(), "filled": False}
        lens = self.model.state.elements[element_index]
        was_plain = getattr(lens, "aberrations", None) is None
        old = getattr(lens, "aberrations", None) or LensAberrations()
        wavelength_nm = self._wavelength_nm(wavelength_nm)
        given = [w040_waves, w131_waves, w222_waves, w220_waves, w311_waves]
        terms_waves = [
            waves(kept_um, wavelength_nm) if value is None else value
            for value, kept_um in zip(given, old.coefficients_um())
        ]
        aberrations = self._aberrations(
            old.full_field_deg if full_field_deg is None else full_field_deg,
            terms_waves,
            wavelength_nm,
        )
        self.model.set_lens_aberrations(element_index, aberrations)
        filled = False
        if fill or (fill is None and was_plain):
            filled = self._fit_beams(element_index, full_field_deg is None)
        return {**self.get_design(), "filled": filled}

    def _fit_beams(self, element_index: int, set_full_field: bool) -> bool:
        """Make the lens the stop the fields fill (``aberrated_lens_fit.fit_beams_to_lens``),
        keeping its full field unless ``set_full_field``; False while the scan mirror is on."""
        lens = self.model.state.elements[element_index]
        assert isinstance(lens, PlacedLens) and lens.aberrations is not None
        full_field_deg = lens.aberrations.full_field_deg
        if not self.model.fit_beams_to_lens(element_index):
            return False
        if not set_full_field:
            lens.aberrations = replace(lens.aberrations, full_field_deg=full_field_deg)
        return True

    def _wavelength_nm(self, wavelength_nm: float | None) -> float:
        """The wavelength the waves are counted in: the given one, else the selected field's."""
        if wavelength_nm is None:
            return self.model.state.selected_field.wavelength_nm
        if not wavelength_nm > 0:
            raise ValueError(f"The wavelength must be above 0 nm, not {wavelength_nm}")
        return float(wavelength_nm)

    def _aberrations(
        self, full_field_deg: float, terms_waves: list[float], wavelength_nm: float | None
    ) -> LensAberrations:
        """The aberrations with these terms (waves at the wavelength) as lengths."""
        wavelength_nm = self._wavelength_nm(wavelength_nm)
        lengths = [length_um(float(value), wavelength_nm) for value in terms_waves]
        return LensAberrations(float(full_field_deg), *lengths)
