"""The ``Bench`` methods for a scattering tissue phantom (2p_tissue_phantom WP2/WP3).

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. The phantom
is a box of scattering tissue whose top is the source plane (or the front of a coverslip
window on it); the emitter is where in it the light starts. Setting them goes through
``Bench._call``; the analyses run locally on a copy of the design and return the core's
results (``raycrafter.core.scattered_collection``, ``scattered_rays_at``, ``ray_export``).
The rules are those of ``raycrafter.core.phantom_settings``.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)  # a water-dipping objective over the tissue, at its wavelength
>>> _ = bench.add_paraxial_lens(20.0, front_z_mm=20.0)
>>> _ = bench.set_finite_object()
>>> _ = bench.set_source_medium("water")
>>> _ = bench.set_field_wavelengths([520.0])
>>> bench.set_tissue_phantom("ZINTER_2011_LS100").scattering_length_um
97.9
>>> bench.set_emitter(shape="box", size_x_um=100.0, size_y_um=100.0, depth_um=200.0).depth_um
200.0
>>> _ = bench.clear_tissue_phantom()
>>> bench.tissue_phantom is None
True
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from raycrafter.core import ray_export, scattered_collection, scattered_rays_at
from raycrafter.core.phantom_settings import design_phantom, emitter_in_use
from raycrafter.core.scattered_collection import PHOTONS, REPLICATES, SEED
from raycrafter.core.state import OpticalState
from raycrafter.core.tissue_scattering import Emitter, TissuePhantom


class PhantomMethods:
    """The tissue phantom, its emitter and its analyses, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        def _state(self, field_index: int | None = None) -> OpticalState: ...

    @property
    def tissue_phantom(self) -> TissuePhantom | None:
        """The scattering tissue under the design, or None if there is none."""
        return self._state().tissue_phantom

    @property
    def emitter(self) -> Emitter:
        """Where in the phantom the light starts: the design's emitter, or by default a disc of
        radius 500 um, 5 um thick, 100 um deep. The unscattered rays start at its
        middle and its edge."""
        return emitter_in_use(self._state())

    def set_tissue_phantom(
        self,
        preset: str | None = None,
        *,
        name: str | None = None,
        scattering_length_um: float | None = None,
        anisotropy_g: float | None = None,
        refractive_index: float | None = None,
        absorption_length_um: float | None = None,
        wavelength_nm: float | None = None,
        fresnel: bool | None = None,
    ) -> TissuePhantom:
        """Put a scattering tissue phantom under the design, or change the one there; return it.

        ``preset`` is "ZINTER_2011_LS50", "ZINTER_2011_LS75", "ZINTER_2011_LS100" or
        "NON_SCATTERING"; without one the design's phantom is changed (a design with none
        needs ``scattering_length_um``, ``anisotropy_g`` and ``refractive_index``). Each value
        given replaces the preset's or the phantom's. A preset with ``wavelength_nm`` (400 to 1300 nm)
        has its scattering scaled from 520 nm (brain power law, Jacques 2013, an estimate; g and index held).
        With a coverslip window on the source plane the source gap (the tissue) is filled with
        the phantom's medium; without one the source gap (immersion, or air) is what the light
        leaves the tissue into. What the user should know (a source gap's medium put back, a
        design the phantom's light cannot be followed through) is issued as a ``UserWarning``.
        Every field takes the phantom's wavelength (one wavelength).
        """
        values = {
            "preset": preset,
            "name": name,
            "scattering_length_um": scattering_length_um,
            "anisotropy_g": anisotropy_g,
            "refractive_index": refractive_index,
            "absorption_length_um": absorption_length_um,
            "wavelength_nm": wavelength_nm,
            "fresnel": fresnel,
        }
        result = self._call(
            "set_tissue_phantom",
            **{key: value for key, value in values.items() if value is not None},
        )
        for warning in result["warnings"]:
            warnings.warn(warning, UserWarning, stacklevel=2)
        phantom = self.tissue_phantom
        assert phantom is not None
        return phantom

    def clear_tissue_phantom(self) -> str:
        """Take the tissue phantom and its emitter off the design, putting back the source gap's
        medium if setting the phantom filled it with the tissue; return what became of that
        medium ("" if the phantom never changed it)."""
        return self._call("clear_tissue_phantom")["note"]

    def set_emitter(
        self,
        shape: str | None = None,
        *,
        size_x_um: float | None = None,
        size_y_um: float | None = None,
        radius_um: float | None = None,
        thickness_um: float | None = None,
        depth_um: float | None = None,
    ) -> Emitter:
        """Set where in the phantom the light starts, and return the emitter.

        ``shape`` is "disc" (``radius_um``) or "box" (``size_x_um`` by ``size_y_um``), both
        ``thickness_um`` thick, their top face ``depth_um`` below the tissue top. What is not
        given keeps its value (``emitter``).
        """
        values = {
            "shape": shape,
            "size_x_um": size_x_um,
            "size_y_um": size_y_um,
            "radius_um": radius_um,
            "thickness_um": thickness_um,
            "depth_um": depth_um,
        }
        self._call(
            "set_emitter", **{key: value for key, value in values.items() if value is not None}
        )
        return self.emitter

    def scattered_collection(
        self,
        depths_um: list[float] | None = None,
        photons: int = PHOTONS,
        replicates: int = REPLICATES,
    ) -> scattered_collection.ScatteredCollection:
        """The phantom's light arriving at each place of the design, at each depth of the
        emitter (its own depth if ``depths_um`` is left out); see
        ``raycrafter.core.scattered_collection.compute_scattered_collection``. Takes seconds
        per depth.

        Raises
        ------
        ValueError
            If the design has no phantom.
        """
        state = self._state()
        phantom, emitter = design_phantom(state)
        return scattered_collection.compute_scattered_collection(
            state, phantom, emitter, depths_um, photons, replicates
        )

    def scattered_rays_at(
        self,
        depth_um: float | None = None,
        *,
        z_mm: float | None = None,
        element: int | str | None = None,
        apertures_mm: list[float] | None = None,
        photons: int = PHOTONS,
        replicates: int = REPLICATES,
        back_aperture_radius_mm: float | None = None,
    ) -> scattered_rays_at.RaysAtPlane:
        """The phantom's light leaving the objective, on a plane behind it (a z, or the front of
        an element by index, id or name): the share through centred apertures of the given
        diameters, and histograms of angle and radius (Zinter & Levene 2011, Fig. 5b); see
        ``raycrafter.core.scattered_rays_at.scattered_rays_at``.

        Raises
        ------
        ValueError
            If the design has no phantom, or the plane is not given once or is in front of the
            objective's back aperture.
        """
        state = self._state()
        phantom, emitter = design_phantom(state)
        if element is not None and not isinstance(element, int):
            # An id is resolved here; any other text is taken as an element's name.
            ids = [each.element_id for each in state.elements]
            element = ids.index(element) if element in ids else element
        return scattered_rays_at.scattered_rays_at(
            state,
            phantom,
            emitter,
            emitter.depth_um if depth_um is None else depth_um,
            z_mm=z_mm,
            element=element,
            aperture_diameters_mm=list(apertures_mm or []),
            photons=photons,
            replicates=replicates,
            oba_radius_mm_override=back_aperture_radius_mm,
        )

    def export_scattered_rays(
        self,
        path: str | Path,
        depth_um: float | None = None,
        format: ray_export.RayFormat = "npz",  # noqa: A002 (as the agent tool calls it)
        where: ray_export.RayPlace = "tissue_top",
        photons: int = PHOTONS,
        seed: int = SEED,
    ) -> Path:
        """Write one Monte Carlo run's rays, at the tissue top or leaving the objective, as npz,
        csv or an OpticStudio NSC Source File, and return the path; see
        ``raycrafter.core.ray_export.export_scattered_rays`` (and ``read_escaped_photons`` to
        read it back).

        Raises
        ------
        ValueError
            If the design has no phantom, or the phantom's light cannot be followed through it.
        """
        state = self._state()
        phantom, emitter = design_phantom(state)
        if depth_um is not None:
            emitter = replace(emitter, depth_um=float(depth_um))
        written, _metadata = ray_export.export_scattered_rays(
            state, phantom, emitter, Path(path).expanduser().resolve(), format, where, photons, seed
        )
        return written
