"""The agent tools for a scattering tissue phantom: setting it and its emitter, and following
its light through the design (2p_tissue_phantom WP2/WP3).

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from that
module to keep it a manageable size. The rules are those of ``raycrafter.core.phantom_settings``;
the analyses are ``raycrafter.core.scattered_collection``, ``scattered_rays_at`` and
``ray_export``. A refused request raises their ``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import TYPE_CHECKING

from raycrafter.core.emitter_points import unscattered_rays_text
from raycrafter.core.model import OpticalModel
from raycrafter.core.phantom_settings import (
    emitter_in_use,
    phantom_to_file,
    phantom_warnings,
    tissue_top_properties,
)
from raycrafter.core.ray_export import RayFormat, RayPlace
from raycrafter.core.scattered_collection import PHOTONS, REPLICATES, SEED
from raycrafter.core.scattered_rays_at import Histogram
from raycrafter.core.state import OpticalState

DIGITS = 5  # shares are rounded to this many decimals


def phantom_properties(state: OpticalState) -> dict:
    """The design's phantom (null if none), where its top is (null if none) and the emitter
    in use, as ``get_design`` gives them, and what its unscattered rays fill, in words."""
    emitter = emitter_in_use(state)
    return {
        "tissue_phantom": phantom_to_file(state.tissue_phantom),
        "tissue_top": tissue_top_properties(state),
        "emitter": {**asdict(emitter), "is_default": state.emitter is None},
        "unscattered_rays": unscattered_rays_text(state) or None,
    }


def _share(value: float) -> float | None:
    """A share for JSON: rounded, null where there is none (NaN)."""
    return round(float(value), DIGITS) if math.isfinite(value) else None


def _histogram(histogram: Histogram | None) -> dict | None:
    if histogram is None:
        return None
    return {
        "edges": [round(float(edge), 6) for edge in histogram.edges],
        "fraction_of_oba": [_share(value) for value in histogram.fraction_of_oba],
        "standard_error": [_share(value) for value in histogram.standard_error],
    }


class PhantomTools:
    """The tissue phantom and its analyses, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

    def set_tissue_phantom(
        self,
        preset: str | None = None,
        name: str | None = None,
        scattering_length_um: float | None = None,
        anisotropy_g: float | None = None,
        refractive_index: float | None = None,
        absorption_length_um: float | None = None,
        wavelength_nm: float | None = None,
        fresnel: bool | None = None,
    ) -> dict:
        """Put a scattering tissue phantom under the design, or change the one there.

        The tissue's top is the source plane, or the front of a coverslip window placed on
        the source plane (within 0.01 mm); with a coverslip the source gap is the tissue, and
        it is filled with the phantom's medium. Without one (a phantom with no coverslip) the
        source gap is what is above the tissue (water for a dipping objective, air for a dry
        one): the light leaves the tissue straight into it, with Fresnel reflection and total
        internal reflection at the tissue's face. It is not changed, except that the tissue's
        medium left there by a coverslip since taken away is replaced by the medium before it.
        The emitter's light is followed in two ways. Its photons, sent in every direction and
        scattered in the tissue, are for get_scattered_collection, get_scattered_rays_at and
        export_scattered_rays. Its unscattered rays are the design's fields, which every other
        analysis uses: object points at the middle of the emitter's thickness, on the axis and
        at its edge in y, refracted at the tissue's top, whose cones fill the objective: its
        stated NA, else what its back aperture, the aperture stop or the first lens lets
        through (NA 0.1 with none; ``unscattered_rays`` says which). They follow the objective,
        cannot be edited, and removing the phantom brings back the points there were (in the
        same session). An objective focused on the tissue's top sees them out of focus:
        put_source_on_focus puts the emitter in focus.

        ``preset`` is "ZINTER_2011_LS50", "ZINTER_2011_LS75", "ZINTER_2011_LS100" (Zinter &
        Levene 2011: l_s 48.95, 73.43, 97.90 um, g 0.9254, n 1.335 at 520 nm) or
        "NON_SCATTERING" (for checks). Without a preset the design's phantom is changed; a
        design with none needs scattering_length_um, anisotropy_g and refractive_index. Each
        value given replaces the preset's or the phantom's: scattering_length_um (mean free
        path to scattering, l_s), anisotropy_g (Henyey-Greenstein g, -1 to 1),
        refractive_index (of the tissue), absorption_length_um (mean free path to absorption;
        none if not given), wavelength_nm (at which the light is traced) and fresnel (false:
        reflect at the faces above the tissue only by total internal reflection). With a
        preset, wavelength_nm (400 to 1300 nm) scales the preset's scattering from 520 nm: the
        reduced scattering falls as (wavelength/520)^-1.611 (brain, Jacques 2013; an estimate,
        its spread is large), g and the index are held, absorption is not scaled; the phantom's
        name says so. A changed preset is renamed "Custom phantom" unless ``name`` is given.

        Returns the design (``tissue_phantom``, ``tissue_top`` and ``emitter``) and
        ``warnings``: a source gap's medium put back, or why the phantom's light cannot be
        followed through the design yet. Every field takes the phantom's wavelength (one
        wavelength).
        """
        warnings = self.model.set_tissue_phantom(
            preset,
            name=name,
            scattering_length_um=scattering_length_um,
            anisotropy_g=anisotropy_g,
            refractive_index=refractive_index,
            absorption_length_um=absorption_length_um,
            wavelength_nm=wavelength_nm,
            fresnel=fresnel,
        )
        return {**self.get_design(), "warnings": warnings}

    def clear_tissue_phantom(self) -> dict:
        """Take the tissue phantom and its emitter off the design. If setting it filled the
        source gap with the tissue (a coverslip on the source plane), the medium that was
        there before comes back, unless the gap has been filled with another since; ``note``
        says what happened to it."""
        note = self.model.clear_tissue_phantom()
        return {**self.get_design(), "note": note}

    def set_emitter(
        self,
        shape: str | None = None,
        size_x_um: float | None = None,
        size_y_um: float | None = None,
        radius_um: float | None = None,
        thickness_um: float | None = None,
        depth_um: float | None = None,
    ) -> dict:
        """Set where in the tissue phantom the light starts: a fluorescent layer centred on
        the axis, emitting equally in all directions.

        ``shape`` is "disc" (``radius_um``) or "box" (``size_x_um`` by ``size_y_um``), both
        ``thickness_um`` thick, their top face ``depth_um`` below the tissue top. What is not
        given keeps its value. Until this is called the emitter is a disc of radius
        500 um, 5 um thick, 100 um deep. The unscattered rays (the fields) follow it.
        ``get_design`` gives ``emitter`` (``is_default`` until it is set).
        """
        self.model.set_emitter(
            shape,
            size_x_um=size_x_um,
            size_y_um=size_y_um,
            radius_um=radius_um,
            thickness_um=thickness_um,
            depth_um=depth_um,
        )
        return {**self.get_design(), "warnings": phantom_warnings(self.model.state)}

    def get_scattered_collection(
        self,
        depths_um: list[float] | None = None,
        photons: int = PHOTONS,
        replicates: int = REPLICATES,
    ) -> dict:
        """How much of the light from the emitter in the tissue phantom arrives at each place of
        the design, at each depth: a Monte Carlo of scattering in the tissue, then a trace of
        the light that leaves its top through the coverslip, immersion, objective and what is
        behind it. Takes seconds per depth.

        ``depths_um`` are the emitter's depths (its top face); the emitter's own if left out.
        ``photons`` are emitted at each depth over ``replicates`` independent runs (each run's
        share rounded up to a power of two); their spread gives the standard errors.

        Each depth lists ``places`` in order along the axis: the objective front aperture
        (OFA), the objective back aperture (OBA: the light the objective collects), each
        element behind the objective ("<name> (element i)"), the image plane (inside its
        clear opening, past the housing of a named detector) and the detector if there is one.
        Each has ``fraction_of_emitted`` (of all the light, 4 pi) and ``fraction_of_oba`` (of
        the light leaving the objective), with standard errors: these are geometric, photons
        counted. ``with_losses`` gives the same light less the glass and coating losses behind
        the objective (each photon's reflection at each face at its own angle, absorption along
        its own path; the objective's own are not counted): ``of_emitted``, ``of_oba`` and
        ``range_of_oba``, the least and most by how a maker's coating does at an angle; null in
        front of the OBA and where a loss is not known (``losses_note`` says why). ``losses``
        is where the light leaving the objective is lost (as shares of it), ``escape`` the
        tissue's tally (shares of the light emitted: escaped by the top, lost by the sides or
        bottom, absorbed, totally reflected above the tissue, stopped by a window's rim;
        ``mean_scatter_count`` of the light escaping), and ``outside_fit`` the light outside
        the fit of a black box in the objective. ``notes`` say what was assumed; ``note`` why
        there is no result, if there is none.
        """
        result = self.model.compute_scattered_collection(
            depths_um, photons=photons, replicates=replicates
        )
        return {
            "phantom": result.phantom.name,
            "emitter": asdict(result.emitter),
            "objective": result.objective,
            "tissue_top_z_mm": None if result.tissue_top is None else result.tissue_top.z_mm,
            "coverslip": None if result.tissue_top is None else result.tissue_top.window or None,
            "depths": [
                {
                    "depth_um": each.depth_um,
                    "photons": each.photons,
                    "places": [
                        {
                            "place": place.place,
                            "z_mm": round(place.z_mm, 6),
                            "fraction_of_emitted": _share(place.fraction_of_emitted),
                            "fraction_of_oba": _share(place.fraction_of_oba),
                            "standard_error_of_emitted": _share(place.standard_error_of_emitted),
                            "standard_error_of_oba": _share(place.standard_error_of_oba),
                            "with_losses": {
                                "of_emitted": _share(place.with_losses.of_emitted),
                                "of_oba": _share(place.with_losses.of_oba),
                                "range_of_oba": [
                                    _share(value) for value in place.with_losses.range_of_oba
                                ],
                            },
                        }
                        for place in each.places
                    ],
                    "losses": {place: _share(share) for place, share in each.losses.items()},
                    "escape": {key: _share(value) for key, value in each.escape.items()},
                    "outside_fit": _share(each.outside_fit),
                    "losses_note": each.losses_reason,
                }
                for each in result.depths
            ],
            "notes": result.notes,
            "note": result.unavailable_reason,
        }

    def get_scattered_rays_at(
        self,
        depth_um: float | None = None,
        z_mm: float | None = None,
        element: int | str | None = None,
        apertures_mm: list[float] | None = None,
        photons: int = PHOTONS,
        replicates: int = REPLICATES,
        back_aperture_radius_mm: float | None = None,
    ) -> dict:
        """The light leaving the objective from the emitter in the tissue phantom, on a plane
        behind the objective: the share through centred circular apertures, and how it spreads
        in angle and radius there (Zinter & Levene 2011, Fig. 5b). Takes seconds.

        The plane is given once: ``z_mm`` on the bench, or the front of ``element`` (index or
        id); it must not be in front of the objective's back aperture (OBA). The rays are
        carried straight from the OBA to it: nothing between is traced (a note names it).
        ``depth_um`` is the emitter's depth (its own if left out); ``photons`` and
        ``replicates`` as for get_scattered_collection. Its runs are reused only within one
        process (a script's or the headless server's); over the window link each call may run
        the Monte Carlo again.

        ``apertures`` gives, for each diameter in ``apertures_mm``, ``fraction_of_oba`` (share
        of the light leaving the objective inside the circle, with ``standard_error``) and the
        paper's ``theta_f_deg``: tan theta_f = (D/2 - r_OBA) / distance, r_OBA being the clear
        radius of the objective's last surface (``back_aperture_radius_mm`` replaces it; a
        lens's clear radius is not its pupil's). ``angle_histogram`` (degrees to the axis)
        and ``radius_histogram`` (mm at the plane) give the shares per bin (``edges``).
        """
        settings: dict = {
            "aperture_diameters_mm": list(apertures_mm or []),
            "photons": photons,
            "replicates": replicates,
            "oba_radius_mm_override": back_aperture_radius_mm,
        }
        if element is not None:
            settings["element"] = self._element_index(element)
        if z_mm is not None:
            settings["z_mm"] = z_mm
        result = self.model.compute_scattered_rays_at(depth_um, **settings)
        return {
            "depth_um": result.depth_um,
            "plane": result.plane,
            "plane_z_mm": _share(result.plane_z_mm),
            "oba_z_mm": _share(result.oba_z_mm),
            "distance_mm": _share(result.distance_mm),
            "oba_radius_mm": _share(result.oba_radius_mm),
            "photons": result.photons,
            "rays_at_oba": result.rays_at_oba,
            "apertures": [
                {
                    "diameter_mm": each.diameter_mm,
                    "theta_f_deg": _share(each.theta_f_deg),
                    "fraction_of_oba": _share(each.fraction_of_oba),
                    "standard_error": _share(each.standard_error),
                }
                for each in result.apertures
            ],
            "angle_histogram": _histogram(result.angle_histogram),
            "radius_histogram": _histogram(result.radius_histogram),
            "notes": result.notes,
            "note": result.unavailable_reason,
        }

    def export_scattered_rays(
        self,
        path: str,
        depth_um: float | None = None,
        format: RayFormat = "npz",  # noqa: A002 (the name agents see)
        where: RayPlace = "tissue_top",
        photons: int = PHOTONS,
        seed: int = SEED,
    ) -> dict:
        """Write the rays of one Monte Carlo run of the tissue phantom to a file, with the seed,
        phantom and emitter. Takes seconds.

        ``where`` is "tissue_top" (the light leaving the tissue's top: x, y in mm from the
        axis, z = 0, directions L, M, N in the tissue with N > 0 up, nothing refracted) or
        "oba" (the same run's light leaving the objective's last surface; x, y from the axis,
        z from the objective's back, whose bench z is ``metadata["oba_z_mm"]``). ``format`` is
        "npz" (arrays and a metadata_json string; path ending .npz), "csv" (a "# {json}" line,
        then x_mm, y_mm, z_mm, L, M, N, scatter_count; .csv) or "zemax_dat" (OpticStudio's
        binary NSC Source File; .sdf or .dat; rays stepped back 1e-6 mm along their
        directions); another suffix, or a folder that does not exist, is refused before any
        work. For OpticStudio set the source's Power to
        ``zemax_source_power_w`` (the share of the light emitted in the file), its wavelength
        to the phantom's, and run with ray splitting and polarization off: the reflections
        above the tissue are already applied. ``photons`` is rounded up to a power of two.

        Returns ``path``, ``rays`` (in the file), ``emitted``, ``zemax_source_power_w`` and
        the ``metadata`` written.
        """
        written, metadata = self.model.export_scattered_rays(
            path, depth_um, format=format, where=where, photons=photons, seed=seed
        )
        emitted = metadata["emitted"]
        return {
            "path": str(written),
            "rays": int(round(metadata["zemax_source_power_w"] * emitted)),
            "emitted": emitted,
            "zemax_source_power_w": metadata["zemax_source_power_w"],
            "metadata": metadata,
        }
