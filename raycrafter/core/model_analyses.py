"""The analyses of the bench, for ``OpticalModel`` to inherit.

Each method is a one-line wrapper of a function of the state in the module its docstring
names. The analyses of the image plane follow the evaluation plane (``evaluated_state``).
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

from raycrafter.core import (
    alignment_card,
    analysis,
    availability,
    beam_crossing,
    clear_aperture,
    collection,
    collimation,
    cylinder_focus,
    dispersion,
    distortion,
    evaluation_plane,
    field_sweep,
    focal_rays,
    focus_curves,
    focusing,
    footprint_diagram,
    light_guide_image,
    light_on_target,
    light_sheet,
    mtf,
    overlays,
    phantom_settings,
    polarisation,
    polychromatic,
    scan_map,
    scattered_collection,
    scattered_rays_at,
    scene,
    star_field,
    star_test,
    transmission,
    two_photon,
    vignetting,
    wavefront,
    wavefront_map,
    wavefront_results,
    zernike,
)
from raycrafter.core.aim_memory import (
    AimMemory,
)
from raycrafter.core.spots import SpotResult
from raycrafter.core.state import (
    ElementRef,
    OpticalState,
)
from raycrafter.lenscatalog.catalog import LensCatalog


class ModelAnalyses:
    """The analyses of the model's design: read only, they change nothing."""

    state: OpticalState
    catalog: LensCatalog
    aim_memory: AimMemory

    def stop_clipped_by(self) -> int | None:
        """What cuts the on-axis light before the stop (``analysis.stop_clipped_by``)."""
        return analysis.stop_clipped_by(self.state)

    def compute_light_outside_clear(self) -> list[clear_aperture.LightOutside]:
        """Light outside the lenses' stated clear apertures (``clear_aperture.light_outside``)."""
        return clear_aperture.light_outside(self.state)

    def compute_scattered_collection(
        self, depths_um: Sequence[float] | None = None, **sampling: Any
    ) -> scattered_collection.ScatteredCollection:
        """The phantom's light arriving at each place, at each depth
        (``scattered_collection.compute_scattered_collection``, on the design's phantom and
        emitter, ``phantom_settings.design_phantom``)."""
        phantom, emitter = phantom_settings.design_phantom(self.state)
        return scattered_collection.compute_scattered_collection(
            self.state, phantom, emitter, depths_um, catalog=self.catalog, **sampling
        )

    def compute_scattered_rays_at(
        self, depth_um: float | None = None, **settings: Any
    ) -> scattered_rays_at.RaysAtPlane:
        """The phantom's light at a plane behind the objective
        (``scattered_rays_at.scattered_rays_at`` on the design's phantom and emitter)."""
        phantom, emitter = phantom_settings.design_phantom(self.state)
        depth = emitter.depth_um if depth_um is None else depth_um
        return scattered_rays_at.scattered_rays_at(self.state, phantom, emitter, depth, **settings)

    def source_image_z(self) -> float | None:
        """Where the source plane is imaged (see ``focusing.source_image_z``)."""
        return focusing.source_image_z(self.state)

    def trace_fast(
        self,
        detector_ray_count: int = 0,
        ray_count: int | None = None,
        exact_lit_pupil: bool = True,
        fan_along: str = "y",
        spots_within_s: float | None = None,
        from_memory: bool = False,
    ) -> analysis.FastTrace:
        """Every field's spot and rays, and the first-order summary (``analysis.trace_fast``).

        ``from_memory`` starts aiming at a filled stop from the last trace, for the window's
        redraws: quicker, but see ``AimMemory``. The default is as the design opened afresh."""
        if not from_memory:
            self.aim_memory = AimMemory()
        return analysis.trace_fast(
            self.state,
            detector_ray_count,
            self.aim_memory,
            ray_count=ray_count,
            exact_lit_pupil=exact_lit_pupil,
            fan_along=fan_along,
            spots_within_s=spots_within_s,
        )

    def trace_at_evaluation_plane(
        self,
        spot_rings: int = analysis.SPOT_RINGS,
        exact_lit_pupil: bool = True,
        spots_within_s: float | None = None,
        from_memory: bool = False,
    ) -> analysis.FastTrace:
        """Every field's spot at the evaluation plane (``analysis.trace_fast`` of
        ``evaluated_state``); the same as ``trace_fast`` while it is the image plane.
        ``from_memory``: as for ``trace_fast``."""
        if not from_memory:
            self.aim_memory = AimMemory()
        return analysis.trace_fast(
            self.evaluated_state(),
            0,
            self.aim_memory,
            spot_rings,
            exact_lit_pupil=exact_lit_pupil,
            spots_within_s=spots_within_s,
        )

    def evaluated_state(self) -> OpticalState:
        """The design the analyses that follow the evaluation plane are given
        (``evaluation_plane.evaluated_state``)."""
        return evaluation_plane.evaluated_state(self.state)

    def evaluation_z(self) -> float | None:
        """z (mm) of the evaluation plane in use; None while it is the image plane
        (``evaluation_plane.evaluation_z``)."""
        return evaluation_plane.evaluation_z(self.state)

    def compute_detector(self) -> list[analysis.DetectorLight]:
        """Each field's light at the detector (see ``analysis.compute_detector``)."""
        return analysis.compute_detector(self.state)

    def compute_section_summaries(self) -> cylinder_focus.SectionSummaries | None:
        """First-order properties of both sections, with a cylindrical lens
        (``cylinder_focus.section_summaries``)."""
        return cylinder_focus.section_summaries(self.state)

    def compute_f_number(self) -> analysis.FNumberResult | None:
        """f-number from the transmitted beam (see ``analysis.compute_f_number``)."""
        return analysis.compute_f_number(self.state)

    def build_scene(self, show_cube_ways: bool = True) -> scene.Scene:
        """The bench as 3D geometry, for the 3D views (``scene.build_scene``)."""
        return scene.build_scene(self.state, show_cube_ways)

    def compute_core_image(self) -> light_guide_image.CoreImage:
        """The image of the light guide's core at the evaluation plane
        (``light_guide_image.compute_core_image``)."""
        return light_guide_image.compute_core_image(self.evaluated_state())

    def compute_core_on_detector(self) -> list[analysis.DetectorLight]:
        """The light guide's core at the detector, per wavelength
        (``light_guide_image.compute_core_on_detector``)."""
        return light_guide_image.compute_core_on_detector(self.state)

    def unavailable_analyses(self, selected_spot: SpotResult | None = None) -> dict[str, str]:
        """Why analyses mean nothing for this design (``availability.unavailable_reasons``)."""
        return availability.unavailable_reasons(self.evaluated_state(), selected_spot)

    def compute_through_focus(
        self, evaluated_trace: analysis.FastTrace | None = None
    ) -> focus_curves.ThroughFocusResult:
        """RMS radius against image plane position, at the evaluation plane
        (``focus_curves.compute_through_focus``). ``evaluated_trace`` is a trace already made
        at the evaluation plane (``trace_at_evaluation_plane``), to spare tracing it again."""
        if evaluated_trace is None:
            evaluated_trace = self.trace_at_evaluation_plane()
        return focus_curves.compute_through_focus(self.evaluated_state(), evaluated_trace)

    def compute_ray_fan(self) -> analysis.RayFanResult:
        """Transverse ray aberration (see ``analysis.compute_ray_fan``)."""
        return analysis.compute_ray_fan(self.evaluated_state())

    def compute_mtf(
        self, geometric: bool = False, frequencies: Sequence[float] | None = None
    ) -> mtf.MtfResult:
        """The MTF of the selected field, or its geometric MTF (see ``mtf.compute_mtf``)."""
        return mtf.compute_mtf(self.evaluated_state(), geometric=geometric, frequencies=frequencies)

    def compute_field_curvature(self) -> focus_curves.FieldCurvatureResult:
        """Best focus against field angle (see ``focus_curves.compute_field_curvature``)."""
        return focus_curves.compute_field_curvature(self.evaluated_state())

    def compute_distortion(
        self, reference: str = "chief_ray", mapping: str = "f-tan"
    ) -> distortion.DistortionResult:
        """Grid distortion of points or beam angles (``distortion.compute_distortion``)."""
        return distortion.compute_distortion(self.evaluated_state(), reference, mapping=mapping)

    def compute_focal_rays(
        self, field_index: int | None = None, fan_rays: int = focal_rays.FAN_RAYS
    ) -> focal_rays.FocalRaysResult:
        """The rays near the image plane by wavelength (``focal_rays.compute_focal_rays``)."""
        return focal_rays.compute_focal_rays(self.evaluated_state(), field_index, fan_rays)

    def compute_annotations(self) -> overlays.Annotations:
        """The teaching overlays (see ``overlays.compute_annotations``)."""
        return overlays.compute_annotations(self.state)

    def is_nearly_afocal(self, output: collimation.CollimationResult | None = None) -> bool:
        """True if the design is afocal but for a little (``availability.design_is_nearly_afocal``)."""
        return availability.design_is_nearly_afocal(self.state, output)

    def compute_collimation(self) -> collimation.CollimationResult:
        """The light leaving the last lens (see ``collimation.compute_collimation``)."""
        return collimation.compute_collimation(self.state)

    def compute_transmission(
        self, leave_out: Collection[int] = ()
    ) -> transmission.TransmissionResult:
        """What the glass and surfaces pass (``transmission.compute_transmission``)."""
        return transmission.compute_transmission(
            self.state, catalog=self.catalog, leave_out=leave_out
        )

    def compute_polarisation(self) -> list[polarisation.PolarisationResult]:
        """The light's polarisation behind each part, at each of the fields' wavelengths
        (``polarisation.compute_all_wavelengths``); empty if nothing is polarised."""
        if not polarisation.is_followed(self.state):
            return []
        return polarisation.compute_all_wavelengths(self.state)

    def compute_collection(
        self, replicates: int = collection.REPLICATES
    ) -> collection.CollectionResult:
        """Of the light the objective collects, the share delivered to the detector
        (``collection.compute_collection``)."""
        return collection.compute_collection(self.state, self.catalog, replicates)

    def compute_light_on_target(self) -> light_on_target.LightOnTarget:
        """How much of the selected beam's light lands on the detector, or on the image plane without
        one (``light_on_target.compute_light_on_target``)."""
        return light_on_target.compute_light_on_target(self.state, catalog=self.catalog)

    def compute_transmission_spectrum(
        self, leave_out: Collection[int] = ()
    ) -> transmission.TransmissionSpectrum:
        """Transmission against wavelength (``transmission.compute_transmission_spectrum``)."""
        return transmission.compute_transmission_spectrum(
            self.state, catalog=self.catalog, leave_out=leave_out
        )

    def compute_dispersion(self) -> dispersion.DispersionResult:
        """The GDD of the glass (``dispersion.compute_dispersion``)."""
        return dispersion.compute_dispersion(self.state)

    def compute_dispersion_spectrum(self) -> dispersion.DispersionSpectrum:
        """GDD against wavelength (``dispersion.compute_dispersion_spectrum``)."""
        return dispersion.compute_dispersion_spectrum(self.state)

    def compute_vignetting(
        self, max_angle_deg: float | None = None, points: int = vignetting.VIGNETTING_POINTS
    ) -> vignetting.VignettingResult:
        """Light lost against field angle (see ``vignetting.compute_vignetting``)."""
        return vignetting.compute_vignetting(self.evaluated_state(), max_angle_deg, points)

    def compute_psf(self, focal_length_mm: float | None = None) -> wavefront_results.PsfResult:
        """The selected field's PSF (see ``wavefront_results.compute_psf``)."""
        return wavefront_results.compute_psf(
            self.evaluated_state(), focal_length_mm=focal_length_mm
        )

    def compute_two_photon_spot(self) -> two_photon.TwoPhotonSpot:
        """The selected field's two-photon spot (``two_photon.compute_two_photon_spot``)."""
        return two_photon.compute_two_photon_spot(self.evaluated_state())

    def prepare_two_photon_spot(self) -> two_photon.TwoPhotonSpotPlan:
        """Its light, traced: ``two_photon.finish_two_photon_spot`` does the rest."""
        return two_photon.prepare_two_photon_spot(self.evaluated_state())

    def compute_two_photon_scan(
        self, max_angle_deg: float | None = None, points: int = two_photon.SCAN_POINTS
    ) -> two_photon.TwoPhotonScan:
        """The two-photon spot across the scan (``two_photon.compute_two_photon_scan``)."""
        return two_photon.compute_two_photon_scan(self.evaluated_state(), max_angle_deg, points)

    def prepare_two_photon_scan(self) -> two_photon.TwoPhotonScanPlan:
        """Its light, traced: ``two_photon.finish_two_photon_scan`` does the rest."""
        return two_photon.prepare_two_photon_scan(self.evaluated_state())

    def compute_light_sheet(self) -> light_sheet.LightSheetResult:
        """The selected field's light sheet across a line focus
        (``light_sheet.compute_light_sheet``)."""
        return light_sheet.compute_light_sheet(self.evaluated_state())

    def prepare_light_sheet(self) -> light_sheet.LightSheetPlan:
        """The selected field's light sheet traced, its sums left to do
        (``light_sheet.prepare_light_sheet``)."""
        return light_sheet.prepare_light_sheet(self.evaluated_state())

    def compute_star_field(
        self, width_deg: float | None = None, magnification: float | None = None
    ) -> star_field.StarFieldResult:
        """A field of stars as the design images them (``star_field.compute_star_field``)."""
        return star_field.compute_star_field(self.state, width_deg, magnification)

    def compute_star_test(
        self, largest_defocus_waves: float = star_test.DEFAULT_LARGEST_DEFOCUS_WAVES
    ) -> star_test.StarTestResult:
        """One star in and out of focus, from the PSF (``star_test.compute_star_test``)."""
        return star_test.compute_star_test(self.state, largest_defocus_waves)

    def compute_wavefront_vs_field(
        self, max_angle_deg: float | None = None, points: int = wavefront.WAVEFRONT_POINTS
    ) -> wavefront_results.WavefrontVsFieldResult:
        """Strehl and wavefront error across the field
        (``wavefront_results.compute_wavefront_vs_field``)."""
        return wavefront_results.compute_wavefront_vs_field(
            self.evaluated_state(), max_angle_deg, points
        )

    def compute_scan_map(self, points: int = scan_map.GRID_SIZES[0]) -> scan_map.ScanMapResult:
        """Strehl and wavefront error over both scan angles (``scan_map.compute_scan_map``)."""
        return scan_map.compute_scan_map(self.evaluated_state(), points)

    def compute_wavefront_map(self) -> wavefront_map.WavefrontMapResult:
        """The selected field's OPD across its pupil (``wavefront_map.compute_wavefront_map``)."""
        return wavefront_map.compute_wavefront_map(self.evaluated_state())

    def compute_zernike(self) -> zernike.ZernikeResult:
        """The selected field's first 21 Zernike terms (``zernike.compute_zernike``)."""
        return zernike.compute_zernike(self.evaluated_state())

    def compute_opd_fan(self) -> wavefront_map.OpdFanResult:
        """The selected field's OPD fans (``wavefront_map.compute_opd_fan``)."""
        return wavefront_map.compute_opd_fan(self.evaluated_state())

    def compute_polychromatic_spot(
        self, field_index: int | None = None
    ) -> polychromatic.PolychromaticSpotResult:
        """The spot at all wavelengths (``polychromatic.compute_polychromatic_spot``)."""
        return polychromatic.compute_polychromatic_spot(self.evaluated_state(), field_index)

    def compute_polychromatic_mtf(
        self, field_index: int | None = None, geometric: bool = False
    ) -> polychromatic.PolychromaticMtfResult:
        """The MTF for all wavelengths (``polychromatic.compute_polychromatic_mtf``)."""
        return polychromatic.compute_polychromatic_mtf(
            self.evaluated_state(), field_index, geometric
        )

    def compute_focal_shift(
        self, field_index: int | None = None, points: int = polychromatic.FOCAL_SHIFT_POINTS
    ) -> polychromatic.FocalShiftResult:
        """Best focus against wavelength (``polychromatic.compute_focal_shift``)."""
        return polychromatic.compute_focal_shift(self.evaluated_state(), field_index, points)

    def compute_beam_crossing(self) -> beam_crossing.BeamCrossingResult:
        """Where scanned beams cross behind the lenses
        (``beam_crossing.compute_beam_crossing``)."""
        return beam_crossing.compute_beam_crossing(self.state)

    def compute_back_aperture(
        self,
        element_index: int | None = None,
        max_angle_deg: float | None = None,
        points: int = field_sweep.FOOTPRINT_POINTS,
    ) -> field_sweep.BackApertureResult:
        """The beams on the back aperture (see ``field_sweep.compute_back_aperture``)."""
        return field_sweep.compute_back_aperture(self.state, element_index, max_angle_deg, points)

    def compute_footprint_diagram(
        self,
        element: ElementRef | None = None,
        surface: int | None = None,
        fields: Sequence[int] | None = None,
        wavelengths_nm: Sequence[float] | None = None,
    ) -> footprint_diagram.FootprintDiagramResult:
        """Every field's rays on one surface (see ``footprint_diagram``)."""
        return footprint_diagram.compute_footprint_diagram(
            self.state, element, surface, fields, wavelengths_nm
        )

    def compute_alignment_card(
        self, plane: str | None = None, total_rays: int = alignment_card.SETTLED_TOTAL_RAYS
    ) -> alignment_card.AlignmentCardResult:
        """The light on an alignment card held at a plane (``alignment_card``)."""
        return alignment_card.compute_alignment_card(self.state, plane, total_rays)

    def compute_footprint(
        self, max_angle_deg: float | None = None, points: int = field_sweep.FOOTPRINT_POINTS
    ) -> field_sweep.FootprintResult:
        """Where the light lands, and the field of view (``field_sweep.compute_footprint``)."""
        return field_sweep.compute_footprint(self.evaluated_state(), max_angle_deg, points)

    def compute_rms_vs_field(
        self, max_angle_deg: float | None = None, points: int = field_sweep.RMS_VS_FIELD_POINTS
    ) -> field_sweep.RmsVsFieldResult:
        """RMS spot radius against angle (see ``field_sweep.compute_rms_vs_field``)."""
        return field_sweep.compute_rms_vs_field(self.evaluated_state(), max_angle_deg, points)
