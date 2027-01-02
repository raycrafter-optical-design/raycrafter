"""The agent tools for tolerancing (#252): the design's tolerance set, the tolerance analysis,
"what if" builds, and the report.

``DesignTools`` (``raycrafter.control.tools``) inherits them. The analysis and the report run
on a copy of the design in the background (``BACKGROUND_TOOL_NAMES``), so a run may change its
inputs (tolerances, errors included, compensators, wavelengths, Monte Carlo builds and seed)
without changing the design's saved set; ``set_tolerances`` and ``set_element_tolerances``
change the saved set. Every number comes from the core functions the report and ``Bench`` use
(``tolerance_analyses``, ``tolerance_advice``).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from raycrafter.control.tolerance_report_view import (
    ReportSnapshot,
    ReportSource,
    describe_open_report,
    without_builds,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.mount_presets import MOUNT_PRESETS
from raycrafter.core.perturbation import ERROR_KINDS, SOURCE_KEY, errors_from_plain
from raycrafter.core.state import OpticalState, state_to_dict
from raycrafter.core.tolerance_advice import advise, result_and_advice
from raycrafter.core.tolerance_analyses import evaluate_errors, run_tolerance_analysis
from raycrafter.core.tolerances import (
    VENDOR_TOLERANCES,
    tolerance_set_summary,
    with_tolerances,
)
from raycrafter.report.tolerance_report import build_tolerance_report


class ToleranceTools:
    """The tolerance set, analysis and report, for ``DesignTools`` to inherit."""

    model: OpticalModel
    # Where the front end keeps its latest tolerance report (set by the window's ``AgentLink``
    # and the MCP server); None: it keeps none.
    report_source: ReportSource | None = None

    if TYPE_CHECKING:  # provided by DesignTools

        def _element_index(self, element: int | str) -> int: ...

    def get_tolerances(self) -> dict:
        """The design's tolerance set, saved with it, every lens's and mirror's tolerances resolved.

        decentre_mm, tilt_deg and gap_mm are the mounting tolerances (± each) of every lens
        and mirror without its own; mount is the kind of mount with those values (null: the design's own)
        and mounts lists every kind, its basis saying which numbers are stated, derived or
        judged. lenses lists each lens's tolerances (decentre_mm, tilt_deg, gap_mm
        behind it, focal_length_percent, centre_thickness_mm, wedge_deg, turn_deg: a
        cylindrical or rectangular lens's turn about the axis, 0 for a round one) with the
        basis of each: set for the lens, the mounting default, or its vendor's spec (``vendors``,
        by kind of lens: singlet, doublet, small plano-convex; others are "assumed"; a
        beam_deviation_deg there is that of the light, turned into each lens's wedge).
        mirrors lists each mirror's (fold, scanning, curved, off-axis parabola) alike: its
        decentre is across and along the axis, turn_deg its turn in the mount about the axis;
        they are assumed, as no vendor states them.
        compensator_gaps are element indices whose gap behind is shimmed; with none and
        auto_pick_gap the analysis picks one. included_tolerances are the kinds of error
        drawn; wavelengths_nm the criterion's ([] = the largest field's); strehl_drop the loss
        the holder spec allows. error_kinds names the build errors evaluate_errors takes.
        """
        return {
            **tolerance_set_summary(self.model.state),
            "vendors": {
                vendor: {kind: spec.to_dict() for kind, spec in by_kind.items()}
                for vendor, by_kind in VENDOR_TOLERANCES.items()
            },
            "mounts": {key: preset.to_dict() for key, preset in MOUNT_PRESETS.items()},
            "error_kinds": list(ERROR_KINDS),
        }

    def set_tolerances(
        self,
        decentre_mm: float | None = None,
        tilt_deg: float | None = None,
        gap_mm: float | None = None,
        compensator_gaps: list[int] | None = None,
        auto_pick_gap: bool | None = None,
        included_tolerances: list[str] | None = None,
        monte_carlo_builds: int | None = None,
        seed: int | None = None,
        wavelengths_nm: list[float] | None = None,
        strehl_drop: float | None = None,
        source_decentre_mm: float | None = None,
        source_tilt_deg: float | None = None,
        source_gap_mm: float | None = None,
        mount: str | None = None,
        return_mirror_tilt_deg: float | None = None,
        objective_decentre_mm: float | None = None,
        assemblies_as_one: bool | None = None,
        mirror_coarse_tilt_deg: float | None = None,
        mirror_fine_tilt_deg: float | None = None,
    ) -> dict:
        """Change the design's saved tolerance set; what is left out stays as it is.

        decentre_mm, tilt_deg (degrees: 3 arcminutes is 0.05) and gap_mm are the mounting
        tolerances of every lens without its own (decentre and gap: of every mirror too).
        mirror_coarse_tilt_deg and mirror_fine_tilt_deg: how far a mirror's angles are left off after
        coarse alignment only (10 arcminutes) and after fine alignment (3); results are given for both,
        and finer may be possible, depending on skill and equipment. mount sets
        decentre_mm, tilt_deg and gap_mm by kind of mount:
        thorlabs_parts (the default: SM lens tubes) or
        custom_machined (bores and holders); one given too replaces the mount's. compensator_gaps: element indices whose
        gap behind is shimmed at assembly ([] for none: the image plane alone is refocused,
        unless auto_pick_gap). source_decentre_mm, source_tilt_deg and source_gap_mm: the
        placing of the source (scanner, input beam or object): across the axis, turned, and
        its distance to the first lens. return_mirror_tilt_deg: the tilt of the mirror that
        sends the light back (send_light_back), about x and y. objective_decentre_mm: how far an
        objective may be off the axis (1), in place of decentre_mm. assemblies_as_one: true to move each assembly of
        lenses as one body, its lenses off by less against each other. included_tolerances: any
        of decentre_mm, tilt_deg, gap_mm, focal_length_percent, centre_thickness_mm, wedge_deg, turn_deg, and source
        (its placing). monte_carlo_builds 0 (none) to 20000.
        Returns get_tolerances.
        """
        self.model.set_tolerances(
            decentre_mm=decentre_mm,
            tilt_deg=tilt_deg,
            gap_mm=gap_mm,
            compensator_gaps=compensator_gaps,
            auto_pick_gap=auto_pick_gap,
            included_tolerances=included_tolerances,
            monte_carlo_builds=monte_carlo_builds,
            seed=seed,
            wavelengths_nm=wavelengths_nm,
            strehl_drop=strehl_drop,
            source_decentre_mm=source_decentre_mm,
            source_tilt_deg=source_tilt_deg,
            source_gap_mm=source_gap_mm,
            mount=mount,
            return_mirror_tilt_deg=return_mirror_tilt_deg,
            objective_decentre_mm=objective_decentre_mm,
            assemblies_as_one=assemblies_as_one,
            mirror_coarse_tilt_deg=mirror_coarse_tilt_deg,
            mirror_fine_tilt_deg=mirror_fine_tilt_deg,
        )
        return self.get_tolerances()

    def set_element_tolerances(
        self,
        element: int | str,
        reset: bool = False,
        decentre_mm: float | None = None,
        tilt_deg: float | None = None,
        gap_mm: float | None = None,
        focal_length_percent: float | None = None,
        centre_thickness_mm: float | None = None,
        wedge_deg: float | None = None,
        turn_deg: float | None = None,
    ) -> dict:
        """Give one lens or mirror (index or id) its own tolerances, saved with the design; a value
        left out keeps what it has. reset first clears its own values, so it takes the
        defaults (mounting and vendor) for every one not given. 0 means that error is left
        out for this part. turn_deg (about the axis) counts only for a cylindrical or
        rectangular lens and for a mirror not square to the axis. A mirror has no
        centre_thickness_mm or wedge_deg, and a flat one no focal_length_percent.
        The mirror that sends the light back (send_light_back) has tilt_deg
        alone. Returns get_tolerances.
        """
        self.model.set_element_tolerances(
            self._element_index(element),
            reset,
            decentre_mm=decentre_mm,
            tilt_deg=tilt_deg,
            gap_mm=gap_mm,
            focal_length_percent=focal_length_percent,
            centre_thickness_mm=centre_thickness_mm,
            wedge_deg=wedge_deg,
            turn_deg=turn_deg,
        )
        return self.get_tolerances()

    def run_tolerance_analysis(
        self,
        monte_carlo: bool = True,
        monte_carlo_builds: int | None = None,
        seed: int | None = None,
        compensator_gaps: list[int] | None = None,
        auto_pick_gap: bool | None = None,
        included_tolerances: list[str] | None = None,
        wavelengths_nm: list[float] | None = None,
        decentre_mm: float | None = None,
        tilt_deg: float | None = None,
        gap_mm: float | None = None,
        strehl_drop: float | None = None,
        element_tolerances: dict[str, dict] | None = None,
        include_builds: bool = False,
        source_decentre_mm: float | None = None,
        source_tilt_deg: float | None = None,
        source_gap_mm: float | None = None,
        mount: str | None = None,
        return_mirror_tilt_deg: float | None = None,
        objective_decentre_mm: float | None = None,
        assemblies_as_one: bool | None = None,
        mirror_coarse_tilt_deg: float | None = None,
        mirror_fine_tilt_deg: float | None = None,
    ) -> dict:
        """The tolerance analysis of the design: how good a real build is, what drives the
        losses and what to do about it. Slow: about a second per error for the sensitivity
        and holder spec, and 0.1 to 0.4 s per Monte Carlo build (minutes for the default 500;
        use fewer builds, or monte_carlo=false, for a quick look); with wide beams on curved mirrors
        1 s or more a build. The builds are made twice if the angles of mirrors matter
        (fine_alignment), and up to 40 are traced again after each adjustment tried (adjustments).
        This call waits for the result, and an MCP client usually gives up after about a minute: keep
        it to runs under
        about 30 s (monte_carlo=false, or about 50 builds), and for a longer one use
        start_tolerance_analysis (same arguments), tolerance_status and tolerance_result.

        Runs with the design's saved tolerance set (get_tolerances), changed for this run
        only by any argument given (as set_tolerances; element_tolerances maps an element
        index to set_element_tolerances' values, e.g. {"2": {"decentre_mm": 0.02}}).

        The result: advice (the verdict: quality, nine_in_ten_strehl, holders with status
        must / care / relaxed, shims with the gap change covering 90 and 95 % of builds (helps
        false: it need not be adjustable; at_limit_share: builds at the end of the range tried),
        focal-plane tilt and edge defocus, image shift, refocus_range_90_um: the focus travel
        from where the build puts the image plane; ignores_field_curvature: true if each scan point was
        judged at its own best focus, so that field curvature and tilt do not count, false if all
        were on one flat plane; other_way_nine_in_ten and other_way_median: the builds judged the
        other way of those two; bow_at_sample_90_um: how far the foci of the scan spread in the sample
        in 9 builds in 10, null where no mirror scans),
        adjustments (which few parts to make adjustable, travel and precision in degrees or mm, and
        what builds then reach; null if builds lose too little to ask), fine_alignment (as
        monte_carlo, which has the mirrors' angles as coarse alignment leaves them, but after fine
        alignment; null where it would change little; advice has fine_nine_in_ten and fine_median),
        sensitivity (each
        error alone at ± its tolerance, costliest first: strehl_change with the compensators
        and refocus_only_strehl_change, focal_tilt_mrad, axis_image_shift_um, ...),
        holder_spec (each error's limit for a drop of strehl_drop; null = none within 16x),
        monte_carlo (percentiles, yield, min, max of each quantity; every build's values
        with include_builds), nominal (the design, per field), compensator_gaps, field_grid,
        tolerance_set (as used). Strehl ratios are the worst over 13 field points (5 with one scanner).
        """
        state = self.changed_design(
            dict(
                monte_carlo_builds=monte_carlo_builds,
                seed=seed,
                compensator_gaps=compensator_gaps,
                auto_pick_gap=auto_pick_gap,
                included_tolerances=included_tolerances,
                wavelengths_nm=wavelengths_nm,
                decentre_mm=decentre_mm,
                tilt_deg=tilt_deg,
                gap_mm=gap_mm,
                strehl_drop=strehl_drop,
                source_decentre_mm=source_decentre_mm,
                source_tilt_deg=source_tilt_deg,
                source_gap_mm=source_gap_mm,
                mount=mount,
                return_mirror_tilt_deg=return_mirror_tilt_deg,
                objective_decentre_mm=objective_decentre_mm,
                assemblies_as_one=assemblies_as_one,
                mirror_coarse_tilt_deg=mirror_coarse_tilt_deg,
                mirror_fine_tilt_deg=mirror_fine_tilt_deg,
            ),
            element_tolerances,
        )
        data = result_and_advice(run_tolerance_analysis(state, monte_carlo=monte_carlo))
        return data if include_builds else without_builds(data)

    def get_open_tolerance_report(self, include_builds: bool = False) -> dict:
        """The tolerance report the user has in front of them, to discuss it and plan changes
        with them. Nothing is run (instant). In the window it is the last tolerance analysis
        that finished in this session (Analyse > Tolerance analysis) or the saved report the
        user has since reopened (Analyse > Saved tolerance reports, also after a restart);
        with no window open, this server's last finished start_tolerance_analysis job. A saved
        report made by an earlier version of RayCrafter holds no numbers: report_open is then
        false, and message says so. made_at, title and report_file say which report this is.

        report_open false: there is none (message says what to do, or that a run is under way).
        Otherwise stale true means the design or its tolerance set has changed since the report
        was made, so its numbers describe an earlier design: stale_reason says what changed;
        say so to the user before relying on them, and offer a new run. running: a newer
        analysis is under way. result is exactly what run_tolerance_analysis returns:
        tolerance_set (every setting used: each lens's and mirror's tolerances, compensators,
        builds, seed, wavelengths, strehl_drop), checked_parts (every part on the bench: the
        errors tried on it, those not tried, and taken_as_perfect: the result says nothing of
        how well such a part must be placed, so tell the user), advice (verdict, holders to tighten or relax, shims;
        design_is_blurred true: no error can lower the Strehl ratio further, so holders
        called relaxed are really unknown),
        sensitivity (each error's cost, worst first), holder_spec, nominal and monte_carlo
        (percentiles, yield, min, max). include_builds adds every build's values
        (monte_carlo.per_build): long, only if you need them.
        """
        snapshot = self.report_source() if self.report_source is not None else ReportSnapshot()
        return describe_open_report(snapshot, state_to_dict(self.model.state), include_builds)

    def evaluate_errors(
        self, errors: dict[str, dict[str, float]], compensator_gaps: list[int] | None = None
    ) -> dict:
        """What if: one build with the given errors, against the design, both with the same
        compensators (the image plane refocused, and compensator_gaps shimmed: by default the
        saved set's; [] for refocus alone).

        errors maps an element index to its errors (error_kinds of get_tolerances), e.g. lens
        2 decentred 80 um in y and tilted 5 arcminutes about x:
        {"2": {"decentre_y_mm": 0.08, "tilt_x_deg": 0.0833}}. The key "source" is the source
        (scanner, input beam or object): its decentre_x/y_mm, tilt_x/y_deg, and gap_mm (its
        distance to the first lens, longer by). A mirror is moved, tipped and turned while the
        rest stays put; decentre_z_mm moves it, or a lens, alone along the axis. The result has design and build
        (worst_strehl and each of the 13 fields' Strehl ratio and RMS wavefront error, the
        focal plane's tilt and P-V, where the axis is imaged, gap_changes_mm),
        worst_strehl_change, refocus_um (focus travel: the image plane moved from where the
        build puts it, i.e. the change of its distance behind the last element),
        object_change_um (a design that magnifies: how far the object is moved from where the build
        puts it, to focus),
        image_plane_shift_um (where it ends up, from the design's), axis_image_shift_um and
        field_scale_change_percent.
        """
        state = self.model.state
        indexed = {
            key if key == SOURCE_KEY else self._element_index(_reference(key)): values
            for key, values in errors.items()
        }
        return evaluate_errors(state, errors_from_plain(indexed), compensator_gaps)

    def write_tolerance_report(
        self,
        path: str,
        title: str = "",
        monte_carlo: bool = True,
        monte_carlo_builds: int | None = None,
        seed: int | None = None,
        compensator_gaps: list[int] | None = None,
        auto_pick_gap: bool | None = None,
    ) -> dict:
        """Run the tolerance analysis (as run_tolerance_analysis, with the saved set changed
        by any argument given) and write its report, a self-contained HTML page for whoever
        builds the design, to path (.html). Returns the path and the advice."""
        target = Path(path).expanduser()
        if target.suffix.lower() not in (".html", ".htm"):
            raise ValueError("The report is an HTML page: give a path ending in .html")
        state = self.changed_design(
            dict(
                monte_carlo_builds=monte_carlo_builds,
                seed=seed,
                compensator_gaps=compensator_gaps,
                auto_pick_gap=auto_pick_gap,
            ),
            None,
        )
        result = run_tolerance_analysis(state, monte_carlo=monte_carlo)
        try:
            target.write_text(build_tolerance_report(result, title, state), encoding="utf-8")
        except OSError as error:
            raise ValueError(f"Could not write {target}: {error}") from error
        return {"path": str(target), "advice": advise(result).to_dict()}

    def changed_design(
        self, settings: dict, element_tolerances: dict[str, dict] | None
    ) -> OpticalState:
        """The design with its tolerance set changed for one run (``with_tolerances``)."""
        given = {name: value for name, value in settings.items() if value is not None}
        elements = {
            self._element_index(_reference(key)): values
            for key, values in (element_tolerances or {}).items()
        }
        return with_tolerances(self.model.state, given, elements)


def _reference(key: int | str) -> int | str:
    """An element given as a key of JSON (always text): an index if it is a number, else an
    id."""
    if isinstance(key, str) and key.strip().lstrip("-").isdigit():
        return int(key)
    return key
