"""The agent tools for the detector, the sensor on the image plane.

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from
that module to keep it a manageable size.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from raycrafter.control.analysis_tools import orientation_key
from raycrafter.core.detector_parts import detector_parts, housing_from_plain, part_of
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import Detector


def detector_properties(detector: Detector | None) -> dict | None:
    """The detector's settings, with the sizes of its shape and, for a named one, how far in
    front of the image plane its housing begins; None if there is none."""
    if detector is None:
        return None
    part = part_of(detector)
    keys = ["diameter_mm"] if detector.shape == "round" else ["width_mm", "height_mm"]
    return {
        "shape": str(detector.shape),
        **{key: getattr(detector, key) for key in keys},
        "acceptance_na": detector.acceptance_na,
        "acceptance_half_angle_deg": detector.acceptance_half_angle_deg,
        "part_number": detector.part_number,
        "name": detector.name,
        "housing": None
        if part is None
        else {
            "active_depth_mm": part.active_depth_mm,
            "front_width_mm": part.front_width_mm,
            "openings": [asdict(opening) for opening in part.openings],
            **({} if part.window is None else {"window": asdict(part.window)}),
        },
        "housing_front_mm": None if part is None else part.active_depth_mm,
        "housing_front_is_known": None if part is None else part.active_depth_is_known,
    }


class DetectorTools:
    """Adding, changing and reading the detector, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

    def get_detector(self) -> dict:
        """The detector and how much of each field's light lands on it.

        ``detector`` is null if there is none, and ``fields`` is then empty. Otherwise each
        field has ``fraction_on_detector`` (0 to 1): the share of the light launched that
        lands on the active area, so light cut off by a lens rim, an aperture or the housing
        of a named detector counts as lost. The light is taken to be uniform across each beam or cone, with no losses in
        the glass; the fraction is good to about 0.005.
        """
        detector = self.model.state.detector
        light = [] if detector is None else self.model.compute_detector()
        return {
            "detector": detector_properties(detector),
            "image_z_mm": round(self.model.state.image_z, 4),
            **orientation_key(self.model.state),
            "fields": [
                {"field_index": index, "fraction_on_detector": round(each.fraction, 4)}
                for index, each in enumerate(light)
            ],
        }

    def list_detectors(self) -> dict:
        """The makers' detectors ``set_detector`` can place by ``part_number``.

        Each has its ``maker``, ``description``, ``shape`` and size, ``wavelength_range_nm``,
        ``active_depth_mm`` (how far the active area is behind the housing's front;
        ``active_depth_is_known`` false: derived, not stated by the maker),
        ``acceptance_angle_deg`` (the maker's, in full; null: not stated), ``openings`` (the round holes in front
        of the active area, by depth behind the front), ``notes`` (what is not known: tell the
        user) and ``sources`` (where each number is from).
        """
        return {"detectors": [asdict(part) for part in detector_parts().values()]}

    def set_detector(
        self,
        shape: str | None = None,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
        acceptance_na: float | None = None,
        acceptance_half_angle_deg: float | None = None,
        part_number: str | None = None,
        housing: dict | None = None,
        name: str | None = None,
    ) -> dict:
        """Put a detector on the image plane, or change the one there.

        It is centred on the axis and moves with the image plane (see ``set_image_z``).
        ``shape`` is "round" (give ``diameter_mm``) or "rectangle" (``width_mm`` along x,
        ``height_mm`` along y); it can be left out if the sizes say which. What is not given
        keeps its value; a new detector is round, 10 mm across, and takes light at any angle.

        ``acceptance_na`` makes it take light only up to that NA, n sin(theta) with theta a
        ray's angle to the axis in the image medium, as a fibre's face at the image does (0
        for none). The light on it (``get_detector``) and the light delivered then count
        only those rays.

        ``acceptance_half_angle_deg`` (more than 0, at most 90; 0 for none) makes it take only
        rays within that angle of its normal, the axis: a recessed photocathode. It combines
        with ``acceptance_na``.

        ``part_number`` chooses a maker's detector (one of ``list_detectors``, e.g. "PDA45"):
        its shape and size are then fixed, and the openings of its housing clip the light on it.
        The housing begins ``housing_front_mm`` in front of the image plane
        (``housing_front_is_known`` false: derived, not stated by the maker; tell the user); keep
        lenses out of it (``get_summary`` warns). "custom" frees the shape and size again.

        A custom detector can have a ``housing`` of its own, which clips the light likewise: give
        ``active_depth_mm`` (the active area behind the housing's front), ``front_width_mm`` and
        ``openings``, front to back, each with ``from_mm``, ``to_mm`` (behind the front) and
        ``diameter_mm``. ``name`` is what a custom one is called ("": its usual name).
        """
        self.model.set_detector(
            shape,
            diameter_mm,
            width_mm,
            height_mm,
            acceptance_na,
            acceptance_half_angle_deg,
            part_number,
            None if housing is None else housing_from_plain(housing),
            name,
        )
        return self.get_design()

    def remove_detector(self) -> dict:
        """Take the detector off the image plane."""
        self.model.remove_detector()
        return self.get_design()
