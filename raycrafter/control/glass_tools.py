"""The agent tools for what the glass does (transmission and pulse dispersion), and for how
much of the light collected reaches the detector.

``DesignTools`` (``raycrafter.control.tools``) inherits them. They are kept apart from that
module to keep it a manageable size.
"""

from __future__ import annotations

import math
from dataclasses import asdict

from raycrafter.core.model import OpticalModel


def _rounded(record: dict) -> dict:
    """A record with its numbers rounded for an agent to read."""
    return {
        name: round(value, 5) if isinstance(value, float) else value
        for name, value in record.items()
    }


class GlassTools:
    """Transmission and GDD, for ``DesignTools`` to inherit."""

    model: OpticalModel

    def get_transmission(self) -> dict:
        """How much light gets through the glass and surfaces of the lenses, along the
        central ray of the selected field at its wavelength.

        total is 0 to 1 (null if there is none, see note). Each lens's share, each surface's
        reflectance ("coated", "uncoated" or "cemented") and each glass's absorption are
        listed, and each filled gap's absorption under media (water, oil, ...). A design with a
        black box counts as one row (black_boxes) if it has a measured value (the Cousa's, with its
        source), else total is null and note says why. polarisation_share is what wave plates,
        polarisers and beam splitter cubes leave, included in total, and polarisation_share_range
        the least and most it can be (null without any: ``get_polarisation`` has the details). notes
        holds the assumptions: a
        coated surface is taken to reflect the vendor's published limit for its coating.
        """
        result = self.model.compute_transmission()
        return {
            "field_index": result.field_index,
            "wavelength_nm": result.wavelength_nm,
            "total": None if result.unavailable_reason else round(result.total, 5),
            "lenses": [_rounded({**asdict(lens), "total": lens.total}) for lens in result.lenses],
            "surfaces": [_rounded(asdict(surface)) for surface in result.surfaces],
            "glass": [_rounded(asdict(piece)) for piece in result.pieces],
            "media": [_rounded(asdict(piece)) for piece in result.media],
            "black_boxes": [_rounded(asdict(box)) for box in result.black_boxes],
            "polarisation_share": None
            if result.polarisation is None
            else round(result.polarisation.share, 5),
            "polarisation_share_range": None
            if result.polarisation is None
            else [round(limit, 5) for limit in result.polarisation.share_range],
            "notes": result.notes,
            "note": result.unavailable_reason,
        }

    def get_light_delivered(self) -> dict:
        """Of the light the objective collects from the object field, the share that reaches
        the detector (or the image plane where there is none): how well the optics behind the
        objective carry it (#301). Needs object points as the fields.

        The object is a disc as wide as the farthest object point, sampled evenly by area
        (not at the drawn points), each point emitting equally in all directions. The
        objective is the elements up to the back aperture where one is marked, else the first
        element; its own losses are not counted. delivered (0 to 1, mean over the fields'
        wavelengths) counts every rim, aperture, black box and the detector's edges behind it,
        and the glass and coating losses behind it where known (else it is geometric and
        transmission_included is false): each ray's reflection at each face at its own angle
        of incidence, unpolarised, and absorption along the central ray. A maker's broadband
        coating is known only at normal incidence, so delivered_range gives the least and the
        most the share can plausibly be (the same as delivered with no such coating;
        range_matters if they are 2 points or more apart: then quote the range). With a light
        guide and no back aperture marked, the first lens's losses count too. geometric leaves
        out glass and coatings; each wavelength's central_ray_transmission is what the glass
        and coatings pass with every face met head-on;
        standard_error is the sampling uncertainty; collected_of_all is the share of all the
        light (4 pi) the objective collects. Each wavelength lists losses: where the rest is
        lost (an element, or "beside the detector"), as shares of the light collected.
        """
        result = self.model.compute_collection()
        available = not result.unavailable_reason

        def number(value: float) -> float | None:
            return round(value, 5) if available and math.isfinite(value) else None

        return {
            "delivered": number(result.delivered),
            "delivered_range": [number(value) for value in result.delivered_range],
            "range_matters": available and result.range_matters,
            "geometric": number(result.geometric),
            "standard_error": number(result.standard_error),
            "collected_of_all": number(result.collected_of_all),
            "transmission_included": result.transmission_included,
            "object_radius_mm": result.object_radius_mm,
            "objective": result.objective,
            "target": result.target,
            "wavelengths": [
                {
                    "wavelength_nm": each.wavelength_nm,
                    "delivered": round(each.delivered, 5),
                    "geometric": round(each.geometric, 5),
                    "transmission": None
                    if math.isnan(each.transmission)
                    else round(each.transmission, 5),
                    "transmission_range": None
                    if math.isnan(each.transmission)
                    else [round(value, 5) for value in each.transmission_range],
                    "central_ray_transmission": None
                    if each.glass_behind is None
                    else round(each.glass_behind.total, 5),
                    "transmission_note": each.transmission_reason,
                    "cone_sampled_deg": round(each.cap_deg, 2),
                    "rays": each.rays,
                    "losses": {place: round(share, 5) for place, share in each.losses.items()},
                }
                for each in result.wavelengths
            ],
            "notes": result.notes,
            "note": result.unavailable_reason,
        }

    def get_dispersion(self, input_pulse_fs: float | None = None) -> dict:
        """The group delay dispersion (GDD, fs^2) the lenses' glass adds along the central
        ray of the selected field at its wavelength.

        Each lens's and glass's share are listed. With input_pulse_fs, output_pulse_fs is
        how long an unchirped Gaussian pulse of that duration (FWHM) is afterwards. The
        lenses on the bench count, and any medium filling a gap (media). A black box adds its
        GDD from its surrogate's optical path (black_boxes; it has no glass list), within the
        wavelengths of its file.
        """
        result = self.model.compute_dispersion()
        available = not result.unavailable_reason
        output = None
        if input_pulse_fs is not None and available:
            output = round(result.pulse_duration_fs(input_pulse_fs), 2)
        return {
            "field_index": result.field_index,
            "wavelength_nm": result.wavelength_nm,
            "gdd_fs2": round(result.gdd_fs2, 2) if available else None,
            "output_pulse_fs": output,
            "lenses": [_rounded(asdict(lens)) for lens in result.lenses],
            "glass": [
                _rounded({**asdict(piece), "gdd_fs2": piece.gdd_fs2}) for piece in result.pieces
            ],
            "media": [
                _rounded({**asdict(piece), "gdd_fs2": piece.gdd_fs2}) for piece in result.media
            ],
            "black_boxes": [_rounded(asdict(box)) for box in result.black_boxes],
            "notes": result.notes,
            "note": result.unavailable_reason,
        }
