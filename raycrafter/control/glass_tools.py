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
        coated surface is taken to reflect the vendor's published limit for its coating. A
        datasheet objective's own losses are not known: objectives_not_counted names it, notes
        says so, and total is without them.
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
            "objectives_not_counted": result.objectives_not_counted,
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
        objective carry it (#301). Needs object points as the fields, or a light guide. share_of
        says what the shares are of.

        The object is a disc as wide as the farthest object point, sampled evenly by area
        (not at the drawn points), each point emitting equally in all directions. The
        objective is the elements up to the back aperture where one is marked, else the first
        element; its own losses are not counted. With a light guide and no back aperture
        marked there is no objective: the shares are of all the light the guide sends, so the
        light that misses the first lens is lost, and that lens's glass and coatings count.

        delivered (0 to 1, mean over the fields' wavelengths) counts every rim, aperture, black
        box and the detector's edges on the way, and the glass and coating losses where known
        (else it is geometric and transmission_included is false): each ray's reflection at
        each face at its own angle, unpolarised, and absorption along its own path. How much a
        maker's broadband coating reflects at an angle is assumed (makers publish it at normal
        incidence), so delivered_range gives the least and the most the share can plausibly be
        (the same as delivered with no such coating). range_matters is true if they are 1 point
        or more apart: then quote the range. geometric leaves out glass and coatings.

        Each wavelength's transmission is what glass and coatings pass of the light delivered;
        central_ray_transmission what they pass of the central ray, every face met head-on.
        losses says where the rest is lost (an element, or "beside the detector"), as shares of
        the same light. standard_error is the sampling uncertainty; collected_of_all the share
        of all the light (4 pi, or the guide's) that the objective or first lens lets through.
        """
        result = self.model.compute_collection()
        available = not result.unavailable_reason

        def number(value: float) -> float | None:
            return round(value, 5) if available and math.isfinite(value) else None

        return {
            "share_of": result.light_counted if available else None,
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
        wavelengths of its file. A datasheet objective's own GDD is not known:
        objectives_not_counted names it, notes says so, and gdd_fs2 and output_pulse_fs are
        without it.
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
            "objectives_not_counted": result.objectives_not_counted,
            "notes": result.notes,
            "note": result.unavailable_reason,
        }
