"""The agent tools for what the glass does: transmission and pulse dispersion.

``DesignTools`` (``raycrafter.control.tools``) inherits them. They are kept apart from that
module to keep it a manageable size.
"""

from __future__ import annotations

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
        source), else total is null and note says why. notes holds the assumptions: a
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
