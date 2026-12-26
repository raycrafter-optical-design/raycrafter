"""The agent tool for a microscope objective's correction collar.

``DesignTools`` (``raycrafter.control.tools``) inherits it. It is kept apart from that module to
keep it a manageable size. The rules are those of ``raycrafter.core.correction_collar``, and a refused
request raises its ``ValueError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.correction_collar import collar_gap_mm, cover_glass_mm, has_collar
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import AnyElement, PlacedLens
from raycrafter.lenscatalog import cousa


def collar_properties(element: AnyElement) -> dict | None:
    """What an objective's correction collar is set to, for ``get_design``; None without one."""
    if not isinstance(element, PlacedLens) or not has_collar(element):
        return None
    return {
        "cover_glass_mm": cover_glass_mm(element),
        "gap_mm": round(collar_gap_mm(element), 4),
        "cover_glass_range_mm": list(cousa.COVER_GLASS_RANGE_MM),
        "gap_range_mm": list(cousa.COLLAR_RANGE_MM),
    }


class CollarTools:
    """Turning a correction collar, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

    def set_correction_collar(
        self,
        element: int | str,
        cover_glass_mm: float | None = None,
        gap_mm: float | None = None,
        for_bench: bool = False,
    ) -> dict:
        """Turn the correction collar of a microscope objective that has one: the Cousa from its
        published lenses (part number "Cousa (published lenses)"). Give one of the three.

        ``cover_glass_mm`` (0 to 1) turns it to that mark: the gap inside the objective that is
        best with that glass and 0.35 mm of water behind it at 920 nm. ``gap_mm`` (5.4 to 6.0) sets
        the gap itself. ``for_bench`` finds the best gap for the glass and water on the bench, at
        the selected field's wavelength over all its fields, and focuses again by moving
        everything behind the objective, so the depth in the water stays; ``collar_result`` says what
        it found. The objective grows with the gap (by 0.6 mm at most) towards the sample, which
        stays put unless the gap behind the objective is locked. ``get_design`` gives the setting
        as ``correction_collar``. A black box's collar cannot be turned.
        """
        index = self._element_index(element)
        if sum((cover_glass_mm is not None, gap_mm is not None, bool(for_bench))) != 1:
            raise ValueError("Give one of cover_glass_mm, gap_mm and for_bench")
        if not for_bench:
            self.model.set_collar(index, cover_glass_mm=cover_glass_mm, gap_mm=gap_mm)
            return self.get_design()
        setting = self.model.set_collar_for_bench(index)
        result = {
            "gap_mm": setting.gap_mm,
            "cover_glass_mm": round(setting.cover_glass_mm, 3),
            "sample_moved_mm": setting.refocus_mm,
            "rms_waves": setting.rms_waves,
            "rms_waves_before": setting.rms_before_waves,
            "is_at_end_of_range": setting.is_at_end,
            "text": setting.text,
        }
        return {**self.get_design(), "collar_result": result}
