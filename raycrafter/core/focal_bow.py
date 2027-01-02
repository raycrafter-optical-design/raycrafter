"""How large the bow or the tilt of a focal plane is at the sample of a scanning microscope (#646).

Where field curvature does not count as blur (``own_focus``), a design may still image a strongly
curved sheet: its edge then lies in another layer of the tissue than its middle. So the bow is always
said, and called large over ``LARGE_BOW_UM``.

A lens of focal length f and an objective of focal length F behind it bring a shift of the focus d at
the lens to the sample as n d (F / f)^2, n being the index there. For the image of a scan lens, f is
the tube lens's; for light judged behind an ideal lens, that lens's. What is not on the bench or in the
form is assumed: ``OBJECTIVE_MM``, ``TUBE_LENS_MM``, and water. It has no Qt code.
"""

from __future__ import annotations

OBJECTIVE_MM = 15.0
TUBE_LENS_MM = 200.0
WATER_INDEX = 1.33
LARGE_BOW_UM = 10.0


def at_sample_um(
    shift_mm: float, focal_mm: float = TUBE_LENS_MM, objective_mm: float = OBJECTIVE_MM
) -> float:
    """How far the focus moves in the sample (um) for a shift of it in the focus of a lens of
    ``focal_mm``, the objective's partner."""
    return 1000.0 * WATER_INDEX * abs(shift_mm) * (objective_mm / focal_mm) ** 2


def is_large(bow_um: float) -> bool:
    """Whether a bow should be pointed out even to those who do not mind a curved focal plane."""
    return bow_um > LARGE_BOW_UM


def bow_words(bow_um: float, objective_mm: float = OBJECTIVE_MM, assumed: bool = True) -> str:
    """The bow in words, with the objective it goes by."""
    lens = f"an {'assumed ' if assumed else ''}objective of {objective_mm:g} mm"
    if not assumed:
        lens = f"your objective of {objective_mm:g} mm"
    large = "LARGE: " if is_large(bow_um) else ""
    return f"{large}about {bow_um:.1f} \u00b5m at the sample in water, with {lens}"
