"""The scan lenses of #252, on which the tolerance analysis was first tried.

"D" is a redesigned 75 mm scan lens: a galvo 18 mm in front of the first lens, a 5.5 mm beam,
fields to +-11 deg, 920 nm. "Original" is the lens it replaced. The issue's prototype gave their
reference numbers (an independent ray trace; Strehl ratio from the Marechal approximation).
"""

from raycrafter import Bench

# (part number, flipped, gap behind in mm)
DESIGN_D = [
    ("ACN254-040-A", False, 0.27),
    ("ACT508-400-C", False, 3.66),
    ("AC300-100-B", True, 3.98),
    ("AC508-150-B", True, 33.36),
    ("LA5215", False, None),
]
ORIGINAL = [
    ("LC1120", True, 30.10),
    ("LB1106", False, 2.00),
    ("ACT508-200-B", True, 1.12),
    ("ACT508-200-B", False, None),
]
SCANNER_GAP_MM = 18.0
BEAM_DIAMETER_MM = 5.5
LARGEST_ANGLE_DEG = 11.0
WAVELENGTH_NM = 920.0


def scan_lens_bench(lenses: list[tuple[str, bool, float | None]]) -> Bench:
    """A headless bench with the lenses at their gaps, the scanner 18 mm in front, beams at 0,
    5.5 and 11 deg, and the image plane at the best focus of the axis."""
    bench = Bench(empty=True)
    for number, (part_number, flipped, _gap) in enumerate(lenses):
        # Far apart at first, so that each goes behind the last; the gaps are set below.
        added = bench.add_lens(part_number, front_z_mm=100.0 + 1000.0 * number)
        if flipped:
            bench.flip_lens(added.index)
    for number, (_part_number, _flipped, gap_mm) in enumerate(lenses):
        if gap_mm is not None:
            bench.set_gap(number, gap_mm)
    bench.lock_source_gap(False)
    bench.set_source_z(bench.elements[0].front_z_mm - SCANNER_GAP_MM)
    bench.lock_source_gap(True)
    bench.set_field(0, diameter_mm=BEAM_DIAMETER_MM, wavelength_nm=WAVELENGTH_NM)
    for angle_deg in (LARGEST_ANGLE_DEG / 2.0, LARGEST_ANGLE_DEG):
        bench.add_field(angle_deg=angle_deg)
    bench.select_field(0)
    bench.autofocus()
    return bench
