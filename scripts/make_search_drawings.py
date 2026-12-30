"""Make the drawings on the first page of the search window (#593): one small real design for each
thing that can be searched for, traced and drawn by RayCrafter itself.

They are kept as plain data, so that the window opens at once, without loading the optics:

    uv run python scripts/make_search_drawings.py

writes ``raycrafter/gui/assets/search_drawings.json.gz``. Run it again when the way designs are drawn
changes (``core.folded_drawing``).
"""

from __future__ import annotations

import gzip
import json
from dataclasses import replace
from pathlib import Path

from raycrafter.core import cage_cubes
from raycrafter.core.fields import set_field_value
from raycrafter.core.model import OpticalModel
from raycrafter.core.search_forms import (
    BETTER_LENS,
    EXPANDER,
    MIRROR_RELAY,
    ONTO_DETECTOR,
    PHANTOM_PATH,
    SCAN_AND_TUBE,
    SCAN_LENS,
    TUBE_LENS,
)
from raycrafter.core.search_report import drawing_of, drawing_to_plain, levelled
from raycrafter.core.source_forms import COLLIMATOR
from raycrafter.core.state import ObjectPoint

DRAWINGS = Path(__file__).parents[1] / "raycrafter/gui/assets/search_drawings.json.gz"
FIRST_Z_MM = 100.0


def bench(width_mm: float, angles_deg: tuple[float, ...] = (0.0,)) -> OpticalModel:
    """A bench with beams of this width at these angles, and nothing else."""
    model = OpticalModel()
    while model.state.elements:
        model.delete_element(0)
    while len(model.state.fields) > len(angles_deg):
        model.remove_fields([len(model.state.fields) - 1])
    while len(model.state.fields) < len(angles_deg):
        model.add_field()
    for number, angle_deg in enumerate(angles_deg):
        set_field_value(model.state, number, "diameter_mm", width_mm)
        set_field_value(model.state, number, "angle_deg", angle_deg)
        set_field_value(model.state, number, "wavelength_nm", 555.0)
    return model


def put(model: OpticalModel, part_number: str, z_mm: float, turned: bool = False) -> int:
    """Put a lens at a place; its index."""
    index = model.insert_element(model.make_lens(part_number, z_mm))
    if turned:
        model.flip_lens(index)
    return index


def focused(model: OpticalModel) -> OpticalModel:
    """The bench with its image plane in focus."""
    model.autofocus()
    return model


def tube_lens() -> OpticalModel:
    """Two achromats behind an open pupil."""
    model = bench(16.0, (0.0, 5.0, -5.0))
    model.state.source_z = 40.0
    put(model, "ACT508-200-A", FIRST_Z_MM)
    put(model, "ACT508-200-A", FIRST_Z_MM + 18.0)
    return focused(model)


def scan_lens() -> OpticalModel:
    """A scanner in the front focal plane of two achromats: every beam comes out level."""
    model = bench(5.0)
    model.add_scanner("CRS 8 kHz")
    put(model, "AC254-100-A", model.state.elements[-1].z + 36.0, turned=True)
    put(model, "AC254-075-A", model.state.elements[-1].z + 14.0)
    return focused(model)


def scan_and_tube() -> OpticalModel:
    """A scanner, a scan lens and a tube lens, the light parallel again."""
    model = bench(4.0)
    model.add_scanner("CRS 8 kHz")
    put(model, "AC254-050-A", model.state.elements[-1].z + 44.0, turned=True)
    put(model, "AC508-100-A", model.state.elements[-1].z + 158.0)
    model.state.image_z = model.state.elements[-1].z + 90.0
    return model


def mirror_relay() -> OpticalModel:
    """A scanner relayed onto a next mirror by two equal lenses that share a focus (4f): the beam
    is as wide on the second mirror, and the parallel beams of the scan cross there."""
    model = bench(4.0)
    model.add_scanner("CRS 8 kHz")
    model.set_mirror_scan(0, max_angle_deg=10.0)
    model.set_field_values(0, {"diameter_mm": 3.6})  # the whole beam stays on the mirror
    to_focus_mm = 43.4  # from the flatter face of the lens to its focus, where the mirrors are
    first = put(model, "AC254-050-A", model.state.elements[-1].z + to_focus_mm, turned=True)
    put(model, "AC254-050-A", model.state.elements[first].z + 111.0)
    mirror_z = model.state.elements[-1].back_z + to_focus_mm
    model.insert_element(model.make_mirror(mirror_z, diameter_mm=10.0))
    model.state.image_z = mirror_z + 30.0
    return model


def beam_expander() -> OpticalModel:
    """A diverging lens and an achromat."""
    model = bench(7.0)
    put(model, "LC1582-A", FIRST_Z_MM)
    put(model, "AC254-125-A", FIRST_Z_MM + 48.0)
    model.state.image_z = FIRST_Z_MM + 90.0
    return model


def better_lens() -> OpticalModel:
    """An expander with a focus, whose first lens is pointed out."""
    model = bench(10.0)
    put(model, "AC254-050-A", FIRST_Z_MM)
    put(model, "AC254-100-A", FIRST_Z_MM + 137.0)
    model.state.image_z = FIRST_Z_MM + 170.0
    return model


def onto_detector() -> OpticalModel:
    """A light guide, a lens, a cage cube, a lens and a detector."""
    model = bench(5.0)
    put(model, "ACL25416U-A", FIRST_Z_MM + 9.0, turned=True)
    cube = "C4W"
    insert = cage_cubes.DICHROIC_REFLECTS
    model.add_instrument(
        "cage_cube",
        {
            "part": cube,
            "insert": insert,
            "entry_face": cage_cubes.usable_entry_faces(cube, insert)[0],
        },
        model.state.elements[0].back_z + 7.0,
    )
    put(model, "ACL25416U-A", model.state.elements[-1].back_z + 9.0)
    model.state.image_z = model.state.elements[-1].back_z + 9.0
    model.set_light_guide(3.0, 0.59)
    model.state.source_z = FIRST_Z_MM
    model.set_detector(part_number="PMT5101/M")
    return model


def phantom_path() -> OpticalModel:
    """What leaves the back of an objective: wide beams at a few angles, a 2" tube lens at a distance, a
    cage cube, a lens and a detector."""
    model = bench(18.0, (0.0, 3.0, -3.0))
    model.state.source_z = FIRST_Z_MM - 90.0
    put(model, "AC508-100-A", FIRST_Z_MM)
    cube = "C4W"
    insert = cage_cubes.DICHROIC_REFLECTS
    model.add_instrument(
        "cage_cube",
        {
            "part": cube,
            "insert": insert,
            "entry_face": cage_cubes.usable_entry_faces(cube, insert)[0],
        },
        model.state.elements[0].back_z + 20.0,
    )
    put(model, "ACL25416U-A", model.state.elements[-1].back_z + 4.0)
    model.state.image_z = model.state.elements[-1].back_z + 7.0
    model.set_detector(part_number="PMT5101/M")
    return model


def collimator() -> OpticalModel:
    """A lens that makes the light of a fibre parallel."""
    model = OpticalModel(empty=True)
    index = model.insert_element(model.make_lens("AC254-040-A", FIRST_Z_MM))
    model.state.source_gap_locked = False
    model.state.source_z = FIRST_Z_MM - 33.4
    model.state.fields = [ObjectPoint(numerical_aperture=0.22, wavelength_nm=555.0)]
    if not model.state.elements[index].flipped:
        model.flip_lens(index)
    model.put_source_on_focus()
    model.state.image_z = model.state.elements[index].back_z + 60.0
    return model


def main() -> None:
    """Make them all, and write the file."""
    plain = {}
    for key, make, chosen in (
        (TUBE_LENS, tube_lens, None),
        (SCAN_LENS, scan_lens, None),
        (SCAN_AND_TUBE, scan_and_tube, None),
        (MIRROR_RELAY, mirror_relay, None),
        (EXPANDER, beam_expander, None),
        (ONTO_DETECTOR, onto_detector, None),
        (PHANTOM_PATH, phantom_path, None),
        (COLLIMATOR, collimator, None),
        (BETTER_LENS, better_lens, 0),
    ):
        ends_parallel = key in (SCAN_AND_TUBE, MIRROR_RELAY, EXPANDER, BETTER_LENS, COLLIMATOR)
        drawing = drawing_of(make().state, with_image=not ends_parallel)
        if key == MIRROR_RELAY:  # its lenses lie level, not what leaves the second mirror
            assert drawing.axis is not None
            along, up = drawing.axis
            drawing = levelled(replace(drawing, axis=(along[:-1], up[:-1])))
        plain[key] = {"drawing": drawing_to_plain(drawing), "chosen": chosen}
    data = json.dumps(plain, separators=(",", ":")).encode()
    DRAWINGS.write_bytes(gzip.compress(data, mtime=0))
    print(f"{DRAWINGS}: {DRAWINGS.stat().st_size} bytes")


if __name__ == "__main__":
    main()
