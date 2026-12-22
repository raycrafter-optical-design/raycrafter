"""Tilted flat plates (#425) saved in project files and written to ZMX files.

The ZMX check is against Optiland reading the written file (its own coordinate breaks), never the
code under test alone, and against our importer reading it back.
"""

import json
import math
import warnings

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.core import OpticalModel
from raycrafter.core.fold_mirrors import make_mirror
from raycrafter.core.placement import make_lens
from raycrafter.core.plate_tilt import set_plate_tilt
from raycrafter.core.project_file import ProjectFileError, load_project, save_project
from raycrafter.core.state import BeamField, OpticalState, PlacedLens
from raycrafter.core.windows import make_window
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_import import load_zmx
from raycrafter.lenscatalog import vendors

CATALOG = vendors.load_catalog()


def converging_bench(tilt_x_deg: float = 0.0, tilt_y_deg: float = 0.0, fold: bool = False):
    """An achromat focusing a beam through a 3 mm N-BK7 plate onto a second achromat; with
    ``fold``, a fold mirror between the first achromat and the plate."""
    first = make_lens(CATALOG["AC254-050-A"], 50.0)
    elements = [first]
    plate_z = first.back_z + 10.0
    if fold:
        elements.append(make_mirror(first.back_z + 5.0, incidence_deg=45.0))
        plate_z += 2.0
    plate = make_window(diameter_mm=25.0, thickness_mm=3.0, material="N-BK7", z=plate_z)
    second = make_lens(CATALOG["AC254-030-A"], plate.back_z + 60.0)
    elements += [plate, second]
    state = OpticalState(
        elements=elements,
        image_z=second.back_z + 25.0,
        fields=[BeamField(diameter_mm=10.0, angle_deg=0.5, wavelength_nm=550.0)],
    )
    set_plate_tilt(state, elements.index(plate), tilt_x_deg, tilt_y_deg)
    return state


def spot_widths_mm(state: OpticalState) -> tuple[float, float]:
    """The x and y standard deviations (mm) of the first field's spot."""
    model = OpticalModel()
    model.state = state
    spot = model.trace_fast().spots[0]
    return float(spot.x.std()), float(spot.y.std())


def optiland_widths_mm(path) -> tuple[float, float]:
    """The same for Optiland's reading of a written file (its first field, all rays alike)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(path))
    optic.trace(0.0, 1.0, 0.55, 6, "hexapolar")
    x, y = np.asarray(optic.surfaces.x)[-1], np.asarray(optic.surfaces.y)[-1]
    return float(x.std()), float(y.std())


def plates(state: OpticalState) -> list[PlacedLens]:
    return [e for e in state.elements if isinstance(e, PlacedLens) and e.is_tilted]


def relative_z(state: OpticalState) -> list[float]:
    """Each element's z, and the image's, from the first element."""
    start = state.elements[0].z
    return [element.z - start for element in state.elements] + [state.image_z - start]


# --------------------------------------------------------------------------- project files


def test_a_tilted_plate_is_saved_and_opened_again(tmp_path):
    state = converging_bench(tilt_y_deg=-30.0)
    path = tmp_path / "tilted.raycrafter"
    save_project(state, path)
    (plate,) = plates(load_project(path))
    assert (plate.tilt_x_deg, plate.tilt_y_deg) == (0.0, -30.0)


def test_a_file_from_before_tilts_opens_with_its_plates_straight(tmp_path):
    path = tmp_path / "old.raycrafter"
    save_project(converging_bench(tilt_x_deg=20.0), path)
    data = json.loads(path.read_text())

    def drop_tilts(value):
        if isinstance(value, dict):
            value.pop("tilt_x_deg", None)
            value.pop("tilt_y_deg", None)
            for item in value.values():
                drop_tilts(item)
        elif isinstance(value, list):
            for item in value:
                drop_tilts(item)

    drop_tilts(data)
    path.write_text(json.dumps(data))
    assert plates(load_project(path)) == []


def test_a_file_that_tilts_a_lens_is_refused(tmp_path):
    path = tmp_path / "bad.raycrafter"
    save_project(converging_bench(tilt_x_deg=20.0), path)
    data = json.loads(path.read_text())
    lenses = [
        element
        for element in data["elements"]
        if element.get("type") == "lens" and "tilt_x_deg" in element
    ]
    lenses[0]["tilt_x_deg"] = 5.0  # the first achromat
    path.write_text(json.dumps(data))
    with pytest.raises(ProjectFileError, match="Only a flat plate"):
        load_project(path)


# ------------------------------------------------------------------------------- ZMX files


@pytest.mark.parametrize(("tilt_x_deg", "tilt_y_deg"), [(30.0, 0.0), (0.0, -20.0)])
@pytest.mark.parametrize("fold", [False, True])
def test_a_tilted_plate_is_written_to_zmx_and_read_back(tmp_path, tilt_x_deg, tilt_y_deg, fold):
    state = converging_bench(tilt_x_deg, tilt_y_deg, fold)
    path = tmp_path / "tilted.zmx"
    save_zmx(state, str(path))
    widths = spot_widths_mm(state)
    assert max(widths) > 0.5  # far out of focus: a big spot, which the plate's tilt shapes
    if not fold:  # Optiland's own reading of the file (it unfolds no mirror for us)
        assert optiland_widths_mm(path) == pytest.approx(widths, rel=1e-5)
    loaded = load_zmx(str(path), CATALOG)
    (plate,) = plates(loaded.state)
    assert (plate.tilt_x_deg, plate.tilt_y_deg) == pytest.approx((tilt_x_deg, tilt_y_deg))
    assert relative_z(loaded.state) == pytest.approx(relative_z(state), abs=1e-9)
    assert spot_widths_mm(loaded.state) == pytest.approx(widths, rel=1e-9)
    # The file recentres the axis behind the plate: nothing to say about where it went.
    (note,) = [note for note in loaded.notes if "flat plate" in note]
    assert "off the file's axis" not in note


def test_the_written_plate_turns_the_beam_the_way_the_bench_does(tmp_path):
    """The sign of the tilt: Optiland's chief ray through the written file leaves the plate on
    the same side as the bench's."""
    state = converging_bench(tilt_x_deg=30.0)
    state.fields = [BeamField(diameter_mm=10.0, angle_deg=0.0, wavelength_nm=550.0)]
    path = tmp_path / "tilted.zmx"
    save_zmx(state, str(path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(path))
    optic.trace_generic(0.0, 0.0, 0.0, 0.0, 0.55)
    from_file = float(np.asarray(optic.surfaces.y)[-1][0])
    from raycrafter.core.optic_builder import build_optic

    bench_optic = build_optic(state)
    bench_optic.trace_generic(0.0, 0.0, 0.0, 0.0, 0.55)
    on_bench = float(np.asarray(bench_optic.surfaces.y)[-1][0])
    assert abs(on_bench) > 0.01
    assert from_file == pytest.approx(on_bench, abs=1e-6)
    assert math.isfinite(from_file)


@pytest.mark.parametrize(("tilt_x_deg", "tilt_y_deg"), [(30.0, 0.0), (0.0, -20.0)])
@pytest.mark.parametrize("rotation_deg", [0.0, 90.0])
@pytest.mark.parametrize("fold", [False, True])
def test_a_tilted_rectangular_plate_round_trips(
    tmp_path, tilt_x_deg, tilt_y_deg, rotation_deg, fold
):
    """#438: through a project file and a ZMX file; turned by 90 degrees, the file holds the
    rectangle as it stands, and is read with its sides swapped and no turn."""
    state = converging_bench(fold=fold)
    (window,) = [e for e in state.elements if isinstance(e, PlacedLens) and e.window is not None]
    window.window = None
    window.rectangle_mm, window.semi_aperture = (16.0, 7.0), 3.5
    window.rotation_deg = rotation_deg
    set_plate_tilt(state, state.elements.index(window), tilt_x_deg, tilt_y_deg)
    standing = (16.0, 7.0) if rotation_deg == 0.0 else (7.0, 16.0)
    widths = spot_widths_mm(state)

    project = tmp_path / "plate.raycrafter"
    save_project(state, project)
    (reopened,) = plates(load_project(project))
    assert (reopened.rectangle_mm, reopened.rotation_deg) == ((16.0, 7.0), rotation_deg)
    assert (reopened.tilt_x_deg, reopened.tilt_y_deg) == (tilt_x_deg, tilt_y_deg)

    path = tmp_path / "plate.zmx"
    save_zmx(state, str(path))
    loaded = load_zmx(str(path), CATALOG)
    (plate,) = plates(loaded.state)
    turned = plate.rectangle_mm if plate.rotation_deg == 0.0 else plate.rectangle_mm[::-1]
    assert turned == pytest.approx(standing)
    assert (plate.tilt_x_deg, plate.tilt_y_deg) == pytest.approx((tilt_x_deg, tilt_y_deg))
    assert relative_z(loaded.state) == pytest.approx(relative_z(state), abs=1e-9)
    assert spot_widths_mm(loaded.state) == pytest.approx(widths, rel=1e-9)


def test_a_rectangle_turned_other_than_by_a_quarter_is_not_written_to_zmx(tmp_path):
    state = converging_bench()
    plate = state.elements[1]
    plate.rectangle_mm, plate.rotation_deg = (16.0, 7.0), 30.0
    with pytest.raises(ValueError, match="turned by 30"):
        save_zmx(state, str(tmp_path / "plate.zmx"))
    assert not (tmp_path / "plate.zmx").exists()
