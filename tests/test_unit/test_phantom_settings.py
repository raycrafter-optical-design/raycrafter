"""The design's tissue phantom and emitter: rules, state, project files (2p_tissue_phantom #13,
#14), on the hand-worked relay of ``test_collection``."""

import copy
import json
import math

import pytest

from raycrafter.core import media, phantom_settings
from raycrafter.core.fields import set_field_value
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.materials import AIR
from raycrafter.core.media import medium_index
from raycrafter.core.model import OpticalModel
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.phantom_settings import (
    CUSTOM_NAME,
    clear_tissue_phantom,
    default_emitter,
    phantom_medium,
    set_emitter,
    set_tissue_phantom,
)
from raycrafter.core.project_file import (
    FORMAT_VERSION,
    ProjectFileError,
    load_project,
    project_to_dict,
    read_project,
    save_project,
)
from raycrafter.core.state import ImportedSource, state_from_dict, state_to_dict
from raycrafter.core.tissue_scattering import ZINTER_2011_LS100, Emitter
from raycrafter.core.windows import make_window
from raycrafter.core.zmx_left_out import left_out_of_zmx
from tests.test_unit.test_collection import FIELD_RADIUS_MM, relay


def coverslip_relay():
    """The relay with a coverslip on the source plane (the source gap left as air)."""
    state = relay()
    state.elements.insert(0, make_window(diameter_mm=25.0, thickness_mm=0.17, z=0.001))
    return state


def phantom_state():
    """The relay in water at 520 nm, with a phantom, a box emitter and an infinite length."""
    state = relay(source_medium="WATER")
    for light in state.fields:
        light.wavelength_nm = 520.0
    set_tissue_phantom(state, "ZINTER_2011_LS100", absorption_length_um=5000.0)
    set_emitter(state, "box", size_x_um=100.0, size_y_um=50.0, depth_um=300.0)
    return state


# ----------------------------------------------------------------------------- rules


def test_a_preset_is_set_and_changed_values_make_it_custom():
    state = relay(source_medium="WATER")
    set_tissue_phantom(state, "zinter_2011_ls100")  # any case
    assert state.tissue_phantom == ZINTER_2011_LS100
    set_tissue_phantom(state, scattering_length_um=50.0)  # the design's own, changed
    assert state.tissue_phantom.scattering_length_um == 50.0
    assert state.tissue_phantom.anisotropy_g == ZINTER_2011_LS100.anisotropy_g
    assert state.tissue_phantom.name == CUSTOM_NAME
    set_tissue_phantom(state, name="Brain")
    assert state.tissue_phantom.name == "Brain"


def test_a_custom_phantom_needs_its_three_numbers_and_bad_values_change_nothing():
    state = relay()
    with pytest.raises(ValueError, match="preset"):
        set_tissue_phantom(state, scattering_length_um=50.0)
    with pytest.raises(ValueError, match="There is no preset"):
        set_tissue_phantom(state, "Brain")
    set_tissue_phantom(state, scattering_length_um=80.0, anisotropy_g=0.9, refractive_index=1.36)
    before = state.tissue_phantom
    with pytest.raises(ValueError, match="anisotropy_g"):
        set_tissue_phantom(state, anisotropy_g=1.5)
    assert state.tissue_phantom == before


def test_without_a_coverslip_the_source_gap_is_kept_as_what_is_above_the_tissue():
    """Rob, 2026-12-08: phantoms may be built without a coverslip. Air above the tissue (a dry
    objective) is then a design like any other, not something to warn of."""
    state = relay()
    warnings = set_tissue_phantom(state, "ZINTER_2011_LS100")
    assert state.source_medium == AIR
    assert not any("coverslip" in each for each in warnings)
    # Rob, 2026-12-09: the phantom is the light, so the fields take its 520 nm (not 555 nm)
    assert {light.wavelength_nm for light in state.fields} == {520.0}
    assert not any("wavelength" in each for each in warnings)
    assert phantom_settings.tissue_top_summary(state) == (
        "Tissue top: the source plane, no coverslip; the light leaves the tissue into Air"
    )
    dipping = relay(source_medium="WATER")
    set_tissue_phantom(dipping, "ZINTER_2011_LS100")
    assert dipping.source_medium == "WATER"
    assert phantom_settings.tissue_top_summary(dipping).endswith("into Water")
    assert "into Water" in "\n".join(phantom_settings.phantom_details(dipping))


def test_with_a_coverslip_the_source_gap_holds_the_tissue_at_its_index():
    state = coverslip_relay()
    warnings = set_tissue_phantom(state, "ZINTER_2011_LS100")
    assert medium_index(state.source_medium, 520.0) == pytest.approx(1.335, abs=1e-6)
    assert state.source_medium == phantom_medium(ZINTER_2011_LS100)
    assert not any("under air" in each for each in warnings)


def test_a_design_the_light_cannot_be_followed_through_is_warned():
    state = relay(source_medium=phantom_medium(ZINTER_2011_LS100))  # tissue, nothing above it
    warnings = set_tissue_phantom(state, "ZINTER_2011_LS100")
    assert any("cannot be followed" in each for each in warnings)


def test_an_immersion_of_the_tissues_index_is_above_it_not_the_tissue():
    """A phantom of water's index under a water-dipping objective with no coverslip: the
    water is what the light leaves into, so the design is not refused."""
    state = relay(source_medium="WATER")
    water_index = medium_index("WATER", 520.0)
    warnings = set_tissue_phantom(
        state, "ZINTER_2011_LS100", refractive_index=water_index, wavelength_nm=520.0
    )
    assert not any("cannot be followed" in each for each in warnings)


def test_taking_the_coverslip_away_is_refused_until_the_phantom_is_set_again():
    """The tissue's medium left in the source gap by a coverslip since taken away says nothing
    about what is above the tissue; setting the phantom again puts back the medium before."""
    state = coverslip_relay()
    state.source_medium = "WATER"
    set_tissue_phantom(state, "ZINTER_2011_LS100")
    assert phantom_settings.tissue_top_summary(state).startswith("Tissue top: the front of")
    del state.elements[0]  # the coverslip
    warnings = phantom_settings.phantom_warnings(state)
    assert any(
        "holds the tissue itself" in each and "set_tissue_phantom again" in each
        for each in warnings
    )
    warnings = set_tissue_phantom(state)
    assert state.source_medium == "WATER" and state.source_medium_before_phantom is None
    assert any("holds Water again" in each for each in warnings)
    assert not any("cannot be followed" in each for each in warnings)


def test_the_default_emitter_is_a_disc_of_radius_500_um():
    assert default_emitter() == Emitter("disc", radius_um=500.0, thickness_um=5.0, depth_um=100.0)
    state = relay()
    emitter = set_emitter(state, depth_um=200.0)  # from the default, one value changed
    assert emitter.shape == "disc" and emitter.radius_um == 500.0
    assert state.emitter.depth_um == 200.0


def test_the_emitter_sets_the_object_points_and_nothing_else_can():
    state = relay()
    own_heights = [light.height_y_mm for light in state.fields]
    set_tissue_phantom(state, "ZINTER_2011_LS100")
    assert [light.height_y_mm for light in state.fields] == [0.0, 0.5]
    set_emitter(state, radius_um=1200.0)
    assert [light.height_y_mm for light in state.fields] == [0.0, 1.2]
    set_emitter(state, "pencil")
    assert [light.height_y_mm for light in state.fields] == [0.0]
    with pytest.raises(ValueError, match="emitter"):
        set_field_value(state, 0, "height_y_mm", 2.0)
    clear_tissue_phantom(state)
    assert [light.height_y_mm for light in state.fields] == own_heights


def test_an_emitter_outside_the_phantom_is_refused():
    state = phantom_state()
    with pytest.raises(ValueError, match="does not fit"):
        set_emitter(state, depth_um=20_000.0)
    with pytest.raises(ValueError, match="unknown emitter shape"):
        set_emitter(state, "cube")
    assert state.emitter.depth_um == 300.0


def test_clearing_takes_both_away():
    state = phantom_state()
    phantom_settings.clear_tissue_phantom(state)
    assert state.tissue_phantom is None and state.emitter is None
    with pytest.raises(ValueError, match="no tissue phantom"):
        phantom_settings.design_phantom(state)


def test_the_phantom_changes_the_fields_of_an_imported_design():
    """The emitter's object points take the place of the imported design's fields."""
    state = relay(source_medium="WATER")
    for light in state.fields:
        light.wavelength_nm = 520.0  # the preset's
    state.imported_from = ImportedSource("zmx", "a.zmx", "", "", "test", copy.deepcopy(state))
    assert state.modified_since_import() is False
    set_tissue_phantom(state, "ZINTER_2011_LS100")
    assert state.modified_since_import() is True  # the emitter's object points


# ----------------------------------------------------------------------------- state and files


def test_the_state_crosses_to_another_process_with_the_phantom():
    state = phantom_state()
    phantom_settings.set_tissue_phantom(state, "NON_SCATTERING")  # an infinite length
    again = state_from_dict(json.loads(json.dumps(state_to_dict(state))))
    assert again == state
    assert isinstance(again.tissue_phantom.box_mm, tuple)  # hashable, as the cache keys need


def test_a_project_keeps_the_phantom_and_the_emitter(tmp_path):
    state = phantom_state()
    named = phantom_state()
    named.tissue_phantom = None
    named.emitter = None
    path = tmp_path / "phantom.raycrafter"
    save_project(state, path, [NamedDesign("without", "", named)])
    project = read_project(path)
    assert project.state.tissue_phantom == state.tissue_phantom
    assert project.state.emitter == state.emitter
    assert project.named_designs[0].state.tissue_phantom is None
    data = json.loads(path.read_text())
    assert data["format_version"] == FORMAT_VERSION >= 32  # the phantom came in 32
    assert data["tissue_phantom"]["absorption_length_um"] == 5000.0
    assert data["tissue_phantom"]["box_mm"] == [10.0, 10.0, 10.0]


def test_infinite_lengths_are_null_in_the_file(tmp_path):
    state = relay()
    set_tissue_phantom(state, "NON_SCATTERING")
    data = project_to_dict(state)
    assert data["tissue_phantom"]["scattering_length_um"] is None
    assert data["tissue_phantom"]["absorption_length_um"] is None
    # The default emitter too is written out: None means another one to 0.1.8 and earlier
    assert data["emitter"]["radius_um"] == 500.0 and data["emitter"]["depth_um"] == 100.0
    path = tmp_path / "plain.raycrafter"
    save_project(state, path)
    loaded = load_project(path)
    assert math.isinf(loaded.tissue_phantom.scattering_length_um)
    assert loaded.emitter is None  # still the default


def saved_by_an_earlier_version(state, path, **changes):
    """The state's file as 0.1.8 or earlier wrote it, with an emitter of None and its fields its
    own; ``changes`` go in as well."""
    data = json.loads(json.dumps(project_to_dict(state)))
    own_fields = json.loads(json.dumps(project_to_dict(relay())))["fields"]
    data.update({"emitter": None, "fields": own_fields} | changes)
    path.write_text(json.dumps(data))
    return read_project(path)


def test_an_earlier_file_keeps_the_emitter_it_implied(tmp_path):
    """A disc as wide as its object field, 1 um thick, at the top, so its results stay."""
    state = relay()
    set_tissue_phantom(state, "ZINTER_2011_LS100")
    project = saved_by_an_earlier_version(state, tmp_path / "earlier.raycrafter")
    assert project.state.emitter == Emitter(
        "disc", radius_um=1000.0 * FIELD_RADIUS_MM, thickness_um=1.0
    )
    heights_mm = [light.height_y_mm for light in project.state.fields]
    assert heights_mm == [0.0, pytest.approx(FIELD_RADIUS_MM)]


def test_an_earlier_files_own_points_are_replaced_with_a_note(tmp_path):
    state = relay()
    set_tissue_phantom(state, "ZINTER_2011_LS100")
    state.emitter = Emitter("disc", radius_um=300.0, thickness_um=5.0)
    emitter = project_to_dict(state)["emitter"]
    project = saved_by_an_earlier_version(state, tmp_path / "own.raycrafter", emitter=emitter)
    assert [light.height_y_mm for light in project.state.fields] == [0.0, 0.3]
    assert any("tissue phantom" in note and "plots differ" in note for note in project.notes)
    clear_tissue_phantom(project.state)
    assert [light.height_y_mm for light in project.state.fields] == [
        light.height_y_mm for light in relay().fields
    ]


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("tissue_phantom", {"name": "x"}, "tissue_phantom: it is missing"),
        ("tissue_phantom", "Zinter", "tissue_phantom: it is not a JSON object"),
        ("emitter", {**Emitter().__dict__, "shape": "cube"}, "emitter: unknown emitter shape"),
        ("emitter", {**Emitter().__dict__, "depth_um": True}, "emitter: depth_um should be"),
    ],
)
def test_a_bad_phantom_or_emitter_is_refused_with_a_reason(tmp_path, key, value, message):
    data = project_to_dict(phantom_state())
    data[key] = value
    path = tmp_path / "bad.raycrafter"
    path.write_text(json.dumps(data))
    with pytest.raises(ProjectFileError, match=message):
        load_project(path)


def test_a_zmx_file_leaves_the_phantom_out():
    assert not any("phantom" in each for each in left_out_of_zmx(relay()))
    assert any("tissue phantom" in each for each in left_out_of_zmx(phantom_state()))


def test_a_tissue_medium_left_from_another_phantom_is_still_the_tissue():
    """Review of #327 (a): the source gap already held the tissue when the coverslip was put
    on (nothing to put back), the coverslip is then taken away and the phantom's index
    changed. The gap's 1.335 tissue medium is not an immersion just because its index is no
    longer the phantom's: the design is refused."""
    state = coverslip_relay()
    state.source_medium = phantom_medium(ZINTER_2011_LS100)
    set_tissue_phantom(state, "ZINTER_2011_LS100")
    assert state.source_medium_before_phantom is None
    del state.elements[0]  # the coverslip
    warnings = set_tissue_phantom(state, refractive_index=1.40)
    assert state.source_medium == phantom_medium(ZINTER_2011_LS100)
    assert any("holds the tissue itself" in each for each in warnings)


def test_a_medium_chosen_since_is_not_warned_of_when_the_phantom_is_set_again():
    state = coverslip_relay()
    set_tissue_phantom(state, "ZINTER_2011_LS100")
    del state.elements[0]  # the coverslip
    media.set_gap_medium(state, SOURCE_GAP_INDEX, "WATER")  # the user's choice since
    warnings = set_tissue_phantom(state, scattering_length_um=50.0)
    assert state.source_medium == "WATER" and state.source_medium_before_phantom is None
    assert not any("source gap" in each for each in warnings)


def test_the_tissue_in_the_source_gap_is_what_the_phantom_put_there():
    """Re-review of #327: the gap is the tissue while it holds the medium set_tissue_phantom
    put there; a change by hand, or clearing the phantom, forgets it."""
    state = coverslip_relay()
    set_tissue_phantom(state, "ZINTER_2011_LS100")
    assert state.source_gap_tissue == state.source_medium == phantom_medium(ZINTER_2011_LS100)
    media.set_gap_medium(state, SOURCE_GAP_INDEX, "WATER")
    assert state.source_gap_tissue is None
    media.set_gap_medium(state, SOURCE_GAP_INDEX, phantom_medium(ZINTER_2011_LS100))
    del state.elements[0]  # the coverslip
    # Put back by hand, not by the phantom: the fallback (no record) still knows the phantom's own
    assert any(
        "holds the tissue itself" in each for each in phantom_settings.phantom_warnings(state)
    )
    phantom_settings.clear_tissue_phantom(state)
    assert state.source_gap_tissue is None


def test_the_tissue_in_the_source_gap_is_saved(tmp_path):
    state = coverslip_relay()
    set_tissue_phantom(state, "ZINTER_2011_LS100")
    path = tmp_path / "phantom.raycrafter"
    save_project(state, path)
    assert json.loads(path.read_text())["source_gap_tissue"] == phantom_medium(ZINTER_2011_LS100)
    assert load_project(path).source_gap_tissue == phantom_medium(ZINTER_2011_LS100)


def _drop_key(data: object, key: str) -> None:
    """Remove ``key`` from every dict inside ``data``."""
    if isinstance(data, dict):
        data.pop(key, None)
        for value in data.values():
            _drop_key(value, key)
    elif isinstance(data, list):
        for value in data:
            _drop_key(value, key)


# ----------------------------------------------------------------------------- clearing


def test_clearing_puts_back_the_medium_under_the_coverslip():
    state = coverslip_relay()
    state.source_medium = "WATER"
    set_tissue_phantom(state, "ZINTER_2011_LS100")
    set_tissue_phantom(state, refractive_index=1.36)  # a second change keeps the first medium
    assert state.source_medium_before_phantom == "WATER"
    note = phantom_settings.clear_tissue_phantom(state)
    assert state.source_medium == "WATER" and "again" in note
    assert state.source_medium_before_phantom is None


def test_clearing_keeps_a_medium_chosen_since_and_changes_nothing_without_a_coverslip():
    state = coverslip_relay()
    set_tissue_phantom(state, "ZINTER_2011_LS100")
    media.set_gap_medium(state, SOURCE_GAP_INDEX, "WATER")  # the user's choice since
    assert "kept" in phantom_settings.clear_tissue_phantom(state)
    assert state.source_medium == "WATER"
    plain = relay(source_medium="WATER")
    set_tissue_phantom(plain, "ZINTER_2011_LS100")
    assert phantom_settings.clear_tissue_phantom(plain) == ""
    assert plain.source_medium == "WATER"


def test_the_medium_to_put_back_survives_a_save(tmp_path):
    state = coverslip_relay()
    set_tissue_phantom(state, "ZINTER_2011_LS100")
    path = tmp_path / "coverslip.raycrafter"
    save_project(state, path)
    loaded = load_project(path)
    assert loaded.source_medium_before_phantom == AIR
    phantom_settings.clear_tissue_phantom(loaded)
    assert loaded.source_medium == AIR


def test_undo_takes_a_phantom_and_its_medium_away_and_redo_brings_them_back():
    model = OpticalModel(empty=True)
    model.state = coverslip_relay()
    model.clear_undo_history()
    model.set_tissue_phantom("ZINTER_2011_LS100")
    model.set_emitter(depth_um=200.0)
    model.record_undo_step()
    tissue = model.state.source_medium
    assert model.undo()
    assert model.state.tissue_phantom is None and model.state.emitter is None
    assert model.state.source_medium == AIR
    assert model.redo()
    assert model.state.tissue_phantom == ZINTER_2011_LS100
    assert model.state.emitter.depth_um == 200.0 and model.state.source_medium == tissue
    model.clear_tissue_phantom()
    model.record_undo_step()
    assert model.state.source_medium == AIR
    assert model.undo() and model.state.source_medium == tissue


def test_a_preset_with_a_wavelength_is_scaled_to_it():
    """#37: the preset's 520 nm scattering is scaled, and the fields take the wavelength."""
    state = relay(source_medium="WATER")
    set_tissue_phantom(state, "ZINTER_2011_LS100", wavelength_nm=650.0)
    phantom = state.tissue_phantom
    assert phantom.scattering_length_um == pytest.approx(97.90 * 1.25**1.611)
    assert phantom.wavelength_nm == 650.0
    assert "scaled to 650 nm" in phantom.name
    assert {light.wavelength_nm for light in state.fields} == {650.0}
    with pytest.raises(ValueError, match="400 to 1300 nm"):
        set_tissue_phantom(state, "ZINTER_2011_LS100", wavelength_nm=2000.0)
    set_tissue_phantom(state, "ZINTER_2011_LS100", wavelength_nm=650.0, anisotropy_g=0.9)
    assert state.tissue_phantom.name == CUSTOM_NAME
