"""Files saved with the instruments removed in #453 (the scanner relay, the OAP scanner relay
and the galvo pair) still open: the elements and the assembly are kept, the instrument is
gone, and a note says so.

``tests/data/retired_instruments`` holds a project and a user part of each kind, saved by
RayCrafter just before the kinds were deleted (their default inputs).
"""

from pathlib import Path

import pytest

from raycrafter.core import instruments, user_parts
from raycrafter.core.analysis import trace_fast
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import PlacedMirror

DATA = Path(__file__).parent.parent / "data" / "retired_instruments"
KINDS = {"scanner_relay": 4, "oap_scanner_relay": 4, "galvo_pair": 2}  # elements of each


def test_the_retired_kinds_are_the_files_kinds():
    assert set(instruments.RETIRED_KINDS) == set(KINDS)
    assert not set(KINDS) & set(instruments.KINDS)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_project_with_a_retired_instrument_opens_with_a_plain_assembly(kind):
    model = OpticalModel(empty=True)
    notes = model.load_project(DATA / f"{kind}.raycrafter")
    state = model.state
    assert state.instruments == {}
    assert len(state.elements) == KINDS[kind]
    assert {element.assembly_id for element in state.elements} != {None}  # still an assembly
    assert any(isinstance(element, PlacedMirror) for element in state.elements)
    [note] = [note for note in notes if "no longer has" in note]
    assert instruments.RETIRED_KINDS[kind] in note and "#453" in note
    assert trace_fast(state).paths  # it traces

    # Plain now: it can be split, which an instrument refuses.
    model.split_assembly(0)
    assert {element.assembly_id for element in model.state.elements} == {None}


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_part_saved_from_a_retired_instrument_is_its_elements_plain(kind):
    part = user_parts.load_part(DATA / f"{kind}.raycrafter-part")
    assert part.instrument is None
    assert len(part.elements) == KINDS[kind]
    assert instruments.RETIRED_KINDS[kind] in part.note and "#453" in part.note

    model = OpticalModel(empty=True)
    model.insert_elements(part.elements_at(60.0), assembly_name=part.name)
    assert model.state.instruments == {}
    assert len({element.assembly_id for element in model.state.elements}) == 1


def test_a_project_with_an_unknown_kind_is_still_refused(tmp_path):
    text = (DATA / "galvo_pair.raycrafter").read_text().replace('"galvo_pair"', '"no_such_kind"')
    path = tmp_path / "unknown.raycrafter"
    path.write_text(text)
    with pytest.raises(Exception, match="no instrument kind"):
        OpticalModel(empty=True).load_project(path)


def test_placing_a_part_saved_from_a_retired_instrument_says_why_it_is_plain(tmp_path):
    # The note was set on the part but shown nowhere (review, 261222).
    import shutil

    from raycrafter.control.tools import DesignTools

    shutil.copy(DATA / "scanner_relay.raycrafter-part", tmp_path)
    model = OpticalModel(empty=True)
    model.parts_folder = tmp_path
    name = model.user_parts()[0].name

    placed = DesignTools(model).insert_user_part(name, 50.0)

    assert placed["new_element_indices"]
    assert placed["notes"] == [model.user_part(name).note]
    assert "no longer has" in placed["notes"][0]
