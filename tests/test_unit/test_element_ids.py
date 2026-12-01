"""Element ids (#32): one name for an element however the bench is edited."""

import pytest

from raycrafter.api import Bench
from raycrafter.core import OpticalModel
from raycrafter.core.history import same_design
from raycrafter.mcp_server.link import LinkClient, LinkServer
from raycrafter.mcp_server.tools import DesignTools


def two_lenses() -> OpticalModel:
    model = OpticalModel(add_default_lens=False)
    model.add_lens("AC254-100-A")
    model.add_lens("LA1509-A")
    return model


def ids(model: OpticalModel) -> list[str]:
    return [element.element_id for element in model.state.elements]


def test_every_element_has_its_own_id_that_cannot_be_taken_for_an_index():
    model = two_lenses()
    model.add_aperture()

    assert len(set(ids(model))) == 3
    assert all(element_id.startswith("e") and len(element_id) == 9 for element_id in ids(model))


def test_an_id_stays_with_its_lens_through_moves_and_flips():
    model = two_lenses()
    first, second = ids(model)

    model.move_element(0, 300.0)  # past its neighbour, so the two swap
    assert ids(model) == [second, first]

    model.flip_lens(1)
    assert ids(model) == [second, first]


def test_a_dragged_aperture_keeps_its_id():
    model = two_lenses()
    model.add_aperture()
    aperture = ids(model)[2]

    model.move_element(2, 10.0)  # to the front

    assert ids(model)[0] == aperture


def test_undo_and_redo_bring_ids_back():
    model = two_lenses()
    model.clear_undo_history()
    before = ids(model)

    model.delete_element(0)
    model.record_undo_step()
    model.undo()
    assert ids(model) == before

    model.redo()
    assert ids(model) == before[1:]


@pytest.mark.parametrize("new_part", ["AC254-150-A", None])
def test_a_replacement_takes_over_the_id(new_part):
    model = two_lenses()
    before = ids(model)

    if new_part is None:
        model.replace_lens(0, model.make_paraxial_lens(100.0))
    else:
        model.replace_lens(0, model.make_lens(new_part))

    assert ids(model) == before


def test_a_plossl_pair_keeps_the_id_on_its_first_lens_and_gives_the_second_a_new_one():
    model = two_lenses()
    first, other = ids(model)

    model.make_plossl(0)

    assert ids(model)[0] == first and ids(model)[2] == other
    assert ids(model)[1] not in (first, other)


def test_replacing_a_plossl_pair_keeps_both_ids():
    model = two_lenses()
    model.make_plossl(0)
    before = ids(model)

    model.replace_plossl_pair(0, "AC254-150-A")

    assert ids(model) == before


def test_a_user_part_placed_again_gets_new_ids(tmp_path):
    bench = Bench(empty=True)
    bench._tools.model.parts_folder = tmp_path
    bench.add_lens("AC254-050-A")
    bench.make_plossl(0)
    bench.save_user_part(0, "pair")

    bench.insert_user_part("pair", front_z_mm=200.0)
    bench.insert_user_part("pair", front_z_mm=300.0)

    all_ids = [element.id for element in bench.elements]
    assert len(all_ids) == 6 and len(set(all_ids)) == 6


def test_an_element_copied_from_one_on_the_bench_gets_its_own_id():
    model = two_lenses()
    duplicate = model.make_lens("LA1509-A")
    duplicate.element_id = ids(model)[0]
    duplicate.z = model.state.elements[-1].back_z + 20.0

    model.insert_element(duplicate)

    assert len(set(ids(model))) == 3


def test_ids_do_not_make_designs_differ():
    first, second = two_lenses(), two_lenses()

    assert ids(first) != ids(second)
    assert same_design(first.state, second.state)


def test_ids_are_not_saved_so_opening_a_project_gives_new_ones(tmp_path):
    model = two_lenses()
    path = tmp_path / "design.raycrafter"
    model.save_project(path)
    before = ids(model)

    model.load_project(path)

    assert not any(element_id in path.read_text() for element_id in before)
    assert set(ids(model)).isdisjoint(before)
    assert not model.has_unsaved_changes()


def test_an_element_is_found_by_index_or_id():
    state = two_lenses().state
    second = state.elements[1].element_id

    assert state.element_index(1) == state.element_index(second) == 1
    with pytest.raises(ValueError, match="no element 2"):
        state.element_index(2)
    with pytest.raises(ValueError, match="no element -1"):
        state.element_index(-1)
    with pytest.raises(ValueError, match="no element with id '1'"):
        state.element_index("1")


def test_a_script_holds_on_to_a_lens_while_the_bench_changes():
    bench = Bench(empty=True)
    doublet = bench.add_lens("AC254-100-A")
    bench.add_lens("LA1509-A", front_z_mm=40.0)  # now the doublet is element 1

    assert bench.element(doublet.id).index == 1
    assert bench.flip_lens(doublet.id).flipped
    assert bench.set_gap(doublet.id, 30.0).gap_after_mm == pytest.approx(30.0)
    assert bench.lock_gap(doublet.id).gap_after_locked
    assert bench.lock_gap(doublet.id, False).id == doublet.id
    bench.set_image_z(300.0)
    assert bench.move_element(doublet.id, 150.0).front_z_mm == pytest.approx(150.0)
    assert bench.move_element_to(doublet.id, 160.0).front_z_mm == pytest.approx(160.0)
    assert bench.replace_lens(doublet.id, "AC254-150-A").id == doublet.id

    bench.set_stop(doublet.id)
    assert bench.element(doublet.id).is_stop
    bench.set_back_aperture(doublet.id)
    assert bench.element(doublet.id).is_back_aperture
    assert bench.back_aperture_footprint(doublet.id).element_index == 1

    bench.delete_element(doublet.id)
    with pytest.raises(ValueError, match="no element with id"):
        bench.element(doublet.id)


def test_a_script_names_assemblies_and_gaps_by_id(tmp_path):
    bench = Bench(empty=True)
    bench._tools.model.parts_folder = tmp_path
    first = bench.add_paraxial_lens(100.0)
    second = bench.add_paraxial_lens(50.0)

    result = bench.optimise_gap(first.id, "collimate", measure_after_element=second.id)
    assert result.gap_after_mm == pytest.approx(150.0, abs=0.01)

    bench.make_assembly(first.id, second.id, "relay")
    assert bench.element(second.id).assembly_name == "relay"
    bench.flip_assembly(second.id)
    bench.save_user_part(first.id, "relay")
    bench.split_assembly(first.id)
    assert bench.element(first.id).assembly is None

    iris = bench.add_aperture(diameter_mm=5.0)
    assert bench.set_aperture(iris.id, 4.0).clear_diameter_mm == 4.0


def test_the_source_gap_is_still_element_minus_one():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0)
    bench.set_finite_object()
    bench.lock_source_gap(False)

    result = bench.optimise_gap(-1, "collimate")

    assert result.gap_after_mm == pytest.approx(100.0, abs=0.01)


def test_ids_name_the_same_elements_through_the_window_link(tmp_path):
    window = DesignTools(two_lenses())
    server = LinkServer(
        lambda tool_name, arguments: getattr(window, tool_name)(**arguments),
        tmp_path / "agent_link.json",
    )
    server.start()
    try:
        client = LinkClient(tmp_path / "agent_link.json")
        second = client.call("get_design", {})["elements"][1]["id"]
        window.model.move_element(1, 20.0)  # by hand in the window, between two calls

        design = client.call("flip_lens", {"element": second})

        assert design["elements"][0]["id"] == second and design["elements"][0]["flipped"]
        connected = Bench.connect(tmp_path / "agent_link.json")
        assert connected.element(second).index == 0
        assert connected.state().elements[0].element_id == second
    finally:
        server.stop()
