"""A single lens saved as a user part (issue #90), including one imported from a ZMX file."""

import json

import pytest

from raycrafter import Bench
from raycrafter.core import user_parts
from raycrafter.core.model import OpticalModel
from raycrafter.core.zmx_import import load_zmx
from tests.act508 import act508_model


@pytest.fixture
def imported(tmp_path) -> OpticalModel:
    """A bench imported from a ZMX file whose lens is not in the catalogue."""
    original = act508_model()
    zmx_path = tmp_path / "other_vendor.zmx"
    original.save_zmx(str(zmx_path))
    curvature = f"CURV {1.0 / original.state.elements[0].surfaces[0].radius:.16E}"
    text = zmx_path.read_text()
    assert curvature in text
    zmx_path.write_text(text.replace(curvature, "CURV 5.0E-03", 1))

    model = OpticalModel(empty=True)
    model.parts_folder = tmp_path / "parts"
    model.state = load_zmx(str(zmx_path), model.catalog).state
    assert model.state.elements[0].part_number == "Imported lens 1"
    return model


def test_an_imported_lens_saved_as_a_part_traces_as_before_in_a_new_design(imported):
    imported.save_user_part(0, "relay lens", vendor="Acme Optics", part_number="AO-123")
    before = imported.trace_fast()

    new_design = OpticalModel(empty=True)
    new_design.parts_folder = imported.parts_folder
    part = new_design.user_part("relay lens")
    front_z = imported.state.elements[0].z
    assert new_design.insert_elements(part.elements_at(front_z), assembly_name=part.name) == [0]
    for name in ("fields", "selected_field_index", "source_z", "image_z"):
        setattr(new_design.state, name, getattr(imported.state, name))

    lens = new_design.state.elements[0]
    assert (lens.vendor, lens.part_number) == ("Acme Optics", "AO-123")
    assert lens.assembly_id is None  # a single lens, not an assembly
    after = new_design.trace_fast()
    assert after.summary.effective_focal_length == pytest.approx(
        before.summary.effective_focal_length
    )
    for old_spot, new_spot in zip(before.spots, after.spots, strict=True):
        assert new_spot.rms_radius == pytest.approx(old_spot.rms_radius)


def test_saving_a_part_leaves_the_bench_alone_and_keeps_what_is_not_given(imported):
    imported.save_user_part(0, "as it is")
    lens = imported.user_part("as it is").elements[0]
    assert (lens.vendor, lens.part_number) == (None, "Imported lens 1")
    imported.save_user_part(0, "named", vendor=" Acme ", part_number="")
    lens = imported.user_part("named").elements[0]
    assert (lens.vendor, lens.part_number) == ("Acme", "Imported lens 1")
    assert imported.state.elements[0].vendor is None


def test_a_lens_may_not_take_the_number_of_a_catalogue_lens(imported):
    with pytest.raises(ValueError, match="in the catalogue"):
        imported.save_user_part(0, "borrowed", part_number="AC254-050-A")
    # A catalogue lens keeps its own number, said or left unsaid.
    imported.insert_element(imported.make_lens("LA1509-A", 400.0))
    imported.state.image_z = max(imported.state.image_z, 600.0)
    index = len(imported.state.elements) - 1
    lens = imported.state.elements[index]
    imported.save_user_part(index, "mine", vendor=lens.vendor, part_number=lens.part_number)


def test_assemblies_and_windows_take_no_vendor_or_part_number(imported):
    imported.insert_element(imported.make_window(z=400.0))
    with pytest.raises(ValueError, match="window"):
        imported.save_user_part(1, "plate", vendor="Acme")
    imported.save_user_part(1, "plate")
    imported.make_assembly(0, 1)
    with pytest.raises(ValueError, match="single lens"):
        imported.save_user_part(0, "pair", part_number="X-1")


def test_a_script_saves_and_inserts_a_single_lens(tmp_path):
    bench = Bench(empty=True)
    bench._tools.model.parts_folder = tmp_path  # a headless bench keeps its own model
    _ = bench.add_paraxial_lens(100.0)
    bench.save_user_part(0, "ideal", vendor="Acme", part_number="P100")
    (new_lens,) = bench.insert_user_part("ideal", front_z_mm=250.0)
    assert (new_lens.vendor, new_lens.part_number) == ("Acme", "P100")
    assert new_lens.assembly_name is None


def test_a_part_with_an_unknown_glass_is_a_problem_and_the_others_still_load(tmp_path):
    # Its glass once escaped as a ValueError, which hid every other part.
    bench = Bench(empty=True)
    bench._tools.model.parts_folder = tmp_path
    _ = bench.add_lens("AC254-050-A")
    bench.save_user_part(0, "good")
    bench.save_user_part(0, "bad")
    bad_path = next(path for path in tmp_path.iterdir() if "bad" in path.name)
    bad_path.write_text(bad_path.read_text().replace('"N-BAF10"', '"NO-SUCH-GLASS"'))
    parts, problems = user_parts.load_parts(tmp_path)
    assert [part.name for part in parts] == ["good"]
    assert len(problems) == 1 and "NO-SUCH-GLASS" in problems[0]


def objective_part(tmp_path) -> Bench:
    """A bench holding a two-lens "objective" with a stop and a back aperture, saved as the
    part "objective"."""
    bench = Bench(empty=True)
    bench._tools.model.parts_folder = tmp_path
    bench.add_paraxial_lens(20.0, front_z_mm=50.0, diameter_mm=20.0)
    bench.add_aperture(front_z_mm=55.0, diameter_mm=8.0)
    bench.add_paraxial_lens(40.0, front_z_mm=60.0, diameter_mm=20.0)
    bench.add_aperture(front_z_mm=65.0, diameter_mm=12.0)
    bench.set_stop(1)
    bench.set_back_aperture(3)
    bench.make_assembly(0, 3, "objective")
    bench.save_user_part(0, "objective")
    return bench


def test_a_part_keeps_its_stop_and_back_aperture_for_a_design_that_has_none(tmp_path):
    """#308: an objective saved as a part lost its back aperture, so the light delivered took
    its first lens as the objective."""
    objective_part(tmp_path)
    bench = Bench(empty=True)
    bench._tools.model.parts_folder = tmp_path
    inserted = bench.insert_user_part("objective", front_z_mm=100.0)
    assert [each.is_stop for each in inserted] == [False, True, False, False]
    assert [each.is_back_aperture for each in inserted] == [False, False, False, True]


def test_a_part_does_not_take_a_role_the_design_has_given(tmp_path):
    objective_part(tmp_path)
    bench = Bench(empty=True)
    bench._tools.model.parts_folder = tmp_path
    bench.add_aperture(front_z_mm=300.0, diameter_mm=5.0)
    bench.add_paraxial_lens(50.0, front_z_mm=320.0)
    bench.set_stop(0)
    bench.set_back_aperture(1)
    inserted = bench.insert_user_part("objective", front_z_mm=100.0)
    assert not any(each.is_stop or each.is_back_aperture for each in inserted)
    marks = [(each.is_stop, each.is_back_aperture) for each in bench.elements]
    assert marks.count((True, False)) == 1 and marks.count((False, True)) == 1


def test_a_complete_design_saved_as_a_part_still_has_the_fields_fill_its_stop(tmp_path):
    """Review of #308: a lens with a stop of its own was made the stop *and* filled by the
    fields when inserted (``take_up_own_stop``); keeping its saved mark must not lose that."""
    source = OpticalModel(empty=True)
    source.parts_folder = tmp_path
    source.insert_element(source.make_lens("Note60-Fig1", 100.0))
    assert source.state.elements[0].is_stop and source.state.fields_fill_stop
    source.save_user_part(0, "design")
    model = OpticalModel(empty=True)
    model.parts_folder = tmp_path
    model.insert_elements(model.user_part("design").elements_at(100.0))
    assert model.state.elements[0].is_stop and model.state.fields_fill_stop


def test_a_bench_with_a_stop_but_no_back_aperture_takes_only_the_back_aperture(tmp_path):
    objective_part(tmp_path)
    bench = Bench(empty=True)
    bench._tools.model.parts_folder = tmp_path
    bench.add_aperture(front_z_mm=300.0, diameter_mm=5.0)
    bench.set_stop(0)
    inserted = bench.insert_user_part("objective", front_z_mm=100.0)
    assert not any(each.is_stop for each in inserted)
    assert [each.is_back_aperture for each in inserted] == [False, False, False, True]


@pytest.mark.parametrize(("version", "advice"), [(12, "0.0.15 first"), (14, "Update RayCrafter")])
def test_a_part_of_another_format_version_is_refused_with_advice(tmp_path, version, advice):
    """#341: only the current version is read."""
    model = OpticalModel()
    model.parts_folder = tmp_path
    model.save_user_part(0, "lens")
    (path,) = tmp_path.glob(f"*{user_parts.PART_EXTENSION}")
    data = json.loads(path.read_text())
    data["format_version"] = version
    path.write_text(json.dumps(data))
    with pytest.raises(user_parts.UserPartError, match=advice):
        user_parts.load_part(path)
