"""Named designs (#81): keeping variants of a design, choosing them, saving and comparing."""

import copy
import json
import re

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core.fields import largest_angle_field_index
from raycrafter.core.model import OpticalModel
from raycrafter.core.named_designs import suggested_name
from raycrafter.core.project_file import (
    ProjectFileError,
    load_project,
    project_to_dict,
    read_project,
)
from raycrafter.report import figures
from raycrafter.report.comparison import (
    COMPARED_PLOTS,
    RAY_LINE_WIDTH,
    ComparedDesign,
    _row_figures,
    build_comparison_from_data,
    build_comparison_html,
    comparison_request,
    share_axis_limits,
    summary_rows,
    thin_rays,
)
from tests.act508 import act508_bench, act508_model


@pytest.fixture
def model() -> OpticalModel:
    """An achromat kept as "Achromat", then a singlet in its place kept as "Singlet"."""
    model = act508_model()
    model.autofocus()
    model.add_named_design("Achromat", "ACT508-200-A")
    model.replace_lens(0, model.make_lens("LA1708-A"))
    model.autofocus()
    model.add_named_design("Singlet")
    return model


def part(model: OpticalModel) -> str:
    return model.state.elements[0].part_number


def test_choosing_a_design_puts_it_on_the_bench(model):
    assert model.current_design() == "Singlet" and not model.design_is_edited()
    model.choose_named_design("Achromat")
    assert part(model) == "ACT508-200-A" and model.current_design() == "Achromat"


def test_an_edited_bench_is_still_the_design_it_came_from_but_edited(model):
    model.state.fields[0].angle_deg = 1.0
    assert model.current_design() == "Singlet" and model.design_is_edited()
    model.update_named_design("Singlet")
    assert not model.design_is_edited()


def test_the_design_left_keeps_the_bench_changes(model):
    model.state.fields[0].angle_deg = 1.0
    assert model.designs_as_shown()[1].state.fields[0].angle_deg == 1.0
    assert model.named_designs[1].state.fields[0].angle_deg == 0.0  # not yet left
    model.choose_named_design("Achromat")
    assert model.named_designs[1].state.fields[0].angle_deg == 1.0
    assert model.named_designs[0].state.fields[0].angle_deg == 0.0


def test_saving_keeps_the_bench_changes_in_its_design(model, tmp_path):
    model.state.fields[0].angle_deg = 3.0
    model.save_project(tmp_path / "designs.raycrafter")
    saved = read_project(tmp_path / "designs.raycrafter").named_designs
    assert [each.state.fields[0].angle_deg for each in saved] == [0.0, 3.0]
    assert not model.has_unsaved_changes()


def test_undo_cannot_write_a_deleted_design_into_a_new_one_of_its_name(model):
    model.clear_undo_history()
    model.delete_named_design("Singlet")
    model.record_undo_step()
    model.add_named_design("Singlet")  # a new one, of the achromat
    while model.undo():
        pass
    assert model.current_design() != "Singlet"


def test_after_an_undo_the_bench_is_the_design_it_matches(model):
    model.record_undo_step()
    model.choose_named_design("Achromat")
    model.record_undo_step()
    model.undo()
    assert model.current_design() == "Singlet"


def test_a_kept_design_is_a_copy(model):
    model.state.elements[0].z += 5.0
    model.choose_named_design("Singlet")
    assert model.state.elements[0].z != pytest.approx(
        model.named_designs[0].state.elements[0].z + 5
    )
    model.state.elements[0].z += 5.0
    assert model.named_designs[1].state.elements[0].z != model.state.elements[0].z


@pytest.mark.parametrize(
    "name, reason", [("", "needs a name"), ("Singlet", "already"), ("x" * 61, "at most")]
)
def test_names_must_be_given_new_and_short(model, name, reason):
    with pytest.raises(ValueError, match=reason):
        model.add_named_design(name)
    assert len(model.named_designs) == 2


def test_renaming_and_removing(model):
    model.edit_named_design("Singlet", " Plano-convex ", "LA1708-A")
    assert [each.name for each in model.named_designs] == ["Achromat", "Plano-convex"]
    assert model.current_design() == "Plano-convex"
    model.remove_named_design("Plano-convex")
    assert model.current_design() is None and part(model) == "LA1708-A"
    assert suggested_name(model.named_designs) == "Design 2"
    with pytest.raises(ValueError, match="no design"):
        model.choose_named_design("Plano-convex")


def test_they_are_saved_in_the_project_and_count_as_changes(model, tmp_path):
    assert model.has_unsaved_changes()
    path = model.save_project(tmp_path / "variants")
    assert not model.has_unsaved_changes()
    model.edit_named_design("Achromat", "Achromat", "a new note")
    assert model.has_unsaved_changes()

    project = read_project(path)
    assert [each.name for each in project.named_designs] == ["Achromat", "Singlet"]
    assert project.named_designs[0].note == "ACT508-200-A"
    reopened = act508_model()
    reopened.load_project(path)
    assert reopened.current_design() == "Singlet" and not reopened.has_unsaved_changes()
    reopened.new_design()
    assert reopened.named_designs == []


def test_an_imported_record_stays_with_the_bench(model):
    model.state.imported_from = "a record"  # stands in for an ImportedSource
    model.add_named_design("Imported")
    assert model.named_designs[-1].state.imported_from is None
    assert model.current_design() == "Imported"
    model.choose_named_design("Achromat")
    assert model.state.imported_from == "a record"


def test_a_bad_named_design_is_refused_with_its_name(model, tmp_path):
    data = project_to_dict(model.state, model.named_designs)
    data["named_designs"][1]["design"]["fields"] = []
    path = tmp_path / "bad.raycrafter"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ProjectFileError, match="named design 'Singlet'"):
        load_project(path)


# ---------------------------------------------------------------------------- comparison


def test_the_comparison_has_a_column_per_design_and_shared_scales(model):
    designs = [ComparedDesign(each.name, each.note, each.state) for each in model.named_designs]
    request = json.loads(json.dumps(comparison_request(designs, "Relay <one>")))
    page = build_comparison_from_data(request)
    assert page.startswith("<!DOCTYPE html>") and "Search: Relay &lt;one&gt;" in page
    assert "<h2>Achromat</h2>" in page and "<h2>Singlet</h2>" in page
    assert "ACT508-200-A" in page and "LA1708-A" in page
    row = [figures.draw_named_plot(each.state, "spot_diagram") for each in designs]
    before = [figure.axes[0].get_xlim() for figure in row]
    share_axis_limits(row)
    after = {figure.axes[0].get_xlim() for figure in row}
    assert len(after) == 1 and max(limit[1] for limit in before) == next(iter(after))[1]
    with pytest.raises(ValueError, match="no designs"):
        build_comparison_html([])


def test_plots_with_nothing_to_show_are_left_out(model):
    # Every field is on the axis, so no design has distortion or field curvature: no rows. Nor is
    # there a map over a scan (#645).
    designs = [ComparedDesign(each.name, each.note, each.state) for each in model.named_designs]
    page = build_comparison_html(designs)
    assert ">Distortion</button>" not in page and ">Grid distortion</button>" not in page
    assert ">Rays at focus</button>" in page
    assert page.count('class="plot"') == 2 * (len(COMPARED_PLOTS) - 4)
    # One design with a tilted beam has it; the other says why it has none.
    designs[1].state.fields[0].angle_deg = 3.0
    page = build_comparison_html(designs)
    assert ">Distortion</button>" in page and ">Grid distortion</button>" in page
    assert page.count('class="missing">Tilt a beam off the axis') == 2
    assert 'id="enlarged"' in page and "ArrowRight" in page


def test_a_plot_with_nothing_drawn_keeps_its_own_scale(model):
    model.insert_element(model.make_aperture(50.0, 0.0))  # no light at all
    blocked = figures.draw_named_plot(model.state, "spot_diagram")
    lit = figures.draw_named_plot(model.named_designs[0].state, "spot_diagram")
    own = blocked.axes[0].get_xlim()
    share_axis_limits([blocked, lit])
    assert blocked.axes[0].get_xlim() == own


def test_the_focal_lengths_and_spot_radii_each_share_a_row_labelled_with_their_units(model):
    readouts = summary_rows(model.named_designs[0].state)
    assert "EFL" not in readouts and "Airy radius" not in readouts
    focal = readouts["Focal lengths"]
    assert focal.startswith("BFL = ") and ", EFL = " in focal and focal.endswith(" mm")
    spot = readouts["Spot radius (selected field)"]
    assert spot.startswith("RMS = ") and ", Airy = " in spot and spot.endswith(" µm")


def test_the_rays_at_focus_are_those_of_the_largest_field_angle(model):
    state = copy.deepcopy(model.named_designs[0].state)
    on_axis = copy.deepcopy(state.fields[0])
    tilted = copy.deepcopy(state.fields[0])
    on_axis.angle_deg = 0.0
    tilted.angle_deg = 2.0
    state.fields = [on_axis, tilted]
    state.selected_field_index = 0  # the on-axis field: not what the comparison shows
    assert largest_angle_field_index(state) == 1
    shown = _row_figures([state], "focal_rays")[0].axes[0].get_title()
    assert shown == figures.draw_focal_rays_of_field(state, 1).axes[0].get_title()
    assert shown != figures.draw_selected_focal_rays(state).axes[0].get_title()


def test_with_every_field_on_the_axis_the_largest_angle_is_the_selected_field(model):
    state = copy.deepcopy(model.named_designs[0].state)
    state.fields = [copy.deepcopy(state.fields[0]), copy.deepcopy(state.fields[0])]
    state.selected_field_index = 1
    assert largest_angle_field_index(state) == 1


def test_the_airy_radius_is_named_on_its_dashed_line(model):
    figure = figures.draw_named_plot(model.named_designs[0].state, "rms_vs_field")
    assert "Airy radius" in [text.get_text() for text in figure.axes[0].texts]


def test_each_row_title_is_a_button_that_folds_its_row(model):
    designs = [ComparedDesign(each.name, each.note, each.state) for each in model.named_designs]
    page = build_comparison_html(designs)
    rows = page.count('<tbody class="row-group">')
    assert rows > 2 and page.count('class="row-toggle"') == rows
    # The title is a line of its own above the row's cells, across every column.
    assert page.count(f'<tr class="row-head"><th colspan="{len(designs)}">') == rows
    assert rows == len(re.findall(r'<td class="plot"|<td class="missing"', page)) / len(designs)


def test_the_readouts_are_one_panel_per_design_with_a_line_each_and_no_fold(model):
    designs = [ComparedDesign(each.name, each.note, each.state) for each in model.named_designs]
    page = build_comparison_html(designs)
    panels = re.findall(r'<div class="readouts-panel">(.*?)</div>', page)
    assert len(panels) == len(designs)
    for panel, design in zip(panels, designs):
        assert panel.count("<p>") == len(summary_rows(design.state))
        assert '<span class="readout-name">Focal lengths</span> BFL = ' in panel
    readouts = re.search(r'<tbody class="readouts">.*?</tbody>', page).group(0)
    assert "row-toggle" not in readouts


def test_the_ray_diagrams_rays_are_thinner_than_the_reports(model):
    figure = figures.draw_named_plot(model.named_designs[0].state, "ray_diagram")
    thin_rays(figure)
    widths = {
        line.get_linewidth()
        for line in figure.axes[0].lines
        if (line.get_gid() or "").startswith("field-")
    }
    assert widths == {RAY_LINE_WIDTH}


def tilted_pair(model) -> list:
    """The two designs, each with its beam tilted, so that they have field curvature."""
    states = [copy.deepcopy(each.state) for each in model.named_designs]
    for state in states:
        state.fields[0].angle_deg = 3.0
    return states


def test_the_field_curvature_of_every_design_is_drawn_in_one_unit(model):
    # Each plot picks µm or mm from its own largest shift; sharing the numbers of a row
    # drawn in two units made a worse design look as good as a better one.
    states = tilted_pair(model)
    states[0].fields[-1].angle_deg = 0.5  # shifts of micrometres here, of millimetres in the other
    states[1].fields[-1].angle_deg = 10.0
    alone = [_row_figures([state], "field_curvature")[0].axes[0].get_xlabel() for state in states]
    assert alone == ["focus shift from axial focus (\u00b5m)", "focus shift from axial focus (mm)"]
    row = _row_figures(states, "field_curvature")
    units = {figure.axes[0].get_xlabel() for figure in row}
    assert units == {"focus shift from axial focus (mm)"}


def test_the_rays_at_focus_of_every_design_fill_the_shared_z_range(model):
    # A design whose rays were worked out over a shorter z range left part of the row's
    # shared axis empty.
    states = tilted_pair(model)
    row = _row_figures(states, "focal_rays")
    ranges = [figure.axes[0].get_xlim() for figure in row]
    assert ranges[0] == pytest.approx(ranges[1])
    for figure, (left, right) in zip(row, ranges):
        drawn = [line.get_xdata() for line in figure.axes[0].lines if len(line.get_xdata()) > 2]
        z = np.concatenate([np.asarray(each, dtype=float) for each in drawn])
        assert np.nanmax(z) == pytest.approx(right)


def test_the_overlaid_curves_are_not_drawn_again_side_by_side(model):
    kinds = [kind for kind, _title in COMPARED_PLOTS]
    assert "through_focus" not in kinds and "rms_vs_field" not in kinds
    assert "mtf" in kinds  # not overlaid


# ------------------------------------------------------------------- scripts and agents


def test_bench_and_agent_tools(tmp_path):
    bench = act508_bench()
    bench.save_design("First", note="as it starts")
    bench.set_field(0, angle_deg=2.0)
    assert bench.design_is_edited
    bench.save_design("Second")
    with pytest.raises(ValueError, match="overwrite"):
        bench.save_design("Second")
    bench.save_design("Second", note="tilted", overwrite=True)
    assert [(each.name, each.is_current) for each in bench.designs] == [
        ("First", False),
        ("Second", True),
    ]
    bench.choose_design("First")
    assert bench.fields[0].angle_deg == 0.0
    bench.edit_design("First", note="flat")
    assert bench.designs[0].note == "flat"
    page = bench.write_comparison(tmp_path / "compare.html")
    assert "<h2>Second</h2>" in page.read_text(encoding="utf-8")
    bench.remove_design("Second")
    assert [each.name for each in bench.designs] == ["First"]

    tools = DesignTools(act508_model())
    tools.save_design("Only")
    assert tools.get_design()["current_design"] == "Only"
    readouts = tools.compare_designs()["designs"][0]["readouts"]
    assert readouts["Elements"] == "ACT508-200-A" and "EFL = " in readouts["Focal lengths"]
    json.dumps(tools.list_designs(), allow_nan=False)


def test_a_switch_keeps_the_field_at_the_same_angle_else_the_same_number_else_the_first():
    from raycrafter.core.named_designs import equivalent_field_index
    from raycrafter.core.state import BeamField, OpticalState

    def beams(*angles: float, wavelength_nm: float = 555.0) -> OpticalState:
        return OpticalState(
            fields=[BeamField(angle_deg=a, wavelength_nm=wavelength_nm) for a in angles]
        )

    old = beams(0.0, 2.0, 5.0)
    old.selected_field_index = 1
    assert equivalent_field_index(old, beams(5.0, 0.0, 2.0)) == 2
    assert equivalent_field_index(old, beams(1.0, 3.0, 6.0)) == 1  # counts match
    assert equivalent_field_index(old, beams(1.0, 3.0)) == 0
    assert equivalent_field_index(old, beams(2.0, 2.0, wavelength_nm=600.0)) == 0


@pytest.mark.parametrize(
    "kept_by_id", ["nothing", "fast scanner", "element tolerances", "compensator"]
)
def test_a_reopened_project_is_still_its_named_design(tmp_path, kept_by_id):
    # Element ids are made new on loading, and once made what is kept by id (the fast scanner,
    # a lens's own tolerances, a compensator gap) differ from the named design's.
    model = OpticalModel(empty=True)
    model.add_mirror(diameter_mm=30.0)
    model.add_mirror(diameter_mm=10.0)
    model.set_mirror_scan(0, True)
    model.set_mirror_scan(1, True)
    model.add_lens("AC254-050-A")
    if kept_by_id == "fast scanner":
        model.set_fast_scanner(0)
    elif kept_by_id == "element tolerances":
        model.set_element_tolerances(2, decentre_mm=0.2)
    elif kept_by_id == "compensator":
        model.state.tolerances.compensator_gaps = [model.state.elements[2].element_id]
    model.add_named_design("Chosen")
    path = model.save_project(tmp_path / "chosen")

    reopened = OpticalModel(empty=True)
    reopened.load_project(path)
    assert reopened.current_design() == "Chosen"
    assert not reopened.design_is_edited()
