"""The HTML report builds from a model, without opening a browser."""

import json
import re

import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.examples import basic_microscope
from raycrafter.core.state import state_to_dict
from raycrafter.report import build_report_html, viewer_3d
from raycrafter.report.report_process import ReportProcess


def test_report_contains_every_plot(focused_model):
    focused_model.state.selected_field.angle_deg = 3.0
    page = build_report_html(focused_model)
    assert page.startswith("<!DOCTYPE html>")
    for key in (
        "footprint_diagram",
        "wavefront_map",
        "opd_fan",
        "encircled_energy",
        "incident_angles",
        "seidel",
    ):
        assert f'data-key="{key}"' in page
    assert "ACT508-200-A" in page


def test_report_gives_the_field_of_view_once_a_field_is_off_the_axis(focused_model):
    on_axis_only = build_report_html(focused_model)
    assert 'data-key="footprint"' in on_axis_only and 'data-key="rms_vs_field"' in on_axis_only
    assert '<span class="label">Field of view</span>' not in on_axis_only

    focused_model.state.selected_field.angle_deg = 3.0
    page = build_report_html(focused_model)
    assert '<span class="label">Field of view</span>' in page
    card = page[page.index('data-card="footprint"') :].split("</section>")[0]
    assert "mm over ±3 deg" in card and "image x=" not in card  # no list of field positions


def test_a_marked_back_aperture_adds_its_three_plots(focused_model):
    assert 'data-key="back_aperture"' not in build_report_html(focused_model)
    focused_model.set_back_aperture(0)
    page = build_report_html(focused_model)
    assert 'data-key="back_aperture"' in page and 'data-key="pupil_walk"' in page
    assert 'data-key="pupil_power"' in page
    assert "ACT508-200-A (back aperture)" in page


def test_report_includes_a_paraxial_lens(focused_model):
    # f = -500 mm keeps a real focus within focusing.FURTHEST_FOCUS_MM of the last lens (#167);
    # -150 mm would put it about 4 m away, so autofocus would find none.
    focused_model.insert_element(focused_model.make_paraxial_lens(-500.0, z=40.0))
    focused_model.autofocus()
    page = build_report_html(focused_model)
    assert "Paraxial f=-500 mm" in page


def test_a_finite_object_report_adds_the_two_distortion_plots():
    model = OpticalModel(empty=True)
    model.state = basic_microscope()
    page = build_report_html(model)
    assert 'data-key="grid_distortion"' in page and 'data-key="distortion"' in page
    assert "Max distortion +0.000%" in page


def packed_text(page: str, name: str) -> str:
    """The text of the <script data-packed=name> element, unpacked."""
    start = f'<script type="text/plain" data-packed="{name}">'
    after_start = page[page.index(start) + len(start) :]
    return viewer_3d.unpack(after_start[: after_start.index("</script>")])


def test_report_carries_the_3d_view_and_everything_it_needs(focused_model):
    """Issue #51: the report is one file that can be shared and opened without the internet."""
    page = build_report_html(focused_model)
    assert 'id="viewer3d"' in page

    scene = json.loads(packed_text(page, "scene"))
    assert scene["format"] == "raycrafter-scene"
    assert "ACT508-200-A" in [item["name"] for item in scene["objects"]]
    assert set(scene["views"]) == {"3D", "Side", "Top", "End"}

    # three.js and the viewer travel inside the page, complete and packed.
    for name, file_name in viewer_3d.THREE_MODULES.items():
        assert packed_text(page, name) == viewer_3d.read_asset(file_name)
    assert packed_text(page, "viewer") == viewer_3d.read_asset("viewer3d.js")
    assert "DecompressionStream" in page  # the boot script, which says when it is missing

    assert not fetched_from_elsewhere(page)


def fetched_from_elsewhere(page: str) -> bool:
    """True if the page would fetch anything: links to click fetch nothing. Only a whole tag as
    the parts list writes it is let through, not whatever is between "<a " and ">"."""
    link_tag = r'<a href="https://[^"<>]*" target="_blank" rel="noopener">'
    without_links = re.sub(link_tag, "", page)
    return re.search(r"""(src|href)\s*=\s*["']https?:""", without_links) is not None


@pytest.mark.parametrize(
    "html",
    [
        '<img src="https://example.org/a.png">',
        "<script src='https://example.org/a.js'></script>",
        '<link rel="stylesheet" href="https://example.org/a.css">',
        '<script>image.src = "https://example.org/a.png"</script>',
        '<script>if (i <a ) image.src = "https://example.org/a.png"; if (b> i) stop()</script>',
    ],
)
def test_what_a_page_would_fetch_is_noticed(html):
    assert fetched_from_elsewhere(html)
    link = '<a href="https://example.org/" target="_blank" rel="noopener">a link</a>'
    assert not fetched_from_elsewhere(link)


def test_the_report_is_small(focused_model):
    """Stage 1 of the redesign: packing took a one-lens report from 2.6 MB to 1.2 MB."""
    assert len(build_report_html(focused_model).encode("utf-8")) < 1.5e6


def test_the_figures_carry_no_metadata(focused_model):
    assert "<metadata>" not in build_report_html(focused_model)


def test_a_part_name_cannot_end_a_script_early(focused_model):
    focused_model.state.elements[0].part_number = "</script><b>lens"
    page = build_report_html(focused_model)
    scene = json.loads(packed_text(page, "scene"))
    assert "</script><b>lens" in [item["name"] for item in scene["objects"]]
    assert "</script><b>lens" not in page  # not as text of the page, whatever the scripts say


def test_the_report_process_builds_the_report_of_the_design_it_is_sent(focused_model):
    """A real worker process (issue #68): it builds, survives a bad request, and stops."""
    report_process = ReportProcess()
    try:
        page = report_process(state_to_dict(focused_model.state))
        assert "ACT508-200-A" in page and 'id="viewer3d"' in page
        worker = report_process._process

        with pytest.raises(RuntimeError, match="KeyError"):
            report_process({"nonsense": 1})
        focused_model.delete_element(0)
        assert "There is no lens" in report_process(state_to_dict(focused_model.state))
        assert report_process._process is worker  # one worker is kept

        worker.kill()  # as if it had crashed: the next report starts another
        worker.wait(5.0)
        assert "There is no lens" in report_process(state_to_dict(focused_model.state))
        worker = report_process._process
    finally:
        report_process.close()
    assert worker.poll() is not None


def test_the_report_worker_ends_when_its_input_does():
    """When RayCrafter closes the pipe, or is killed, which closes it too, the worker ends."""
    report_process = ReportProcess()
    worker = report_process._start()
    try:
        worker.stdin.close()
        assert worker.wait(60.0) == 0
    finally:
        report_process.close()


def test_the_report_has_no_star_pictures_with_or_without_a_telescope(focused_model):
    """The star pictures (#379) are for the window's tabs only; the report never holds them."""
    telescope = OpticalModel(empty=True)
    telescope.add_instrument("newtonian", {})
    for model in (focused_model, telescope):
        page = build_report_html(model)
        assert 'data-key="star_field"' not in page and 'data-key="star_test"' not in page
