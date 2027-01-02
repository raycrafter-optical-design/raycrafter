"""The evaluation plane in the report and its figures (#245)."""

import re

from raycrafter.core.model import OpticalModel
from raycrafter.report import build_report_html, figures
from tests.act508 import act508_model


def separated_model(z_mm: float) -> OpticalModel:
    model = act508_model()
    model.autofocus()
    model.set_evaluation_plane(z_mm)
    return model


def test_plots_that_follow_the_plane_say_so_and_the_others_do_not():
    state = separated_model(250.0).state
    caption = "at the evaluation plane, z = 250.0 mm"
    spot = figures.draw_named_plot(state, "spot_diagram")
    assert caption in [text.get_text() for text in spot.texts]
    rays = figures.draw_named_plot(state, "ray_diagram")
    assert caption not in [text.get_text() for text in rays.texts]
    assert "spot_diagram" in figures.EVALUATION_PLANE_PLOTS
    assert not {"detector", "footprint_diagram", "back_aperture"} & set(
        figures.EVALUATION_PLANE_PLOTS
    )
    # Seidel follows it (#249): the surfaces in front of the plane, said so.
    assert "seidel" in figures.EVALUATION_PLANE_PLOTS


def test_the_report_adds_a_section_at_the_plane_and_keeps_the_image_plane():
    model = separated_model(250.0)
    model.couple_evaluation_plane()
    coupled = build_report_html(model)
    assert 'class="grid evaluation-plane"' not in coupled
    model.separate_evaluation_plane()
    report = build_report_html(model)
    assert 'class="grid evaluation-plane"' in report
    assert "At the evaluation plane, z = 250.0 mm" in report
    assert report.count("at the evaluation plane, z = 250.0 mm") >= 5  # one per plot
    # The main part is still of the image plane: its spot card says what the coupled one does.
    start = '<h2>Spot diagram</h2><p class="sub">'
    subtitle = coupled[coupled.index(start) :].split("</p>")[0]
    assert report.index(subtitle) < report.index('class="grid evaluation-plane"')
    assert model.evaluation_z() == 250.0  # the report changed nothing


def test_the_seidel_plot_says_it_is_of_the_surfaces_in_front_of_the_plane():
    """The default doublet has three surfaces, all in front of a plane behind it; a plane
    inside nothing can cut it, so the sums are the whole design's: the bar says "to the plane"."""
    state = separated_model(250.0).state
    figure = figures.draw_named_plot(state, "seidel")
    assert "at the evaluation plane, z = 250.0 mm" in [text.get_text() for text in figure.texts]
    labels = [label.get_text() for label in figure.axes[0].get_xticklabels()]
    assert labels[-1] == "Sum to the plane"
    whole = figures.draw_named_plot(act508_model().state, "seidel")
    assert [label.get_text() for label in whole.axes[0].get_xticklabels()][-1] == "Sum"


def test_the_image_simulation_figure_says_where_the_image_is():
    state = separated_model(250.0).state
    figure = figures.draw_named_plot(state, "image_simulation")
    assert "at the evaluation plane, z = 250.0 mm" in [text.get_text() for text in figure.texts]


def chip_value(report: str, label: str) -> str:
    """The value of the chip with this label (prefix) in the report's HTML."""
    start = report.index(f'<span class="label">{label}')
    return report[report.index('<span class="value">', start) :].split("</span>")[0]


def test_the_chips_follow_the_plane_while_separate_and_return_when_coupled():
    """RMS radius, image height and Airy radius are the evaluation plane's, labelled so (#283,
    Rob 261206); the image plane's go in the section; coupled again, they are the image's."""
    model = separated_model(250.0)
    model.couple_evaluation_plane()
    coupled = build_report_html(model)
    image_rms = chip_value(coupled, "RMS radius")
    assert "at the evaluation plane" not in coupled.split("<h2>")[0]
    model.separate_evaluation_plane()
    separate = build_report_html(model)
    assert "RMS radius (at the evaluation plane)</span>" in separate
    assert "Airy radius (at the evaluation plane)</span>" in separate
    assert chip_value(separate, "RMS radius") != image_rms
    plain = image_rms.removeprefix('<span class="value">')
    assert f"RMS radius {plain}" in separate  # the section has the image plane's
    model.couple_evaluation_plane()
    assert chip_value(build_report_html(model), "RMS radius") == image_rms


def test_the_chips_keep_their_places():
    """The chips that follow the plane stay where they were: RMS radius after the planes,
    the Airy radius after the f-number, coupled or separate (#283)."""
    model = separated_model(250.0)
    for separate in (False, True):
        if not separate:
            model.couple_evaluation_plane()
        else:
            model.separate_evaluation_plane()
        head = build_report_html(model).split("<h2>")[0]
        labels = [part.split("<")[0] for part in head.split('<span class="label">')[1:]]
        planes = 3 if separate else 2  # Fields, Image plane (and Evaluation plane)
        assert labels[planes].startswith("RMS radius")
        assert labels[labels.index("f-number") + 1].startswith("Airy radius")


def test_the_field_curvature_of_both_planes_says_where_its_zero_is():
    model = separated_model(250.0)
    model.state.selected_field.angle_deg = 3.0
    report = build_report_html(model)
    planes = re.findall(r"Zeroed on the axial focus, which is [^<]*the (\w+ plane)", report)
    assert planes == ["image plane", "evaluation plane"]
