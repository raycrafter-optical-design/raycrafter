"""The evaluation plane in the report and its figures (#245)."""

from raycrafter.core.model import OpticalModel
from raycrafter.report import build_report_html, figures


def separated_model(z_mm: float) -> OpticalModel:
    model = OpticalModel()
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
    assert not {"detector", "footprint_diagram", "back_aperture", "seidel"} & set(
        figures.EVALUATION_PLANE_PLOTS
    )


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
