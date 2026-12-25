"""GUI tests: the folded side view says which thing is the image plane and which the mirror that
sends the light back, and hatches the back of each mirror (#588)."""

import numpy as np
import pytest
from PyQt6.QtCore import QPointF, QRectF

from raycrafter.gui.folded_tags import MirrorBack
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tag_labels import TAG_TRIM_PX
from tests.return_pass_benches import tools_for_empty_bench


def mirror_only(tools):
    tools.add_lens("AC254-100-A")
    tools.add_lens("AC254-050-A")
    tools.model.flip_lens(1)
    tools.set_gap(0, 140.497)
    tools.add_mirror(incidence_deg=0.0)
    tools.set_gap(1, 40)


def sent_back(tools):
    mirror_only(tools)
    tools.send_light_back(2, 0)


def third_lens(tools):
    sent_back(tools)
    tools.add_lens("AC254-150-A")
    tools.set_gap(5, 50)
    tools.model.autofocus()


def fold_45(tools):
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=45)
    tools.set_gap(0, 50)
    tools.model.autofocus()


def periscope(tools):
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=45)
    tools.add_mirror(incidence_deg=45)
    tools.model.set_mirror(2, turn_deg=270.0)
    tools.set_gap(0, 30)
    tools.set_gap(1, 40)
    tools.model.autofocus()


def schmidt_cassegrain(tools):
    tools.model.add_instrument("sct")


RETURN_DESIGNS = [sent_back, third_lens]
DESIGNS = [mirror_only, *RETURN_DESIGNS, fold_45, periscope, schmidt_cassegrain]


def folded_window(application, build) -> MainWindow:
    tools = tools_for_empty_bench()
    build(tools)
    window = MainWindow(tools.model)
    window.resize(1280, 800)
    window.show()
    window.folded.show_folded()
    window.recompute_and_redraw()
    application.processEvents()
    return window


def tag_rect(tag) -> QRectF:
    """A tag's box in the plot item's pixels."""
    return tag.mapRectToParent(tag.boundingRect()).adjusted(0, TAG_TRIM_PX, 0, -TAG_TRIM_PX)


def shown_tags(window) -> dict:
    tags = window.folded.view.tags.tags
    return {tag.toPlainText(): tag_rect(tag) for tag in tags if tag.isVisible()}


def lens_rects(window) -> list[QRectF]:
    """The boxes of the glass, in the plot item's pixels."""
    view_box = window.folded.view.getPlotItem().vb
    plot_item = window.folded.view.getPlotItem()
    rects = []
    for item in window.folded.view.element_items:
        if hasattr(item, "brush") and hasattr(item, "path"):
            box = item.path().boundingRect()
            corners = [view_box.mapViewToScene(c) for c in (box.topLeft(), box.bottomRight())]
            corners = [plot_item.mapFromScene(c) for c in corners]
            rects.append(QRectF(*corners).normalized())
    return rects


def check_tags(window, texts: set[str]):
    tags = shown_tags(window)
    assert set(tags) == texts
    area = window.folded.view.getPlotItem().vb.geometry()
    buttons = window.folded.view.tags.button_rects()
    assert buttons, "the Unfold button lies over the view"
    for name, rect in tags.items():
        assert area.adjusted(-0.5, -0.5, 0.5, 0.5).contains(rect), name
        for other in [*buttons, *lens_rects(window)]:
            assert not rect.intersects(other), name
        assert all(not rect.intersects(each) for key, each in tags.items() if key != name)


@pytest.mark.parametrize("build", DESIGNS)
def test_the_folded_view_tags_the_image_and_a_return_mirror(application, build):
    window = folded_window(application, build)
    texts = {"image", "return mirror"} if build in RETURN_DESIGNS else {"image"}
    check_tags(window, texts)
    window.resize(900, 650)
    application.processEvents()
    check_tags(window, texts)


def test_each_tag_is_beside_what_it_names(application):
    window = folded_window(application, sent_back)
    state, view = window.model.state, window.folded.view
    view_box, plot_item = view.getPlotItem().vb, view.getPlotItem()
    tags = shown_tags(window)
    image_z = view.image_curve.getData()[0][0]  # where it is drawn: folded back in space
    for name, z in (("image", image_z), ("return mirror", state.elements[2].z)):
        line_x = plot_item.mapFromScene(view_box.mapViewToScene(QPointF(z, 0.0))).x()
        assert tags[name].left() - 10 < line_x < tags[name].right() + 10, name


def test_the_tags_of_what_is_zoomed_out_of_view_are_hidden(application):
    window = folded_window(application, third_lens)
    window.folded.view.getPlotItem().vb.setRange(xRange=(100.0, 200.0), padding=0)
    application.processEvents()
    assert not shown_tags(window)


@pytest.mark.parametrize(
    "build, backs",
    [
        (mirror_only, [(1.0, 0.0)]),
        (fold_45, [(np.sqrt(0.5), -np.sqrt(0.5))]),
        (periscope, [(np.sqrt(0.5), -np.sqrt(0.5)), (np.sqrt(0.5), np.sqrt(0.5))]),
    ],
)
def test_each_mirror_is_hatched_on_the_side_the_light_does_not_meet(application, build, backs):
    window = folded_window(application, build)
    items = window.folded.view.element_items
    hatched = [item for item in items if isinstance(item, MirrorBack)]
    assert len(hatched) == len(backs)
    for item, back in zip(hatched, backs):
        assert item.back == pytest.approx(back, abs=1e-6)
        assert len(item.strokes(item.getViewBox().mapViewToScene)) >= 5
