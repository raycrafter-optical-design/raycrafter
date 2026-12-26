"""The MTF tab's two views (#551): the diffraction MTF or the geometric MTF, chosen in its
heading; the geometric one shown anyway where the aberrations are too large for diffraction."""

from pathlib import Path

from raycrafter import Bench
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.zmx_import import load_zmx
from raycrafter.gui.analysis_panels import GEOMETRIC_LINE, INSTEAD_LINE
from raycrafter.gui.main_window import MainWindow

DATA = Path(__file__).parents[2] / "data" / "zemax"


def legend_names(panel) -> list[str]:
    legend = panel.getPlotItem().legend
    return [legend.getLabel(curve).text for curve in (panel.tangential_curve, panel.sagittal_curve)]


def test_the_heading_chooses_the_geometric_mtf_and_back(application, discard_unsaved_changes):
    window = MainWindow()
    window.show()
    window.show_tab(window.mtf_panel)
    window.update_slow_plots()
    panel = window.mtf_panel
    heading = window.tabs_holding(panel).heading
    assert heading.controls is panel.heading_controls and panel.heading_controls.isVisible()
    diffraction = panel.tangential_curve.getData()[1].copy()
    assert legend_names(panel) == ["tangential", "sagittal"] and panel.note.toPlainText() == ""

    panel.view_buttons.button(1).click()  # Geometric: the window works it out at once
    assert panel.geometric_chosen
    assert legend_names(panel) == ["tangential (geometric)", "sagittal (geometric)"]
    assert panel.note.toPlainText() == GEOMETRIC_LINE
    geometric = panel.tangential_curve.getData()[1]
    assert geometric.size and not (
        geometric.size == diffraction.size and (geometric == diffraction).all()
    )

    panel.view_buttons.button(0).click()
    assert legend_names(panel) == ["tangential", "sagittal"] and panel.note.toPlainText() == ""


def test_too_aberrated_for_diffraction_it_shows_the_geometric_mtf(
    application, discard_unsaved_changes
):
    """A plano-convex lens at f/1.7: too much spherical aberration."""
    window = MainWindow()
    window.show()
    bench = Bench(empty=True)
    bench.add_lens("LA1951-A")
    bench.set_field(0, diameter_mm=15.0, wavelength_nm=550.0)
    bench.autofocus()
    window.model.state = bench.state()
    window.show_new_design()
    window.show_tab(window.mtf_panel)
    window.update_slow_plots()
    panel = window.mtf_panel
    assert not panel.geometric_chosen
    names = [name.removesuffix(" (stops short)") for name in legend_names(panel)]
    assert names == ["tangential (geometric)", "sagittal (geometric)"]
    assert panel.note.toPlainText() == INSTEAD_LINE
    assert panel.toolTip() == ""


def test_far_from_focus_it_shows_the_diffraction_mtf(application, discard_unsaved_changes):
    """Thorlabs' MPD129-G01 at 1 degree, 16 waves RMS of coma: worked out frequency by frequency
    (#440). The Strehl ratio, which needs the whole wavefront, is given as next to nothing."""
    window = MainWindow()
    window.show()
    state = load_zmx(DATA / "thorlabs_MPD129-G01.zmx", window.model.catalog).state
    state.fields[0] = swung_to_angle(state, state.fields[0], 1.0)
    window.model.state = state
    window.show_new_design()
    window.show_tab(window.mtf_panel)
    window.update_slow_plots()
    assert legend_names(window.mtf_panel) == ["tangential", "sagittal"]
    assert window.mtf_panel.note.toPlainText() == ""

    window.show_tab(window.psf_panel)
    window.update_slow_plots()
    title = window.psf_panel.plot_widget.getPlotItem().titleLabel.text
    assert "Strehl ≈ 0 (&lt; 0.01)" in title  # HTML, which shows "<"
