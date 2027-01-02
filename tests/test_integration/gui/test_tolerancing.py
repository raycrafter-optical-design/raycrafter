"""GUI tests: Analyse > Tolerance analysis and its saved reports (#252)."""

import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path

import anyio
import pytest
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox, QWidget

from raycrafter.control.link import LinkClient
from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel
from raycrafter.core.mount_presets import MOUNT_PRESETS
from raycrafter.gui import tolerance_actions
from raycrafter.gui.agent_link import AgentLink
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tolerance_actions import (
    AUTO_PICK,
    REFOCUS_ONLY,
    SCRIPT_GAPS,
    ToleranceDialog,
    report_path,
)
from raycrafter.mcp_server.server import build_server
from tests.act508 import act508_model
from tests.return_pass_benches import double_pass_bench


def analyse_menu_texts(window: MainWindow) -> list[str]:
    (analyse,) = [a.menu() for a in window.menuBar().actions() if a.text() == "Analyse"]
    return [action.text() for action in analyse.actions()]


def test_the_dialog_shows_and_sets_the_designs_tolerance_set(application):
    window = MainWindow(act508_model())
    assert analyse_menu_texts(window)[:3] == [
        "Web report",
        "Tolerance analysis...",
        "Saved tolerance reports",
    ]
    window.model.add_lens("AC254-050-A")
    window.model.set_tolerances(tilt_deg=0.1, compensator_gaps=[0])
    dialog = ToleranceDialog(window, window.model)
    assert dialog.tilt.value() == 6.0  # arcminutes
    assert dialog.shim.currentData() == 0
    dialog.decentre.setValue(20.0)
    dialog.shim.setCurrentIndex(dialog.shim.findData(REFOCUS_ONLY))
    settings = dialog.settings()
    assert settings["decentre_mm"] == 0.02 and settings["compensator_gaps"] == []
    assert settings["auto_pick_gap"] is False
    dialog.shim.setCurrentIndex(dialog.shim.findData(AUTO_PICK))
    assert dialog.settings()["auto_pick_gap"] is True
    # The source's placing (#254): its distance means nothing with the source on the lens.
    dialog.source_tilt.setValue(10.0)
    assert dialog.settings()["source_tilt_deg"] == pytest.approx(10.0 / 60.0)
    assert dialog.source_decentre.isEnabled() and not dialog.source_gap.isEnabled()


def test_no_simulated_builds_is_shown_again_when_the_dialog_is_reopened(application):
    window = MainWindow(act508_model())
    dialog = ToleranceDialog(window, window.model)
    dialog.builds.setValue(0)
    window.model.set_tolerances(**dialog.settings())
    again = ToleranceDialog(window, window.model)
    assert again.builds.value() == 0 and not again.with_monte_carlo


def test_several_gaps_set_by_a_script_are_kept_unless_another_choice_is_made(application):
    window = MainWindow(act508_model())
    window.model.add_lens("AC254-050-A")
    window.model.add_lens("AC254-050-A")
    window.model.set_tolerances(compensator_gaps=[0, 1])
    dialog = ToleranceDialog(window, window.model)
    assert dialog.shim.currentText() == "Shim 2 gaps (set by a script)"
    assert dialog.settings()["compensator_gaps"] == [0, 1]
    assert not window.tolerancing._differs(dialog.settings())
    dialog.shim.setCurrentIndex(dialog.shim.findData(1))
    assert dialog.settings()["compensator_gaps"] == [1]
    window.model.set_tolerances(**dialog.settings())
    assert ToleranceDialog(window, window.model).shim.findData(SCRIPT_GAPS) == -1


def test_the_dialog_says_and_sets_the_wavelengths_judged(application):
    window = MainWindow(act508_model())
    model = window.model
    model.state.fields[0].wavelength_nm = 555.0
    dialog = ToleranceDialog(window, model)
    texts = [dialog.wavelengths.itemText(n) for n in range(dialog.wavelengths.count())]
    assert texts == ["555 nm, the largest field's"]  # one wavelength: nothing else to offer
    assert dialog.settings()["wavelengths_nm"] == []
    for wavelength_nm, angle_deg in ((640.0, 1.0), (488.0, 2.0)):
        model.add_field()
        model.state.fields[-1].wavelength_nm = wavelength_nm
        model.state.fields[-1].angle_deg = angle_deg
    dialog = ToleranceDialog(window, model)
    texts = [dialog.wavelengths.itemText(n) for n in range(dialog.wavelengths.count())]
    assert texts == ["488 nm, the largest field's", "488, 555 and 640 nm together"]
    assert dialog.settings()["wavelengths_nm"] == []  # the default is as it was
    dialog.wavelengths.setCurrentIndex(1)
    assert dialog.settings()["wavelengths_nm"] == [488.0, 555.0, 640.0]
    assert window.tolerancing._differs(dialog.settings())
    model.set_tolerances(**dialog.settings())
    assert ToleranceDialog(window, model).wavelengths.currentIndex() == 1
    # What a script chose is kept as it is, in its order too.
    for saved, text in (
        ([640.0, 488.0, 555.0], "488, 555 and 640 nm together"),
        ([900.0, 920.0], "900 and 920 nm (saved with the design)"),
        ([488.0], "488 nm, the largest field's"),
    ):
        model.set_tolerances(wavelengths_nm=saved)
        dialog = ToleranceDialog(window, model)
        assert dialog.wavelengths.currentText() == text
        assert dialog.settings()["wavelengths_nm"] == saved


def test_the_mount_chosen_is_shown_again_when_the_dialog_is_reopened(application):
    """#259: a new window starts with Thorlabs parts; then a choice, and a number changed after
    it, come back as they were left."""
    window = MainWindow()
    model = window.model
    dialog = ToleranceDialog(window, model)
    assert dialog.mount.currentData() == "thorlabs_parts"
    dialog.mount.setCurrentIndex(dialog.mount.findData("custom_machined"))
    model.set_tolerances(**dialog.settings())
    dialog = ToleranceDialog(window, model)
    assert dialog.mount.currentData() == "custom_machined"
    dialog.gap.setValue(0.5)
    model.set_tolerances(**dialog.settings())
    dialog = ToleranceDialog(window, model)
    assert dialog.mount.currentIndex() == -1 and dialog.gap.value() == 0.5
    assert dialog.decentre.value() == 50.0
    dialog.mount.setCurrentIndex(dialog.mount.findData("custom_machined"))
    assert dialog.gap.value() == 0.1


def test_a_mount_fills_the_boxes_and_a_value_of_ones_own_makes_it_custom(application):
    """#259. Nothing in the dialog moves as the mount and the line under it change."""
    window = MainWindow(act508_model())
    dialog = ToleranceDialog(window, window.model)
    dialog.show()
    application.processEvents()

    def geometry() -> list:
        return [w.geometry() for w in dialog.findChildren(QWidget) if w.isVisible()]

    placed, size = geometry(), dialog.size()
    before = dialog.settings()
    assert dialog.mount.currentText() == "Thorlabs parts"
    assert dialog.mount.count() == 2
    for key, preset in MOUNT_PRESETS.items():
        dialog.mount.setCurrentIndex(dialog.mount.findData(key))
        settings = dialog.settings()
        for name in ("decentre_mm", "tilt_deg", "gap_mm"):
            assert settings[name] == pytest.approx(getattr(preset, name))
        assert dialog.mount.currentData() == key
        assert dialog.mount_support.text() == preset.support_summary
        application.processEvents()
        assert geometry() == placed and dialog.size() == size
    dialog.gap.setValue(0.2)
    assert dialog.mount.currentIndex() == -1 and "Your own" in dialog.mount.placeholderText()
    shown = dialog.mount.grab().toImage()  # the text is drawn, not only set
    dialog.mount.setPlaceholderText("Another text")
    assert dialog.mount.grab().toImage() != shown
    assert dialog.decentre.value() == 50.0
    application.processEvents()
    assert geometry() == placed and dialog.size() == size
    dialog.mount.setCurrentIndex(dialog.mount.findData("thorlabs_parts"))
    assert dialog.settings() == before  # the design's own set again, so nothing to save
    dialog.close()


def test_the_dialog_sets_the_tilt_of_a_return_mirror_only_where_there_is_one(application):
    window = MainWindow(act508_model())
    assert ToleranceDialog(window, window.model).return_mirror_tilt is None
    window = MainWindow(double_pass_bench().model)
    dialog = ToleranceDialog(window, window.model)
    assert dialog.return_mirror_tilt.value() == 10.0  # arcminutes
    for key in ("custom_machined", "thorlabs_parts"):  # the lenses' mount leaves it as it is
        dialog.mount.setCurrentIndex(dialog.mount.findData(key))
        assert dialog.return_mirror_tilt.value() == 10.0
    assert not window.tolerancing._differs(dialog.settings())
    dialog.return_mirror_tilt.setValue(4.0)
    assert window.tolerancing._differs(dialog.settings())
    window.model.set_tolerances(**dialog.settings())
    assert window.model.state.tolerances.return_mirror_tilt_deg == pytest.approx(4.0 / 60.0)


def test_a_run_changes_the_set_and_opens_the_report(application, monkeypatch):
    window = MainWindow(act508_model())
    window.model.add_field()
    window.model.state.fields[1].angle_deg = 1.0
    window.model.autofocus()
    window.model.set_tolerances(included_tolerances=["decentre_mm"])

    def accept_with_few_builds(dialog: ToleranceDialog) -> QDialog.DialogCode:
        dialog.builds.setValue(3)
        return QDialog.DialogCode.Accepted

    opened = []
    monkeypatch.setattr(ToleranceDialog, "exec", accept_with_few_builds)
    monkeypatch.setattr(tolerance_actions.webbrowser, "open", opened.append)
    window.tolerancing.open_dialog()
    assert window.model.state.tolerances.monte_carlo_builds == 3
    deadline = time.monotonic() + 120.0
    while window.tolerancing.is_running and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.05)
    window.tolerancing.stop()
    # Opened once, at its first page; a design never saved has it in a temporary folder.
    assert len(opened) == 1
    assert re.search(r"/design_tolerance_\d{6}_\d{4}\.html$", opened[0])
    assert window.tolerancing.report is not None and window.tolerancing.report.exists()


def test_the_saved_reports_menu_lists_only_this_designs_newest_first(application, tmp_path):
    window = MainWindow(act508_model())
    window.model.project_path = tmp_path / "scan_lens.raycrafter"
    window.tolerancing.fill_saved_reports_menu(window.saved_tolerance_menu)
    assert not window.saved_tolerance_menu.menuAction().isEnabled()  # none made yet
    for name in (
        "scan_lens_tolerance_261203_0910.html",
        "scan_lens_tolerance_261204_1530.html",
        "other_design_tolerance_261204_1600.html",  # another design's
        "scan_lens_tolerance_261204_1530.html.part",  # being written
        "scan_lens_notes.html",
    ):
        (tmp_path / name).write_text("<html></html>")
    window.tolerancing.fill_saved_reports_menu(window.saved_tolerance_menu)
    assert window.saved_tolerance_menu.menuAction().isEnabled()
    texts = [action.text() for action in window.saved_tolerance_menu.actions()]
    assert texts == ["4 Dec 2026, 15:30", "3 Dec 2026, 09:10"]


def test_a_report_is_saved_beside_the_design_with_the_time_in_its_name(tmp_path):
    when = datetime(2026, 12, 4, 15, 30)
    design = tmp_path / "scan_lens.raycrafter"
    assert report_path(design, Path("/elsewhere"), when) == (
        tmp_path / "scan_lens_tolerance_261204_1530.html"
    )
    assert report_path(None, tmp_path, when) == tmp_path / "design_tolerance_261204_1530.html"


def test_a_design_that_cannot_be_toleranced_is_explained(application, monkeypatch):
    window = MainWindow(act508_model())
    window.model.delete_element(0)
    told = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: told.append(args[2]))
    window.tolerancing.open_dialog()
    assert told and "lens" in told[0]


def read_report_through_mcp(application, server, **arguments) -> dict:
    """Call the MCP tool from a thread, as the MCP server process does, while Qt runs events."""
    outcome = {}

    def call() -> None:
        outcome["result"] = anyio.run(server.call_tool, "get_open_tolerance_report", arguments)

    thread = threading.Thread(target=call)
    thread.start()
    while thread.is_alive():
        application.processEvents()
        time.sleep(0.005)
    thread.join()
    return json.loads(outcome["result"].content[0].text)


def test_an_agent_reads_the_open_tolerance_report_and_is_told_when_it_is_stale(
    application, monkeypatch, tmp_path
):
    """#295: no report, a run under way, the finished report, then a changed design."""
    window = MainWindow(act508_model())
    window.model.add_field()
    window.model.state.fields[1].angle_deg = 1.0
    window.model.autofocus()
    window.model.set_tolerances(included_tolerances=["decentre_mm"])
    endpoint_path = tmp_path / "agent_link.json"
    agent_link = AgentLink(window, endpoint_path)
    agent_link.start()
    server = build_server(OpticalModel(empty=True), LinkClient(endpoint_path))
    try:
        none = read_report_through_mcp(application, server)
        assert none["connected_to"] == "window" and none["report_open"] is False

        def accept_with_few_builds(dialog: ToleranceDialog) -> QDialog.DialogCode:
            dialog.builds.setValue(3)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(ToleranceDialog, "exec", accept_with_few_builds)
        monkeypatch.setattr(tolerance_actions.webbrowser, "open", lambda url: None)
        window.tolerancing.open_dialog()
        under_way = read_report_through_mcp(application, server)
        assert under_way["report_open"] is False and "running" in under_way["message"]
        deadline = time.monotonic() + 120.0
        while window.tolerancing.is_running and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.05)
        window.tolerancing.stop()

        answer = read_report_through_mcp(application, server)
        assert answer["connected_to"] == "window" and answer["report_open"] is True
        assert answer["stale"] is False and answer["source"] == "window"
        assert answer["report_file"] == str(window.tolerancing.report)
        shown = answer["result"]
        assert shown["tolerance_set"]["monte_carlo_builds"] == 3
        assert shown["tolerance_set"]["included_tolerances"] == ["decentre_mm"]
        assert shown["sensitivity"] and shown["advice"]["quality"]
        assert shown["monte_carlo"]["builds"] == 3 and "per_build" not in shown["monte_carlo"]
        with_builds = read_report_through_mcp(application, server, include_builds=True)
        assert len(with_builds["result"]["monte_carlo"]["per_build"]["worst_strehl"]) == 3

        window.model.set_tolerances(decentre_mm=0.2)  # the user changes the design afterwards
        stale = read_report_through_mcp(application, server)
        assert stale["stale"] is True and "tolerance set" in stale["stale_reason"]
        assert stale["result"]["advice"] == answer["result"]["advice"]  # what was made

        # A new run, under way and then cancelled, leaves the finished report readable.
        window.model.set_tolerances(monte_carlo_builds=500)  # long enough to catch it running
        window.tolerancing.start()
        newer = read_report_through_mcp(application, server)
        assert newer["report_open"] is True and "running" in newer
        assert newer["made_at"] == answer["made_at"]
        window.tolerancing.cancel()
        deadline = time.monotonic() + 60.0
        while window.tolerancing.is_running and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.05)
        after_cancel = read_report_through_mcp(application, server)
        assert after_cancel["report_open"] is True and "running" not in after_cancel
        assert after_cancel["result"]["advice"] == answer["result"]["advice"]
    finally:
        agent_link.stop()
        window.close()


def test_a_reopened_saved_report_is_the_one_an_agent_reads(application, monkeypatch, tmp_path):
    """#296: after a restart nothing is open; reopening a saved page from the menu reads its
    numbers back; a page without them, or damaged, is said to hold none."""
    model = act508_model()
    model.add_field()
    model.state.fields[1].angle_deg = 1.0
    model.autofocus()
    model.set_tolerances(included_tolerances=["decentre_mm"], monte_carlo_builds=3)
    made = DesignTools(model).write_tolerance_report(
        str(tmp_path / "scan_lens_tolerance_261203_0910.html")
    )
    (tmp_path / "scan_lens_tolerance_261202_0900.html").write_text("<html>an old page</html>")
    (tmp_path / "scan_lens_tolerance_261201_0900.html").write_bytes(b"\xff\xfe damaged \x00")

    window = MainWindow(model)  # a new window: as after a restart
    window.model.project_path = tmp_path / "scan_lens.raycrafter"
    opened = []
    monkeypatch.setattr(tolerance_actions.webbrowser, "open", opened.append)
    tools = DesignTools(window.model)
    tools.report_source = window.tolerancing.report_snapshot
    assert tools.get_open_tolerance_report()["report_open"] is False

    window.tolerancing.fill_saved_reports_menu(window.saved_tolerance_menu)
    newest, old, damaged = window.saved_tolerance_menu.actions()
    newest.trigger()
    answer = tools.get_open_tolerance_report()
    assert opened == [Path(made["path"]).as_uri()]
    assert answer["report_open"] is True and answer["stale"] is False
    assert answer["source"] == "saved report" and answer["report_file"] == made["path"]
    assert answer["made_at"] == "2026-12-03T09:10:00"
    assert answer["result"]["advice"] == made["advice"]

    for action in (old, damaged):
        action.trigger()
        none = tools.get_open_tolerance_report()
        assert none["report_open"] is False and "no numbers" in none["message"]
    assert len(opened) == 3  # each still opens as before
    window.close()


def test_a_design_that_collects_light_has_a_dialog_of_its_own(application, monkeypatch):
    """#611: its limits and how the detector can be moved go to the worker."""
    window = MainWindow(act508_model())
    monkeypatch.setattr(tolerance_actions, "judged_by", lambda _state: tolerance_actions.LIGHT)
    asked = []

    def accept(dialog):
        dialog.boxes["detector_mm"].setValue(0.2)
        dialog.mount.setCurrentIndex(dialog.mount.findData("custom_machined"))
        dialog.moves.setCurrentIndex(dialog.moves.findData("z"))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(tolerance_actions.LightToleranceDialog, "exec", accept)
    monkeypatch.setattr(window.tolerancing, "start", lambda light: asked.append(light))
    window.tolerancing.open_dialog()
    (light,) = asked
    assert light["moves"] == "z" and light["errors"]["detector_mm"] == 0.2
    assert light["errors"]["lens_mm"] == window.model.state.tolerances.decentre_mm == 0.05
    window.tolerancing.open_dialog()  # what was asked for last is there again
    assert asked[1] == light


def test_a_beam_expander_has_no_gap_to_choose(application):
    window = MainWindow(act508_model())
    dialog = ToleranceDialog(window, window.model, is_parallel=True)
    assert dialog.shim.parent() is None and dialog.wavelengths.parent() is None


def test_the_dialog_shows_and_sets_whether_field_curvature_counts(application, monkeypatch):
    """Ticked by itself where a mirror scans; only a change of the tick makes it a choice."""
    window = MainWindow(act508_model())
    actions = window.tolerancing
    monkeypatch.setattr(actions, "start", lambda *_args, **_kwargs: None)
    model = window.model
    assert not ToleranceDialog(window, model).own_focus.isChecked()

    def accept(ticked: bool):
        def run(dialog) -> QDialog.DialogCode:
            dialog.own_focus.setChecked(ticked)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(ToleranceDialog, "exec", run)
        actions.open_dialog()

    accept(False)
    assert model.state.ignore_field_curvature is None
    accept(True)
    assert model.state.ignore_field_curvature is True
    assert ToleranceDialog(window, model).own_focus.isChecked()
