"""GUI tests: the new-release notice, the daily check and the Help entries (#329)."""

from datetime import datetime, timedelta

import pytest
from PyQt6.QtCore import QSettings

from raycrafter import updates
from raycrafter.gui import update_notice
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.update_notice import UpdateChecker
from raycrafter.updates import InstallKind


@pytest.fixture
def window(application):
    window = MainWindow()
    yield window
    window.close()


@pytest.fixture
def settings(tmp_path):
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def make_checker(window, settings, latest, kind=InstallKind.PIP, installed="0.0.11"):
    calls = []

    def fetch():
        calls.append(1)
        return latest

    checker = UpdateChecker(window, settings, fetch, installed, kind)
    checker.fetch_calls = calls
    return checker


def test_newer_release_shows_notes_link_and_button(window, settings):
    checker = make_checker(window, settings, "0.0.12")
    checker._on_fetched("0.0.12")
    assert not checker.notice.isHidden()
    assert "/releases/tag/v0.0.12" in checker.notice.label.text()
    assert "you have 0.0.11)" in checker.notice.label.text()
    assert not checker.notice.update_button.isHidden()


def test_same_release_shows_nothing_and_manual_check_says_so(window, settings):
    checker = make_checker(window, settings, "0.0.11")
    checker.manual_check = True
    checker._on_fetched("0.0.11")
    assert checker.notice.isHidden()
    assert "latest release" in window.statusBar().currentMessage()


def test_failed_fetch_is_quiet_unless_asked_for(window, settings):
    checker = make_checker(window, settings, None)
    checker._on_fetched(None)
    assert window.statusBar().currentMessage() == ""
    checker.manual_check = True
    checker._on_fetched(None)
    assert "Could not reach PyPI" in window.statusBar().currentMessage()


def test_uvx_gets_the_command_to_type_instead_of_a_button(window, settings):
    checker = make_checker(window, settings, "0.0.12", kind=InstallKind.UVX)
    checker._on_fetched("0.0.12")
    assert checker.notice.update_button.isHidden()
    assert "uvx --refresh raycrafter" in checker.notice.label.text()


def test_start_asks_pypi_only_once_a_day(window, settings, monkeypatch):
    started = []
    checker = make_checker(window, settings, "0.0.12")
    monkeypatch.setattr(checker.fetcher, "start", lambda fetch: started.append(fetch))
    checker.start()
    assert len(started) == 1
    settings.setValue(update_notice.LAST_CHECK_KEY, datetime.now().isoformat())
    checker.start()
    assert len(started) == 1
    old = (datetime.now() - timedelta(days=2)).isoformat()
    settings.setValue(update_notice.LAST_CHECK_KEY, old)
    checker.start()
    assert len(started) == 2


def test_known_newer_release_shows_at_start_without_the_network(window, settings, monkeypatch):
    settings.setValue(update_notice.LAST_CHECK_KEY, datetime.now().isoformat())
    settings.setValue(update_notice.LATEST_SEEN_KEY, "0.0.12")
    checker = make_checker(window, settings, "0.0.12")
    monkeypatch.setattr(checker.fetcher, "start", lambda fetch: pytest.fail("asked PyPI"))
    checker.start()
    assert not checker.notice.isHidden()


def test_switched_off_check_does_nothing(window, settings, monkeypatch):
    settings.setValue(update_notice.ENABLED_KEY, False)
    checker = make_checker(window, settings, "0.0.12")
    monkeypatch.setattr(checker.fetcher, "start", lambda fetch: pytest.fail("asked PyPI"))
    checker.start()
    assert checker.notice.isHidden()


def test_help_menu_switch_is_remembered(window, settings):
    checker = make_checker(window, settings, "0.0.12")
    checker.add_menu_entries(window.help_menu)
    switch = next(a for a in window.help_menu.actions() if "at start-up" in a.text())
    assert switch.isChecked()
    switch.trigger()
    assert not checker.enabled


def test_update_button_closes_then_starts_the_script(window, settings, monkeypatch):
    started = []
    monkeypatch.setattr(
        updates, "run_and_restart", lambda command, task: started.append((command, task)) or True
    )
    monkeypatch.setattr(update_notice.QApplication, "quit", lambda: None)
    checker = make_checker(window, settings, "0.0.12")
    window.show()
    checker.update_and_restart()
    assert [task for _command, task in started] == ["Updating RayCrafter"]
    assert not window.isVisible()


def test_cancelled_close_does_not_update(window, settings, monkeypatch):
    monkeypatch.setattr(updates, "run_and_restart", lambda *_args: pytest.fail("started"))
    checker = make_checker(window, settings, "0.0.12")
    window.show()
    monkeypatch.setattr(window, "close", lambda: False)  # as when "Cancel" is chosen
    checker.update_and_restart()
    assert window.isVisible()
