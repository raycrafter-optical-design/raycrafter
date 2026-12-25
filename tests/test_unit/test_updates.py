"""The update check and the update script (#329): version logic, install detection, scripts."""

import io
import os
import subprocess
import sys
import urllib.error

import pytest

import raycrafter
from raycrafter import updates
from raycrafter.updates import InstallKind


@pytest.mark.parametrize(
    ("latest", "installed", "expected"),
    [("0.0.12", "0.0.11", True), ("0.0.11", "0.0.11", False), ("0.0.9", "0.0.11", False),
     ("0.1.0", "0.0.11", True), ("1.0", "0.9.9", True), ("0.0.12rc1", "0.0.11", False),
     ("0.0.12", "0.0.11.dev3+gabc", False)],
)  # fmt: skip
def test_is_newer(latest, installed, expected):
    assert updates.is_newer(latest, installed) is expected


def test_release_build_is_a_plain_version_outside_a_checkout():
    assert not updates.is_release_build("0.0.12.dev3+g1a2b3c")
    assert not updates.is_release_build("unknown")


@pytest.mark.parametrize(
    ("prefix", "environment", "expected"),
    [
        ("/home/a/.local/share/uv/tools/raycrafter", {}, InstallKind.UV_TOOL),
        ("C:/Users/a/AppData/Roaming/uv/data/tools/raycrafter", {}, InstallKind.UV_TOOL),
        ("/custom/tools/raycrafter", {"UV_TOOL_DIR": "/custom/tools"}, InstallKind.UV_TOOL),
        ("/home/a/.cache/uv/archive-v0/AbC123", {}, InstallKind.UVX),
        ("/home/a/venv", {}, InstallKind.PIP),
        ("/home/a/other/tools/raycrafter", {}, InstallKind.PIP),
    ],
)
def test_detect_install(prefix, environment, expected):
    assert updates.detect_install(prefix, environment) is expected


def test_a_uv_tool_environment_is_known_by_its_receipt(tmp_path):
    environment = tmp_path / "somewhere" / "odd"
    environment.mkdir(parents=True)
    assert updates.detect_install(str(environment), {}) is InstallKind.PIP
    (environment / "uv-receipt.toml").write_text("[tool]\n")
    assert updates.detect_install(str(environment), {}) is InstallKind.UV_TOOL


def test_a_python_without_pip_is_updated_by_uv_pip_or_not_at_all(monkeypatch):
    monkeypatch.setattr(updates.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(updates.shutil, "which", lambda name: "/bin/uv")
    command = updates.upgrade_command(InstallKind.PIP)
    assert command[:3] == ["/bin/uv", "pip", "install"] and sys.executable in command
    monkeypatch.setattr(updates.shutil, "which", lambda name: None)
    assert updates.upgrade_command(InstallKind.PIP) is None


def test_latest_release_survives_a_broken_answer(monkeypatch):
    import http.client

    def broken(*args, **kwargs):
        raise http.client.IncompleteRead(b"")

    monkeypatch.setattr(updates.urllib.request, "urlopen", broken)
    assert updates.latest_release() is None


def test_latest_release_is_none_without_a_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setattr(updates.urllib.request, "urlopen", refuse)
    assert updates.latest_release() is None


def test_a_refused_check_for_a_release_closes_the_reply(monkeypatch):
    refusal = urllib.error.HTTPError(updates.PYPI_URL, 404, "Not Found", {}, io.BytesIO())

    def refuse(*args, **kwargs):
        raise refusal

    monkeypatch.setattr(updates.urllib.request, "urlopen", refuse)
    assert updates.latest_release() is None and refusal.closed


def test_uvx_has_no_upgrade_command():
    assert updates.upgrade_command(InstallKind.UVX) is None


def test_windows_script_waits_then_upgrades_then_restarts():
    suffix, text = updates.update_script(
        ["C:\\Program Files\\uv\\uv.exe", "tool", "upgrade", "raycrafter"],
        ["C:\\py\\python.exe", "-m", "raycrafter"],
        4321,
        windows=True,
        task="Updating RayCrafter",
    )
    assert suffix == ".bat"
    assert text.index("PID eq 4321") < text.index('"C:\\Program Files\\uv\\uv.exe" tool upgrade')
    assert text.index("tool upgrade") < text.index('start "RayCrafter"')
    assert "\r\n" in text


@pytest.mark.skipif(sys.platform == "win32", reason="runs the POSIX script")
def test_posix_script_runs_upgrade_then_relaunch(tmp_path):
    """Run the real script, with echo for the commands, once the process it waits for is gone."""
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    log = tmp_path / "log.txt"
    suffix, text = updates.update_script(
        ["sh", "-c", f"echo upgraded >> {log}"],
        ["sh", "-c", f"echo relaunched >> {log}"],
        finished.pid,
        windows=False,
        task="Updating RayCrafter",
    )
    script = tmp_path / f"update{suffix}"
    script.write_text(text)
    subprocess.run(["/bin/sh", str(script)], check=True, timeout=30)
    assert log.read_text().split() == ["upgraded", "relaunched"]


@pytest.mark.skipif(sys.platform == "win32", reason="runs the POSIX script")
def test_posix_script_reopens_and_says_so_when_the_upgrade_fails(tmp_path, monkeypatch):
    log = tmp_path / "update.log"
    monkeypatch.setattr(updates, "UPDATE_LOG", log)
    marker = tmp_path / "relaunched"
    suffix, text = updates.update_script(
        ["sh", "-c", "echo broken; exit 3"],
        ["sh", "-c", f'echo "${updates.FAILED_ENVIRONMENT}" > {marker}'],
        99999999,
        False,
        "Installing",
    )
    script = tmp_path / f"update{suffix}"
    script.write_text(text)
    subprocess.run(["/bin/sh", str(script)], text=True, timeout=30, check=True)
    assert marker.read_text().strip() == str(log)  # reopened, told where the log is
    assert log.read_text().strip() == "broken"
    assert not os.path.exists(script)  # the script removes itself


def test_short_version_drops_the_hash_and_keeps_a_release():
    assert updates.short_version("0.0.11.dev148+g507bfcf11.d20261209") == "0.0.11.dev148"
    assert updates.short_version("0.0.11") == "0.0.11"


def test_cad_install_commands(monkeypatch):
    monkeypatch.setattr(updates, "is_release_build", lambda: True)
    monkeypatch.setattr(updates.shutil, "which", lambda name: "/bin/uv")
    pinned = f"raycrafter[cad]=={raycrafter.__version__}"  # adds the extra, updates nothing
    unpinned = f"raycrafter[cad]>={raycrafter.__version__}"  # the receipt must not pin (#update)
    assert updates.cad_install_command(InstallKind.UV_TOOL) == [
        "/bin/uv", "tool", "install", "--force", unpinned
    ]  # fmt: skip
    assert updates.cad_install_command(InstallKind.PIP)[-1] == pinned
    assert updates.cad_install_command(InstallKind.UVX) is None
    monkeypatch.setattr(updates.shutil, "which", lambda name: None)
    assert updates.cad_install_command(InstallKind.UV_TOOL) is None  # no uv to run


def test_cad_is_not_installed_from_pypi_into_a_development_checkout(monkeypatch):
    monkeypatch.setattr(updates, "is_release_build", lambda: False)
    assert updates.cad_install_command(InstallKind.PIP) is None


def test_cad_install_text_names_the_extra_for_each_install():
    for kind in InstallKind:
        assert "raycrafter[cad]" in updates.cad_install_text(kind)


def test_uv_tool_upgrade_ignores_a_pin_and_keeps_extras(monkeypatch, tmp_path):
    (tmp_path / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "raycrafter", extras = ["cad"], specifier = "==0.0.12" }]\n'
    )
    monkeypatch.setattr(updates.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(updates.shutil, "which", lambda name: "/bin/uv")
    assert updates.upgrade_command(InstallKind.UV_TOOL) == [
        "/bin/uv", "tool", "install", "--force", "--upgrade", "raycrafter[cad]"
    ]  # fmt: skip
