"""Help > Connect to Claude: the command that edits Claude desktop's config file (#340)."""

import json

from raycrafter import claude_connect as cc
from raycrafter.updates import InstallKind

LAUNCH = cc.ServerLaunch("/opt/x/raycrafter-mcp")
ENTRY = {"command": "/opt/x/raycrafter-mcp"}


def test_connect_creates_the_file_when_there_is_none(tmp_path):
    path = tmp_path / "Claude" / "claude_desktop_config.json"
    result = cc.connect_claude_desktop(LAUNCH, path)
    assert result.outcome is cc.Outcome.ADDED
    assert json.loads(path.read_text()) == {"mcpServers": {"raycrafter": ENTRY}}


def test_connect_adds_to_an_empty_file_or_one_without_mcp_servers(tmp_path):
    path = tmp_path / "c.json"
    path.write_text("  \n")
    assert cc.connect_claude_desktop(LAUNCH, path).outcome is cc.Outcome.ADDED
    path.write_text(json.dumps({"theme": "dark"}))
    assert cc.connect_claude_desktop(LAUNCH, path).outcome is cc.Outcome.ADDED
    assert json.loads(path.read_text()) == {"theme": "dark", "mcpServers": {"raycrafter": ENTRY}}


def test_connect_keeps_other_servers_the_indent_and_a_backup(tmp_path):
    path = tmp_path / "c.json"
    original = {"mcpServers": {"other": {"command": "npx", "args": ["x"]}}, "a": [1]}
    path.write_text(json.dumps(original, indent=4), encoding="utf-8-sig")  # with a BOM
    assert cc.connect_claude_desktop(LAUNCH, path).outcome is cc.Outcome.ADDED
    written = path.read_text(encoding="utf-8")
    assert not written.startswith("﻿") and '\n    "' in written
    config = json.loads(written)
    assert config["mcpServers"]["other"] == original["mcpServers"]["other"]
    assert config["a"] == [1] and config["mcpServers"]["raycrafter"] == ENTRY
    assert json.loads((tmp_path / "c.json.bak").read_text(encoding="utf-8-sig")) == original


def test_connect_leaves_a_current_entry_alone(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"mcpServers": {"raycrafter": ENTRY}}))
    before = path.read_text()
    assert cc.connect_claude_desktop(LAUNCH, path).outcome is cc.Outcome.UNCHANGED
    assert path.read_text() == before and not (tmp_path / "c.json.bak").exists()


def test_connect_rewrites_a_stale_entry_but_keeps_its_other_keys(tmp_path):
    path = tmp_path / "c.json"
    stale = {"command": "/old/raycrafter-mcp", "args": ["--old"], "env": {"K": "v"}}
    path.write_text(json.dumps({"mcpServers": {"raycrafter": stale}}))
    assert cc.connect_claude_desktop(LAUNCH, path).outcome is cc.Outcome.UPDATED
    entry = json.loads(path.read_text())["mcpServers"]["raycrafter"]
    assert entry == {**ENTRY, "env": {"K": "v"}}  # the old args are gone, env stays


def test_connect_writes_the_uvx_arguments(tmp_path):
    path = tmp_path / "c.json"
    launch = cc.ServerLaunch("/bin/uvx", ("--from", "raycrafter", "raycrafter-mcp"))
    cc.connect_claude_desktop(launch, path)
    entry = json.loads(path.read_text())["mcpServers"]["raycrafter"]
    assert entry == {"command": "/bin/uvx", "args": ["--from", "raycrafter", "raycrafter-mcp"]}


def test_connect_does_not_touch_a_file_that_is_not_a_json_object(tmp_path):
    path = tmp_path / "c.json"
    for text in ("{ not json", "[1, 2]", '{"mcpServers": []}'):
        path.write_text(text)
        assert cc.connect_claude_desktop(LAUNCH, path).outcome is cc.Outcome.REFUSED
        assert path.read_text() == text
    assert not (tmp_path / "c.json.bak").exists()


def test_connect_refuses_without_a_server_to_point_at(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "server_launch", lambda: None)
    result = cc.connect_claude_desktop(None, tmp_path / "c.json")
    assert result.outcome is cc.Outcome.REFUSED and not (tmp_path / "c.json").exists()


def test_connect_command_for_each_install():
    assert cc.connect_command(InstallKind.UV_TOOL) == "raycrafter connect-claude-desktop"
    assert cc.connect_command(InstallKind.UVX) == "uvx raycrafter connect-claude-desktop"
    assert cc.connect_command(InstallKind.PIP).endswith("-m raycrafter connect-claude-desktop")


def test_page_leads_with_the_command_and_keeps_the_hand_edit(tmp_path):
    page = cc.build_page(
        LAUNCH, cc.Status(cc.State.NOT_CONNECTED), cc.Status(cc.State.NOT_CONNECTED), tmp_path, "1"
    )
    assert cc.connect_command() in page and "Edit the file by hand" in page
