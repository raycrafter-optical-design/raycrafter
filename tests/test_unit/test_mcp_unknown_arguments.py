"""The MCP server refuses an argument that a tool does not have, for every tool, and says which
it has; the MCP library alone would drop it without a word."""

import json

import anyio
import jsonschema
import pytest
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel
from raycrafter.mcp_server.server import build_server

TOOLS = {tool.name: tool for tool in anyio.run(build_server().list_tools)}


@pytest.fixture
def model() -> OpticalModel:
    return OpticalModel(empty=True)


def call(model: OpticalModel, tool_name: str, arguments: dict) -> dict:
    result = anyio.run(build_server(model).call_tool, tool_name, arguments)
    return json.loads(result.content[0].text)


def test_every_tool_refuses_an_unknown_argument_and_names_its_own(monkeypatch):
    async def try_all() -> dict[str, str]:
        server = build_server(OpticalModel(empty=True))
        messages = {}
        for name in TOOLS:
            try:
                await server.call_tool(name, {"no_such_setting": 1})
            except ToolError as error:
                messages[name] = str(error)
        return messages

    messages = anyio.run(try_all)

    assert set(messages) == set(TOOLS)
    for name, message in messages.items():
        properties = TOOLS[name].input_schema.get("properties", {})
        assert f"{name} has no argument 'no_such_setting'" in message
        assert all(argument in message for argument in properties)


def test_every_argument_misspelt_is_answered_with_the_right_name():
    async def try_all() -> list[tuple[str, str, str]]:
        server = build_server(OpticalModel(empty=True))
        wrong = []
        for name, tool in TOOLS.items():
            for argument in tool.input_schema.get("properties", {}):
                misspelt = argument + "x"
                with pytest.raises(ToolError) as error:
                    await server.call_tool(name, {misspelt: 1})
                if f"{misspelt!r} (did you mean {argument!r}?)" not in str(error.value):
                    wrong.append((name, argument, str(error.value)))
        return wrong

    assert anyio.run(try_all) == []


def test_a_misspelt_thickness_changes_nothing(model):
    with pytest.raises(ToolError, match="'thicknes_mm' .did you mean 'thickness_mm'"):
        call(model, "add_window", {"thicknes_mm": 9.0, "diameter_mm": 20.0})
    assert model.state.elements == []

    design = call(model, "add_window", {"thickness_mm": 9.0, "diameter_mm": 20.0})
    assert "9 mm" in design["elements"][0]["name"]


def test_a_client_reads_the_refusal_and_its_own_data_is_not_refused(model):
    """Over the protocol: the refusal is an ordinary tool error; ``_meta`` passes."""

    async def talk():
        async with Client(build_server(model)) as client:
            refused = await client.call_tool("add_window", {"thicknes_mm": 9.0})
            meta = await client.call_tool("get_design", {}, meta={"example.org/trace": "1"})
            return refused, meta

    refused, with_meta = anyio.run(talk)

    assert refused.is_error and "did you mean 'thickness_mm'" in refused.content[0].text
    assert not with_meta.is_error


@pytest.mark.parametrize("added", [{"_meta": {"a": 1}}, {"random_string": "x"}])
def test_what_clients_add_among_the_arguments_is_passed_over(model, added):
    assert call(model, "get_design", added)["elements"] == []


def test_optional_arguments_given_as_null_are_as_left_out(model):
    names = TOOLS["add_window"].input_schema["properties"]
    required = TOOLS["add_window"].input_schema.get("required", [])
    optional = {
        name: None
        for name, schema in names.items()
        if name not in required and {"type": "null"} in schema.get("anyOf", [])
    }
    assert "front_z_mm" in optional
    design = call(model, "add_window", optional)
    alone = OpticalModel(empty=True)
    DesignTools(alone).add_window()
    assert design["elements"][0]["name"] == alone.state.elements[0].name


def test_the_schemas_are_valid_and_list_exactly_the_arguments_taken():
    for tool in TOOLS.values():
        jsonschema.Draft202012Validator.check_schema(tool.input_schema)
        assert tool.input_schema["type"] == "object"
    # The names the server checks against are those of the schemas
    names = build_server()._argument_names
    assert names == {name: list(t.input_schema["properties"]) for name, t in TOOLS.items()}
