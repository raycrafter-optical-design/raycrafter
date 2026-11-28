"""Check that the agent docs (``agent_docs/``) still cover every module of the package.

``agent_docs/README.md`` has a table giving each topic the modules it owns, and each topic file
has a map of those modules. These tests fail when a module is added, renamed or deleted without
the docs being updated, which is how such maps usually go stale.
"""

import fnmatch
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AGENT_DOCS = REPO / "agent_docs"
PACKAGE = REPO / "raycrafter"

# The short prefixes the docs use for the subpackages (defined in agent_docs/README.md).
PREFIXES = {
    "c": "raycrafter.core",
    "g": "raycrafter.gui",
    "r": "raycrafter.report",
    "l": "raycrafter.lenscatalog",
    "m": "raycrafter.mcp_server",
}


def package_modules() -> list[str]:
    """Every module of the package as a dotted name, e.g. ``raycrafter.core.state``."""
    modules = []
    for path in sorted(PACKAGE.rglob("*.py")):
        dotted = ".".join(path.relative_to(REPO).with_suffix("").parts)
        modules.append(dotted)
    return modules


def expand(pattern: str) -> str:
    """A pattern from the docs (``c.state``, ``l.*``) as a dotted glob (``raycrafter.core.state``)."""
    head, _, rest = pattern.partition(".")
    if head in PREFIXES:
        return PREFIXES[head] + ("." + rest if rest else "")
    return pattern


def topic_ownership() -> dict[str, list[str]]:
    """Each topic file's name, with the module patterns the README's topic table gives it."""
    readme = (AGENT_DOCS / "README.md").read_text()
    ownership = {}
    for line in readme.splitlines():
        row = re.match(r"\|\s*`(\w+\.md)`\s*\|([^|]*)\|", line)
        if row:
            patterns = re.findall(r"`([^`]+)`", row.group(2))
            ownership[row.group(1)] = [
                expand(p)
                for p in patterns
                if p.split(".")[0] in PREFIXES or p.startswith("raycrafter.")
            ]
    return ownership


def owners_of(module: str, ownership: dict[str, list[str]]) -> list[str]:
    """The topics whose patterns match this module (a package matches its ``__init__``)."""
    name = module.removesuffix(".__init__") if module.count(".") > 1 else module
    return [
        topic
        for topic, patterns in ownership.items()
        if any(fnmatch.fnmatchcase(module, p) or fnmatch.fnmatchcase(name, p) for p in patterns)
    ]


def test_every_topic_in_the_readme_has_a_file():
    ownership = topic_ownership()
    assert len(ownership) >= 9
    for topic in ownership:
        assert (AGENT_DOCS / topic).is_file(), (
            f"agent_docs/README.md lists {topic}, which is missing"
        )


def test_every_module_belongs_to_exactly_one_topic():
    ownership = topic_ownership()
    problems = []
    for module in package_modules():
        owners = owners_of(module, ownership)
        if len(owners) != 1:
            problems.append(f"{module}: {owners or 'no topic'}")
    assert not problems, "Fix the topic table in agent_docs/README.md:\n" + "\n".join(problems)


def test_every_module_is_named_in_its_topic_file():
    ownership = topic_ownership()
    missing = []
    for module in package_modules():
        stem = module.rsplit(".", 1)[-1]
        if stem == "__init__":
            continue
        for topic in owners_of(module, ownership):
            if not re.search(rf"\b{re.escape(stem)}\b", (AGENT_DOCS / topic).read_text()):
                missing.append(f"{module} in {topic}")
    assert not missing, "Add these modules to their topic's map:\n" + "\n".join(missing)
