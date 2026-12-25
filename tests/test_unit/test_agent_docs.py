"""Check that the agent docs (``agent_docs/``) still match the code.

``agent_docs/README.md`` has a table giving each topic the modules it owns, and each topic file
has a map of those modules. These tests fail when a module is added, renamed or deleted without
the docs being updated, which is how such maps usually go stale.

The docs point to code by name, so they also fail when a name written in `backticks` (a
module, class, function, constant or file) is no longer in the code. The decision logs are
history and are not checked.
"""

import ast
import builtins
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
    "ct": "raycrafter.control",
}

# The docs' other abbreviations (agent_docs/README.md) that are used in code names.
ABBREVIATIONS = {"OM", "OS", "MW", "SV", "RaCr", "OL"}
# Words the docs write in backticks that are not names in this code: placeholders for a family
# of names, a version pattern, a branch, a command, and a Qt method.
NOT_CODE_NAMES = {"_upgrade_from_version_N", "compute_x", "vX", "Y", "Z", "dev", "uv", "grab"}
# Names in the report's JavaScript and CSS (agent_docs/report3d.md), which are not Python names.
NOT_CODE_NAMES |= {
    "globalThis",
    "raycrafterHiddenFields",
    "raycrafterCharts",
    "raycrafterScene",
    "localStorage",
    "sessionStorage",
    "li",
    "rank",
}
FILE_SUFFIXES = (".py", ".md", ".toml", ".lock", ".yml", ".yaml", ".json", ".gz", ".js", ".css")
# A dotted name, optionally followed by a call's brackets: ``MW.is_dragging()``.
CODE_NAME = re.compile(r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?:\([^`]*\))?")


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
    readme = (AGENT_DOCS / "README.md").read_text(encoding="utf-8")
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
            topic_text = (AGENT_DOCS / topic).read_text(encoding="utf-8")
            if not re.search(rf"\b{re.escape(stem)}\b", topic_text):
                missing.append(f"{module} in {topic}")
    assert not missing, "Add these modules to their topic's map:\n" + "\n".join(missing)


def names_in_code() -> set[str]:
    """Every name the code defines or uses: modules, classes, functions, variables, attributes,
    arguments, imports, and strings that are a single word (e.g. an environment variable)."""
    names: set[str] = set(dir(builtins))
    for pattern in ("raycrafter/**/*.py", "tests/**/*.py", "scripts/**/*.py"):
        for path in REPO.glob(pattern):
            if path == Path(__file__).resolve():
                continue  # this file quotes names that must not count as code
            names.update(path.relative_to(REPO).with_suffix("").parts)
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(node.name)
                elif isinstance(node, ast.Name):
                    names.add(node.id)
                elif isinstance(node, ast.Attribute):
                    names.add(node.attr)
                elif isinstance(node, ast.arg):
                    names.add(node.arg)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names.update(node.module.split("."))
                elif isinstance(node, ast.alias):
                    names.update(node.name.split("."))
                    names.add(node.asname or node.name)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if node.value.isidentifier():
                        names.add(node.value)
    return names


def stale_names(text: str, known: set[str]) -> list[str]:
    """The backticked names and file names in ``text`` that are not in the code."""
    known = known | ABBREVIATIONS | NOT_CODE_NAMES | set(PREFIXES)
    stale = []
    for token in re.findall(r"`([^`\n]+)`", text):
        if token.endswith(FILE_SUFFIXES) and re.fullmatch(r"[\w./-]+", token):
            if not any(REPO.rglob(Path(token).name)):
                stale.append(token)
            continue
        match = CODE_NAME.fullmatch(token)
        if match and any(part not in known for part in match.group(1).split(".")):
            stale.append(token)
    return stale


def test_the_names_in_the_docs_are_still_in_the_code():
    known = names_in_code()
    problems = []
    for doc in sorted(AGENT_DOCS.glob("*.md")):
        current = doc.read_text(encoding="utf-8").split("\n## Log\n")[0]
        problems += [f"{doc.name}: `{name}`" for name in stale_names(current, known)]
    assert not problems, (
        "These names are no longer in the code; update the docs (a word that is not a code "
        "name goes in NOT_CODE_NAMES):\n" + "\n".join(problems)
    )


def test_a_renamed_function_or_file_is_noticed():
    known = names_in_code()
    text = "`c.project_file`: `element_to_dict`, `MW.is_dragging()`, `gui.md`, `*_methods.py`"
    assert stale_names(text, known) == []
    renamed = "`lens_to_dict` `c.no_such_module` `MW.no_such_method()` `no_such_file.py`"
    assert stale_names(renamed, known) == [
        "lens_to_dict",
        "c.no_such_module",
        "MW.no_such_method()",
        "no_such_file.py",
    ]
