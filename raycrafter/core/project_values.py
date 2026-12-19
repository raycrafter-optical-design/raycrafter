"""The checks a project file's values go through, and the error they raise.

Every reader of ``raycrafter.core.project_file`` (and its element and field modules) refuses a
wrong key or a wrongly typed value through these, naming where in the file it is.
"""

from __future__ import annotations

from raycrafter.core.materials import check_medium


class ProjectFileError(ValueError):
    """The file is not a RayCrafter project RayCrafter can read; the message says why."""


def check_keys(data: dict, expected: list[str], where: str) -> None:
    """Refuse a missing or unknown key, naming it."""
    missing = [key for key in expected if key not in data]
    unknown = [key for key in data if key not in expected]
    problems = []
    if missing:
        problems.append("is missing " + ", ".join(missing))
    if unknown:
        problems.append("has unknown " + ", ".join(unknown))
    if problems:
        raise ProjectFileError(f"{where[0].upper()}{where[1:]} {' and '.join(problems)}.")


def read_number(value: object, where: str) -> float:
    # bool is a subclass of int in Python, but true and false are not numbers in a project.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProjectFileError(f"{where} should be a number, not {value!r}.")
    return float(value)


def read_integer(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProjectFileError(f"{where} should be a whole number, not {value!r}.")
    return value


def read_boolean(value: object, where: str) -> bool:
    if not isinstance(value, bool):
        raise ProjectFileError(f"{where} should be true or false, not {value!r}.")
    return value


def read_text(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise ProjectFileError(f"{where} should be text, not {value!r}.")
    return value


def read_optional_text(value: object, where: str) -> str | None:
    return None if value is None else read_text(value, where)


def read_medium(value: object, where: str) -> str:
    """A medium's name, one RayCrafter offers (``materials.check_medium``)."""
    name = read_text(value, where)
    try:
        check_medium(name)
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}.") from error
    return name


def read_list(value: object, where: str) -> list:
    if not isinstance(value, list):
        raise ProjectFileError(f"{where} should be a list, not {value!r}.")
    return value
