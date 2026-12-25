"""The error of the ZMX import, and reading a file's text and numbers (no Qt, no Optiland)."""

import re
from pathlib import Path


class ZmxImportError(ValueError):
    """The file cannot be read, or describes something RayCrafter cannot represent."""


def decode_zmx(content: bytes) -> str:
    """A ZMX file's text. Zemax writes UTF-16 with a byte-order mark, as Optiland's writer
    does from 0.7.0; older files and RayCrafter's own are UTF-8 (ASCII).

    Every line ends in ``\\n``, whatever the file has: Zemax, and Optiland on Windows, end lines
    in ``\\r\\n``, and a ``\\r`` left on a line hides it from edits that compare whole lines (#584)."""
    is_utf16 = content[:2] in (b"\xff\xfe", b"\xfe\xff")
    text = content.decode("utf-16" if is_utf16 else "utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_zmx_text(file_path: str | Path) -> str:
    """The text of the ZMX file at ``file_path``, in either encoding (``decode_zmx``)."""
    return decode_zmx(Path(file_path).read_bytes())


_GLASS_PICKUP = re.compile(r"(?m)^[ \t]*GLAS[ \t]+___BLANK[ \t]+2[ \t]+(\d+)\b.*\n?")
_GLASS = re.compile(r"(?m)^[ \t]*GLAS\b")


def without_air_pickups(zmx_text: str) -> str:
    """The text without the ``GLAS`` lines of surfaces whose material is picked up from air.

    Zemax writes such a line as ``GLAS ___BLANK 2 <surface> 1.5 40 ...``: no name, solve 2 (a
    pickup) and its placeholder numbers, which read as a model glass of n_d 1.5 (#585). A
    pickup of a glass is left alone: its line has that glass's name, or its numbers.

    Example
    -------
    >>> without_air_pickups(
    ...     "SURF 0\\nSURF 1\\n  GLAS ___BLANK 2 0 1.5 40 0 0 0 0 0 0\\n  DIAM 2\\n"
    ... )
    'SURF 0\\nSURF 1\\n  DIAM 2\\n'
    """
    head, *rest = re.split(r"(?m)^(SURF[ \t]+\d+)[ \t]*$", zmx_text)
    blocks = {int(name.split()[1]): block for name, block in zip(rest[::2], rest[1::2])}

    def is_air(number: int, seen: frozenset[int] = frozenset()) -> bool:
        """Whether nothing but air follows the surface, itself perhaps picked up."""
        block = blocks.get(number)
        if block is None or number in seen:
            return False
        pickup = _GLASS_PICKUP.search(block)
        if pickup is not None:
            return is_air(int(pickup.group(1)), seen | {number})
        return _GLASS.search(block) is None

    parts = [head]
    for name, block in zip(rest[::2], rest[1::2]):
        if _GLASS_PICKUP.search(block) and is_air(int(name.split()[1])):
            block = _GLASS_PICKUP.sub("", block)
        parts += [name, block]
    return "".join(parts)


def number_from_file(word: str, description: str = "") -> float:
    """A number from the file; ZmxImportError if it is not one."""
    try:
        return float(word)
    except ValueError:
        raise ZmxImportError(
            f"The file has a value that is not a number: {description or word!r}"
        ) from None
