"""The error of the ZMX import, and reading a file's text and numbers (no Qt, no Optiland)."""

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


def number_from_file(word: str, description: str = "") -> float:
    """A number from the file; ZmxImportError if it is not one."""
    try:
        return float(word)
    except ValueError:
        raise ZmxImportError(
            f"The file has a value that is not a number: {description or word!r}"
        ) from None
