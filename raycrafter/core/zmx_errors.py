"""The error of the ZMX import, and reading a number from a file (no Qt, no Optiland)."""


class ZmxImportError(ValueError):
    """The file cannot be read, or describes something RayCrafter cannot represent."""


def number_from_file(word: str, description: str = "") -> float:
    """A number from the file; ZmxImportError if it is not one."""
    try:
        return float(word)
    except ValueError:
        raise ZmxImportError(
            f"The file has a value that is not a number: {description or word!r}"
        ) from None
