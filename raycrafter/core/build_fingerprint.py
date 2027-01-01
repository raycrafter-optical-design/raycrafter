"""What the lens searches are made with: this RayCrafter's own code and its lens catalogue (#593).

A saved search (``saved_searches``) may stand in for a new one only if a new one would give the
same, so it is kept with a ``MadeWith``. The version alone does not do: every commit between two
releases may change a search, and an editable install keeps its number. So the files themselves are
read: all that a search can import or load (a test checks the list against what its worker process
really imports), and the versions of the libraries that do the arithmetic. Any change to them counts,
also one to a comment: a search that is run once more costs minutes, a wrong result costs trust. Nobody
has to remember to raise a number.

It has no Qt code.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import raycrafter

logger = logging.getLogger(__name__)

PACKAGE = Path(raycrafter.__file__).resolve().parent
# What a search can use: the optics with their data, the catalogues, the cage cubes, and its process
SEARCH_CODE = (
    "core",
    "lenscatalog",
    "optomech",
    "control/lens_search_worker.py",
    "worker_process.py",
)
CATALOGUES = ("lenscatalog/data", "optomech/data")  # the parts; counted apart, to say which changed
LIBRARIES = ("optiland", "numpy", "scipy", "numba")
_DEVELOPMENT = re.compile(r"(\.dev|\+).*$")


@dataclass(frozen=True)
class MadeWith:
    """What a search was made with; two that are equal give the same designs.

    Attributes
    ----------
    version : str
        RayCrafter's version, without what only counts commits ("0.1.9" for "0.1.9.dev545+g20a5"):
        ``code`` tells those apart, and a commit that touches no search changes nothing.
    code : str
        The fingerprint of the code and of its libraries' versions; empty if it cannot be read, which is
        equal to nothing (``is_known``).
    catalogue : str
        The fingerprint of the catalogues' data, likewise.
    """

    version: str
    code: str
    catalogue: str

    @property
    def is_known(self) -> bool:
        """False if the files could not be read: nothing can be said then."""
        return bool(self.code and self.catalogue)


@lru_cache(maxsize=1)
def made_with_now() -> MadeWith:
    """What this process runs, read from its files the first time it is asked for (about 20 ms)."""
    libraries = []
    for name in LIBRARIES:
        try:
            libraries.append(f"{name} {version(name)}")
        except PackageNotFoundError:
            libraries.append(f"{name} unknown")
    catalogues = _files_in(CATALOGUES)
    code = [path for path in _files_in(SEARCH_CODE) if path not in set(catalogues)]
    return MadeWith(
        _DEVELOPMENT.sub("", raycrafter.__version__),
        fingerprint_of(PACKAGE, code, libraries),
        fingerprint_of(PACKAGE, catalogues),
    )


def _files_in(places: Iterable[str]) -> list[Path]:
    """The files of these folders of the package, and those of them that are files; not what Python and
    numba keep in ``__pycache__``, which they write while a search runs."""
    found: list[Path] = []
    for place in places:
        path = PACKAGE / place
        found += [path] if path.is_file() else [each for each in path.rglob("*") if each.is_file()]
    return [
        path
        for path in found
        if "__pycache__" not in path.parts
        and path.suffix != ".pyc"
        and not path.name.startswith(".")
    ]


def fingerprint_of(folder: Path, files: Iterable[Path], words: Iterable[str] = ()) -> str:
    """The fingerprint of these files, by their names within ``folder`` and what is in them, and of
    some words with them; empty if there are none or one cannot be read."""
    named = sorted((path.relative_to(folder).as_posix(), path) for path in files)
    if not named:
        return ""
    whole = hashlib.sha256("\n".join(words).encode())
    try:
        for name, path in named:
            whole.update(f"\n{name}\n".encode())
            whole.update(hashlib.sha256(path.read_bytes()).digest())
    except OSError as problem:
        logger.warning("The searches' own files cannot be read: %s", problem)
        return ""
    return whole.hexdigest()[:16]
