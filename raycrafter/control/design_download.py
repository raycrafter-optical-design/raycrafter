"""Fetching a design from the evaluation website, for "Open in RayCrafter" (#292).

The website's design pages send the window a path inside the evaluation repository (e.g.
``designs/blackbox/Cousa/Cousa.raycrafter``). The window never takes a URL from the request: it
checks the path (``check_repository_path``), builds the address itself from one fixed base
(``evaluation_base_url``), and downloads at most ``MAX_DOWNLOAD_BYTES`` from there, following
no redirect. Qt-free, so it can be tested without a window.

``RAYCRAFTER_EVALUATION_BASE`` replaces the fixed base. It exists for the tests, which serve the
evaluation repository from a local web server; leave it unset.
"""

from __future__ import annotations

import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import IO

EVALUATION_SITE_URL = "https://raycrafter.org/evaluation/"
BASE_OVERRIDE_VARIABLE = "RAYCRAFTER_EVALUATION_BASE"  # tests only
DESIGN_SUFFIX = ".raycrafter"
MAX_DOWNLOAD_BYTES = 5 * 1024 * 1024  # the largest published design is far below this
DOWNLOAD_TIMEOUT_S = 20.0
MAX_PATH_LENGTH = 300
# Every character a published design path uses; anything else is refused (no "%" escapes,
# ":" for a scheme or drive, "\\" or "/" tricks, control characters, "?" and "#").
PATH_SEGMENT = re.compile(r"[A-Za-z0-9_+() -][A-Za-z0-9._+() -]*")

Opener = Callable[[str, float], IO[bytes]]


def evaluation_base_url() -> str:
    """The address every design is fetched from (always ends with "/")."""
    base = os.environ.get(BASE_OVERRIDE_VARIABLE) or EVALUATION_SITE_URL
    return base if base.endswith("/") else base + "/"


def check_repository_path(file: str) -> str:
    """Return ``file`` if it is a plain path to a ``.raycrafter`` file in the repository.

    Raises
    ------
    ValueError
        For anything else: an absolute path, ``..`` or ``.`` parts, a scheme, a backslash, an
        escape, a name that does not end in ``.raycrafter``, or an over-long path.
    """
    reason = "Only a .raycrafter file in the evaluation repository can be opened"
    if not file or len(file) > MAX_PATH_LENGTH or not file.endswith(DESIGN_SUFFIX):
        raise ValueError(reason)
    parts = file.split("/")
    # An absolute path or a double slash gives an empty part; "." and ".." never match.
    if not all(PATH_SEGMENT.fullmatch(part) and part not in (".", "..") for part in parts):
        raise ValueError(reason)
    return file


def design_url(file: str) -> str:
    """The address of repository file ``file``, built from the fixed base (never from a URL)."""
    path = urllib.parse.quote(check_repository_path(file), safe="/")
    return evaluation_base_url() + path


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """A redirect could send the download anywhere, so it is an error."""

    def redirect_request(self, *args, **kwargs):
        return None


def open_url(url: str, timeout_s: float) -> IO[bytes]:
    """Open ``url`` for reading, with a time limit and without following a redirect."""
    return urllib.request.build_opener(_NoRedirects).open(url, timeout=timeout_s)


def download_design(file: str, opener: Opener = open_url) -> bytes:
    """Download repository file ``file`` and return its bytes.

    Parameters
    ----------
    file : str
        Path in the evaluation repository (see ``check_repository_path``).
    opener : callable
        ``opener(url, timeout_s)`` returns a readable response; replaced in tests.

    Raises
    ------
    ValueError
        With a message for the user if the path is refused, the file cannot be fetched or it
        is larger than ``MAX_DOWNLOAD_BYTES``.
    """
    url = design_url(file)
    try:
        with opener(url, DOWNLOAD_TIMEOUT_S) as response:
            declared = (
                response.headers.get("Content-Length") if hasattr(response, "headers") else None
            )
            if declared is not None and declared.isdigit() and int(declared) > MAX_DOWNLOAD_BYTES:
                raise ValueError("The design file is too large to open (over 5 MB)")
            data = response.read(MAX_DOWNLOAD_BYTES + 1)
    except urllib.error.HTTPError as error:
        with error:  # the error is also the site's reply: close its connection
            raise ValueError(f"The evaluation site answered {error.code} for {file}") from error
    except (OSError, urllib.error.URLError) as error:  # includes timeouts
        raise ValueError(f"Could not download {file}: {error}") from error
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ValueError("The design file is too large to open (over 5 MB)")
    return data
