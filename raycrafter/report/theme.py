"""The look of the HTML pages: the app's warm paper and sepia ink (``raycrafter.palette``), as
the CSS variables ``assets/report.css`` is written in.

Light theme: parchment behind sheets of paper. Dark theme: a dark desk behind the same sheets, so
that plots (matplotlib figures, the 3D view) keep the colours they were drawn for; only what is
behind the sheets changes. The dark theme follows the browser's setting unless the reader has
chosen one with the page's button (``data-theme`` on the root element, set by ``report.js``).
"""

from __future__ import annotations

from raycrafter import palette
from raycrafter.report.viewer_3d import read_asset

# Variables of what is on the sheets (cards, tiles, notes): the same in both themes.
SHEET_VARIABLES = {
    "card": palette.PAPER,
    "surface": palette.PANEL,
    "text": palette.TEXT,
    "text-2": palette.TEXT_SECONDARY,
    "muted": palette.TEXT_SECONDARY,
    "faint": palette.TABLE_RULE,
    "line": palette.BORDER_SOFT,
    "line-strong": palette.BORDER,
    "accent": palette.ACCENT,
    "accent-glow": "rgba(74, 111, 134, 0.18)",
    "green": palette.IMAGE,
    "orange": palette.KEY_PLANE,
    "red": palette.GHOST_BLOCKED,
    "hero": "#e9c46a",
    "hero-text": palette.TEXT,
    "info-bg": "#e6edf0",
    "info-line": "#9db6c4",
    "warn-bg": "#f6e7b8",
    "warn-line": "#d9b85a",
    "chart-grid": palette.SIDE_GRID,
    "chart-axis": palette.BORDER_SOFT,
    "chart-tick": palette.TEXT_MUTED,
    "chart-label": palette.TEXT_SECONDARY,
    "chart-surface": palette.PAPER,
    "shadow": "rgba(59, 47, 34, 0.07)",
}
# What is behind the sheets, in each theme.
LIGHT_DESK = {
    "page-bg": palette.WINDOW,
    "page-text": palette.TEXT,
    "page-muted": palette.TEXT_SECONDARY,
    "page-rule": palette.BORDER_SOFT,
    "bar-bg": palette.BAR,
}
DARK_DESK = {
    "page-bg": palette.DESK_DARK,
    "page-text": palette.DESK_TEXT_DARK,
    "page-muted": palette.DESK_MUTED_DARK,
    "page-rule": palette.DESK_RULE_DARK,
    "bar-bg": palette.DESK_BAR_DARK,
}


def _block(selector: str, variables: dict[str, str]) -> str:
    body = " ".join(f"--{name}: {value};" for name, value in variables.items())
    return f"{selector} {{ {body} }}\n"


def theme_css() -> str:
    """The CSS variables of both themes."""
    return (
        _block(":root", SHEET_VARIABLES | LIGHT_DESK)
        + "@media (prefers-color-scheme: dark) {\n"
        + _block('  html:not([data-theme="light"])', DARK_DESK)
        + "}\n"
        + _block('html[data-theme="dark"]', DARK_DESK)
        + "html { color-scheme: light; }\n"
        + 'html[data-theme="dark"] { color-scheme: dark; }\n'
    )


def report_css() -> str:
    """The style of a report page: the theme's variables, then ``assets/report.css``."""
    return theme_css() + read_asset("report.css")
