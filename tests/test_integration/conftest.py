"""Fixtures of the integration tests: a real browser, where one is installed."""

import pytest


@pytest.fixture(scope="session")
def browser():
    """A headless Chromium (playwright), or skip the test where there is none.

    Software WebGL is allowed, so that the 3D view of a report can draw on a machine with no
    graphics card. Install the browser with ``playwright install chromium``.
    """
    playwright_api = pytest.importorskip("playwright.sync_api")
    with playwright_api.sync_playwright() as playwright:
        try:
            launched = playwright.chromium.launch(
                args=[
                    "--use-gl=swiftshader",
                    "--enable-unsafe-swiftshader",
                    "--ignore-gpu-blocklist",
                ]
            )
        except playwright_api.Error as error:
            pytest.skip(f"no browser to run in: {error}")
        yield launched
        launched.close()
