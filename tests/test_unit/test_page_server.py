"""The page server of the comparison: the Save button and the copy it saves."""

import urllib.request

import pytest

from raycrafter.report.page_server import PageServer
from raycrafter.report.report_sections import nav_html

PAGE = (
    f"<html><head><title>Design comparison</title></head><body>{nav_html([('a', 'A')])}"
    "<main>x</main></body></html>"
)


@pytest.fixture
def served():
    """The running server and what it was told."""
    events: list[str] = []
    server = PageServer(PAGE, lambda: events.append("fetched"), lambda: events.append("shown"))
    server.start()
    yield server, events
    server.stop()


def fetched(address: str) -> str:
    with urllib.request.urlopen(address, timeout=10) as response:
        return response.read().decode()


def test_the_page_has_a_save_button_before_print(served):
    server, _events = served
    page = fetched(server.url)
    assert page.index('id="save-button"') < page.index('id="print-button"')
    assert 'data-name="Design_comparison_' in page


def test_the_saved_copy_is_the_page_alone_and_does_not_count_as_showing_it(served):
    server, events = served
    assert fetched(server.url + "copy") == PAGE
    assert events == []
    fetched(server.url)
    assert events == ["fetched"]
