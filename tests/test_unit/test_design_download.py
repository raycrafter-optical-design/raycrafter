"""Open in RayCrafter (#292), the part without a window: the browser route of the link server
and the download of a design from the evaluation site (no network is used)."""

import io
import urllib.error
import urllib.request

import pytest

from raycrafter.control import design_download
from raycrafter.control.design_download import (
    EVALUATION_SITE_URL,
    MAX_DOWNLOAD_BYTES,
    check_repository_path,
    design_url,
    download_design,
)
from raycrafter.control.link import LinkServer

GOOD_PATH = "designs/blackbox/Cousa/Cousa.raycrafter"


@pytest.fixture(autouse=True)
def fixed_base(monkeypatch):
    monkeypatch.delenv(design_download.BASE_OVERRIDE_VARIABLE, raising=False)


# ---------------------------------------------------------------- the path and the address


def test_a_repository_path_to_a_raycrafter_file_is_accepted():
    assert check_repository_path(GOOD_PATH) == GOOD_PATH
    assert check_repository_path("designs/from_raycrafter/a_b-1+2(x)/a b.raycrafter")


@pytest.mark.parametrize(
    "refused",
    [
        "",
        "/etc/passwd.raycrafter",  # absolute
        "/designs/x/x.raycrafter",
        "C:/designs/x.raycrafter",  # a drive
        "designs/../../secret.raycrafter",  # up
        "../x.raycrafter",
        "designs/./x.raycrafter",
        "designs//x.raycrafter",
        "https://evil.example/x.raycrafter",  # a scheme
        "//evil.example/x.raycrafter",
        "designs\\x\\x.raycrafter",  # a backslash
        "designs/%2e%2e/x.raycrafter",  # an escape
        "designs/x.raycrafter?next=http://evil.example",
        "designs/x.raycrafter#frag",
        "designs/x.zmx",  # the wrong kind of file
        "designs/x.raycrafter.html",
        "designs/x.raycrafter\n",
        "designs/x\x00.raycrafter",
        "designs/" + "a" * 400 + ".raycrafter",
    ],
)
def test_every_other_form_of_path_is_refused(refused):
    with pytest.raises(ValueError, match="Only a .raycrafter file"):
        check_repository_path(refused)


def test_the_address_is_built_from_the_fixed_site_not_from_the_request():
    assert design_url(GOOD_PATH) == EVALUATION_SITE_URL + GOOD_PATH
    assert design_url("designs/x/a b.raycrafter").endswith("/a%20b.raycrafter")
    assert EVALUATION_SITE_URL.startswith("https://raycrafter.org/")


def test_the_base_can_be_replaced_for_tests_only_through_the_variable(monkeypatch):
    monkeypatch.setenv(design_download.BASE_OVERRIDE_VARIABLE, "http://127.0.0.1:9/site")
    assert design_url(GOOD_PATH) == "http://127.0.0.1:9/site/" + GOOD_PATH


# ---------------------------------------------------------------- the download


class FakeResponse(io.BytesIO):
    def __init__(self, data, declared_length=None):
        super().__init__(data)
        self.headers = {} if declared_length is None else {"Content-Length": str(declared_length)}


def fake_opener(data, declared_length=None, seen=None):
    def opener(url, timeout_s):
        if seen is not None:
            seen.append((url, timeout_s))
        return FakeResponse(data, declared_length)

    return opener


def test_a_download_returns_the_bytes_from_the_built_address_with_a_time_limit():
    seen = []
    assert download_design(GOOD_PATH, fake_opener(b"design", seen=seen)) == b"design"
    assert seen == [(EVALUATION_SITE_URL + GOOD_PATH, design_download.DOWNLOAD_TIMEOUT_S)]


def test_a_file_over_the_size_cap_is_refused_even_without_a_declared_length():
    at_cap = b"x" * MAX_DOWNLOAD_BYTES
    assert download_design(GOOD_PATH, fake_opener(at_cap)) == at_cap
    with pytest.raises(ValueError, match="too large"):
        download_design(GOOD_PATH, fake_opener(at_cap + b"x"))


def test_a_declared_length_over_the_cap_is_refused_before_reading():
    with pytest.raises(ValueError, match="too large"):
        download_design(GOOD_PATH, fake_opener(b"x", declared_length=MAX_DOWNLOAD_BYTES + 1))


def test_a_failed_download_is_reported_in_plain_words():
    refusal = urllib.error.HTTPError(
        design_download.EVALUATION_SITE_URL, 404, "Not Found", {}, io.BytesIO()
    )

    def not_found(url, timeout_s):
        raise refusal

    def timed_out(url, timeout_s):
        raise TimeoutError("timed out")

    with pytest.raises(ValueError, match="answered 404"):
        download_design(GOOD_PATH, not_found)
    assert refusal.closed  # it holds the connection
    with pytest.raises(ValueError, match="Could not download"):
        download_design(GOOD_PATH, timed_out)


def test_a_refused_path_is_never_downloaded():
    def opener(url, timeout_s):
        raise AssertionError("nothing may be fetched")

    with pytest.raises(ValueError):
        download_design("../x.raycrafter", opener)


def test_a_redirect_is_not_followed():
    handler = design_download._NoRedirects()
    request = urllib.request.Request("http://127.0.0.1/a.raycrafter")
    assert handler.redirect_request(request, None, 302, "Found", {}, "http://evil.example/") is None


# ---------------------------------------------------------------- the browser route


@pytest.fixture
def server(tmp_path):
    opened = []

    def open_handler(file):
        opened.append(file)
        if file == "refuse":
            raise ValueError("Refused <b>this</b>")
        return f"Opened {file} in RayCrafter."

    link = LinkServer(lambda tool, arguments: {}, tmp_path / "link.json", open_handler)
    link.start()
    link.opened = opened
    yield link
    link.stop()


def get(server, query, host=None):
    """GET /open?query; returns (status, body, headers)."""
    request = urllib.request.Request(f"http://127.0.0.1:{server.port}/open?{query}")
    if host is not None:
        request.add_header("Host", host)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.read().decode(), response.headers
    except urllib.error.HTTPError as error:
        with error:
            return error.code, error.read().decode(), error.headers


def test_a_valid_token_opens_the_file_and_replies_with_a_small_page(server):
    status, body, headers = get(server, f"token={server.browser_token}&file={GOOD_PATH}")
    assert status == 200
    assert f"Opened {GOOD_PATH} in RayCrafter." in body
    assert server.opened == [GOOD_PATH]
    assert headers["Content-Type"].startswith("text/html")


def test_no_reply_carries_a_cors_header(server):
    _status, _body, good = get(server, f"token={server.browser_token}&file={GOOD_PATH}")
    _status, _body, bad = get(server, "token=wrong&file=x")
    assert "Access-Control-Allow-Origin" not in good
    assert "Access-Control-Allow-Origin" not in bad


@pytest.mark.parametrize("query", ["file=x", "token=&file=x", "token=wrong&file=x"])
def test_a_missing_or_wrong_token_gets_403_and_opens_nothing(server, query):
    assert get(server, query)[0] == 403
    assert server.opened == []


def test_the_agent_token_does_not_open_designs_and_the_browser_token_does_not_call_tools(server):
    assert get(server, f"token={server.token}&file=x")[0] == 403
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.port}/call",
        data=b'{"tool": "get_design"}',
        headers={"X-RayCrafter-Token": server.browser_token},
    )
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request, timeout=5)
    refused.value.close()
    assert refused.value.code == 403
    assert server.opened == []


def test_a_non_ascii_token_is_refused_not_a_crash(server):
    assert get(server, "token=%C3%A9&file=x")[0] == 403


def test_a_request_whose_host_is_not_this_server_is_refused(server):
    query = f"token={server.browser_token}&file={GOOD_PATH}"
    assert get(server, query, host="evil.example")[0] == 403
    assert get(server, query, host=f"localhost:{server.port}")[0] == 200


def test_only_get_opens_a_design(server):
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.port}/open?token={server.browser_token}&file=x",
        data=b"",
    )
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request, timeout=5)
    refused.value.close()
    assert refused.value.code == 403
    assert server.opened == []


def test_a_refusal_is_shown_in_plain_words_and_escaped(server):
    status, body, _headers = get(server, f"token={server.browser_token}&file=refuse")
    assert status == 400
    assert "Refused &lt;b&gt;this&lt;/b&gt;" in body


def test_the_browser_token_is_not_in_the_endpoint_file(server):
    assert server.browser_token not in server.endpoint_path.read_text()
    assert server.browser_token != server.token


def test_without_an_open_handler_there_is_no_route(tmp_path):
    link = LinkServer(lambda tool, arguments: {}, tmp_path / "link.json")
    link.start()
    try:
        assert get(link, f"token={link.browser_token}&file=x")[0] == 403
    finally:
        link.stop()
