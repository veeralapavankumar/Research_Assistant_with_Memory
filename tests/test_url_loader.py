import socket

import httpx
import pytest

from app.ingestion.errors import (
    FetchTimeoutError, HTTPStatusError, InvalidURLError, NetworkError, RedirectError,
    ResponseTooLargeError, UnsafeURLError, UnsupportedContentError,
)
from app.ingestion.url_loader import (
    UrlLoader, is_public_ip, normalize_url, resolve_public_addresses, validate_url_syntax,
)

PUBLIC = "93.184.216.34"
HTML = b"<html><head><title>T</title></head><body><p>hello world content</p></body></html>"


def fake_resolver(mapping):
    def resolve(host, port):
        if host not in mapping:
            raise socket.gaierror("nope")
        return mapping[host]
    return resolve


def make_loader(handler, mapping=None, **kw):
    mapping = mapping or {"example.com": [PUBLIC], "www.example.com": [PUBLIC], "evil.test": ["127.0.0.1"]}
    return UrlLoader(resolver=fake_resolver(mapping), transport=httpx.MockTransport(handler), **kw)


def html_response(body=HTML, ctype="text/html; charset=utf-8", status=200):
    return httpx.Response(status, content=body, headers={"content-type": ctype})


# ---- normalisation ----------------------------------------------------------
@pytest.mark.parametrize("raw,expected", [
    ("HTTP://Example.COM:80/a/b/?b=2&a=1#frag", "http://example.com/a/b?a=1&b=2"),
    ("https://example.com:443/", "https://example.com/"),
    ("https://example.com", "https://example.com/"),
    ("https://example.com/p?utm_source=x&fbclid=1&id=7", "https://example.com/p?id=7"),
    ("https://example.com/p/", "https://example.com/p"),
    ("https://example.com:80/p", "https://example.com:80/p"),
    ("  https://example.com/x  ", "https://example.com/x"),
    ("https://BÜCHER.example/x", "https://xn--bcher-kva.example/x"),
])
def test_normalize(raw, expected):
    assert normalize_url(raw) == expected


# ---- syntax / SSRF ----------------------------------------------------------
@pytest.mark.parametrize("url", [
    "", "   ", "ftp://example.com/x", "file:///etc/passwd", "javascript:alert(1)", "example.com",
    "http://", "http://user:pw@example.com/", "http://exa mple.com", "http://evil.com\\@good.com",
    "http://example.com:99999/", "https://example.com/" + "a" * 2100,
])
def test_invalid_urls(url):
    with pytest.raises(InvalidURLError):
        validate_url_syntax(url)


@pytest.mark.parametrize("url", [
    "http://localhost/", "http://LOCALHOST./", "http://foo.localhost/", "http://printer.local/",
    "http://127.0.0.1/", "http://10.0.0.5/", "http://192.168.1.1/", "http://172.16.0.1/",
    "http://169.254.169.254/latest/meta-data", "http://0.0.0.0/", "http://[::1]/", "http://[fe80::1]/",
    "http://[::ffff:127.0.0.1]/", "http://100.64.0.1/", "http://example.com:8080/", "http://example.com:22/",
])
def test_unsafe_urls(url):
    with pytest.raises(UnsafeURLError):
        validate_url_syntax(url)


@pytest.mark.parametrize("ip,expected", [
    ("93.184.216.34", True), ("8.8.8.8", True), ("2001:4860:4860::8888", True),
    ("127.0.0.1", False), ("10.1.2.3", False), ("192.168.0.1", False), ("169.254.1.1", False),
    ("100.64.0.1", False), ("0.0.0.0", False), ("224.0.0.1", False), ("240.0.0.1", False),
    ("::1", False), ("fc00::1", False), ("fe80::1", False), ("::ffff:10.0.0.1", False),
    ("::ffff:8.8.8.8", True), ("64:ff9b::7f00:1", False), ("2002:7f00:1::", False), ("garbage", False),
])
def test_is_public_ip(ip, expected):
    assert is_public_ip(ip) is expected


def test_decimal_ip_encoding_is_blocked_after_resolution():
    # "2130706433" == 127.0.0.1; the system resolver accepts it without network.
    with pytest.raises(UnsafeURLError):
        UrlLoader().load("http://2130706433/")


def test_dns_all_addresses_must_be_public():
    with pytest.raises(UnsafeURLError):
        resolve_public_addresses("x.test", 80, fake_resolver({"x.test": [PUBLIC, "10.0.0.1"]}))
    assert resolve_public_addresses("x.test", 80, fake_resolver({"x.test": [PUBLIC]})) == [PUBLIC]


def test_dns_failure_is_network_error():
    with pytest.raises(NetworkError):
        resolve_public_addresses("missing.test", 80, fake_resolver({}))


def test_unsafe_error_message_does_not_leak_address():
    with pytest.raises(UnsafeURLError) as exc:
        resolve_public_addresses("evil.test", 80, fake_resolver({"evil.test": ["10.9.8.7"]}))
    assert "10.9.8.7" not in exc.value.message


# ---- fetching ---------------------------------------------------------------
def test_fetch_success_pins_validated_ip_and_keeps_host():
    seen = {}

    def handler(request):
        seen["host"] = request.url.host
        seen["header_host"] = request.headers["host"]
        seen["sni"] = request.extensions.get("sni_hostname")
        return html_response()

    page = make_loader(handler).load("https://example.com/a?x=1#frag")
    assert seen == {"host": PUBLIC, "header_host": "example.com", "sni": "example.com"}
    assert page.final_url == "https://example.com/a?x=1"
    assert page.content_type == "text/html" and page.content == HTML


def test_redirect_chain_followed_and_revalidated():
    def handler(request):
        if request.headers["host"] == "example.com":
            return httpx.Response(301, headers={"location": "https://www.example.com/new"})
        return html_response()

    page = make_loader(handler).load("http://example.com/old")
    assert page.final_url == "https://www.example.com/new"
    assert page.redirect_chain == ("https://www.example.com/new",)


def test_redirect_to_internal_host_is_blocked():
    def handler(request):
        return httpx.Response(302, headers={"location": "http://evil.test/admin"})

    with pytest.raises(UnsafeURLError):
        make_loader(handler).load("https://example.com/")


@pytest.mark.parametrize("location", ["http://localhost/x", "http://169.254.169.254/", "http://example.com:8080/"])
def test_redirect_to_unsafe_literal_blocked(location):
    handler = lambda r: httpx.Response(302, headers={"location": location})
    with pytest.raises(UnsafeURLError):
        make_loader(handler).load("https://example.com/")


def test_redirect_to_bad_scheme_rejected():
    handler = lambda r: httpx.Response(302, headers={"location": "ftp://example.com/x"})
    with pytest.raises(RedirectError):
        make_loader(handler).load("https://example.com/")


def test_redirect_without_location_and_loops():
    with pytest.raises(RedirectError):
        make_loader(lambda r: httpx.Response(302)).load("https://example.com/")
    loop = lambda r: httpx.Response(302, headers={"location": "https://example.com/again"})
    with pytest.raises(RedirectError, match="Too many"):
        make_loader(loop, max_redirects=3).load("https://example.com/")


@pytest.mark.parametrize("status", [400, 403, 404, 410, 500, 503])
def test_http_errors(status):
    with pytest.raises(HTTPStatusError) as exc:
        make_loader(lambda r: httpx.Response(status)).load("https://example.com/")
    assert exc.value.status_code == status


def test_timeout_and_connection_errors():
    def timeout(request):
        raise httpx.ReadTimeout("slow")

    def refused(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(FetchTimeoutError):
        make_loader(timeout).load("https://example.com/")
    with pytest.raises(NetworkError):
        make_loader(refused).load("https://example.com/")


def test_total_deadline_enforced():
    with pytest.raises(FetchTimeoutError):
        make_loader(lambda r: html_response(), total_timeout=-1).load("https://example.com/")


def test_size_limit_declared_and_streamed():
    big = b"<html><body>" + b"x" * 5000 + b"</body></html>"
    with pytest.raises(ResponseTooLargeError):
        make_loader(lambda r: html_response(big), max_bytes=1000).load("https://example.com/")

    def streamed(request):  # no content-length header
        return httpx.Response(200, content=iter([b"<html>" + b"x" * 400] * 10), headers={"content-type": "text/html"})

    with pytest.raises(ResponseTooLargeError):
        make_loader(streamed, max_bytes=1000).load("https://example.com/")


@pytest.mark.parametrize("ctype", ["application/pdf", "image/png", "application/json", "text/plain"])
def test_unsupported_content_types(ctype):
    with pytest.raises(UnsupportedContentError):
        make_loader(lambda r: html_response(b"data", ctype)).load("https://example.com/")


def test_missing_content_type_sniffing():
    ok = lambda r: httpx.Response(200, content=HTML)
    assert make_loader(ok).load("https://example.com/").content == HTML
    with pytest.raises(UnsupportedContentError):
        make_loader(lambda r: httpx.Response(200, content=b"\x89PNG\r\n\x00\x00")).load("https://example.com/")


def test_invalid_url_never_reaches_network():
    called = []
    loader = make_loader(lambda r: called.append(1) or html_response())
    with pytest.raises(InvalidURLError):
        loader.load("ftp://example.com/")
    with pytest.raises(UnsafeURLError):
        loader.load("http://127.0.0.1/")
    assert called == []
