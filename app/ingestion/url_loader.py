"""Validate, normalise and safely fetch URLs (SSRF-hardened).

Security model
--------------
* Only ``http``/``https``; only ports 80/443; no embedded credentials.
* Hostnames are resolved by us and **every** resolved address must be public
  (no loopback, private, link-local, CGNAT, reserved, multicast, ...).
* The connection is made to the *validated IP* (with the original ``Host``
  header and TLS SNI/certificate hostname), so DNS cannot change between the
  check and the connect (DNS rebinding).
* Redirects are followed manually; each hop is re-validated and re-resolved.
* ``trust_env=False``: environment proxies are ignored (a proxy would resolve
  hostnames itself and bypass the checks above).
* Timeouts (per operation and total), a decoded-size cap and a content-type
  allow-list bound resource use.
"""
from __future__ import annotations

import ipaddress
import logging
import socket
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union
from urllib.parse import SplitResult, parse_qsl, urldefrag, urlencode, urljoin, urlsplit

import httpx

from app.ingestion.errors import (
    FetchTimeoutError,
    HTTPStatusError,
    IngestionError,
    InvalidURLError,
    NetworkError,
    RedirectError,
    ResponseTooLargeError,
    UnsafeURLError,
    UnsupportedContentError,
)

logger = logging.getLogger(__name__)

ALLOWED_SCHEMES = frozenset({"http", "https"})
ALLOWED_PORTS = frozenset({80, 443})
DEFAULT_PORTS = {"http": 80, "https": 443}
MAX_URL_LENGTH = 2048
USER_AGENT = "ResearchAssistantBot/0.1"
HTML_CONTENT_TYPES = frozenset({"text/html", "application/xhtml+xml"})
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

_BLOCKED_HOSTS = frozenset({"localhost"})
_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".localdomain", ".home.arpa")
_TRACKING_PREFIXES = ("utm_",)
_TRACKING_PARAMS = frozenset(
    {"fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "igshid", "yclid", "_hsenc", "_hsmi"}
)
_NAT64 = ipaddress.ip_network("64:ff9b::/96")

Resolver = Callable[[str, int], Sequence[str]]
_IP = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]


# --------------------------------------------------------------------------
# Validation / normalisation
# --------------------------------------------------------------------------
def safe_url_for_log(url: str) -> str:
    """Strip query/fragment (may hold tokens) before logging a URL."""
    try:
        p = urlsplit(url)
        return f"{p.scheme}://{p.hostname or ''}{p.path}"
    except ValueError:
        return "<unparseable url>"


def _parse_ip(host: str) -> Optional[_IP]:
    try:
        return ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return None


def is_public_ip(address: Union[str, _IP]) -> bool:
    """True only for globally routable unicast addresses.

    IPv6 forms that embed an IPv4 address (IPv4-mapped, 6to4, Teredo, NAT64)
    are judged by the embedded IPv4 address as well.
    """
    ip = _parse_ip(address) if isinstance(address, str) else address
    if ip is None:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        embedded: list[ipaddress.IPv4Address] = []
        if ip.ipv4_mapped:
            embedded.append(ip.ipv4_mapped)
        if ip.sixtofour:
            embedded.append(ip.sixtofour)
        if ip.teredo:
            embedded.extend(ip.teredo)
        if ip in _NAT64:
            embedded.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        if any(not is_public_ip(v4) for v4 in embedded):
            return False
        if ip.ipv4_mapped:
            return True  # mapped address already judged above
    return bool(ip.is_global) and not ip.is_multicast


def validate_url_syntax(url: str) -> SplitResult:
    """Validate URL shape and obviously-internal hosts (no DNS lookup)."""
    if not isinstance(url, str) or not url.strip():
        raise InvalidURLError("URL is empty.")
    url = url.strip()
    if len(url) > MAX_URL_LENGTH:
        raise InvalidURLError("URL is too long.")
    if "\\" in url or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        raise InvalidURLError("URL contains whitespace, backslashes or control characters.")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise InvalidURLError("URL is malformed or has an invalid port.") from None
    if parts.scheme.lower() not in ALLOWED_SCHEMES:
        raise InvalidURLError("Only http and https URLs are supported.")
    host = parts.hostname
    if not host:
        raise InvalidURLError("URL has no host.")
    if parts.username is not None or parts.password is not None:
        raise InvalidURLError("URLs with embedded credentials are not allowed.")
    if port is not None and port not in ALLOWED_PORTS:
        raise UnsafeURLError("Only ports 80 and 443 are allowed.")
    bare = host.lower().rstrip(".")
    if bare in _BLOCKED_HOSTS or bare.endswith(_BLOCKED_SUFFIXES):
        raise UnsafeURLError("Host is not publicly routable.")
    ip = _parse_ip(bare)
    if ip is not None and not is_public_ip(ip):
        raise UnsafeURLError("Host is not publicly routable.")
    return parts


def _ascii_host(host: str) -> str:
    if _parse_ip(host) is not None:
        return host
    try:
        return host.encode("idna").decode("ascii").lower()
    except UnicodeError:
        raise InvalidURLError("URL host is not a valid domain name.") from None


def _bracket(host: str) -> str:
    return f"[{host}]" if ":" in host else host


def normalize_url(url: str) -> str:
    """Canonical form used for identity/duplicate detection.

    Lower-cases scheme and host (IDNA), drops fragment, default port and
    tracking parameters (``utm_*``, ``fbclid``, ...), sorts the query and
    removes a trailing slash from non-root paths.
    """
    parts = validate_url_syntax(url)
    scheme = parts.scheme.lower()
    host = _ascii_host(parts.hostname or "")
    port = parts.port
    netloc = _bracket(host)
    if port is not None and port != DEFAULT_PORTS[scheme]:
        netloc += f":{port}"
    path = parts.path or "/"
    if len(path) > 1:
        path = path.rstrip("/") or "/"
    query = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in _TRACKING_PARAMS and not k.lower().startswith(_TRACKING_PREFIXES)
    )
    result = f"{scheme}://{netloc}{path}"
    return f"{result}?{urlencode(query)}" if query else result


# --------------------------------------------------------------------------
# DNS
# --------------------------------------------------------------------------
def default_resolver(host: str, port: int) -> list[str]:
    """Resolve ``host`` to unique IP strings using the system resolver."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    seen: list[str] = []
    for info in infos:
        addr = str(info[4][0]).split("%", 1)[0]
        if addr not in seen:
            seen.append(addr)
    return seen


def resolve_public_addresses(host: str, port: int, resolver: Resolver = default_resolver) -> list[str]:
    """Resolve ``host`` and require EVERY address to be public."""
    literal = _parse_ip(host)
    if literal is not None:
        addresses = [str(literal)]
    else:
        try:
            addresses = [str(a) for a in resolver(host, port)]
        except OSError:
            raise NetworkError("Could not resolve the host name.") from None
    if not addresses:
        raise NetworkError("Could not resolve the host name.")
    if not all(is_public_ip(a) for a in addresses):
        # Deliberately no address in the message (avoid mapping internal networks).
        raise UnsafeURLError("URL resolves to a non-public address.")
    return addresses


# --------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LoadedPage:
    """A successfully fetched HTML page."""

    requested_url: str
    final_url: str
    status_code: int
    content_type: str
    content: bytes
    redirect_chain: tuple[str, ...] = ()


class UrlLoader:
    """Fetch web pages with SSRF protection, limits and clear errors."""

    def __init__(
        self,
        *,
        connect_timeout: float = 5.0,
        read_timeout: float = 10.0,
        total_timeout: float = 20.0,
        max_bytes: int = 5_000_000,
        max_redirects: int = 5,
        resolver: Resolver = default_resolver,
        transport: Optional[httpx.BaseTransport] = None,
        user_agent: str = USER_AGENT,
    ) -> None:
        self._timeout = httpx.Timeout(read_timeout, connect=connect_timeout)
        self._total_timeout = total_timeout
        self._max_bytes = max_bytes
        self._max_redirects = max_redirects
        self._resolver = resolver
        self._transport = transport  # injectable for tests
        self._user_agent = user_agent

    @classmethod
    def from_settings(cls, settings, **overrides) -> "UrlLoader":  # type: ignore[no-untyped-def]
        """Build a loader from :class:`app.config.settings.Settings`."""
        return cls(
            read_timeout=settings.fetch_timeout_seconds,
            connect_timeout=min(5.0, settings.fetch_timeout_seconds),
            total_timeout=settings.fetch_total_timeout_seconds,
            max_bytes=settings.max_response_bytes,
            max_redirects=settings.max_redirects,
            **overrides,
        )

    def load(self, url: str) -> LoadedPage:
        """Fetch ``url`` (following validated redirects) and return its HTML."""
        validate_url_syntax(url)
        current = urldefrag(url.strip())[0]
        deadline = time.monotonic() + self._total_timeout
        chain: list[str] = []
        for hop in range(self._max_redirects + 1):
            if time.monotonic() > deadline:
                raise FetchTimeoutError("Fetching the page took too long.")
            status, headers, body = self._fetch_once(current, deadline)
            if status in REDIRECT_STATUSES:
                location = headers.get("location")
                if not location:
                    raise RedirectError("Redirect response had no Location header.")
                if hop == self._max_redirects:
                    raise RedirectError("Too many redirects.")
                target = urldefrag(urljoin(current, location))[0]
                try:
                    validate_url_syntax(target)
                except InvalidURLError as exc:
                    raise RedirectError(f"Redirect target rejected: {exc.message}") from None
                chain.append(target)
                current = target
                continue
            if status >= 300:
                raise HTTPStatusError(f"Server returned HTTP {status}.", status)
            assert body is not None
            content_type = headers.get("content-type", "").split(";")[0].strip().lower()
            self._check_content_type(content_type, body)
            logger.info("Fetched %s (%d bytes)", safe_url_for_log(current), len(body))
            return LoadedPage(url.strip(), current, status, content_type, body, tuple(chain))
        raise RedirectError("Too many redirects.")  # pragma: no cover

    # -- internals ---------------------------------------------------------
    def _fetch_once(
        self, url: str, deadline: float
    ) -> tuple[int, httpx.Headers, Optional[bytes]]:
        parts = validate_url_syntax(url)
        scheme = parts.scheme.lower()
        host = _ascii_host(parts.hostname or "")
        port = parts.port or DEFAULT_PORTS[scheme]
        ip = resolve_public_addresses(host, port, self._resolver)[0]

        pinned = f"{scheme}://{_bracket(ip)}:{port}{parts.path or '/'}"
        if parts.query:
            pinned += f"?{parts.query}"
        host_header = _bracket(host) + ("" if port == DEFAULT_PORTS[scheme] else f":{port}")
        headers = {
            "Host": host_header,
            "User-Agent": self._user_agent,
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
        }
        try:
            with httpx.Client(
                transport=self._transport,
                timeout=self._timeout,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                with client.stream(
                    "GET", pinned, headers=headers, extensions={"sni_hostname": host}
                ) as response:
                    status = response.status_code
                    if status in REDIRECT_STATUSES or status >= 300:
                        return status, response.headers, None
                    declared = response.headers.get("content-length", "")
                    if declared.isdigit() and int(declared) > self._max_bytes:
                        raise ResponseTooLargeError("Page is larger than the allowed size.")
                    buffer = bytearray()
                    for chunk in response.iter_bytes():
                        buffer.extend(chunk)
                        if len(buffer) > self._max_bytes:
                            raise ResponseTooLargeError("Page is larger than the allowed size.")
                        if time.monotonic() > deadline:
                            raise FetchTimeoutError("Fetching the page took too long.")
                    return status, response.headers, bytes(buffer)
        except IngestionError:
            raise
        except httpx.TimeoutException:
            raise FetchTimeoutError("The request timed out.") from None
        except httpx.InvalidURL:
            raise InvalidURLError("URL could not be used for a request.") from None
        except httpx.HTTPError:
            raise NetworkError("Could not retrieve the page (connection, TLS or transfer error).") from None

    @staticmethod
    def _check_content_type(content_type: str, body: bytes) -> None:
        if content_type:
            if content_type not in HTML_CONTENT_TYPES:
                raise UnsupportedContentError(
                    f"Unsupported content type '{content_type}'. Only HTML pages are supported."
                )
            return
        head = body[:1024].lower()
        if not any(marker in head for marker in (b"<html", b"<!doctype html", b"<head", b"<body")):
            raise UnsupportedContentError("Response is not recognisable as an HTML page.")
