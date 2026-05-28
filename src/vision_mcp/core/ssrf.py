from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

from vision_mcp.errors import ErrorCode, VisionError


def assert_url_safe(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise VisionError(ErrorCode.SSRF_BLOCKED, f"Disallowed scheme: {parsed.scheme}")
    host = parsed.hostname
    if not host:
        raise VisionError(ErrorCode.SSRF_BLOCKED, "Missing host")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise VisionError(ErrorCode.SSRF_BLOCKED, f"DNS resolution failed: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            raise VisionError(ErrorCode.SSRF_BLOCKED, f"Blocked address: {ip}")
