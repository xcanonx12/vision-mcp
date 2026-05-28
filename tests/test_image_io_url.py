import pytest

from vision_mcp.core import ssrf
from vision_mcp.errors import VisionError, ErrorCode


@pytest.mark.parametrize("url", [
    "http://localhost/x.png",
    "http://127.0.0.1/x.png",
    "http://169.254.169.254/latest/meta-data",
    "http://10.0.0.5/x.png",
    "http://192.168.1.81/x.png",
    "file:///etc/passwd",
])
def test_ssrf_blocks(url):
    with pytest.raises(VisionError) as e:
        ssrf.assert_url_safe(url)
    assert e.value.code == ErrorCode.SSRF_BLOCKED


def test_ssrf_allows_public():
    ssrf.assert_url_safe("https://example.com/a.png")  # no raise
