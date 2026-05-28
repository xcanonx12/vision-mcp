from __future__ import annotations

import asyncio
import os
import subprocess
import time

import httpx
import pytest

from vision_client.mcp_client import connect


MCP_URL = os.environ.get("MCP_SERVER_URL_TEST", "http://localhost:5005/mcp")


def _container_up() -> bool:
    try:
        r = httpx.post(MCP_URL, json={}, timeout=2.0)
        return r.status_code in (200, 400, 406)
    except Exception:
        return False


def _ensure_container():
    if _container_up():
        return False  # already up; caller did not start it
    subprocess.run(
        ["docker", "compose", "up", "-d"],
        check=True,
        cwd=os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    )
    deadline = time.time() + 30
    while time.time() < deadline:
        if _container_up():
            return True  # caller started; caller tears down
        time.sleep(1)
    raise RuntimeError("container failed to become ready")


@pytest.fixture(scope="module")
def container():
    started = _ensure_container()
    yield
    if started:
        subprocess.run(
            ["docker", "compose", "down"],
            check=False,
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        )


@pytest.mark.integration
def test_connect_loads_tools(container):
    async def run():
        async with connect(MCP_URL) as tools:
            return [t.name for t in tools]

    names = asyncio.run(run())
    assert len(names) >= 10
    expected = {"health", "ocr_from_base64", "resize"}
    assert expected.issubset(set(names)), f"missing tools: {expected - set(names)}, got {names}"


@pytest.mark.integration
def test_connect_bad_url_raises():
    async def run():
        async with connect("http://localhost:1/mcp") as tools:
            return tools

    with pytest.raises(Exception):
        asyncio.run(asyncio.wait_for(run(), timeout=10.0))
