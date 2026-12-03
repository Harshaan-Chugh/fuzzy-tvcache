"""The Docker terminal sandbox against the terminal contract. Needs a Docker daemon."""

import asyncio

import pytest

from fuzzytv.interfaces import FAILED_PREFIX, decode_result
from fuzzytv.terminal import (
    BashCall,
    check_terminal_sandbox,
    docker_available,
    docker_sandbox_class,
)

IMAGE = "debian:bookworm-slim"

pytestmark = pytest.mark.skipif(not docker_available(), reason="requires a running Docker daemon")


async def test_docker_sandbox_meets_terminal_contract() -> None:
    await check_terminal_sandbox(docker_sandbox_class(IMAGE), BashCall, workdir="/tmp")


async def test_timeout_fails_and_sandbox_recovers() -> None:
    sandbox = docker_sandbox_class(IMAGE, workdir="/tmp", timeout_seconds=2)(task_name="t")
    await sandbox.start()
    try:
        await sandbox.execute(BashCall("cd /etc"))
        value = await sandbox.execute(BashCall("sleep 4; touch /tmp/late"))
        assert value.startswith(FAILED_PREFIX)
        await asyncio.sleep(4)
        after = decode_result(await sandbox.execute(BashCall("pwd; ls /tmp")))
        # The timed-out command was killed before its write; the shell's cwd is kept.
        assert after is not None and after.output == "/etc\n" and after.cwd == "/etc"
    finally:
        await sandbox.stop()


async def test_non_bash_call_and_writes_to_status_fd_fail() -> None:
    sandbox = docker_sandbox_class(IMAGE)(task_name="t")
    await sandbox.start()
    try:
        assert sandbox.cwd == "/"  # the image has no WORKDIR

        class SqlCall(BashCall):
            def to_dict(self) -> dict:
                return {"tool": "sql", "query": "SELECT 1"}

        assert (await sandbox.execute(SqlCall(""))).startswith(FAILED_PREFIX)
        assert (await sandbox.execute(BashCall("echo spoof >&3"))).startswith(FAILED_PREFIX)
    finally:
        await sandbox.stop()
