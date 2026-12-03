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
from fuzzytv.terminal.docker import _docker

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


async def test_cancellation_removes_the_running_command_container() -> None:
    sandbox = docker_sandbox_class(IMAGE, workdir="/tmp")(task_name="cancel")
    await sandbox.start()
    container = sandbox.env_id
    pending = asyncio.create_task(sandbox.execute(BashCall(
        "touch /tmp/started; sleep 30; touch /tmp/late"
    )))

    async def wait_until_started() -> None:
        while True:
            code, _, _ = await _docker("exec", container, "test", "-f", "/tmp/started")
            if code == 0:
                return
            await asyncio.sleep(0.05)

    try:
        await asyncio.wait_for(wait_until_started(), timeout=15)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert sandbox.env_id is None and sandbox.cwd is None
        code, _, _ = await _docker("container", "inspect", container)
        assert code != 0
    finally:
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await sandbox.stop()
