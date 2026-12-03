"""Docker adapter lifecycle checks without a container runtime."""

import asyncio
from types import SimpleNamespace

import pytest

from fuzzytv.interfaces import FAILED_PREFIX
from fuzzytv.terminal import BashCall
from fuzzytv.terminal import docker as adapter


async def test_cancelling_exec_removes_the_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    blocked = asyncio.Event()
    commands: list[tuple[str, ...]] = []

    async def docker(*args: str, timeout: float | None = None) -> tuple[int, str, str]:
        commands.append(args)
        if args[0] == "exec":
            started.set()
            await blocked.wait()
        return 0, "", ""

    monkeypatch.setattr(adapter, "_docker", docker)
    sandbox = adapter.docker_sandbox_class("image")("task", env_id="container")
    sandbox.cwd = "/app"
    pending = asyncio.create_task(sandbox.execute(BashCall("sleep 30")))
    await started.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert ("rm", "-f", "container") in commands
    assert sandbox.env_id is None and sandbox.cwd is None


async def test_failed_timeout_recovery_discards_the_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[tuple[str, ...]] = []

    async def docker(*args: str, timeout: float | None = None) -> tuple[int, str, str]:
        commands.append(args)
        if args[0] == "exec":
            raise asyncio.TimeoutError()
        if args[0] == "restart":
            return 1, "", "restart failed"
        return 0, "", ""

    monkeypatch.setattr(adapter, "_docker", docker)
    sandbox = adapter.docker_sandbox_class("image")("task", env_id="container")
    sandbox.cwd = "/app"
    value = await sandbox.execute(BashCall("sleep 30"))
    assert value.startswith(FAILED_PREFIX)
    assert ("rm", "-f", "container") in commands
    assert sandbox.env_id is None and sandbox.cwd is None


async def test_cli_cancellation_is_not_masked_by_an_exited_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def communicate() -> None:
        raise asyncio.CancelledError()

    async def wait() -> int:
        return 0

    def kill() -> None:
        raise ProcessLookupError()

    async def create(*args: str, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(returncode=0, communicate=communicate, wait=wait, kill=kill)

    monkeypatch.setattr(adapter.asyncio, "create_subprocess_exec", create)
    with pytest.raises(asyncio.CancelledError):
        await adapter._docker("exec", "container", "true")
