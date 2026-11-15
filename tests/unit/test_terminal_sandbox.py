"""The reference bash sandbox against the terminal contract."""

from pathlib import Path

import pytest

from fuzzytv.interfaces import (
    FAILED_PREFIX,
    CommandResult,
    bash_call,
    decode_result,
    encode_result,
    sql_schema,
)
from fuzzytv.terminal import (
    BashCall,
    bash_sandbox_class,
    bwrap_available,
    check_terminal_sandbox,
)

needs_bwrap = pytest.mark.skipif(
    not bwrap_available(), reason="requires bubblewrap and user namespaces"
)


def test_result_encoding_round_trips_and_is_deterministic() -> None:
    result = CommandResult("héllo\n", 3, "/app/sub")
    value = encode_result(result)
    assert decode_result(value) == result
    assert value == encode_result(CommandResult("héllo\n", 3, "/app/sub"))
    assert decode_result(encode_result(CommandResult("", 0, None))).cwd is None


@pytest.mark.parametrize("value", [
    "plain output",
    f"{FAILED_PREFIX}: timed out",
    "[1, 2]",
    '{"output": "x"}',
    '{"fuzzytv_result":2,"output":"x","exit_code":0,"cwd":null}',
    '{"fuzzytv_result":1,"output":"x","exit_code":true,"cwd":null}',
    '{"fuzzytv_result":1,"output":"x","exit_code":0,"cwd":"relative"}',
    '{"fuzzytv_result":1,"output":"x","exit_code":0,"cwd":null,"extra":1}',
])
def test_decode_rejects_everything_else(value: str) -> None:
    assert decode_result(value) is None


def test_shared_call_schema_and_schema_key() -> None:
    assert bash_call("ls") == {"tool": "bash", "command": "ls"}
    assert BashCall("ls").to_dict() == bash_call("ls")
    assert sql_schema("main") == "sql:schema:main"


@needs_bwrap
async def test_reference_sandbox_satisfies_contract(tmp_path: Path) -> None:
    await check_terminal_sandbox(bash_sandbox_class(tmp_path), BashCall)
    assert not list(tmp_path.iterdir())


@needs_bwrap
async def test_initial_files_isolation_and_read_only_system(tmp_path: Path) -> None:
    sandbox_class = bash_sandbox_class(tmp_path, {"/app/config.json": "initial"})
    first, second = sandbox_class("task"), sandbox_class("task")
    await first.start()
    await second.start()
    try:
        async def run(sandbox, command: str) -> CommandResult:
            return decode_result(await sandbox.execute(BashCall(command)))

        assert (await run(first, "cat config.json")) == CommandResult("initial", 0, "/app")
        await run(first, "echo changed > config.json; echo t > /tmp/t")
        assert (await run(second, "cat config.json; ls /tmp")).output == "initial"
        assert (await run(first, "touch /etc/x")).exit_code != 0
        # Shell variables do not outlive a call, so restore cannot lose them.
        await run(first, "export FOO=1")
        assert (await run(first, "echo ${FOO:-unset}")).output == "unset\n"
        exited = await run(first, "cd /tmp; exit 4")
        assert (exited.exit_code, exited.cwd) == (4, "/tmp")
    finally:
        await first.stop()
        await second.stop()


@needs_bwrap
async def test_timeout_and_bad_calls_use_the_failure_prefix(tmp_path: Path) -> None:
    sandbox = bash_sandbox_class(tmp_path, timeout_seconds=0.5)("task")
    await sandbox.start()
    try:
        value = await sandbox.execute(BashCall("echo started; sleep 30"))
        assert value.startswith(FAILED_PREFIX) and "timed out" in value
        after = decode_result(await sandbox.execute(BashCall("echo ok")))
        assert after == CommandResult("ok\n", 0, "/app")

        class SqlCall(BashCall):
            def to_dict(self) -> dict:
                return {"tool": "sql", "query": self.command}

        assert (await sandbox.execute(SqlCall("SELECT 1"))).startswith(FAILED_PREFIX)
    finally:
        await sandbox.stop()
    assert (await sandbox.execute(BashCall("echo ok"))).startswith(FAILED_PREFIX)
