"""Executable form of the terminal contract in docs/interfaces.md.

Run `check_terminal_sandbox` against any terminal `Sandbox` class before
enabling `RelevantStateExecutor(command_results=True)` for it:

    await check_terminal_sandbox(MySandbox, MyToolCall, task_name="some-task",
                                 workdir="/app")

`make_call(command)` must build the workload's ToolCall for one bash command.
The check creates and removes `<workdir>/fuzzytv_conformance`; `workdir` must
be a writable directory that is part of the sandbox's snapshotted state. Each
failure is an AssertionError naming the violated rule.
"""

from collections.abc import Callable

from tvclient.sandbox import Sandbox
from tvclient.tool_call import ToolCall

from fuzzytv.interfaces import CommandResult, decode_result


async def check_terminal_sandbox(
    sandbox_class: type[Sandbox],
    make_call: Callable[[str], ToolCall],
    *,
    task_name: str = "fuzzytv-conformance",
    workdir: str = "/app",
) -> None:
    scratch = f"{workdir.rstrip('/')}/fuzzytv_conformance"
    started: list[Sandbox] = []
    snapshots: list[str] = []

    async def fresh(env_id: str | None = None) -> Sandbox:
        sandbox = sandbox_class(task_name=task_name, env_id=env_id)
        await sandbox.start()
        started.append(sandbox)
        return sandbox

    async def run(sandbox: Sandbox, command: str) -> CommandResult:
        value = await sandbox.execute(make_call(command))
        result = decode_result(value)
        assert result is not None, (
            f"R1 result encoding: {command!r} returned {value[:200]!r}, "
            "not encode_result(CommandResult(...))"
        )
        return result

    try:
        live = await fresh()
        setup = await run(live, f"rm -rf {scratch} && mkdir -p {scratch}/sub && cd {scratch}")
        assert setup.exit_code == 0, f"setup failed: {setup.output!r}"
        assert setup.cwd == scratch, f"R4 cwd after cd: got {setup.cwd!r}"

        # R2: output is the command's own, byte for byte.
        await run(live, "echo one")
        second = await run(live, "echo two")
        assert second.output == "two\n", (
            f"R2 call-local output: `echo two` after `echo one` gave {second.output!r}"
        )
        assert (await run(live, "printf abc")).output == "abc", (
            "R2 call-local output: a missing trailing newline must be preserved"
        )
        assert (await run(live, "true")).output == "", "R2: `true` must print nothing"
        both = await run(live, "echo out; echo err >&2")
        assert both.output == "out\nerr\n", (
            f"R2 call-local output: stdout and stderr interleaved, got {both.output!r}"
        )
        multi = await run(live, "echo a\necho b")
        assert multi.output == "a\nb\n", f"R2 multi-line command: got {multi.output!r}"

        # R3: exit status of the command.
        assert (await run(live, "true")).exit_code == 0, "R3 exit code of `true`"
        assert (await run(live, "false")).exit_code == 1, "R3 exit code of `false`"
        assert (await run(live, "(exit 7)")).exit_code == 7, "R3 exit code of `(exit 7)`"
        missing = await run(live, "cat no_such_file")
        assert missing.exit_code != 0 and "no_such_file" in missing.output, (
            f"R3 failed command: got {missing!r}"
        )
        syntax = await run(live, "if then")
        assert syntax.exit_code != 0, "R3 a syntax error is a non-zero result"
        assert (await run(live, "echo alive")).output == "alive\n", (
            "R3 the session must survive a syntax error"
        )

        # R4: cwd is reported after every command and persists between calls.
        assert (await run(live, "true")).cwd == scratch, "R4 cwd persists across calls"
        failed_cd = await run(live, "cd no_such_dir")
        assert failed_cd.exit_code != 0 and failed_cd.cwd == scratch, (
            f"R4 a failed cd must not move the reported cwd: got {failed_cd!r}"
        )
        moved = await run(live, "cd sub")
        assert moved.cwd == f"{scratch}/sub", f"R4 relative cd: got {moved.cwd!r}"
        assert (await run(live, "pwd")).output == f"{scratch}/sub\n", (
            "R4 the reported cwd must be the shell's own"
        )

        # R5: a snapshot restores files and cwd, and is immutable.
        await run(live, "echo snapshot > f.txt")
        snapshot = (await live.fork()).get_id()
        snapshots.append(snapshot)
        await run(live, f"echo later > f.txt && echo extra > g.txt && cd {scratch}")
        for attempt in ("first", "second"):
            restored = await fresh(snapshot)
            seen = await run(restored, "cat f.txt; ls")
            assert seen.cwd == f"{scratch}/sub", (
                f"R5 restore ({attempt}): cwd is {seen.cwd!r}, not the snapshot's"
            )
            assert seen.output == "snapshot\nf.txt\n", (
                f"R5 restore ({attempt}): files differ from the snapshot: {seen.output!r}"
            )
            await run(restored, "echo scribble > f.txt")
        assert (await run(live, "cat sub/f.txt")).output == "later\n", (
            "R5 restoring a snapshot must not affect the sandbox it was taken from"
        )

        # R6: equal state and command give byte-identical values.
        first_listing = await live.execute(make_call(f"ls {scratch}"))
        second_listing = await live.execute(make_call(f"ls {scratch}"))
        assert first_listing == second_listing, "R6 repeated command must be deterministic"

        await run(live, f"cd {workdir} && rm -rf {scratch}")
    finally:
        for sandbox in started:
            await sandbox.stop()
        for snapshot in snapshots:
            await sandbox_class(task_name=task_name, env_id=snapshot).stop()
