"""Terminal mode end to end: real bash, the real fs canonicalizer, no server.

Every returned value, cached or not, is compared with an independent sandbox
that runs the same rollout without a cache.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fuzzytv.cache.executor import RelevantStateExecutor
from fuzzytv.cache.validation import ReferenceValidator
from fuzzytv.fs import FsCanonicalizer
from fuzzytv.interfaces import (
    CWD,
    FAILED_PREFIX,
    CacheScope,
    CallAnalysis,
    CallContext,
    CommandResult,
    decode_result,
    fs_file,
)
from fuzzytv.terminal import BashCall, bash_sandbox_class, bwrap_available

pytestmark = pytest.mark.skipif(
    not bwrap_available(), reason="requires bubblewrap and user namespaces"
)

FILES = {
    "/app/config.json": "initial\n",
    "/app/notes.txt": "notes\n",
    "/app/sub/data.txt": "data\n",
}
CONFIG = fs_file("/app/config.json")


@pytest.fixture
def terminal(tmp_path: Path, memory_cache: SimpleNamespace) -> SimpleNamespace:
    sandbox_class = bash_sandbox_class(tmp_path, FILES)

    def make_executor(
        *, snapshot: bool = False, sandbox: type = sandbox_class, **options: Any
    ) -> RelevantStateExecutor:
        options.setdefault("canonicalizer", FsCanonicalizer())
        options.setdefault("initial_cwd", "/app")
        executor = RelevantStateExecutor(
            sandbox, BashCall, "task",
            scope=CacheScope("terminal-fixture-v1", "fs-terminal-v1"),
            command_results=True,
            adaptive=False, fixed_threshold_seconds=1_000_000, **options,
        )
        if snapshot:
            executor.snapshot_policy.should_snapshot = lambda: True
        return executor

    async def rollout(
        commands: list[str], *, read_only: tuple[str, ...] = (), **options: Any
    ) -> SimpleNamespace:
        """Run one validated rollout; returns per-call sources, results, reasons."""
        reference = sandbox_class("task")
        await reference.start()
        validator = ReferenceValidator(reference)
        sources, results, reasons, keys = [], [], [], []
        try:
            async with make_executor(**options) as executor:
                history: list[BashCall] = []
                for command in commands:
                    history.append(BashCall(command, mutating=command not in read_only))
                    value = await executor.lookup_or_execute(list(history))
                    await validator.check(list(history), value, executor.last_decision)
                    sources.append(executor.last_decision.source)
                    reasons.append(executor.last_decision.reason)
                    keys.append(executor.last_decision.fuzzy_key)
                    results.append(decode_result(value))
        finally:
            await reference.stop()
        assert validator.false_fuzzy_hits == 0
        return SimpleNamespace(
            sources=sources, results=results, reasons=reasons, keys=keys,
            executor=executor,
        )

    return SimpleNamespace(
        rollout=rollout, make_executor=make_executor, sandbox=sandbox_class,
        cache=memory_cache, base=tmp_path,
    )


async def test_reuse_after_unrelated_write_and_rejection_after_relevant_one(
    terminal: SimpleNamespace,
) -> None:
    first = await terminal.rollout(["echo hello > config.json", "cat config.json"])
    assert first.sources == ["execute", "execute"]
    second = await terminal.rollout(
        ["echo hello > config.json", "echo x > notes.txt", "cat ./config.json"]
    )
    assert second.sources == ["exact", "execute", "fuzzy"]
    assert second.results[-1] == CommandResult("hello\n", 0, "/app")
    assert second.keys[-1] == first.keys[-1]
    third = await terminal.rollout(["echo world > config.json", "cat config.json"])
    assert third.sources == ["execute", "execute"]
    assert third.keys[-1] != first.keys[-1]
    assert all(count == 0 for count in terminal.cache.leases.values())
    assert not list(terminal.base.iterdir())


async def test_logical_cwd_follows_cached_results_without_execution(
    terminal: SimpleNamespace,
) -> None:
    await terminal.rollout(["cd sub", "cat data.txt"])
    second = await terminal.rollout(["cd sub", "cat ./data.txt"])
    # `cd sub` was an exact hit and the read a fuzzy hit: nothing ran, yet the
    # relative path was resolved against the right directory.
    assert second.sources == ["exact", "fuzzy"]
    assert second.executor.total_executions == 0
    assert second.executor.cwd == "/app/sub"
    assert second.results[-1] == CommandResult("data\n", 0, "/app/sub")


async def test_fuzzy_hit_reports_the_requesting_rollouts_cwd(
    terminal: SimpleNamespace,
) -> None:
    first = await terminal.rollout(["cat /app/config.json"])
    assert first.results[-1].cwd == "/app"
    second = await terminal.rollout(["cd sub", "cat ../config.json"])
    assert second.sources[-1] == "fuzzy"
    assert second.results[-1] == CommandResult("initial\n", 0, "/app/sub")


async def test_failed_read_is_never_shared(terminal: SimpleNamespace) -> None:
    first = await terminal.rollout(["cat missing.txt"])
    assert first.results[-1].exit_code != 0
    assert first.reasons[-1] == "non-zero exit is not reusable"
    assert not first.executor.tracker.fuzzy_disabled
    # Same canonical form and key, but bash spells the path as typed.
    second = await terminal.rollout(["cat ./missing.txt"])
    assert second.keys == first.keys
    assert second.sources == ["execute"]
    assert second.results[-1].output != first.results[-1].output


async def test_failed_cd_changes_nothing(terminal: SimpleNamespace) -> None:
    first = await terminal.rollout(["cd no_such_dir", "cat config.json"])
    assert first.results[0].exit_code != 0
    assert first.executor.cwd == "/app"
    assert not first.executor.tracker.fuzzy_disabled
    assert CWD not in first.executor.tracker.versions
    second = await terminal.rollout(["echo x > notes.txt", "cat config.json"])
    assert second.sources[-1] == "fuzzy"


async def test_failed_write_disables_fuzzy_reuse(terminal: SimpleNamespace) -> None:
    await terminal.rollout(["cat config.json"])
    run = await terminal.rollout(["echo x > no_such_dir/f.txt", "cat ./config.json"])
    assert run.results[0].exit_code != 0
    assert run.executor.tracker.fuzzy_disabled
    assert "known write exited non-zero" in run.reasons[-1]
    assert run.sources[-1] == "execute" and run.keys[-1] is None


async def test_hits_then_miss_replays_and_restores_cwd(terminal: SimpleNamespace) -> None:
    await terminal.rollout(["cd sub", "echo one > a.txt", "cat a.txt"], snapshot=True)
    run = await terminal.rollout(
        ["cd sub", "echo one > a.txt", "cat ./a.txt", "echo two > b.txt", "cat b.txt", "ls"],
        snapshot=True,
    )
    assert run.sources == ["exact", "exact", "fuzzy", "execute", "execute", "execute"]
    # Resumed from the snapshot after `echo one`: the skipped read is replayed,
    # then three new calls run, all in the restored /app/sub.
    assert run.executor.total_executions == 4
    assert run.results[-1] == CommandResult("a.txt\nb.txt\ndata.txt\n", 0, "/app/sub")


async def test_read_only_hint_avoids_replaying_a_fuzzy_hit(
    terminal: SimpleNamespace,
) -> None:
    reads = ("cat config.json", "cat ./config.json")
    await terminal.rollout(["cat config.json"], read_only=reads)
    run = await terminal.rollout(
        ["echo x > notes.txt", "cat ./config.json", "echo y > notes.txt"],
        read_only=reads,
    )
    assert run.sources == ["execute", "fuzzy", "execute"]
    assert run.executor.total_executions == 2


async def test_timeout_disables_fuzzy_and_forgets_cwd(terminal: SimpleNamespace) -> None:
    slow = bash_sandbox_class(terminal.base, FILES, timeout_seconds=0.5)
    async with terminal.make_executor(sandbox=slow) as executor:
        calls = [BashCall("sleep 30")]
        assert (await executor.lookup_or_execute(calls)).startswith(FAILED_PREFIX)
        assert executor.tracker.fuzzy_disabled and executor.cwd is None
        calls.append(BashCall("cat /app/config.json"))
        value = await executor.lookup_or_execute(list(calls))
        assert decode_result(value) == CommandResult("initial\n", 0, "/app")
        assert executor.last_decision.fuzzy_key is None
        assert executor.cwd == "/app"


async def test_unknown_initial_cwd_blocks_fuzzy_lookup_until_observed(
    terminal: SimpleNamespace,
) -> None:
    await terminal.rollout(["cat /app/config.json"])
    run = await terminal.rollout(
        ["cat /app/notes.txt", "cat /app/./config.json"], initial_cwd=None
    )
    assert run.keys[0] is None and run.reasons[0] == "logical cwd unknown"
    assert run.sources == ["execute", "fuzzy"]


async def test_unanalyzed_cwd_move_is_detected(terminal: SimpleNamespace) -> None:
    class WrongCanonicalizer:
        def analyze(self, call: dict[str, Any], ctx: CallContext) -> CallAnalysis:
            return CallAnalysis(call["command"], reads=frozenset({CONFIG}))

    run = await terminal.rollout(["cd sub"], canonicalizer=WrongCanonicalizer())
    assert run.executor.tracker.fuzzy_disabled
    assert "cwd changed by a call not analyzed as writing it" in run.reasons[0]
    assert run.executor.cwd == "/app/sub"


async def test_plain_string_results_violate_the_contract(
    terminal: SimpleNamespace,
) -> None:
    class PlainSandbox(terminal.sandbox):
        async def execute(self, tool_call: BashCall) -> str:
            return decode_result(await super().execute(tool_call)).output

    async with terminal.make_executor(sandbox=PlainSandbox) as executor:
        assert await executor.lookup_or_execute([BashCall("cat config.json")]) == "initial\n"
        assert executor.tracker.fuzzy_disabled
        assert "not an encoded CommandResult" in executor.last_decision.reason


async def test_uninterpretable_index_entry_is_a_miss(terminal: SimpleNamespace) -> None:
    first = await terminal.rollout(["cat config.json"])
    async with terminal.make_executor() as writer:
        # First-writer-wins in the real server; the memory store overwrites.
        await writer.index.put(first.keys[0], "legacy plain value", None)
    run = await terminal.rollout(["echo x > notes.txt", "cat ./config.json"])
    assert run.sources == ["execute", "execute"]
