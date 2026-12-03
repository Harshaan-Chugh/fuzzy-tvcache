"""Terminal mode against a real server; opt in with --run-tvcache-integration."""

import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import uuid4

import pytest
from tvclient.sandbox import Sandbox

from fuzzytv.cache.executor import RelevantStateExecutor
from fuzzytv.cache.validation import ReferenceValidator
from fuzzytv.fs import FsCanonicalizer
from fuzzytv.interfaces import CacheScope, CommandResult, decode_result
from fuzzytv.terminal import (
    BashCall,
    bash_sandbox_class,
    bwrap_available,
    docker_available,
    docker_sandbox_class,
)

INITIAL_FILES = {"/app/notes.txt": "notes\n", "/app/sub/data.txt": "data\n"}
DOCKERFILE = """FROM debian:bookworm-slim
RUN mkdir -p /app/sub && echo notes > /app/notes.txt && echo data > /app/sub/data.txt
WORKDIR /app
"""


@pytest.fixture(params=["bash", "docker"])
async def terminal_sandbox_class(
    request: pytest.FixtureRequest, tmp_path: Path,
) -> AsyncIterator[type[Sandbox]]:
    if request.param == "bash":
        if not bwrap_available():
            pytest.skip("requires bubblewrap and user namespaces")
        base = bash_sandbox_class(tmp_path, INITIAL_FILES)
    else:
        if not docker_available():
            pytest.skip("requires a running Docker daemon")
        subprocess.run(
            ["docker", "build", "-q", "-t", "fuzzytv-terminal-integration", "-"],
            input=DOCKERFILE.encode(), check=True, capture_output=True,
        )
        base = docker_sandbox_class("fuzzytv-terminal-integration")
    snapshots: list[str] = []

    class OwnedSandbox(base):
        async def fork(self) -> Sandbox:
            snapshot = await super().fork()
            snapshots.append(snapshot.get_id())
            return snapshot

    try:
        yield OwnedSandbox
    finally:
        # All rollout executors have closed before fixture teardown. Remove
        # test-owned snapshot children before parents; keep the reusable image.
        for snapshot in reversed(snapshots):
            await base(task_name="terminal-integration", env_id=snapshot).stop()

ROLLOUTS = {
    # label: (commands, expected source of each call)
    "A": (["cd sub", "echo one > a.txt", "cat a.txt"],
          ["execute", "execute", "execute"]),
    # Unrelated write, respelled read: reuse without touching the sandbox.
    "B": (["cd sub", "echo one > a.txt", "echo x > /app/notes.txt", "cat ./a.txt"],
          ["exact", "exact", "execute", "fuzzy"]),
    # Relevant write: must execute.
    "C": (["cd sub", "echo two > a.txt", "cat a.txt"],
          ["exact", "execute", "execute"]),
    # Hits, then a miss that resumes from a snapshot and keeps the cwd.
    "D": (["cd sub", "echo one > a.txt", "cat /app/sub/a.txt", "echo y > b.txt", "ls"],
          ["exact", "exact", "fuzzy", "execute", "execute"]),
    # A failed write disables fuzzy reuse; exact hits continue.
    "E": (["cd sub", "echo z > missing/f.txt", "cat data.txt"],
          ["exact", "execute", "execute"]),
    "F": (["mkdir out && echo hi > out/data.txt",
           "cat out/data.txt && cat sub/data.txt"],
          ["execute", "execute"]),
    "G": (["mkdir out && echo hi > out/data.txt", "echo unrelated > notes.txt",
           "cat ./out/data.txt&&cat ./sub/data.txt"],
          ["exact", "execute", "fuzzy"]),
    "H": (["mkdir out && echo hi > out/data.txt", "echo changed > out/data.txt",
           "cat out/data.txt && cat sub/data.txt"],
          ["exact", "execute", "execute"]),
    "I": (["mkdir partial && echo kept > partial/data.txt && cat missing",
           "cat partial/data.txt"],
          ["execute", "execute"]),
    "J": (["printf unknown > notes.txt", "cat sub/data.txt"],
          ["execute", "execute"]),
    "K": (["cat missing && cat sub/data.txt", "cat sub/data.txt"],
          ["execute", "execute"]),
}

DISABLED = {"E", "I", "J"}


async def test_real_server_terminal_rollouts(
    terminal_sandbox_class, tvcache_address: tuple[str, int],
) -> None:
    host, port = tvcache_address
    task = f"terminal-integration-{uuid4().hex}"
    sandbox_class = terminal_sandbox_class
    validated_fuzzy_hits = 0
    for label, (commands, expected) in ROLLOUTS.items():
        reference = sandbox_class(task)
        await reference.start()
        validator = ReferenceValidator(reference)
        sources = []
        try:
            executor = RelevantStateExecutor(
                sandbox_class, BashCall, task,
                canonicalizer=FsCanonicalizer(),
                scope=CacheScope("terminal-integration-v1", "fs-terminal-v1"),
                command_results=True, initial_cwd="/app",
                host=host, port=port,
                adaptive=False, fixed_threshold_seconds=1_000_000,
            )
            executor.snapshot_policy.should_snapshot = lambda: True
            async with executor:
                history: list[BashCall] = []
                for command in commands:
                    history.append(BashCall(command))
                    value = await executor.lookup_or_execute(list(history))
                    await validator.check(list(history), value, executor.last_decision)
                    sources.append(executor.last_decision.source)
                assert executor.tracker.fuzzy_disabled == (label in DISABLED)
                assert executor.cwd == decode_result(value).cwd
                if label in DISABLED:
                    assert executor.last_decision.fuzzy_key is None
            print(f"terminal rollout {label}: {sources}; independently validated")
        finally:
            await reference.stop()
        assert sources == expected, label
        assert validator.false_fuzzy_hits == 0
        validated_fuzzy_hits += validator.validated_fuzzy_hits
        if label == "D":
            assert decode_result(value) == CommandResult(
                "a.txt\nb.txt\ndata.txt\n", 0, "/app/sub"
            )
    assert validated_fuzzy_hits == 3
