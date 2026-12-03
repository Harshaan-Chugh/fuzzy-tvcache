"""Fixed-trace cache correctness on a selected real task image.

Set FUZZYTV_TASK_DIR to a supported Terminal-Bench task directory and opt in
with --run-tvcache-integration. This does not run an agent or benchmark.
"""

import json
import os
from pathlib import Path
from shlex import quote
from uuid import uuid4

import pytest
from tvclient.executor import TvcacheToolExecutor
from tvclient.sandbox import Sandbox

from fuzzytv.cache.executor import RelevantStateExecutor
from fuzzytv.cache.validation import ReferenceValidator
from fuzzytv.fs import FsCanonicalizer
from fuzzytv.interfaces import CacheDecision, CacheScope, decode_result
from fuzzytv.terminal import BashCall, check_terminal_sandbox, docker_available
from fuzzytv.terminal.docker import docker_checked, docker_sandbox_class
from fuzzytv.terminal.tbench import build_task_image, task_usable


@pytest.mark.parametrize("mode", ["exact", "relevant_state"])
async def test_selected_terminal_task_image(
    tvcache_address: tuple[str, int], mode: str,
) -> None:
    directory = os.environ.get("FUZZYTV_TASK_DIR")
    if not directory:
        pytest.skip("set FUZZYTV_TASK_DIR to a supported Terminal-Bench task directory")
    if not docker_available():
        pytest.skip("requires a running Docker daemon")
    task_dir = Path(directory)
    assert task_dir.is_dir(), task_dir
    assert task_usable(task_dir) is None, task_usable(task_dir)
    image = await build_task_image(task_dir)
    image_id = await docker_checked("image", "inspect", "-f", "{{.Id}}", image)
    base = docker_sandbox_class(image_id)
    probe = base(task_name="probe")
    await probe.start()
    try:
        workdir = probe.cwd
        assert workdir is not None
    finally:
        await probe.stop()
    nonce = uuid4().hex
    task = f"terminal-task/{mode}/{nonce}"
    await check_terminal_sandbox(base, BashCall, task_name=task, workdir=workdir)
    scratch = f"{workdir.rstrip('/')}/fuzzytv_integration_{nonce}"
    setup = (
        f"mkdir -p {quote(scratch + '/sub')} && "
        f"echo data > {quote(scratch + '/sub/data.txt')}"
    )
    cd = f"cd {quote(scratch + '/sub')}"
    fuzzy_or_execute = "fuzzy" if mode == "relevant_state" else "execute"
    traces = [
        ("A", [setup, cd, "cat data.txt"],
         ["execute", "execute", "execute"]),
        ("B", [setup, cd, "echo unrelated > notes.txt", "cat ./data.txt"],
         ["exact", "exact", "execute", fuzzy_or_execute]),
        ("C", [setup, cd, "echo changed > data.txt", "cat data.txt"],
         ["exact", "exact", "execute", "execute"]),
        ("D", [setup, cd, "cat ././data.txt",
               "mkdir extra && echo after > extra/value.txt", "cat extra/value.txt"],
         ["exact", "exact", fuzzy_or_execute, "execute", "execute"]),
        ("E", [setup, cd,
               "mkdir partial && echo kept > partial/value.txt && cat missing",
               "cat partial/value.txt"],
         ["exact", "exact", "execute", "execute"]),
        ("F", [setup, cd, "printf unknown > notes.txt", "cat data.txt"],
         ["exact", "exact", "execute", "execute"]),
    ]
    snapshots: list[str] = []

    class TaskSandbox(base):
        async def fork(self) -> Sandbox:
            snapshot = await super().fork()
            snapshots.append(snapshot.get_id())
            return snapshot

    host, port = tvcache_address
    validated = 0
    false_hits = 0
    try:
        for label, commands, expected in traces:
            reference = base(task_name=task)
            await reference.start()
            validator = ReferenceValidator(reference)
            options = dict(
                host=host, port=port, adaptive=False, fixed_threshold_seconds=1_000_000,
            )
            if mode == "relevant_state":
                executor = RelevantStateExecutor(
                    TaskSandbox, BashCall, task,
                    canonicalizer=FsCanonicalizer(),
                    scope=CacheScope(image_id, "terminal-reliability-v2"),
                    command_results=True, initial_cwd=workdir, **options,
                )
            else:
                executor = TvcacheToolExecutor(TaskSandbox, BashCall, task, **options)
            executor.snapshot_policy.should_snapshot = lambda: True
            sources: list[str] = []
            try:
                async with executor:
                    history: list[BashCall] = []
                    for command in commands:
                        history.append(BashCall(command))
                        before = executor.rollout_sandbox
                        before_history = executor.sandbox_history.copy()
                        executions = executor.total_executions
                        value = await executor.lookup_or_execute(history.copy())
                        if isinstance(executor, RelevantStateExecutor):
                            decision = executor.last_decision
                        else:
                            decision = CacheDecision(
                                "exact" if executor.total_executions == executions
                                else "execute"
                            )
                        sources.append(decision.source)
                        await validator.check(history.copy(), value, decision)
                        if decision.source == "fuzzy":
                            assert executor.rollout_sandbox is before
                            assert executor.sandbox_history == before_history
                            assert executor.total_executions == executions
                    assert sources == expected, label
                    if isinstance(executor, RelevantStateExecutor):
                        assert executor.cwd == decode_result(value).cwd
                        assert executor.tracker.fuzzy_disabled == (label in {"E", "F"})
                    print(json.dumps({
                        "task": task_dir.name, "mode": mode,
                        "trace": label, "sources": sources, "matched": True,
                    }), flush=True)
            finally:
                await reference.stop()
            validated += validator.validated_fuzzy_hits
            false_hits += validator.false_fuzzy_hits
        assert false_hits == 0
        assert validated == (2 if mode == "relevant_state" else 0)
    finally:
        # These snapshots belong only to this test's unique task namespace.
        # Delete children before their parents after every live sandbox closes.
        for snapshot in reversed(snapshots):
            await base(task_name=task, env_id=snapshot).stop()
