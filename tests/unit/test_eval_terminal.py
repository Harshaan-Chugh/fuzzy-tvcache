"""Terminal-bench traces through the eval runner, with a fake terminal sandbox.

The fake follows the terminal contract (encoded CommandResults, cwd from the
shell) over the emulated shell, so no Docker is needed. The Docker path itself
is covered by tests/integration/test_docker_sandbox.py.
"""

import copy
import itertools

import pytest
from tvclient.sandbox import Sandbox

from fuzzytv.eval import sandboxes
from fuzzytv.eval.calls import bash_call
from fuzzytv.eval.runner import Mode, RunConfig, run_mode, summarize
from fuzzytv.eval.sandboxes import (
    SandboxCounters,
    ShellState,
    counted_terminal_class,
    run_shell,
)
from fuzzytv.eval.workloads import Step, Task, Workload
from fuzzytv.interfaces import CommandResult, decode_result, encode_result

FAST = RunConfig(latency_scale=0.0)
FILES = {"/app/a.txt": "one\n", "/app/notes.txt": "notes\n", "/app/sub/b.txt": "b\n"}


def fake_terminal_factory(initial_state: dict, counters: SandboxCounters) -> type[Sandbox]:
    ids = itertools.count()
    states: dict[str, ShellState] = {}
    snapshots: set[str] = set()

    class FakeTerminal(Sandbox):
        async def start(self) -> None:
            source = self.env_id
            state = (ShellState.from_initial({"files": FILES, "cwd": "/app"})
                     if source is None else copy.deepcopy(states[source]))
            self.env_id = f"live-{next(ids)}"
            states[self.env_id] = state

        async def fork(self) -> Sandbox:
            handle = f"snap-{next(ids)}"
            states[handle] = copy.deepcopy(states[self.env_id])
            snapshots.add(handle)
            return FakeTerminal(self.task_name, handle)

        async def execute(self, tool_call) -> str:
            state = states[self.env_id]
            if tool_call.to_dict()["command"] == "cat /app/stamp":  # differs per container,
                # like the `..` mtime in `ls -la`
                return encode_result(CommandResult(f"{self.env_id}\n", 0, state.cwd))
            if tool_call.to_dict()["command"] == "ls -la":  # only the times differ
                minute = int(self.env_id.split("-")[1]) % 60
                return encode_result(CommandResult(
                    "total 8\n"
                    f"drwxr-xr-x 1 root root 4096 Dec  3 10:{minute:02d} .\n"
                    f"drwxr-xr-x 1 root root 4096 Dec  3 10:{minute:02d} ..\n"
                    "-rw-r--r-- 1 root root    4 Nov 30  2025 a.txt\n",
                    0, state.cwd))
            code, _, output = run_shell(state, tool_call.to_dict()["command"]).partition("\n")
            return encode_result(CommandResult(output, int(code[5:]), state.cwd))

        async def stop(self) -> None:
            states.pop(self.env_id, None)
            snapshots.discard(self.env_id)
            self.env_id = None

    cls = counted_terminal_class(FakeTerminal, counters)
    cls.leftover_snapshots = snapshots  # for the test
    made.append(cls)
    return cls


made: list[type] = []


def workload(rollouts: list[list[str]]) -> Workload:
    def steps(commands: list[str]) -> list[Step]:
        state = ShellState.from_initial({"files": FILES, "cwd": "/app"})
        out = []
        for command in commands:
            out.append(Step(bash_call(command), state.cwd, None, None, "agent"))
            run_shell(state, command)
        return out

    task = Task("tbench-demo", {"task": "demo", "image": "img", "workdir": "/app"},
                [steps(r) for r in rollouts])
    return Workload("tbench-test", "terminal-bench", 0, {"will_mutate_state": True}, [task])


ROLLOUTS = [
    ["cat a.txt", "cd sub", "cat b.txt"],
    ["echo x > notes.txt", "cat ./a.txt", "cd sub", "cat ../a.txt"],  # unrelated write: reuse
    ["echo two > a.txt", "cat a.txt"],  # relevant write: must execute
    ["cd /app/sub", "cat /app/sub/b.txt"],
    [],  # a rollout that answered without a command
]


@pytest.fixture(autouse=True)
def fake_docker(monkeypatch):
    made.clear()
    monkeypatch.setitem(sandboxes.SANDBOX_FACTORIES, "terminal-bench", fake_terminal_factory)


@pytest.mark.parametrize(
    "name", ["none", "exact", "canonical:real", "relevant_state:real",
             "relevant_state:real-loose"],
)
async def test_terminal_modes_replay_and_validate(name: str) -> None:
    w = workload(ROLLOUTS)
    result = await run_mode(w, Mode.parse(name), FAST)
    s = summarize(result, w, FAST)
    assert s["calls"] == w.total_calls == s["validated_calls"]
    assert s["false_exact_hits"] == s["mismatched_executions"] == 0
    assert s["leaked_sandboxes"] == 0
    assert all(not cls.leftover_snapshots for cls in made)
    if name == "relevant_state:real":
        assert s["fuzzy_hits"] >= 2 and s["false_fuzzy_hits"] == 0
    if name == "relevant_state:real-loose":
        assert s["false_fuzzy_hits"] >= 1  # reuses `cat a.txt` after `echo two > a.txt`


async def test_fuzzy_hit_keeps_the_rollouts_own_cwd() -> None:
    w = workload([["cd sub", "cat b.txt"], ["echo x > notes.txt", "cd sub", "cat ./b.txt"]])
    config = RunConfig(latency_scale=0.0, keep_values=True)
    result = await run_mode(w, Mode.parse("relevant_state:real"), config)
    last = result.records[-1]
    assert last.source == "fuzzy" and last.matched
    assert decode_result(last.returned) == CommandResult("b\n", 0, "/app/sub")


async def test_hints_need_oracle_analyses() -> None:
    with pytest.raises(ValueError, match="no oracle"):
        await run_mode(workload(ROLLOUTS), Mode.parse("exact"),
                       RunConfig(latency_scale=0.0, read_only_hints=True))


async def test_snapshots_are_removed_after_each_task() -> None:
    w = workload(ROLLOUTS)
    config = RunConfig(latency_scale=0.0, snapshot="always")
    result = await run_mode(w, Mode.parse("relevant_state:real"), config)
    s = summarize(result, w, config)
    assert s["sandbox_forks"] > 0 and s["false_fuzzy_hits"] == 0
    assert not result.counters.cleanup
    assert all(not cls.leftover_snapshots for cls in made)


async def test_replay_divergence_turns_fuzzy_off_for_that_rollout_only() -> None:
    # Rollout 2 gets an exact hit on a read whose output, then must replay it in a new
    # differs per container, then replays it in a new one to run the write.
    w = workload([
        ["cat /app/stamp", "cat a.txt"],
        ["cat /app/stamp", "echo x > notes.txt", "cat a.txt"],
        ["echo y > notes.txt", "cat a.txt"],
    ])
    result = await run_mode(w, Mode.parse("relevant_state:real"), FAST)
    s = summarize(result, w, FAST)
    assert s["calls"] == w.total_calls == s["validated_calls"]
    assert s["false_fuzzy_hits"] == 0
    sources = [r.source for r in result.records]
    # the only wrong hit is the exact hit on the stamp read itself (noise, as in exact mode)
    wrong = [(r.rollout, r.step) for r in result.records
             if r.source == "exact" and not r.matched]
    assert wrong == [(1, 0)] and s["false_exact_hits"] == 1
    # rollout 2's `cat a.txt` would be a fuzzy hit without the divergence
    assert sources[4] == "execute"
    assert any("diverged" in reason for reason in result.reasons)
    # an unaffected rollout still reuses
    assert sources[6] == "fuzzy"
    assert s["leaked_sandboxes"] == 0


async def test_ls_long_timestamps_do_not_count_as_replay_divergence() -> None:
    w = workload([
        ["ls -la", "cat a.txt"],
        ["ls -la", "echo x > notes.txt", "cat a.txt"],  # replays `ls -la` in a new container
    ])
    result = await run_mode(w, Mode.parse("relevant_state:real"), FAST)
    s = summarize(result, w, FAST)
    assert [r.source for r in result.records] == [
        "execute", "execute", "exact", "execute", "fuzzy"
    ]
    assert s["false_fuzzy_hits"] == 0
    assert not any("diverged" in reason for reason in result.reasons)
