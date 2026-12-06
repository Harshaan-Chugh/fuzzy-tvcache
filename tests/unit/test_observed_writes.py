"""Observed writes: manifests, tracker versions, and the eval mode end to end.

The fake terminal emulates the shell and builds manifests from its state, so
no Docker is needed. tests/integration/test_docker_sandbox.py covers the real
probe.
"""

import copy
import hashlib
import itertools
import posixpath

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
from fuzzytv.interfaces import (
    CallAnalysis,
    CommandResult,
    ObservedWrites,
    encode_result,
    fs_dir,
    fs_file,
)
from fuzzytv.state.tracker import StateTracker
from fuzzytv.terminal.observe import (
    FIELDS,
    Entry,
    changed_paths,
    files_to_hash,
    observed_writes,
    parse_manifest,
    parse_mount_points,
    parse_sha256sum,
    refusal,
)


def entry(kind: str = "f", ctime: str = "1", size: str = "3", target: str = "") -> Entry:
    return Entry(kind, "644", "0", "0", size, "7", ctime, ctime, target)


def raw(manifest: dict[str, Entry]) -> str:
    return "".join(
        "\0".join([e.kind, path, *e[1:]]) + "\0" for path, e in manifest.items()
    )


BASE = {"/": entry("d"), "/app": entry("d"), "/app/a.txt": entry(), "/app/b.txt": entry()}


# ------------------------------------------------------------------ manifests


def test_manifest_round_trip_and_rejects_partial_records() -> None:
    text = raw(BASE)
    assert parse_manifest(text) == BASE
    assert len(text.split("\0")) - 1 == len(BASE) * (FIELDS + 1)
    with pytest.raises(ValueError):
        parse_manifest(text[:-1])
    with pytest.raises(ValueError):
        parse_manifest(raw({"/app": entry("d")}))  # no root entry


def test_changes_are_entries_that_differ_or_exist_on_one_side() -> None:
    after = {**BASE, "/app/a.txt": entry(ctime="2"), "/app/c.txt": entry()}
    del after["/app/b.txt"]
    assert changed_paths(BASE, after) == {"/app/a.txt", "/app/b.txt", "/app/c.txt"}


@pytest.mark.parametrize("path, kind, reason", [
    ("/app/link", "l", "symlink"),
    ("/usr/local/bin/cat", "f", "command binary"),
    ("/usr/lib/x86_64-linux-gnu/libc.so.6", "f", "shared library"),
    ("/etc/ld.so.cache", "f", "loader"),
])
def test_untrackable_changes_are_refused(path: str, kind: str, reason: str) -> None:
    after = {**BASE, path: entry(kind, target="/x" if kind == "l" else "")}
    problem = refusal(changed_paths(BASE, after), BASE, after)
    assert problem is not None and reason in problem


def test_python_extension_modules_are_not_loader_inputs() -> None:
    path = "/usr/local/lib/python3.11/site-packages/numpy/core/_umath.cpython-311.so"
    after = {**BASE, path: entry()}
    assert refusal(changed_paths(BASE, after), BASE, after) is None


def test_states_describe_contents_listings_and_deletions() -> None:
    after = {**BASE, "/app": entry("d", ctime="2"), "/app/c.txt": entry(),
             "/app/a.txt": entry(ctime="2")}
    del after["/app/b.txt"]
    changed = changed_paths(BASE, after)
    writes = observed_writes(changed, after, {"/app/a.txt": "ab" * 32}, frozenset())
    assert writes.states[fs_file("/app/b.txt")] == "absent"
    assert writes.states[fs_file("/app/a.txt")].endswith("ab" * 32)
    assert writes.states[fs_file("/app/c.txt")].split(":")[-2] == "unhashed"
    listing = hashlib.sha256("a.txt\0c.txt".encode()).hexdigest()
    assert writes.states[fs_dir("/app")] == "entries:" + listing
    # Unhashed files never share a state, even with themselves.
    again = observed_writes(changed, after, {}, frozenset())
    assert again.states[fs_file("/app/c.txt")] != writes.states[fs_file("/app/c.txt")]


def test_symlinks_and_mounts_are_untracked() -> None:
    after = {**BASE, "/lib": entry("l", target="usr/lib")}
    mounts = parse_mount_points(
        "1 0 8:1 / / rw - overlay overlay rw\n"
        "2 1 0:5 / /dev/shm rw - tmpfs shm rw\n"
        "3 1 8:1 / /etc/my\\040hosts rw - ext4 /dev/sda rw\n\n"
    )
    assert mounts == {"/dev/shm", "/etc/my hosts"}
    writes = observed_writes(set(), after, {}, mounts)
    assert writes.untracked == {"/lib", "/dev/shm", "/etc/my hosts"}


def test_hash_budget_and_sha256sum_output() -> None:
    after = {**BASE, "/big": entry(size=str(2 << 20)), "/app/d": entry("d")}
    assert files_to_hash({"/big", "/app/d", "/app/a.txt"}, after) == ["/app/a.txt"]
    digest = "0f" * 32
    assert parse_sha256sum(f"{digest}  /app/a b\0") == {"/app/a b": digest}
    with pytest.raises(ValueError):
        parse_sha256sum("nonsense\0")


# ------------------------------------------------------------------ tracker


READ_A = CallAnalysis("cat /app/a.txt", reads=frozenset({fs_file("/app/a.txt")}))
READ_B = CallAnalysis("cat /app/b.txt", reads=frozenset({fs_file("/app/b.txt")}))


def test_measured_writes_change_only_the_measured_components() -> None:
    plain, measured = StateTracker("t"), StateTracker("t")
    measured.observe_writes(ObservedWrites({fs_file("/app/b.txt"): "absent"}))
    assert not measured.fuzzy_disabled
    assert measured.fuzzy_key(READ_A) == plain.fuzzy_key(READ_A)
    assert measured.fuzzy_key(READ_B) != plain.fuzzy_key(READ_B)


def test_equal_measured_states_share_keys_across_rollouts() -> None:
    first, second = StateTracker("t"), StateTracker("t")
    first.observe_writes(ObservedWrites({fs_file("/app/a.txt"): "file:644:0:0:aa"}))
    second.observe_writes(ObservedWrites({fs_file("/app/a.txt"): "file:644:0:0:aa"}))
    assert first.fuzzy_key(READ_A) == second.fuzzy_key(READ_A) is not None
    second.observe_writes(ObservedWrites({fs_file("/app/a.txt"): "file:644:0:0:bb"}))
    assert first.fuzzy_key(READ_A) != second.fuzzy_key(READ_A)


def test_reads_through_untracked_paths_are_not_reused() -> None:
    tracker = StateTracker("t")
    tracker.observe_writes(ObservedWrites({}, frozenset({"/app"})))
    assert tracker.fuzzy_key(READ_A) is None
    other = CallAnalysis("cat /srv/x", reads=frozenset({fs_file("/srv/x")}))
    assert tracker.fuzzy_key(other) is not None


# ------------------------------------------------------------------ eval mode


FAST = RunConfig(latency_scale=0.0)
FILES = {"/app/a.txt": "one\n", "/app/notes.txt": "notes\n", "/app/sub/b.txt": "b\n"}


def _manifest(state: ShellState) -> dict[str, Entry]:
    """Entries whose ctime stands in for the kernel's: it changes with content."""
    names: dict[str, list[str]] = {}
    for path in [*state.files, *state.dirs]:
        if path != "/":
            names.setdefault(posixpath.dirname(path), []).append(path)
    manifest = {}
    for path in state.dirs:
        stamp = hashlib.sha256("\0".join(sorted(names.get(path, []))).encode()).hexdigest()
        manifest[path] = Entry("d", "755", "0", "0", "4096", "1", stamp, stamp, "")
    for path, text in state.files.items():
        stamp = hashlib.sha256(text.encode()).hexdigest()
        manifest[path] = Entry("f", "644", "0", "0", str(len(text)), "1", stamp, stamp, "")
    return manifest


def measuring_terminal_factory(initial_state: dict, counters: SandboxCounters) -> type[Sandbox]:
    ids = itertools.count()
    states: dict[str, ShellState] = {}

    class MeasuringTerminal(Sandbox):
        async def start(self) -> None:
            state = (ShellState.from_initial({"files": FILES, "cwd": "/app"})
                     if self.env_id is None else copy.deepcopy(states[self.env_id]))
            self.env_id = f"live-{next(ids)}"
            states[self.env_id] = state

        async def fork(self) -> Sandbox:
            handle = f"snap-{next(ids)}"
            states[handle] = copy.deepcopy(states[self.env_id])
            return MeasuringTerminal(self.task_name, handle)

        async def execute(self, tool_call) -> str:
            state = states[self.env_id]
            code, _, output = run_shell(state, tool_call.to_dict()["command"]).partition("\n")
            return encode_result(CommandResult(output, int(code[5:]), state.cwd))

        async def execute_observed(self, tool_call):
            before = _manifest(states[self.env_id])
            value = await self.execute(tool_call)
            state = states[self.env_id]
            after = _manifest(state)
            changed = changed_paths(before, after)
            digests = {
                path: hashlib.sha256(state.files[path].encode()).hexdigest()
                for path in files_to_hash(changed, after)
            }
            return value, observed_writes(changed, after, digests, frozenset())

        async def stop(self) -> None:
            states.pop(self.env_id, None)
            self.env_id = None

    return counted_terminal_class(MeasuringTerminal, counters)


def workload(rollouts: list[list[str]]) -> Workload:
    def steps(commands: list[str]) -> list[Step]:
        state = ShellState.from_initial({"files": FILES, "cwd": "/app"})
        out = []
        for command in commands:
            out.append(Step(bash_call(command), state.cwd, None, None, "agent"))
            run_shell(state, command)
        return out

    task = Task("tbench-observed", {"task": "demo", "image": "img", "workdir": "/app"},
                [steps(r) for r in rollouts])
    return Workload("tbench-observed", "terminal-bench", 0, {"will_mutate_state": True}, [task])


@pytest.fixture(autouse=True)
def measuring_docker(monkeypatch):
    monkeypatch.setitem(sandboxes.SANDBOX_FACTORIES, "terminal-bench",
                        measuring_terminal_factory)


ROLLOUTS = [
    ["cat a.txt", "cat sub/b.txt"],
    ["rm notes.txt", "cat a.txt"],         # unrelated measured write: hit
    ["rm a.txt", "cat a.txt"],             # relevant measured write: must execute
    ["touch x", "rm notes.txt", "ls"],     # same listing reached two ways ...
    ["touch y", "rm y", "touch x", "rm notes.txt", "ls"],  # ... so this `ls` is a hit
    ["rm notes.txt", "cat sub/b.txt"],     # `rm` is an exact hit: not measured here
]


def sources(result, rollout: int) -> list[str]:
    return [r.source for r in result.records if r.rollout == rollout]


async def test_measured_writes_keep_unrelated_reads_reusable() -> None:
    w = workload(ROLLOUTS)
    observed = await run_mode(w, Mode.parse("relevant_state:real-observed"), FAST)
    plain = await run_mode(w, Mode.parse("relevant_state:real"), FAST)
    s, p = summarize(observed, w, FAST), summarize(plain, w, FAST)
    assert s["validated_calls"] == s["calls"] == w.total_calls
    assert s["false_fuzzy_hits"] == s["false_exact_hits"] == 0
    assert sources(observed, 1) == ["execute", "fuzzy"]
    assert sources(observed, 2) == ["execute", "execute"]
    assert sources(observed, 4) == ["execute"] * 4 + ["fuzzy"]
    assert sources(observed, 5) == ["exact", "execute"]
    assert sources(plain, 1) == ["execute", "execute"]
    assert s["fuzzy_hits"] == 2 and p["fuzzy_hits"] == 0


async def test_sandbox_without_measurement_falls_back_to_disabling(monkeypatch) -> None:
    def plain_factory(initial_state: dict, counters: SandboxCounters) -> type[Sandbox]:
        cls = measuring_terminal_factory(initial_state, counters)
        cls.execute_observed = None  # getattr finds no measurement method
        return cls

    monkeypatch.setitem(sandboxes.SANDBOX_FACTORIES, "terminal-bench", plain_factory)
    w = workload(ROLLOUTS[:2])
    result = await run_mode(w, Mode.parse("relevant_state:real-observed"), FAST)
    assert sources(result, 1) == ["execute", "execute"]
