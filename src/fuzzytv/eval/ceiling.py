"""Offline reuse ceiling for a terminal trace (no Docker, no server).

    python -m fuzzytv.eval.ceiling trace.json

Simulates, per task and in rollout order, what each cache could reuse:

- exact: TVCache with every call mutating, i.e. the whole command history
  plus the current command was seen before in the task;
- relevant_state: on an exact miss, the fs canonicalizer's fuzzy key (same
  StateTracker rules as RelevantStateExecutor) was seen before in the task;
- unsafe bound: the same, but pretending unknown writes do not disable fuzzy
  lookup. This is NOT a correct cache; it bounds what parser coverage of reads
  alone could add while writes stay unsupported;
- repeated command: the same command text in the same cwd ran before in the
  task, in any state. No correct cache can exceed this.

The container replay (`python -m fuzzytv.eval run`) is the measured result;
this explains it. Hit counts can differ slightly from a replay because the
replay also requires exit status 0 and a known cwd for fuzzy reuse.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from fuzzytv.fs import FsCanonicalizer
from fuzzytv.interfaces import CallContext
from fuzzytv.state.tracker import StateTracker


def _name(command: str) -> str:
    words = command.strip().split()
    return words[0] if words else "<empty>"


def ceiling(trace: dict[str, Any]) -> dict[str, Any]:
    fs = FsCanonicalizer()
    calls = exact = fuzzy = unsafe = repeated = rollouts = blocked = blocked_first = 0
    first_blocker: Counter = Counter()
    for task in trace["tasks"]:
        prefixes: set[tuple[str, ...]] = set()
        keys: set[str] = set()
        unsafe_keys: set[str] = set()
        seen: set[tuple[str, str | None]] = set()
        for rollout in task["rollouts"]:
            rollouts += 1
            tracker = StateTracker(task["task_id"])
            ideal = StateTracker(task["task_id"])
            history: list[str] = []
            first: int | None = None
            for index, step in enumerate(rollout):
                command, cwd = step["call"]["command"], step["cwd"]
                calls += 1
                history.append(command)
                path = tuple(history)
                analysis = fs.analyze({"command": command}, CallContext(cwd=cwd))
                key = tracker.fuzzy_key(analysis)
                unsafe_key = ideal.fuzzy_key(analysis)
                if path in prefixes:
                    exact += 1
                else:
                    fuzzy += key is not None and key in keys
                    unsafe += unsafe_key is not None and unsafe_key in unsafe_keys
                    repeated += (command, cwd) in seen
                prefixes.add(path)
                seen.add((command, cwd))
                if key is not None:
                    keys.add(key)
                if unsafe_key is not None:
                    unsafe_keys.add(unsafe_key)
                if analysis.writes_unknown and first is None:
                    first = index
                    first_blocker[_name(command)] += 1
                tracker.observe(analysis)
                if not analysis.writes_unknown:
                    ideal.observe(analysis)
            if first is not None:
                blocked += 1
                blocked_first += first == 0

    def share(n: int) -> float:
        return round(100 * n / calls, 1) if calls else 0.0

    return {
        "rollouts": rollouts,
        "calls": calls,
        "exact_hits": exact,
        "fuzzy_hits": fuzzy,
        "unsafe_fuzzy_bound": unsafe,
        "repeated_non_exact": repeated,
        "exact_pct": share(exact),
        "relevant_state_pct": share(exact + fuzzy),
        "unsafe_bound_pct": share(exact + unsafe),
        "repeated_pct": share(exact + repeated),
        "rollouts_with_unknown_write": blocked,
        "rollouts_unknown_write_first": blocked_first,
        "first_blockers": first_blocker.most_common(10),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(ceiling(json.loads(args.trace.read_text())), indent=2))


if __name__ == "__main__":
    main()
