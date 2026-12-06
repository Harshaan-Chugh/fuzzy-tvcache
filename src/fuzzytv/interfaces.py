"""Shared contract between canonicalizers (sql/, fs/) and the matcher (state/).

A canonicalizer looks at ONE tool call and says what it means: its canonical
form, which pieces of state it reads, and which it writes. It knows nothing
about rollout history. The state tracker (state/) combines these analyses with
history to decide whether a cached result can be reused.

State-key names (build them with the helpers below, never by hand):
  sql:table:<db>.<table>   rows AND schema of a table (DDL counts as a write)
  fs:file:<abs path>       contents and existence of a file (or anything else) at that path
  fs:dir:<abs path>        set of entry names in a directory
  fs:cwd                   the shell's current working directory
  sql:schema:<db>          the set of schema objects in a database and their
                           definitions (what sqlite_master shows); every DDL
                           statement writes it in addition to its table

Rules for implementers:
  - analyze() is pure: no I/O, no sandbox access, never raises on bad input.
  - When in doubt, say so: set reads_unknown / writes_unknown (or return
    unknown(reason)). Guessing produces wrong cached results; "unknown" only
    costs a cache hit.
  - The canonical form is used only for cache keys. It is never executed.

Terminal workloads additionally share (see docs/interfaces.md, "Terminal
contract"):
  - bash_call(command): the tool-call dict a terminal ToolCall.to_dict() returns.
  - CommandResult: what Sandbox.execute returns for one command, encoded as a
    string with encode_result() because upstream cache values are strings.

See docs/interfaces.md for worked examples.
"""

import json
from dataclasses import dataclass
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class CallContext:
    """What a canonicalizer may know besides the call itself."""

    cwd: str | None = None  # None = unknown; relative paths are then unanalyzable
    database: str | None = None  # SQL default database


@dataclass(frozen=True)
class CallAnalysis:
    """What one tool call means, as reported by a canonicalizer."""

    canonical: str | None  # equivalent calls -> identical string; None if not canonicalizable
    reads: frozenset[str] = frozenset()
    writes: frozenset[str] = frozenset()
    reads_unknown: bool = False  # may read state not listed in `reads` (incl. time, network)
    writes_unknown: bool = False  # may write state not listed in `writes`
    reason: str | None = None  # why the call is not fuzzy-eligible, for logs/evaluation

    @property
    def fuzzy_eligible(self) -> bool:
        """True if the call may be served by a fuzzy cache hit.

        Only fully understood, read-only calls qualify: a write must actually
        run in the rollout's sandbox, and unknown reads leave nothing to compare.
        """
        return (
            self.canonical is not None
            and not self.reads_unknown
            and not self.writes_unknown
            and not self.writes
        )


class Canonicalizer(Protocol):
    """Implemented by sql/ (Kevin) and fs/ (Etienne)."""

    def analyze(self, call: dict[str, Any], ctx: CallContext) -> CallAnalysis: ...


SQL_TOOL = "sql"
BASH_TOOL = "bash"


def sql_call(query: str) -> dict[str, Any]:
    return {"tool": SQL_TOOL, "query": query}


def bash_call(command: str) -> dict[str, Any]:
    return {"tool": BASH_TOOL, "command": command}


FAILED_PREFIX = "Failed to execute"
"""Upstream's marker for "the environment could not run this call" (timeout,
dead shell, lost container). Upstream never caches such a value. It is not a
CommandResult: a command that ran and exited non-zero is an ordinary result."""

_RESULT_VERSION = 1


@dataclass(frozen=True)
class CommandResult:
    """What one terminal command produced, and where it left the shell.

    `output` and `exit_code` are the command's own observable result. `cwd` is
    context for the *next* call; it depends on the rollout's history, so a
    fuzzy hit never takes it from the cache.
    """

    output: str  # this command's stdout and stderr only: no prompt, echo or earlier output
    exit_code: int
    cwd: str | None  # absolute logical cwd ($PWD) after the command; None = unknown


def encode_result(result: CommandResult) -> str:
    """Deterministic string form: equal results give byte-identical values."""
    return json.dumps(
        {
            "fuzzytv_result": _RESULT_VERSION,
            "output": result.output,
            "exit_code": result.exit_code,
            "cwd": result.cwd,
        },
        sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    )


def decode_result(value: str) -> CommandResult | None:
    """Inverse of encode_result; None for anything else (never raises)."""
    try:
        data = json.loads(value)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or set(data) != {
        "fuzzytv_result", "output", "exit_code", "cwd"
    }:
        return None
    output, exit_code, cwd = data["output"], data["exit_code"], data["cwd"]
    if (
        data["fuzzytv_result"] != _RESULT_VERSION
        or not isinstance(output, str)
        or type(exit_code) is not int
        or not (cwd is None or (isinstance(cwd, str) and cwd.startswith("/")))
    ):
        return None
    return CommandResult(output, exit_code, cwd)


@dataclass(frozen=True)
class ObservedWrites:
    """What one executed command actually changed, as a sandbox measured it.

    Produced by a sandbox's `execute_observed` for a command the canonicalizer
    could not analyze (docs/state-tracking.md, "Observed writes"). `states`
    maps every state component the command changed (`fs:file:` and `fs:dir:`
    keys of physical paths) to a description of its new state: equal
    descriptions mean equal state. `untracked` lists paths whose subtree the
    measurement can't vouch for: every symlink (a read through one names a
    different path than the one that changed) and every other mount point.
    """

    states: dict[str, str]
    untracked: frozenset[str] = frozenset()


CacheSource = Literal["exact", "fuzzy", "execute"]


@dataclass(frozen=True)
class CacheScope:
    """Identity of initial state and the complete analysis/output policy.

    Ordinary task IDs must still satisfy upstream initial-state isolation.
    """

    initial_state_id: str
    policy_version: str

    def __post_init__(self) -> None:
        if not self.initial_state_id or not self.policy_version:
            raise ValueError("initial-state identity and policy version are required")


@dataclass
class CacheStats:
    """Completed logical lookups; upstream execution counts include replay."""

    exact_hits: int = 0
    fuzzy_hits: int = 0
    misses: int = 0
    secondary_errors: int = 0


@dataclass(frozen=True)
class CacheDecision:
    source: CacheSource
    fuzzy_key: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class ValidationRecord:
    decision: CacheDecision
    returned_value: str
    reference_value: str

    @property
    def matched(self) -> bool:
        return self.returned_value == self.reference_value


def unknown(reason: str) -> CallAnalysis:
    """Fail-closed result: the call may read and write anything."""
    return CallAnalysis(canonical=None, reads_unknown=True, writes_unknown=True, reason=reason)


CWD = "fs:cwd"


def sql_table(database: str, table: str) -> str:
    return f"sql:table:{database}.{table}"


def sql_schema(database: str) -> str:
    return f"sql:schema:{database}"


def fs_file(path: str) -> str:
    _require_absolute(path)
    return f"fs:file:{path}"


def fs_dir(path: str) -> str:
    _require_absolute(path)
    return f"fs:dir:{path}"


def _require_absolute(path: str) -> None:
    # Relative paths would make the same name mean different files under
    # different working directories; resolve against CallContext.cwd first.
    if not path.startswith("/"):
        raise ValueError(f"state-key paths must be absolute, got {path!r}")
