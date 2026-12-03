# Shared interfaces (v0)

Code: `src/fuzzytv/interfaces.py`. Tests: `tests/unit/test_interfaces.py`.

The split of responsibility:
**Kevin (`sql/`) and Etienne (`fs/`) determine what a call means and which state it reads and
writes. Harshaan (`state/`) decides whether a cached result is reusable.** A canonicalizer sees one
call and no history; the state tracker sees the history and builds cache keys.

## The contract

```python
class Canonicalizer(Protocol):
    def analyze(self, call: dict[str, Any], ctx: CallContext) -> CallAnalysis: ...
```

| Field of `CallAnalysis` | Meaning |
|---|---|
| `canonical` | Normalized call string. Equivalent calls give identical strings. `None` if it can't be canonicalized. Used only for cache keys, never executed. |
| `reads` | State-key names the output depends on. |
| `writes` | State-key names the call may change. |
| `reads_unknown` | The call may read things not listed (unsupported command, time, network). |
| `writes_unknown` | The call may write things not listed. The state tracker treats all state as unreliable afterwards. |
| `reason` | Why the call is not fuzzy-eligible, e.g. `"unsupported command: python"`. For logs and evaluation. |
| `fuzzy_eligible` (property) | Canonical, no unknowns, no writes. Only these calls may be served by a fuzzy hit. |

`unknown(reason)` is shorthand for "may read and write anything". It's the safe default.

`CallContext` carries `cwd` and `database`, either of which may be `None` (unknown).

## State-key names

Build these with the helpers `sql_table`, `fs_file`, `fs_dir` and `CWD`, never by hand.

| Name | Covers |
|---|---|
| `sql:table:<db>.<table>` | Rows **and** schema. DDL on a table is a write to this key. |
| `fs:file:<abs path>` | Contents and existence of a file, and whether anything exists at that path: `mkdir` writes it, `echo >` and `mkdir` read it for the parent. |
| `fs:dir:<abs path>` | Set of entry names in a directory. Creating or deleting a file writes its parent directory. |
| `fs:cwd` | The shell's current directory. `cd` writes it. |
| `sql:schema:<db>` | The set of schema objects in a database and their definitions, i.e. what `sqlite_master` shows. Every DDL statement writes it, in addition to its `sql:table` key. Supported `sqlite_master` reads (columns `type`, `name`, `tbl_name`, `sql`) read it. Build it with `sql_schema(db)`. |

## Decisions (2026-10-31)

- **A.** A schema change is a write to the same `sql:table` key as a data change.
- **B.** There are two unknown flags. A read-only but unsupported call (e.g. `grep`) sets only
  `reads_unknown`. It isn't eligible, but it doesn't make later calls in the rollout ineligible.
- **C.** With `cwd=None`, a relative path is unanalyzable, so set `reads_unknown` (and
  `writes_unknown` for writes).
- A call may both read and write (e.g. `UPDATE ... WHERE`). List both, honestly.
- State keys are strings.

## Worked examples (cwd = `/app`, database = `main`)

These are the target outputs for the canonicalizers. They are encoded, with more equivalent and
non-equivalent cases, in `tests/unit/test_canonicalizer_contract.py`. Those tests expect
`fuzzytv.sql.SqlCanonicalizer` and `fuzzytv.fs.FsCanonicalizer` (no-argument constructors).
One addition came from the evaluation harness: SQLite labels unaliased
result columns with the select-list text as typed, so `SUM(x)` and `sum(x)` are **not**
equivalent when output includes headers (see `docs/evaluation.md`).

| Call | canonical | reads | writes | flags / reason |
|---|---|---|---|---|
| `SELECT name FROM users WHERE id=1` | `SELECT name FROM users WHERE id = 1` | `sql:table:main.users` | — | eligible |
| `select name\nfrom users where id=1` | same as above | same | — | eligible |
| `UPDATE employees SET salary=1 WHERE id=1` | normalized | `sql:table:main.employees` | `sql:table:main.employees` | — |
| `SELECT * FROM a JOIN b ON …` | normalized | `…main.a`, `…main.b` | — | eligible |
| `SELECT NOW()` | — | — | — | `reads_unknown`, `"volatile"` |
| `ALTER TABLE users ADD c INT` | original text | — | `sql:table:main.users`, `sql:schema:main` | — |
| `SELECT name FROM sqlite_master WHERE type='table'` | normalized | `sql:schema:main` | — | eligible |
| `SELECT * FROM sqlite_master` | — | — | — | `reads_unknown` (`rootpage` depends on data pages) |
| unparseable SQL | `None` | — | — | `unknown("sql parse failed")` |
| `cat ./data/f.txt` | `cat /app/data/f.txt` | `fs:file:/app/data/f.txt` | — | eligible |
| `cat a.txt b.txt` | `cat /app/a.txt /app/b.txt` | both files | — | eligible |
| `ls /app` | `ls /app` | `fs:dir:/app` | — | eligible (`/app` is the cwd, so it must be a directory) |
| `ls data` | `ls /app/data # as data` | `fs:dir:/app/data`, `fs:file:/app/data` | — | eligible (may be a file: spelling reaches the output, and `echo > data` must invalidate it) |
| `ls -l /app` | — | — | — | `reads_unknown`, `"unsupported flag -l"` |
| `echo hi > a.txt` | `echo hi > /app/a.txt` | `fs:file:/app` (parent exists) | `fs:file:/app/a.txt`, `fs:dir:/app` | — |
| `cd data` | `cd /app/data` | — | `fs:cwd` | — |
| `mkdir out` | `mkdir /app/out` | `fs:file:/app` | `fs:dir:/app`, `fs:dir:/app/out`, `fs:file:/app/out` | — |
| `cd src && cat main.py` | `cd /app/src && cat /app/src/main.py` | `fs:file:/app/src/main.py` | `fs:cwd` | — |
| `cat a.txt && ls` | `cat /app/a.txt && ls /app` | `fs:file:/app/a.txt`, `fs:dir:/app` | — | eligible |
| `grep foo a.txt` | `None` | — | — | `reads_unknown`, `"unsupported command: grep"` |
| `cat *.txt` | — | — | — | `unknown("glob")` |
| `python run.py` | — | — | — | `unknown("unsupported command: python")` |

## Terminal contract (2026-11-15)

This is what a terminal environment adapter (the Docker adapter
`fuzzytv.terminal.docker_sandbox_class`, see `docs/terminal-bench.md`, or the reference
`fuzzytv.terminal.bash_sandbox_class`) must provide before fuzzy reuse may be turned on for it
with `RelevantStateExecutor(command_results=True, initial_cwd=...)`. The adapter is an ordinary
upstream `tvclient.sandbox.Sandbox` plus a `ToolCall`; no new base classes.

**Call.** `ToolCall.to_dict()` returns `bash_call(command)`, i.e.
`{"tool": "bash", "command": "<text as the agent wrote it>"}`. One call is one command string,
which may span several lines.

**Result.** `Sandbox.execute` returns `encode_result(CommandResult(output, exit_code, cwd))`.
Upstream cache values are strings, so the result travels as a versioned JSON string;
`decode_result` reverses it. The glue that shows the observation to the model decodes it.

| Rule | Requirement |
|---|---|
| R1 | Every executed command returns an encoded `CommandResult`. If the environment could not run the command or could not capture its result (timeout, dead shell, lost container), return a string starting with `FAILED_PREFIX` (`"Failed to execute"`) instead. Upstream never caches those, and we stop fuzzy reuse for the rollout. A command that ran and exited non-zero is an ordinary result, not a failure. |
| R2 | `output` is this command's stdout and stderr and nothing else: no prompt, no echo of the command, no output of earlier commands, no capture markers. A missing trailing newline is preserved. |
| R3 | `exit_code` is the command's exit status. The session survives a failing command or a syntax error. |
| R4 | `cwd` is the shell's logical working directory (`$PWD`) after the command, absolute, or `None` if it could not be read. It persists between calls. A failed `cd` leaves it unchanged. |
| R5 | `fork()` returns an immutable snapshot. `start()` on a snapshot handle gives a new sandbox with the snapshot's files **and its cwd**; later changes to either sandbox don't affect the other. Shell variables, functions and background processes need not survive a restore. |
| R6 | Equal state and equal command give byte-identical values: fixed locale, fixed terminal width, no timestamps or durations added by the adapter. |

`fuzzytv.terminal.check_terminal_sandbox(sandbox_class, make_call, task_name=..., workdir=...)`
runs these rules against any adapter and names the rule that fails. Run it against a real task
image before enabling fuzzy reuse.

What the executor does with the result (justified in `state-tracking.md`, "Terminal results"):
it keeps the rollout's logical cwd from each returned `cwd`, including results served from the
cache, and passes it to canonicalizers as `CallContext.cwd`. The adapter is never asked for the
cwd separately, because after a cache hit the live sandbox is behind the rollout.

A reference implementation of R1–R6 over real bash is `src/fuzzytv/terminal/sandbox.py`. It runs
each command as `eval "$command"` in a fresh shell and reads the status and `$PWD` from a side
file, so nothing has to be parsed out of the output. An adapter that types into a persistent tmux
shell has to delimit output itself. Build delimiters with `printf` from separate pieces (e.g.
`printf '%s_%s\n' FTV_END "$nonce"`) so the echoed command line doesn't contain the delimiter.

## Requirements from upstream (see `architecture.md`)

- The dict schema is `sql_call(query)` / `bash_call(command)` from `interfaces.py`, dispatched on
  `tool`. The upstream glue's own `to_dict()` is still unconfirmed (ask Bhaskar); an adapter maps
  it to this schema.
- In the terminal workload the shell session persists, so `cd` mutates cwd.
- Terminal calls are likely raw bash strings, possibly multi-line scripts joined with `&&`.
  Anything other than a simple supported command must analyze to "unknown".
- Precondition for any fuzzy hit: the cached value must be the call's own output, not
  accumulated terminal/pane history. The terminal contract above (R2) states this; the real
  container backend doesn't satisfy it yet.

## Open questions

- Who dispatches a call to the SQL or fs canonicalizer? Decided: dispatch on `tool`, using the
  `sql_call` / `bash_call` schema now in `interfaces.py`
  (`fuzzytv.eval.canonicalizers.RealCanonicalizer`).
- How does the cache layer learn the new cwd after `cd`? Decided: from `CommandResult.cwd`, never
  from the canonical string (see the terminal contract).
- `$VAR` expansion needs the shell's environment. `CallContext` has no `env` field: it would
  make every adapter report the environment after each command. Commands with expansions stay
  unknown until traces show this is worth the cost.
- `sql:schema:<db>`: decided (2026-12-01). `SqlCanonicalizer` emits it for supported
  `sqlite_master` reads and every DDL write (justified in `state-tracking.md`, "SQL schema
  catalog"). Callers that persist secondary entries across this change must bump their
  `CacheScope.policy_version`.
- Does Rohan's harness consume the same analysis objects to explain false hits? Yes: per-call
  records carry the executor's decision reason, and each trace stores the oracle analysis.
