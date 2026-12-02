# Filesystem canonicalizer (final report section)

Author: Etienne Sasenarine. Code: `src/fuzzytv/fs/__init__.py` (`FsCanonicalizer`).
Behavior reference: `docs/taxonomy.md`; assumptions: `docs/state-tracking.md`.

## What it does

A terminal agent's tool call is a bash command. To reuse a cached result safely, the cache needs
two things from each command: a canonical form, so that `cat ./a`, `cat a` and `cat /app/a` share
a key, and the exact pieces of state the command reads and writes, so the state tracker can tell
whether anything relevant changed since the result was cached. `FsCanonicalizer` provides both for
a small, provably understood subset of bash and answers "unknown" for everything else, which falls
back to exact TVCache.

| Command | Canonical form (cwd `/app`) | Reads | Writes |
|---|---|---|---|
| `cat a b` | `cat /app/a /app/b` | each file | — |
| `ls d` (known directory) | `ls /app/d` | entries of `d` | — |
| `ls x` (may be a file) | `ls /app/x # as x` | entries of `x`, file `x` | — |
| `echo hi > f` | `echo hi > /app/f` | parent exists | file `f`, entries of parent |
| `cd d` | `cd /app/d` | — | cwd |
| `mkdir [-p] d` | `mkdir /app/d` | parent exists | entries of parent and `d`, path `d` |
| `a && b` | `a' && b'` | union | union |

## Design

**Only literal commands.** Before looking at the command name, a tokenizer that follows bash's
quoting rules rejects anything bash could expand or chain in ways the module doesn't model:
`;`, `||`, `|`, `&`, `<`, newlines, `$`, backticks, globs, `~`, `#`, `!`, backslashes and brace
expansion. The only redirect is a trailing `echo … > file` or `>> file`. This ordering matters:
a naive whitespace split reads `ls>out` as a harmless `ls` and `cat a;rm a` as a read of a file
named `a;rm`.

**Paths are resolved, not guessed.** Relative paths are resolved against the logical cwd, which
the terminal executor takes from each command's result. Only leading `..` is collapsed: with
symlinks, `link/../f` need not be `f`, and `missing/../f` fails where `f` succeeds.

**What reaches the output decides the key.** Three cases came from comparing against real bash:

- `ls x` prints `x` as typed when `x` is a file, so `ls ./x` and `ls x` can differ. Spellings are
  merged only when the operand must be a directory (the cwd or one of its ancestors).
- `ls x` must be invalidated when `echo > x` creates a file there, so it also reads the file key.
  The interface's original worked example omitted this; the bash differential test shows the
  resulting false hit.
- A failed `cat ./x` names the path as typed. The terminal executor never stores non-zero
  results, which closes this.

**Directories and chains.** `mkdir d` changes what `cat d` returns ("No such file" becomes
"Is a directory"), so it writes `d`'s file key, and writes into `d` read that key. Without that
read, a failed `echo hi > d/x` before `mkdir d` and a successful one after it would give `d/x`
the same version, a false hit the bash differential test reproduces. In `a && b`, `b` runs only
if `a` succeeded, so a chain reads and writes the union of its parts, and paths after a `cd`
resolve against the new directory.

## Testing

- Unit tests (`tests/unit/test_fs_canonicalizer.py`) and the shared acceptance tests pin the
  worked examples and the traps above.
- Differential tests (`tests/unit/test_fs_properties.py`) run random command sequences under real
  bash in a temporary tree. They check that equal fuzzy keys give byte-identical output, and that
  every file or directory bash actually changed appears in the reported writes. A control run
  with read dependencies removed must produce false hits, so the test is not vacuous.
- Mutation testing: each safety rule was removed in turn from a scratch copy, and the suite was
  checked to fail. All 17 mutants were caught.

## Results

Controlled fs workloads (`docs/evaluation.md`), every rollout validated against an uncached
reference sandbox. Hit rate with `relevant_state` mode; executions are physical tool executions.

| Trace | Read-only hints | `exact` | Oracle (midpoint spec) | **This canonicalizer** | False hits |
|---|---|---|---|---|---|
| fs-small | off | 2.2% | 28.7% | **34.2%** | 0 / 246 |
| fs-small | on | 11.0% | 31.2% | **36.6%** | 0 / 222 |
| fs-large (seed 1) | off | 4.5% | 37.9% | **39.3%** | 0 / 1670 |
| fs-large (seed 1) | on | 17.1% | 41.4% | **42.8%** | 0 / 1596 |

- **Safe:** 0 false hits in every run, 7,743 validated fuzzy hits in total across runs that share
  calls. The largest single run bounds the false-hit rate below 0.21% (95% Wilson).
- **Above the oracle:** the oracle predates `&&` support and stops fuzzy lookup at
  `cd src && ls`; this canonicalizer treats that as a known cwd write and keeps going.
- **Saves work only with read-only hints:** with hints, `fs-large` runs 2858 tool executions
  against 4099 for `exact` (30% fewer). Without hints, reads join TVCache's history and are
  replayed on the next miss, so executions fall by only 3%.
- **Correct on the real server:** the memory backend made identical decisions to the real
  TVCache server for these modes, and the terminal-mode integration test (real bash, real server,
  `FsCanonicalizer`) validated every value.
- **Workload artifact:** the generator writes JSON unquoted (`echo {"a":1,"b":2} > f`), which real
  bash brace-expands, so the canonicalizer correctly rejects it. Quoting it raises the
  fs-small hit rate further, to 35.7% (hints off) and 38.2% (on).

## Limitations

- Coverage of reference terminal-bench solutions is low (14.5% of 2587 `solution.sh` lines are eligible reads and 2.7% known writes; 82.3% fall back to exact). Most lines use `$VAR`
  expansion, which needs the shell's environment in `CallContext`, or tools such as `apt-get`,
  `curl` and `sed` that are left unknown on purpose.
- Assumes no symlinks, no aliases for the supported commands, a fixed `ls` format, and a correct
  logical cwd (`docs/state-tracking.md`).
- Results on real terminal-bench rollouts need a Docker adapter whose output satisfies the
  terminal contract (one command's output per call); the container-manager server currently
  returns the whole tmux pane.
