# Relevant-state tracking

Author: Harshaan Chugh.

Implementation: `src/fuzzytv/state/tracker.py` (Option B: per-component lineage).
Create one `StateTracker(task_id)` per rollout. It consumes `CallAnalysis`;
it does not parse commands, inspect a sandbox, hash live contents, or implement
cache lookup policy. Import it from `fuzzytv.state.tracker`.

## Component identities and fuzzy keys

Identities are SHA-256 fingerprints of structured JSON, serialized with sorted
object keys, compact separators, ASCII escaping, and UTF-8 encoding. Initial,
write, and fuzzy-key payloads use distinct versioned namespaces:
`fuzzytv.initial.v1`, `fuzzytv.write.v1`, and `fuzzytv.key.v1`.

An unwritten component has the lazy initial identity:

    initial(c) = H(initial namespace, task ID, component name)

Only explicitly updated identities are stored in `versions`. This is lineage,
not a mutation counter: two different first writes must not receive the same ID.
For an understood mutation, each written component receives:

    version(c) = H(write namespace, previous version(c),
                   canonical mutation, sorted read-component/version pairs)

The previous version carries the task and component identity through its initial
ancestor. Every dependency and previous version comes from the pre-write state.
All new identities are computed before any are installed. Thus copying B into A
includes B's identity, and simultaneous writes do not depend on update order.
The tracker trusts the supplied write set; it does not infer extra dependencies.

An eligible read receives:

    key = H(key namespace, task ID, canonical call,
            sorted read-component/version pairs)

Only the components listed in `reads` contribute. Changing notes.txt does not
change a config.json read key. Changing config.json does. Task ID contributes
both to initial identities and to lookup keys. A fully understood read with no
dependencies is eligible and depends only on task ID and canonical text.

## Unsafe calls and execution order

`fuzzy_key()` returns `None` for ineligible calls or a disabled rollout.
Eligibility comes from `CallAnalysis.fuzzy_eligible`: canonical text, no unknown
reads or writes, and no known writes. `observe()` permanently disables fuzzy
lookup, in this priority order, for:

1. Unknown writes, even when the known write set is empty.
2. Known writes without canonical text.
3. Known writes with unknown read dependencies.

The first disabling reason is retained, including analyzer diagnostics when
available. Disabling leaves existing versions unchanged; later observations are
no-ops and all later fuzzy keys are `None`. A fresh tracker starts enabled.
There is no reset API. Disabling affects only fuzzy reuse; the integration caller
must continue ordinary TVCache lookup/execution.

An unsupported read-only call with unknown reads is itself ineligible but does
not change identities or disable later supported reads. Missing canonical text
without any writes also leaves the rollout enabled.

The caller analyzes a call, computes its key against pre-call state, attempts
lookup/execution, then observes its analysis once the call enters logical rollout
history. Writes must be observed exactly once, including exact hits whose physical
execution may later be materialized by replay. Replaying a sandbox must not observe
the same logical mutations a second time. Failed or partially executed mutations
whose effects cannot be determined must disable fuzzy reuse, for example by
observing `unknown(reason)`; this API does not carry execution outcomes.

`task_id`, `versions`, `fuzzy_disabled`, and `disabled_reason` are exposed for
inspection. Callers must not mutate them. A tracker belongs to one sequential
rollout; it is not a concurrent shared-state service.

## Guarantees and assumptions

Assuming no fingerprint collisions, equal lineage identities establish equal
encoded mutation ancestry and tracked dependency identities. Irrelevant writes
do not affect a read's key; known relevant writes update affected identities.
Unsafe writes disable fuzzy matching.

Real-state equivalence additionally requires:

1. Rollouts sharing a task ID start with equivalent relevant initial state.
   Future integration must include environment, dataset, or seed identity when
   task ID alone is insufficient.
2. Canonicalizers report all read and write dependencies.
3. Equal canonical strings preserve relevant semantics.
4. Eligible reads are deterministic given their tracked state. Time, randomness,
   external services, and other uncontrolled inputs must make calls ineligible.
5. Mutations are determined by each written component's prior state, canonical
   operation, and all reported read dependencies. Other mutations are unsafe.
6. Cached values contain the current call's observable result. Accumulated
   terminal output may depend on unrelated history; real terminal integration
   has not established this precondition.
7. Component naming and invalidation are sound. SQL schema changes, triggers,
   views, transactions, filesystem aliases, symlinks, directory entries, and
   metadata require correct dependency handling or conservative rejection.

Use the shared component helpers. A SQL table key covers rows and schema;
creating/deleting a file also writes its parent directory key. A file read need
not depend on its parent directory's listing. Metadata-dependent commands such
as `ls -l` require more state than the entry-name directory component provides.
Cwd changes write `CWD`; resolving later relative paths still requires a sound
`CallContext.cwd`, which this tracker does not discover or maintain.

### Filesystem assumptions

`FsCanonicalizer` (see `docs/taxonomy.md`) adds these to the list above. A fuzzy hit on a
filesystem read is justified only while they hold:

- Paths involve only regular files and directories. A symlink is an alias the state keys can't
  see, so writing through one would leave the other name's key unchanged.
- `CallContext.cwd` is the shell's logical cwd and `CDPATH` is unset. A failed `cd` must not
  change the cwd the context provider reports.
- `cat`, `ls`, `echo`, `cd` and `mkdir` are not aliased or redefined. `ls` formatting and sort order are
  fixed for the session, so terminal width and locale must match across rollouts.
- Metadata changes go only through commands analyzed as unknown, so permission and ownership
  stay fixed while fuzzy matching is enabled. No background process writes to the tree.

### SQL schema catalog

A supported `sqlite_master` read (see `docs/taxonomy.md`) reads only `sql:schema:<db>`, and every
supported DDL statement writes it. A fuzzy hit on such a read is justified because:

- The columns `type`, `name`, `tbl_name` and `sql` change only through DDL. DML never changes
  them; `sqlite_sequence` is created by the `CREATE TABLE … AUTOINCREMENT` itself, not by a
  later insert. Unsupported DDL (views, triggers, `DROP INDEX`, `VACUUM`, temp tables) is
  `unknown`, which disables fuzzy reuse.
- The schema after a DDL statement is a function of the schema before it, its text, and (for
  `CREATE TABLE … AS`) the reported source tables. DDL canonical forms are the original text, so
  two statements that store different names or `sql` text never share a lineage.
- `rootpage` is excluded: it depends on page allocation, which inserts into other tables change
  (`test_schema_reads_have_no_false_hits_against_sqlite` shows a 3 vs 10 difference).
- Row order without `ORDER BY` follows `sqlite_master`'s rowids, which only DDL assigns.

Known limitation: the error from a failed `cat` names the path as typed. `cat ./x` and `cat x`
share a canonical form, as `docs/interfaces.md` requires, and the canonicalizer can't see whether
`x` exists. If `x` is missing, a reused value can therefore differ in its error text. The exit
status and stdout still match. In terminal mode the cache layer closes this by keeping non-zero
results out of the fuzzy index (see "Terminal results"). `tests/unit/test_fs_properties.py`
compares failed `cat` calls by exit status and stdout only, and compares every other read in full.

Lineage equality is therefore not an unconditional proof of equal live contents.
Different histories can also produce equal contents but different identities,
causing conservative false misses. An overwrite does not erase prior ancestry.
Actual bytes/rows hashing may be useful in future validation but is not part of
this tracker. No dependencies, shared interfaces, canonicalizers, upstream
submodules, or exact cache behavior are changed by this slice.

### SQL results

Rule 3 (equal canonical strings preserve semantics) holds only for successful results and
statements SQLite accepts. Found on the full SkyRL-SQL replay (49 wrong fuzzy hits of 3,388,
all involving errors):

- **Errors echo spelling.** `no such column: T1.program_id` names the alias as typed, so two
  canonically equal queries that both fail return different text. The executor's
  `reusable_result` stores and serves only `exit=0` results under a fuzzy key; failures are
  still reused by the exact tree, where the text is identical.
- **SQLGlot accepts SQL that SQLite rejects** (`... LIMIT 5 ORDER BY x`, the keyword `is` as an
  alias) and renders it as valid SQL, so a rejected statement could share a key with a valid
  one. `SqlCanonicalizer` compiles each statement with `EXPLAIN` on an empty in-memory
  database (no file or sandbox access; SQLite reports syntax errors before name resolution)
  and answers unknown on a syntax error. This assumes the sandbox's SQLite accepts the same
  grammar as the canonicalizer's.

## Mock demonstration and tests

Run `pytest -q -s tests/unit/test_mock_rollouts.py`, then `pytest -q` for the
complete unit suite. Neither requires a server or running sandbox.

Each mock rollout starts from the same fake world and task ID:

- A writes hello to config, misses, executes, and stores the read result.
- B performs the same config write and an unrelated notes write, then hits A's key.
- C writes world to config, obtains a different key, and executes on a miss.
- D performs an unknown write; both subsequent reads execute without fuzzy lookup.

Every read is independently executed against its requesting rollout's fake world
for validation, including cache hits. Policy executions and validation executions
are counted separately: four policy reads, five validation reads, two stored
entries. B's extra directory write does not enter its file-only read key. D never
accesses or populates the fuzzy index after disabling.

Tracker unit tests cover the fourteen agreed scenarios: identical state/call,
equivalent canonical text, unrelated and relevant writes, different and equivalent
cross-rollout writes, mutation order, unknown writes, unsupported read-only calls,
missing mutation canonical text, unknown mutation reads, cross-component reads,
task isolation, and write ineligibility. Additional checks cover simultaneous
pre-write dependencies, deterministic sorted serialization, key field separation,
and stateless reads. This demonstrates the tracker/cache boundary; it does not
exercise the real TVCache server, replay, or terminal integration.

## Executor integration

`RelevantStateExecutor` uses this tracker with exact-first lookup. Its secondary
namespace also includes a caller-supplied initial-state identity and policy
version. Policy version must identify the canonicalization, dependency,
eligibility, and output-format rules used to populate entries.

The executor requires every logical call in sequential append-only history.
It observes completed calls once, including mutations returned by exact hits.
Physical replay does not advance lineage. Execution failures during replay or
the current call permanently disable fuzzy reuse.

Missing or changed history, analysis/context failures, and potentially mutating
calls omitted by upstream's replay classification also disable fuzzy reuse.
The ordinary exact path remains available.

A context provider must describe logical rollout context. Reading cwd from a
lagging live sandbox is insufficient. The wrapper does not infer cwd transitions
from canonical strings.

Fuzzy reuse requires explicit confirmation that values are call-local.
Accumulated terminal output remains unsupported. Eligible successful results
from execution and exact hits populate a value-only secondary index; failed
results do not. Secondary-cache availability failures fall back to upstream.

The integration tests extend the A–D scenario through the real server and
controlled sandboxes. D remains exact-only after an unknown write; ordinary
exact hits are still permitted.

Production workload integration still requires verified call schemas,
initial-state isolation, logical context, complete dependency analyses, and
call-local outputs. Lineage assumptions remain necessary even when controlled
integration tests pass.

## Terminal results

`RelevantStateExecutor(command_results=True, initial_cwd=...)` is the terminal mode. The sandbox
must satisfy the terminal contract in `docs/interfaces.md` (R1–R6); `check_terminal_sandbox`
tests it. Each rule below says what the executor does and why the resulting fuzzy hits are safe.

1. **Call-local values.** The contract's R2 is assumption 6 above, so this mode implies
   `call_local_results`. A sandbox value that is neither an encoded `CommandResult` nor an
   upstream failure breaks the contract and disables fuzzy reuse for the rollout.
2. **Logical cwd comes from results.** After every call the executor sets its cwd to the returned
   `CommandResult.cwd`. This holds for exact hits too: the cached value of `cd sub` records where
   an identical history left the shell. The cwd is therefore right when the live sandbox is
   behind the rollout, and a failed `cd` (R4) cannot move it. No canonical string is interpreted.
3. **A fuzzy hit does not move the cwd.** Only calls with no writes are eligible, and a cwd change
   is a write to `fs:cwd`. Index entries are stored without a cwd, and a fuzzy hit returns the
   stored output and exit status with the requesting rollout's own cwd. The storing rollout's cwd
   would be wrong whenever the two rollouts read the same file from different directories.
   Secondary lookup accepts only successful encoded results with a null cwd; malformed,
   non-zero, and context-bearing entries are treated as misses.
4. **Cross-check.** If a call that was not analyzed as writing `fs:cwd` (and has no unknown
   writes) returns a different cwd, the analysis was wrong, and fuzzy reuse is disabled.
5. **Unknown cwd means no fuzzy lookup.** With `initial_cwd=None`, a `None` cwd from the adapter,
   or after a failure, the executor can't say where a hit would leave the shell, so it looks up
   exact only until a result reports the cwd again.
6. **Non-zero results never enter the secondary index.** Error text may spell paths as typed
   (the `cat` limitation above), so failed reads cannot be fuzzy-reused across spellings.
   Ordinary exact hits remain possible. A failed read with known dependencies doesn't
   disable later reuse.
7. **A failed known write disables fuzzy reuse.** Lineage records a write by its canonical text.
   Whether `echo x > d/f` succeeds depends on whether `d` exists. Since `mkdir` support, the fs
   canonicalizer reports that as a read (`fs:file:d`), but a write can still fail for reasons no
   key tracks (permissions, a full disk), so two rollouts could give `d/f` the same version while
   only one of them has the file. Disabling is the conservative answer. The one exception is a call whose only write is
   `fs:cwd`, that exits non-zero, and whose returned cwd equals the cwd before it: the result
   shows that it changed nothing, so it is not observed as a write at all. Observing it would be
   unsound for the same reason (a failed and a successful `cd d` share canonical text).
8. **Timeouts and environment failures.** These arrive as upstream `"Failed to execute"` values
   (R1). As before, they disable fuzzy reuse; they also make the cwd unknown.
9. **Previously observed replay results must match.** In terminal mode, each completed logical
   call retains a SHA-256 digest of its encoded result, covering output, exit status and cwd.
   When upstream physically replays a stateful suffix, each result is compared with that
   occurrence's digest before upstream can insert it or execute the next call. A changed result,
   or replay of a previously uninterpretable result, disables fuzzy reuse for the rest of the
   rollout, which then behaves like upstream exact mode: the replayed environment is a real
   execution of the exact-tree path, so upstream may keep and cache it, and later replays are
   not checked. It no longer aborts the rollout: in terminal-bench, `ls -la` output differs
   across containers (the `..` mtime is the container's creation time), and aborting ended
   whole eval runs. The digest ignores the timestamp column of `ls -l` lines (GNU default,
   long-iso and full-iso formats); sizes, modes, owners, link counts and names still count.
   This is sound because no call the fs canonicalizer can reuse reads a timestamp: `cat`,
   unflagged `ls`, `echo`, `cd` and `mkdir` print no times, and `ls` with any flag is not
   analyzed. So time-only drift between the logical and the live sandbox cannot reach an
   indexed result. A canonicalizer that adds a time-reading command must revisit this.
   Repeated identical command
   strings retain separate expectations at their separate history positions. Snapshot resume
   selects only the expectations after its resume depth; the current call is not a replay.
   Discontinuous supplied histories already disable fuzzy reuse and have no verified replay
   expectations. This check detects observable drift; equal outputs do not prove equal contents.
10. **Cancellation discards uncertain physical state.** A cancelled lookup/execution detaches
    the terminal sandbox, schedules its stop, clears materialized history and makes logical cwd
    unknown. Fuzzy disabling remains permanent. Docker command cancellation removes the
    container as well as cancelling the CLI; killing the CLI alone can leave its command alive.
    Timeout recovery checks whether restart succeeded and discards the container if it did not.

A snapshot must restore the cwd along with the files (R5): upstream resumes from a snapshot and
runs the remaining calls there. Results feed rule 2; verified replay also checks rule 9.
Bare upstream `TvcacheToolExecutor` remains the `exact` implementation, without these added
terminal guards. Result digests are rollout-local observability checks, not file/row content
hashes and not part of `StateTracker`'s relevant-state identity.

A failed compound `&&` call can have completed earlier mutations. Unless its only possible
write is cwd and the returned cwd verifiably stayed the same, apply rule 7 even when the last
operation was a read. This preserves actual partial effects for ordinary execution while
preventing their uncertain lineage from entering the fuzzy index.

Not covered: shell variables, functions, aliases and `$?` carried between calls. The
canonicalizer analyzes commands that set or expand them as unknown, which disables fuzzy reuse
before such state can matter.

Tests: `tests/unit/test_terminal_executor.py` runs these cases with real bash and
`FsCanonicalizer`, comparing every value with an uncached reference sandbox.
`tests/integration/test_terminal_integration.py` does the same against a real server.

## Observed writes

Mode `relevant_state:real-observed` (`RelevantStateExecutor(observe_writes=True)`, terminal mode
only). Without it, the first command the canonicalizer can't analyze (`pip install`, `python3
script.py`, `rm`) turns fuzzy reuse off for the rest of the rollout (rule 1 of "Unsafe calls"). With
it, the sandbox measures what such a command changed, and the tracker gives new versions to exactly
those components. Reads of anything else keep their keys.

**Measurement** (`DockerSandbox.execute_observed`, pure logic in `fuzzytv.terminal.observe`). Right
before the command, the sandbox lists every entry of the container's root filesystem with GNU `find
-xdev`: type, mode, owner, size, inode, ctime and mtime (no contents). It waits 20 ms, runs the
command, and lists again. An entry that differs between the lists, or exists in only one, changed.
This finds every write because:

1. The kernel sets an inode's ctime to the current time on every content or metadata change, and
   no unprivileged call sets it back. The command starts at least one clock tick (≤ 10 ms) after
   the first listing, so each of its writes gives a ctime that list did not contain. A rename or
   replace changes the inode or the parent directory's times. A hard-linked file shows the change
   under every name.
2. No other process writes during the measurement. `docker top` must show only the container's own
   init and `sleep` both before the command and after it. A command that leaves a process running
   is not measured.
3. Other mounts (`/dev/shm`, the bind-mounted `/etc/hosts`, volumes) are not in the listing. Their
   mount points are `untracked` (below).

**Versions.** For each changed path, `fs:file:p` gets a version fingerprinting its new state: type,
mode, owner and, for regular files, the SHA-256 of the contents (hashed in the container: files up to
1 MiB, 64 MiB per command). `fs:dir:p` gets a version fingerprinting the sorted entry names, which is
what plain `ls` prints. A deleted path is `absent`. A file too large to hash gets a random state, so
no other rollout ever shares it. These versions replace lineage for those components (namespace
`fuzzytv.observed.v1`). Equal fingerprints mean equal state, so two rollouts that reach the same
files by different commands share keys. A later known write continues lineage from the measured
version. If the command moved the shell, `fs:cwd` gets the new cwd as its state. The command's exit
status doesn't matter: whatever it did, including partial effects, was measured.

**What is refused** (the command is treated as unknown, as before, and fuzzy reuse turns off):

- A changed symlink. A read through a symlink names a different path than the one that changed.
- A changed `cat`, `ls`, `mkdir`, `bash`, `sh`, `dash` or `env` anywhere, any shared library
  outside `site-packages`/`dist-packages`/`node_modules`, or `/etc/ld.so*`. Reused reads print
  what those programs print. Python extension modules are not on the loader path.
- A probe failure: no GNU `find`, a non-root user that can't list everything, a timeout.
- A sandbox without `execute_observed`.

**Untracked paths.** Every symlink in the after-listing and every other mount point is recorded. Once
any write has been measured, a read whose path is at or below one of them gets no fuzzy key: `cat
/lib/x` may read `/usr/lib/x`, which is the path that changed. Reads elsewhere are unaffected.
Before any measured write, the existing filesystem assumptions apply unchanged.

**The measured sandbox must stay the live one.** A measurement describes one execution. TVCache's
exact tree assumes that running the same command path again gives the same state, which `pip install`
does not promise (`.pyc` timestamps, newer releases). So, after a measured write:

- If upstream replaces the live sandbox (fork of a cached snapshot or a fresh replay), fuzzy reuse
  turns off. That sandbox's files came from another execution.
- An unanalyzed command served as an exact hit is not executed here, so nothing is measured, and
  fuzzy reuse turns off.
- Exact hits are not added to the fuzzy index. Their value may come from a rollout whose measured
  files differed, and it would be stored under this rollout's versions.

Values this rollout executes on the measured sandbox, and fuzzy hits whose keys match its versions,
are covered by the argument above. Shell state does not carry between calls (each command is a fresh
`bash -c`), so files and the cwd are the whole state a later command can see, apart from processes,
which rule 2 excludes.

Tests: `tests/unit/test_observed_writes.py` covers manifests, refusals, tracker versions, and the eval
mode end to end with a fake terminal that measures its own state. Every value is validated against
an uncached run. `tests/integration/test_docker_sandbox.py` runs the probe in a real container
(passed on the Linux Docker host, 2026-12-06).
