# Evaluation plan (owner: Rohan)

## Modes

| Mode | Behavior |
|---|---|
| `none` | Execute every call. No TVCache. |
| `exact` | Unmodified upstream `TvcacheToolExecutor`. |
| `canonical` | Canonicalized call strings in the key. Full stateful-chain history is still required. |
| `relevant_state` | Canonical call plus relevant-state identity (fuzzy index), with fallback to exact. |

The mode is chosen explicitly (config/CLI). `exact` must be the upstream behavior with no changes.

## Metrics (denominators fixed up front)

- **Hit rate** = hits / total tool calls (`executor.total_calls`). Reported per mode, with the
  `relevant_state` hits split into exact and fuzzy.
- **Additional fuzzy hits** = fuzzy hits that `exact` mode would have missed on the same trace.
- **False-hit rate** = false hits / *validated* fuzzy hits. A false hit is a reused value that
  differs from executing the call in the **requesting rollout's own state** (not the state that
  produced the cached value). Compare the full value string (stdout, stderr, exit status, as
  encoded by the workload's `Sandbox.execute`).
- Matching overhead and state-tracking overhead per call; end-to-end tool time; rollout and step
  time; RL reward (late Nov).

## Validation

The live cache-backed sandbox may lag logical history after exact or fuzzy hits.
Do not assume it is materialized at the requesting rollout's current state.

The controlled validation harness maintains a separate reference sandbox with
equivalent initial state. It executes every original logical call in order,
including calls served by exact and fuzzy hits, without consulting cache keys
or cached snapshots. Compare the complete returned value strings.

`ReferenceValidator` validates every call supplied to it and rejects skipped
history. It records mismatches before raising an assertion failure. All fuzzy
hits in correctness tests are validated; sampling is deferred to the workload
evaluation harness.

Report policy execution counts separately from reference executions.
`CacheStats` counts completed logical exact hits, fuzzy hits, misses, and
secondary-cache errors. Upstream `total_executions` includes physical replay.
An exact miss followed by a fuzzy hit is an additional fuzzy hit.

Default `pytest -q` runs server-free tests and skips server integration tests.
Use a dedicated running server for:

```bash
pytest -q -s --run-tvcache-integration tests/integration
```

On Perlmutter, `slurm/cache-integration.sbatch` builds and starts a dedicated
server on a compute node, runs tests, and writes logs under `$SCRATCH`.

Workloads must be reproducible: fixed traces or seeds, stored under `eval/workloads/` if small,
otherwise on `$SCRATCH`.

## Workload evaluation harness (`src/fuzzytv/eval/`)

Usage is in [eval/README.md](../eval/README.md). The design decisions:

**Traces.** Each `eval/workloads/*.json` trace holds tasks (initial state plus a group of
rollouts, as in GRPO), generated from a seed. Rollouts follow a per-task plan with seeded
perturbations:
- spelling variants (SQL case, whitespace, aliases; `./a`, `a`, `/app/a`);
- inserted irrelevant writes;
- inserted relevant writes and unknown commands;
- dropped steps and early stops.

Calls use the dict schema in `fuzzytv/eval/calls.py`: `{"tool": "sql", "query": ...}` and
`{"tool": "bash", "command": ...}`. This is our proposal until the production `to_dict()` is
confirmed.

**Sandboxes.** SQL runs on in-memory SQLite. Terminal commands run in an emulated shell over a
virtual filesystem, which is deterministic and does no host I/O. Values are
`exit=<code>\n<output>` and call-local, so `call_local_results=True` holds. Neither sandbox
replaces the real container backend; they make the controlled numbers exact and reproducible.

**Canonicalizers.**
- `oracle`: what a canonicalizer following `docs/interfaces.md` exactly would return. It's known
  by construction from the generator, so no parsing is involved. It's the upper bound for
  Kevin's and Etienne's implementations and is usable before they exist.
- `loose`: the proposal's least-strict level. It classifies read vs. write only and ignores read
  dependencies. It is unsafe on purpose, to measure the cost side and to show that the validator
  catches false hits.
- `real`: dispatches by tool to `fuzzytv.sql.SqlCanonicalizer` / `fuzzytv.fs.FsCanonicalizer`.

**Modes.**
- `canonical:<c>` keys each call on `{"fuzzytv_canonical_v1": canonical}` when one exists,
  otherwise on the upstream serialization. The full stateful history is still required, and the
  original call is what executes.
- `relevant_state:<c>` is `RelevantStateExecutor`.

**Read-only hints.** Upstream `will_mutate_state()` defaults to True, so every read joins the
stateful chain and is replayed on the next miss. `--read-only-hints on` marks the oracle's
read-only calls as stateless, modeling a tool that declares its reads. Results differ a lot
between the two settings, so we report both.

**Validation.** Sampling is per rollout, seeded, at `--sample-rate`. A sampled rollout replays
every original call in a fresh reference sandbox. Every returned value from that rollout (exact,
fuzzy or executed) is compared with the full reference value. False-hit rate = false fuzzy hits ÷
validated fuzzy hits, with a 95% Wilson interval. Exact-hit and executed-call mismatches are also
reported and must be 0 (they would indicate nondeterministic tools). Reference executions are
counted separately from policy executions.

**Backends.** `--backend memory` (default) is an in-process stand-in for the Rust server's trie
semantics. `tests/integration/test_eval_backend_parity.py` asserts call-for-call identical
decisions against a real server. It passed on Perlmutter (job 60884044, 2026-11-05) in all 24
configurations: sql/fs × exact/canonical/relevant_state × snapshots always/never × hints
off/on. Memory-backend hit, fuzzy-hit and false-hit counts therefore carry over to the real
server; timings do not.

**Time.**
- Wall time on the memory backend measures our Python overhead only.
- Policy sandboxes sleep `cost × --latency-scale` per operation, so the adaptive snapshot policy
  sees realistic relative costs.
- `modeled_tool_seconds` = count of each operation × `CostModel`. It is a projection, and only
  as good as the cost model. Real step-time numbers need the container backend.

## Baseline results (controlled workloads; confirmed on the real server; 2026-11-05)

`python -m fuzzytv.eval run eval/workloads/sql-small.json eval/workloads/fs-small.json`,
every rollout validated, adaptive snapshots. Across three runs, hit and false-hit counts were
identical. Execution ratios varied by ±0.01, because adaptive snapshotting reacts to measured
time. Use `--snapshot always` or `--snapshot never` for exactly reproducible executions.

The same run against the real TVCache server on a Perlmutter CPU node (`slurm/eval.sbatch`,
job 60884044) reproduced every hit, fuzzy-hit and false-hit count in the table below exactly.
Execution counts differed by at most 2 (same timing wobble). Modeled tool time was higher
there for cached modes, e.g. sql `exact` 142.8 s vs. 122.6 s. Decisions were identical, so the
gap comes from the adaptive policy taking more snapshots: the simulated sleeps measure
differently on that machine. Modeled time is therefore machine-dependent and is not reported as
a result.

| workload | hints | mode | hit rate | fuzzy hits | false / validated fuzzy | executions vs. `none` |
|---|---|---|---|---|---|---|
| sql | off | exact | 5.9% | 0 | — | 1.00 |
| sql | off | canonical:oracle | 9.3% | 0 | — | 1.00 |
| sql | off | relevant_state:oracle | 45.2% | 207 | 0 / 207 | 0.91 |
| sql | off | relevant_state:loose | 56.9% | 269 | **44 / 269** | 0.87 |
| sql | on | exact | 20.1% | 0 | — | 0.83 |
| sql | on | canonical:oracle | 30.0% | 0 | — | 0.75 |
| sql | on | relevant_state:oracle | 47.8% | 180 | 0 / 180 | 0.55 |
| sql | on | relevant_state:loose | 59.6% | 248 | **44 / 248** | 0.43 |
| fs | off | exact | 2.2% | 0 | — | 1.00 |
| fs | off | canonical:oracle | 5.8% | 0 | — | 0.99 |
| fs | off | relevant_state:oracle | 28.7% | 205 | 0 / 205 | 0.98 |
| fs | off | relevant_state:loose | 54.8% | 406 | **92 / 406** | 0.89 |
| fs | on | exact | 11.0% | 0 | — | 0.91 |
| fs | on | canonical:oracle | 18.8% | 0 | — | 0.84 |
| fs | on | relevant_state:oracle | 31.2% | 178 | 0 / 178 | 0.71 |
| fs | on | relevant_state:loose | 56.8% | 383 | **92 / 383** | 0.45 |

Baseline findings:

1. **Hit rate is not saved work.** With upstream's default (every call stateful), fuzzy hits
   barely reduce physical executions. On fs, a 29% hit rate cuts executions by only 2%, because
   a later miss replays the skipped reads. Relevant-state matching pays off mainly together with
   read-only hints or snapshots. This is why the report must show executions and time, not only
   hit rate.
2. **SQL output carries column labels.** SQLite labels unaliased result columns with the
   select-list text as typed (`SUM(amount)` vs. `sum(amount)`). Rows were identical but values
   differed, which produced false hits until the oracle separated these spellings. The SQL
   canonicalizer must preserve select-list text (or its case) unless the column is aliased.
   This is encoded in `test_sql_output_column_labels_are_preserved`, and `fuzzytv.sql` now does
   this (see the midpoint results).
3. **Ignoring read dependencies is unsafe.** The loose level adds 12–26 points of hit rate but
   16–24% of its fuzzy hits are wrong. The spec-level oracle has 0 false hits in 770 validated
   fuzzy hits. Upper 95% bound per cell is about 2%.

## Midpoint results: real canonicalizers (2026-11-06; confirmed on the real server)

Both teammate canonicalizers are on `main` (`fuzzytv.sql`, PR #4; `fuzzytv.fs`, PR #5). Two
gaps in the SQL canonicalizer found by the harness are fixed on this branch: result column labels
are preserved (the two failing contract tests now pass) and `PRAGMA table_info(t)` is a read of
`t` instead of unknown. Before the PRAGMA fix, `relevant_state:real` got 4 fuzzy hits on
`sql-small` (405 misses were caused by PRAGMA disabling fuzzy lookup); after, 184.

Command (memory backend, adaptive snapshots, every rollout validated):

```bash
python -m fuzzytv.eval run eval/workloads/sql-small.json eval/workloads/fs-small.json \
    --modes none exact canonical:oracle canonical:real relevant_state:oracle \
    relevant_state:real relevant_state:loose relevant_state:real-loose \
    --read-only-hints both --name midpoint --plot
```

| workload | hints | mode | hit rate | fuzzy hits | false / validated fuzzy (95% CI) | executions vs. `none` | analysis µs/call |
|---|---|---|---|---|---|---|---|
| sql | off | exact | 5.9% | 0 | — | 1.00 | — |
| sql | off | canonical:real | 7.0% | 0 | — | 1.00 | 1068 |
| sql | off | relevant_state:oracle | 45.2% | 207 | 0 / 207 (0–1.8%) | 0.91 | 10 |
| sql | off | **relevant_state:real** | **40.8%** | 184 | **0 / 184** (0–2.0%) | 0.92 | 999 |
| sql | off | relevant_state:real-loose | 54.5% | 256 | 45 / 256 (13–23%) | 0.87 | 945 |
| sql | on | exact | 20.1% | 0 | — | 0.83 | — |
| sql | on | canonical:real | 28.1% | 0 | — | 0.77 | 1001 |
| sql | on | relevant_state:oracle | 47.8% | 180 | 0 / 180 (0–2.1%) | 0.55 | 9 |
| sql | on | **relevant_state:real** | **44.8%** | 151 | **0 / 151** (0–2.5%) | 0.58 | 854 |
| sql | on | relevant_state:real-loose | 57.1% | 231 | 46 / 231 (15–26%) | 0.46 | 918 |
| fs | off | exact | 2.2% | 0 | — | 1.00 | — |
| fs | off | canonical:real | 5.5% | 0 | — | 1.00 | 46 |
| fs | off | relevant_state:oracle | 28.7% | 205 | 0 / 205 (0–1.8%) | 0.98 | 10 |
| fs | off | **relevant_state:real** | **26.4%** | 186 | **0 / 186** (0–2.0%) | 0.99 | 46 |
| fs | off | relevant_state:real-loose | 52.3% | 386 | 87 / 386 (19–27%) | 0.90 | 48 |
| fs | on | exact | 11.0% | 0 | — | 0.91 | — |
| fs | on | canonical:real | 18.2% | 0 | — | 0.85 | 45 |
| fs | on | relevant_state:oracle | 31.2% | 178 | 0 / 178 (0–2.1%) | 0.71 | 9 |
| fs | on | **relevant_state:real** | **28.8%** | 160 | **0 / 160** (0–2.3%) | 0.73 | 54 |
| fs | on | relevant_state:real-loose | 54.3% | 364 | 87 / 364 (20–29%) | 0.48 | 45 |

On the final code (commit `6a35103`, memory backend, 2026-12-05) `sql-small` gives
`relevant_state:real` 44.8% (0 / 205) with hints off and 47.4% (0 / 172) with hints on; without read
tracking 45 / 260 and 46 / 239 are wrong. Rerun 2026-12-06 with the corrected oracle (listing
tables reads `sql:schema:main`, not every table's rows), `relevant_state:oracle` gives 46.9%
(0 / 216) and 49.5% (0 / 190); the real counts reproduced exactly. An audit of every call in the
fs and SQL traces finds none that the real canonicalizers analyze more precisely than the oracle. The gain over this table comes from SQL canonicalizer
changes since the midpoint; the SQL-results fix does not change these numbers (checked with and
without it).

Exact-hit and executed-call mismatches are 0 in every cell. The same run against the real
TVCache server on a Perlmutter CPU node (`slurm/eval.sbatch`, job 60891246, which also passed
the memory/server parity test including the `:real` modes) reproduced every hit, fuzzy-hit and
false-hit count exactly; physical executions differed by at most 4 (adaptive snapshot timing).
Figures:
`docs/figures/midpoint/{hit_rates,false_hits,executions}.png`.

Findings:

1. **The real canonicalizers are safe on these workloads.** 0 false hits in 681 validated fuzzy
   hits across both workloads and both hint settings (pooled 95% upper bound 0.6%).
2. **They reach about 90% of the oracle's fuzzy hits.** SQL: 184 of 207 (hints off). fs: 186 of
   205. The remaining SQL gap is `sqlite_master` queries (27 misses), which read every table's
   schema and have no state key yet. The fs canonicalizer (as of the midpoint) marks exactly the
   same 447 `fs-small` calls eligible as the oracle. Its gap has two causes. (a) The generator writes config JSON unquoted
   (`echo {"debug":true,"level":5} > …`), which real bash brace-expands, so the canonicalizer
   rejects it and fuzzy lookup stops in 19 of 48 rollouts. Quoting the JSON raises
   `relevant_state:real` from 26.4% to 27.1% (hints off). (b) `ls` keeps the operand as typed
   unless it is known to be a directory (`ls ./x` prints `./x` for a file), splitting 2 of 9
   oracle canonical forms. `a && b` is not a cause: at the midpoint both treated chains as unknown.
   Both handle chains now (see "fs canonicalizer with `mkdir` and `&&`" below).
3. **The `-loose` variant of the real canonicalizers is as unsafe as the oracle's.** It drops
   read dependencies and gets 18–24% false hits, so read-dependency tracking, not
   canonicalization, is what makes fuzzy reuse correct.
4. **Fuzzy matching needs read-only declarations to save work.** Without hints, a 41% hit rate
   cuts SQL executions by 8% and a 26% hit rate cuts fs executions by 1%. With hints,
   `relevant_state:real` cuts executions by 42% (SQL) and 27% (fs), vs. 17% and 9% for `exact`.
5. **SQL analysis costs about 1 ms per call** (SQLGlot parse and label recovery); fs about 50 µs.
   This is small next to container tool latency but not next to an in-process SQLite query, so
   the report should give overhead per call next to tool time.

### Coverage on real benchmark text

`python -m fuzzytv.eval.coverage` runs the real canonicalizers over benchmark text without a
model. Gold queries and reference solutions are a proxy for model-written calls.

| Benchmark | Calls | Fuzzy-eligible reads | Known writes | Fall back to exact | Top reasons |
|---|---|---|---|---|---|
| SkyRL-SQL gold queries (653) | 653 | 96.6% | 0% | 3.4% | volatile (`'now'`, `random()`) |
| terminal-bench easy+medium `solution.sh` lines (146 tasks) | 2041 | 15.2% | 1.4% | 83.4% | `$VAR` expansion 342, `&&`/`;`/pipes 209, control chars 112, globs 85, `curl` 61, `apt-get` 51, `if/fi` 50, `mkdir` 36 |

Most SQL the benchmark uses is in the supported subset. Terminal solutions are mostly setup and
scripting, which falls back to exact, so fuzzy gains on terminal-bench will come from the agent's
exploratory reads (`cat`, `ls`), not from its writes. Supporting `mkdir`, `$VAR` with a known
environment, and `&&` sequences of supported commands are the largest next steps for fs coverage.

`mkdir` and `&&` chains (2026-12-01), measured on the current terminal-bench snapshot (176
easy+medium tasks with `solution.sh`, 2587 lines; the table above used 146): known writes rose
from 1.1% to 2.7% of lines and fallback to exact fell from 84.0% to 82.3%. Eligible reads stayed
at 14.5%. Most `&&` chains in reference solutions also contain `$VAR`, globs or unsupported
commands (`apt-get`, `curl`, `sed`), so they stay unknown; `$VAR` (396 lines) is the largest
remaining cause and needs an environment in `CallContext` (open question in `interfaces.md`).

### fs canonicalizer with `mkdir` and `&&` (2026-12-01)

Memory backend, adaptive snapshots, every rollout validated (Perlmutter debug job 62436918,
commit `baf15a1`). The server integration job for the same commit (62379608) passed all
integration tests, including memory/server parity for `canonical:real` and `relevant_state:real`
on fs and the terminal-mode test with `FsCanonicalizer`, so these counts carry over to the real
server; its server-backend eval run hit the one-hour limit and is not reported. `fs-large` is
`generate --kind fs --seed 1 --tasks 20 --rollouts 16`; the `-quoted` traces single-quote the
generator's JSON `echo` text, which real bash would otherwise brace-expand.

| trace | hints | exact | `relevant_state:oracle` | **`relevant_state:real`** | false / validated (real) | executions: exact → real |
|---|---|---|---|---|---|---|
| fs-small | off | 2.2% | 37.7% | **34.2%** | 0 / 246 | 770 → 760 |
| fs-small | on | 11.0% | 40.1% | **36.6%** | 0 / 222 | 699 → 503 |
| fs-small-quoted | off | 2.2% | 37.7% | **35.7%** | 0 / 258 | 770 → 760 |
| fs-small-quoted | on | 11.0% | 40.1% | **38.2%** | 0 / 234 | 699 → 491 |
| fs-large | off | 4.5% | 43.8% | **39.3%** | 0 / 1670 | 4792 → 4648 |
| fs-large | on | 17.1% | 47.2% | **42.8%** | 0 / 1596 | 4099 → 2858 |
| fs-large-quoted | off | 4.5% | 43.8% | **41.9%** | 0 / 1797 | 4792 → 4622 |
| fs-large-quoted | on | 17.1% | 47.2% | **45.3%** | 0 / 1720 | 4099 → 2736 |

0 false hits in every cell; the largest single cell (0 / 1797) bounds the false-hit rate below
0.21% (95% Wilson). The `relevant_state:oracle` column is from a rerun on 2026-12-06 (memory
backend, same traces; the `relevant_state:real` counts reproduced exactly). The oracle used to
label `cd dir && ls` unknown, which put it below the real canonicalizer once that analyzed chains
(37.9% vs. 39.3% on `fs-large`); it now labels the chain as reading `fs:dir:<dir>` and writing
`fs:cwd`, as `interfaces.md` specifies, and is an upper bound again. The real canonicalizer reaches
90–96% of it. The remaining gap is unquoted JSON, which real bash brace-expands and the
canonicalizer rejects (27 of 48 `fs-small` rollouts), and `ls` operands kept as typed.

Open evaluation work:
- collect SkyRL-SQL rollouts on Perlmutter GPUs, and terminal-bench rollouts on a Docker host;
- verl RL runs (reward, step time).

## Real workloads (from the TVCache paper)

The TVCache paper (arXiv 2602.10986, ICML 2026) evaluates on terminal-bench, SkyRL-SQL and
EgoSchema. Our proposal covers the first two.

| | Terminal | SQL |
|---|---|---|
| Benchmark | terminal-bench easy (51) and medium (95) | SkyRL-SQL, 653 questions |
| Our copy | `container-manager`: `tasks_easy_network_skip` (51), `tasks_medium_network_skip` (95) | `NovaSky-AI/SkyRL-SQL-653-data-newfmt` + `seeklhy/OmniSQL-datasets` |
| Model | Qwen3-4B-Instruct-2507 / Qwen3-14B | Qwen2.5-Coder-7B-Instruct |
| Rollouts per prompt | 8 | 5 |
| Tool call | Terminus-2 JSON keystroke batches into tmux | one `<sql>` per turn, at most 6 turns |
| State | every call treated as mutating | read-only (rolled-back transactions) |
| Paper hit rate | 14–25% | 33% |

**SkyRL-SQL collection** (`fuzzytv.eval.skyrl_sql`) reproduces SkyRL's text2sql environment and
training recipe. Sampling, stop strings, observation text and the turn/turns-left rules are taken
from `skyrl-gym` source. It is inference only. `--passes k` re-samples each question to approximate
repeated epochs; the policy does not change between passes as it would during training. Run:
`bash slurm/setup_skyrl_sql.sh` on a login node, then
`sbatch -A <account>_g -q regular slurm/collect_skyrl_sql.sbatch`.

**Pilot run** (job 60910257, 2026-11-06; one A100 node, 20 questions × 5 samples × 1 pass,
Qwen2.5-Coder-7B-Instruct): 100 rollouts, 334 SQL calls, 3.3 calls per rollout, 76 ended with a
solution and 24 at the turn limit. Collection took 4 minutes. Replay, every rollout validated:

| mode | hit rate | fuzzy hits | false / validated fuzzy | executions vs. `none` |
|---|---|---|---|---|
| exact (original TVCache) | 33.2% | 0 | — | 0.67 |
| canonical:real | 34.4% | 0 | — | 0.66 |
| relevant_state:real | 34.4% | 5 | 0 / 5 | 0.66 |

Exact TVCache's 33.2% matches the paper's 33% on this workload. Fuzzy matching adds little here
because no call mutates state, so only spelling differences can add hits (see the notes below).
The pilot's rewards were mis-scored (the prompt's example `<solution>` was counted); fixed
before the full run.

**Full run** (collection: GPU job 60910831, 2026-11-06, one A100 node, all 653 questions × 5
samples × 3 passes, 24 minutes; replay: CPU job 62716893, 2026-12-05, 28 minutes): 9,795 rollouts,
32,112 SQL calls, 3.3 calls per rollout, mean reward 0.28; 7,887 rollouts ended with a solution,
1,907 at the turn limit. Every rollout validated:

| mode | hit rate | exact hits | fuzzy hits | false / validated fuzzy | executions |
|---|---|---|---|---|---|
| none | 0% | 0 | 0 | — | 32,112 |
| exact (original TVCache) | 41.4% | 13,298 | 0 | — | 18,814 |
| canonical:real | 46.9% | 15,066 | 0 | — | 17,046 |
| **relevant_state:real** | **46.4%** | 11,749 | 3,143 | **0 / 3,143** | 17,220 |
| relevant_state:real-loose | 46.5% | 11,724 | 3,197 | 0 / 3,197 | 17,191 |

Exact reuse is higher than the paper's 33% because three passes over the same questions repeat
more queries. No call writes, so read tracking only matters for correctness of errors and the
gain over exact (+5.0 points, 4,700 fewer executions) is respelled queries.

The first replay of this trace (job 62711562, 46.8%) had 49 / 3,388 false fuzzy hits, none with
different rows: 39 errors whose message names an alias as typed (`no such column: T1.x` returned
for a query spelling it `pf.x`), 8 syntax errors from a keyword alias (`is`) that SQLGlot renamed,
and 2 valid results served to queries SQLite rejects (`LIMIT 5 ORDER BY ...`). Since commit
`6a35103`, only successful results are reused under a fuzzy key and statements SQLite cannot parse
are unknown (`docs/state-tracking.md`, "SQL results"). `canonical:real` has no success check, so
its exact-tree hits can still return another spelling's error text.

Notes from SkyRL's code that matter for caching:
- **Observation row order varies between processes.** Observations print a `frozenset` of rows,
  so the same query in the same state can print differently in different processes. Replay
  compares sorted rows.
- **The turns-left reminder is not part of the result.** Each observation ends with "You have N
  turns left". If a cached value included it, reuse at a different turn would be wrong. Our
  replay caches only the query result.
- **Because every call is stateless, relevant-state tracking adds nothing here.** Only
  canonicalization can add hits beyond `exact`.

**terminal-bench.** `rlhf_server/server.py` in container-manager exposes `/start`, `/execute`,
`/get_pane_logs`, `/fork`, `/test` and `/stop`.
- **The full pane comes back.** `/execute` returns only a status; output comes from
  `/get_pane_logs`, which returns the **entire tmux pane**, i.e. all earlier commands. A cached
  value is therefore not call-local unless the integration extracts per-command output. This
  confirms the risk in `docs/architecture.md`.
- **Docker is required.** Tasks need Docker Compose, which Perlmutter compute nodes lack (the
  paper used its own servers). Collection and replay therefore ran on a Linux Docker host (below).

### terminal-bench agent rollouts (2026-12-03)

Kevin's Docker sandbox and agent loop (`docs/terminal-bench.md`): Qwen2.5-Coder-7B-Instruct, the
11 selected easy tasks × 5 samples, temperature 0.6, up to 30 turns, one bash command per turn.
55 rollouts, 313 commands, 7 solved (hello-world 5, recover-obfuscated-files 2). 54 of 55
rollouts are distinct. (The first collection sent one seed with every request and produced
1–2 distinct rollouts per task; it is discarded.) Replay on the same host: memory backend,
adaptive snapshots, hints off, every rollout validated against an uncached reference run.

| mode | hit rate | exact hits | fuzzy hits | false / validated fuzzy | physical executions |
|---|---|---|---|---|---|
| none | — | — | — | — | 313 |
| exact (original TVCache) | 6.4% | 20 | 0 | — | 310 |
| canonical:real | 6.4% | 20 | 0 | — | 310 |
| **relevant_state:real** | **6.4%** | 20 | **0** | — | 310 |
| relevant_state:real-loose | 6.7% | 20 | 1 | 0 / 1 | 310 |

**No wrong values.** 0 false exact or fuzzy hits in 1565 validated calls. Every mismatch (11 per
mode, 16 in `exact`) is an uncached execution of a network command (`apt-get`, `pip`, `curl`)
whose progress output changes between runs, or a command after an `apt-get` that timed out in one
run and not the other. These measure environment nondeterminism, not cache errors.

**No fuzzy hits, because this agent writes scripts.** The fs canonicalizer marks 271 of 313
commands (87%) as unknown writes: multi-line commands (102; heredocs, comments, Python), `chmod`,
`./script.sh`, globs, `sudo`, redirections on `awk`/`python3`. An unknown write stops fuzzy lookup
for the rest of the rollout (`state-tracking.md`), and in 48 of 55 rollouts the *first* command is
one. Only 3 analyzable reads ever happen while fuzzy lookup is on. Splitting multi-line commands
into lines would not help: none of the 102 has every line analyzable. Analysis cost 25 µs per
call and changed no execution count, so on this workload the layer is safe and free but adds
nothing.

**Exact TVCache is also low** (6.4% vs. the paper's 14–25%). The paper used Terminus-2
keystroke batches, 8 rollouts per prompt and more tasks; with 5 samples of a 7B model writing
whole scripts, siblings rarely repeat a command verbatim. 17 of the 20 exact hits are one
`processing-pipeline` rollout repeating a sibling's first 14 commands; the other 3 are
`hello-world`'s single command.

### terminal-bench, Terminus-2 with Qwen3-4B (2026-12-04)

The paper's setup (`docs/terminal-bench.md`, Terminus mode): Qwen3-4B-Instruct-2507, 8 samples,
temperature 0.7, the easy tasks that built (40 of 51). 320 rollouts, 8,142 commands, 18 solved.
Docker replay on Kevin's host (2026-12-05; memory backend, adaptive snapshots, hints off, every
call validated against an uncached reference run; 1.3–1.5 h per mode, four modes in parallel):

| mode | hit rate | exact hits | fuzzy hits | false / validated fuzzy (95% CI) | mismatched executions | physical executions |
|---|---|---|---|---|---|---|
| exact (original TVCache) | 4.4% | 362 | 0 | — | 143 | 8080 |
| canonical:real | 4.6% | 373 | 0 | — | 106 | 8080 |
| **relevant_state:real** | **4.7%** | 359 | 23 | **0 / 23** (0–14%) | 103 | 8079 |
| relevant_state:real-loose | 5.2% | 357 | 63 | 10 / 63 (9–27%) | 103 | 8070 |
| **relevant_state:real-observed** | **5.7%** | 359 | 102 | **0 / 102** (0–3.6%) | — | 8064 |

`real-observed` (2026-12-06, same host and trace) measures what each unanalyzed command changed
instead of ending fuzzy reuse (`state-tracking.md`, "Observed writes"). It is the only mode above
`real-loose`'s hit rate, with no wrong hits; its mismatched-execution count was not in the log. The Docker
sandbox integration tests, including the probe's, passed on the same host first.

`real-loose`'s wrong hits are stale reads of files an unanalyzed command rewrote (e.g.
`cat results.txt` after `python3 airline_analysis.py`, `cat grid_transform.py`, `cat /app/data/*.DAT`).
False exact hits (9–11 per mode, 11 in `exact` itself) and mismatched executions are run-to-run
nondeterminism: `ls -la` timestamps, `apt`/`pip`/`wget`/`git` network output, `source`/`export`
of environment files, and a backgrounded `move N & E & S & W` race. `canonical:real` adds 11 exact
hits because respelled analyzable commands share a TVCache path.

Offline simulation with the real canonicalizer and state rules (`python -m fuzzytv.eval.ceiling`)
predicted 362 exact and 22 fuzzy hits:

| | share of calls |
|---|---|
| exact (TVCache) | 4.4% (362) |
| relevant_state:real | 4.7% (+22 fuzzy) |
| relevant_state:real-observed (replay, not simulated) | 5.7% (+102 fuzzy) |
| unsafe bound: unknown writes ignored | 7.1% (+216) |
| same command and cwd seen before in the task, any state | 76.2% |

250 of 320 rollouts run an unknown write (105 as their first command, half by their second); the
first one is usually `python3`, `echo`/`cat` heredocs into files, `sed -i`, `sudo`, `pip`, `git`.
The 76% of repeated commands are mostly `move N/S/E/W` in a maze game, `apt update`,
`conda create`, `tar -xzf`, `hdfs namenode -format`: their output depends on state outside any
parser's model, so no correct cache can reuse them. Exact reuse is also far below the paper's
20.2%: Qwen3-4B's sampled histories rarely match a sibling's verbatim.

The first replay attempt of the `relevant_state` modes aborted: replaying `ls -la` in a new
container changes the `..` mtime (the container's creation time), and a replay mismatch raised.
Now a mismatch turns fuzzy reuse off for that rollout only, and `ls -l` timestamps are ignored in
the check (`state-tracking.md`, rule 9).
