# Final results (evaluation section)

Author: Rohan Shankar. Poster: `final-poster.pdf` (source `final-poster.html`; re-export as in
`midpoint/README.md`). Full tables and commands: `docs/evaluation.md`.

## Since the midpoint

At the midpoint we had shown, on generated SQL and shell traces, that keying a read on its
canonical text plus the versions of the state it reads gives several times TVCache's hit rate with
no wrong results. Since then we moved to real agents. Kevin built a Docker sandbox for
terminal-bench in which each command returns its own output, exit code and working directory, with
`docker commit` snapshots so TVCache can resume rollouts. We connected it to the cache's terminal
mode. Etienne extended the shell canonicalizer to `mkdir` and `&&` chains. For commands it still
can't analyze, the sandbox now lists the container's filesystem before and after and versions
exactly what changed, instead of ending fuzzy reuse for the rollout. We added replay
checks: when TVCache rebuilds a container, each replayed result is compared with what the rollout
saw, and any drift (other than `ls -l` timestamps, which no reusable command reads) turns fuzzy
reuse off for that rollout. We collected three sets of real rollouts: SkyRL-SQL on Perlmutter GPUs
(Qwen2.5-Coder-7B, 15 samples on all 653 questions: 9,795 rollouts, 32,112 queries), a terminal
bash agent (Qwen2.5-Coder-7B, 55 rollouts) and the TVCache paper's terminal setup, Terminus-2 with
Qwen3-4B, 8 samples on 40 easy tasks (320 rollouts, 8,142 commands). The SkyRL-SQL replay found 49
wrong fuzzy hits, all SQL errors: SQLite error messages name aliases as typed, and SQLGlot accepts
some SQL that SQLite rejects. We now reuse a result across spellings only if it succeeded and
SQLite parses the query, which removed all 49.

The results have three parts. On workloads that interleave reads with unrelated writes, our cache
reaches 39–47% hit rates against TVCache's 4.5–20% (up to 8.7×) with 0 wrong hits in every run,
while the same lookup without read tracking returns 17–24% wrong results. On the real SkyRL-SQL
agent, whose queries never write, respelled queries raise reuse from 41.4% to 46.4% of 32,112
calls, with 0 wrong of 3,143 fuzzy hits. On real terminal-bench agents the gain is small:
TVCache's exact reuse is 4.4% and ours 5.7%, with 0 wrong of 102 fuzzy hits, while without read
tracking 10 of 63 fuzzy hits (16%) are wrong. 250 of 320 rollouts run a command no parser can
analyze, usually early; treating it as an unknown write turned fuzzy reuse off and gave only 4.7%.
Measuring what such a command actually changed in the container's filesystem keeps fuzzy reuse on
and raised it to 5.7%. 76% of commands repeat an earlier one, but they are mostly installs,
scripts and game moves whose output depends on state outside the filesystem paths they name, so no
correct cache reuses them. So read tracking is what makes fuzzy reuse correct, and its benefit
depends on how much of an agent's work is analyzable reads.

## Results

Generated traces (memory backend; shell also confirmed on the real TVCache server; SQL rerun on
the final code, 2026-12-05), hit rate:

| workload | hints | exact (TVCache) | ours | oracle | wrong fuzzy hits: ours | without read tracking |
|---|---|---|---|---|---|---|
| SQL | off | 5.9% | 44.8% | 46.9% | 0 / 205 | 45 / 260 |
| SQL | on | 20.1% | 47.4% | 49.5% | 0 / 172 | 46 / 239 |
| shell (fs-large) | off | 4.5% | 39.3% | 43.8% | 0 / 1,670 | — |
| shell (fs-large) | on | 17.1% | 42.8% | 47.2% | 0 / 1,596 | — |

Wrong hits without read tracking on shell are from fs-small (87 / 386 and 87 / 364). The oracle
labels each generated call with its true reads and writes; on 2026-12-06 we fixed two labels that
were coarser than our canonicalizers (`cd dir && ls`, and listing tables, which reads only the
schema) and reran it. Every call is now analyzed at least as precisely by the oracle as by ours.

Real agent rollouts:

| workload | calls | exact | ours | wrong | source |
|---|---|---|---|---|---|
| SkyRL-SQL, Qwen2.5-Coder-7B, 653 questions × 15 | 32,112 | 41.4% | 46.4% | 0 / 3,143 fuzzy | container-free replay (Perlmutter) |
| terminal-bench, Qwen2.5-Coder-7B bash agent | 313 | 6.4% | 6.4% | 0 / 1,565 validated | Docker replay (Linux host) |
| terminal-bench, Qwen3-4B Terminus-2 | 8,142 | 4.4% | 5.7% | 0 / 102 fuzzy | Docker replay (Linux host) |

Qwen3-4B Docker replay on Kevin's Linux machine (not Perlmutter, which has no Docker), every call
validated against an uncached run (first four modes 2026-12-05, measured writes 2026-12-06):

| mode | hit rate | exact hits | fuzzy hits | wrong fuzzy hits | physical executions |
|---|---|---|---|---|---|
| exact (TVCache) | 4.4% | 362 | 0 | — | 8,080 |
| canonical:real | 4.6% | 373 | 0 | — | 8,080 |
| ours, unknown writes end fuzzy reuse (relevant_state:real) | 4.7% | 359 | 23 | 0 / 23 | 8,079 |
| ours without read tracking | 5.2% | 357 | 63 | 10 / 63 (16%) | 8,070 |
| **ours, measured writes** (relevant_state:real-observed) | **5.7%** | 359 | 102 | **0 / 102** | 8,064 |

Without read tracking the wrong hits are real stale reads: for example `cat results.txt` returning
the file's old contents after `python3 airline_analysis.py` rewrote it. The 9–11 exact hits per mode
that differ from the uncached run (TVCache's own mode included) are outputs that change between
runs anyway: `ls -la` timestamps, `pip install` progress, a backgrounded `move` race.

The offline simulation (`python -m fuzzytv.eval.ceiling trace.json`) applies the same canonicalizer
and state rules without containers; it predicted 362 exact and 22 fuzzy hits. Qwen3-4B ceiling:

| | share of calls |
|---|---|
| exact (TVCache) | 4.4% |
| ours, unknown writes end fuzzy reuse | 4.7% |
| ours, measured writes (replay) | 5.7% |
| unsafe bound (unknown writes ignored) | 7.1% |
| same command in the same directory, any state | 76.2% |

SkyRL-SQL full replay (2026-12-05, Perlmutter CPU job 62716893; trace from GPU job 60910831),
every call validated against direct execution:

| mode | hit rate | exact hits | fuzzy hits | wrong fuzzy hits | physical executions |
|---|---|---|---|---|---|
| exact (TVCache) | 41.4% | 13,298 | 0 | — | 18,814 |
| canonical:real | 46.9% | 15,066 | 0 | — | 17,046 |
| **ours** (relevant_state:real) | **46.4%** | 11,749 | 3,143 | **0 / 3,143** | 17,220 |
| ours without read tracking | 46.5% | 11,724 | 3,197 | 0 / 3,197 | 17,191 |

SkyRL-SQL queries never write, so read tracking changes little here; the gain is respelled
queries. Before the fix (job 62711562) ours reached 46.8% with 49 / 3,388 wrong, all errors
reused across spellings. `canonical:real` keys TVCache's exact tree on canonical text with no
success check, so it can still return an error that names another spelling's alias.
