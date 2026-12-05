# Final results (evaluation section)

Author: Rohan Shankar. Poster: `final-poster.pdf` (source `final-poster.html`; re-export as in
`midpoint/README.md`). Full tables and commands: `docs/evaluation.md`.

## Since the midpoint

At the midpoint we had shown, on generated SQL and shell traces, that keying a read on its
canonical text plus the versions of the state it reads gives several times TVCache's hit rate with
no wrong results. Since then we moved to real agents. Kevin built a Docker sandbox for
terminal-bench in which each command returns its own output, exit code and working directory, with
`docker commit` snapshots so TVCache can resume rollouts. We connected it to the cache's terminal
mode. Etienne extended the shell canonicalizer to `mkdir` and `&&` chains. We added replay
checks: when TVCache rebuilds a container, each replayed result is compared with what the rollout
saw, and any drift (other than `ls -l` timestamps, which no reusable command reads) turns fuzzy
reuse off for that rollout. We collected two sets of real rollouts: a bash agent
(Qwen2.5-Coder-7B, 55 rollouts) and the TVCache paper's setup, Terminus-2 with Qwen3-4B, 8 samples
on 40 easy tasks (320 rollouts, 8,142 commands).

The results have two parts. On workloads that interleave reads with unrelated writes, our cache
reaches 39–45% hit rates against TVCache's 4.5–20% (up to 8.7×) with 0 wrong hits in every run,
while the same lookup without read tracking returns 18–24% wrong results. On real terminal-bench
agents the gain is small: TVCache's exact reuse is 4.4% and ours 4.7%, still with 0 wrong hits,
while without read tracking 10 of 63 fuzzy hits (16%) are wrong. 76% of commands repeat an
earlier one, but they are mostly installs, scripts and game moves whose output depends on state no
parser can see, and 250 of 320 rollouts run such a command early, so fuzzy reuse turns off. Even an
unsafe cache that ignored them would add only 2.7 points. So read tracking is what makes fuzzy reuse
correct, and its benefit depends on how much of an agent's work is analyzable reads.

## Results

Generated traces (memory backend; confirmed on the real TVCache server), hit rate:

| workload | hints | exact (TVCache) | ours | oracle | wrong fuzzy hits: ours | without read tracking |
|---|---|---|---|---|---|---|
| SQL | off | 5.9% | 40.8% | 45.2% | 0 / 184 | 45 / 256 |
| SQL | on | 20.1% | 44.8% | 47.8% | 0 / 151 | 46 / 231 |
| shell (fs-large) | off | 4.5% | 39.3% | 37.9% | 0 / 1,670 | — |
| shell (fs-large) | on | 17.1% | 42.8% | 41.4% | 0 / 1,596 | — |

Wrong hits without read tracking on shell are from fs-small (87 / 386 and 87 / 364).

Real agent rollouts:

| workload | calls | exact | ours | wrong | source |
|---|---|---|---|---|---|
| SkyRL-SQL, Qwen2.5-Coder-7B, 20 questions × 5 (pilot) | 334 | 33.2% | 34.4% | 0 | container-free replay |
| terminal-bench, Qwen2.5-Coder-7B bash agent | 313 | 6.4% | 6.4% | 0 / 1,565 validated | Docker replay (Linux host) |
| terminal-bench, Qwen3-4B Terminus-2 | 8,142 | 4.4% | 4.7% | 0 / 23 fuzzy | Docker replay (Linux host) |

Qwen3-4B Docker replay on Kevin's Linux machine (not Perlmutter, which has no Docker), all four modes
(2026-12-05), every call validated against an uncached run:

| mode | hit rate | exact hits | fuzzy hits | wrong fuzzy hits | physical executions |
|---|---|---|---|---|---|
| exact (TVCache) | 4.4% | 362 | 0 | — | 8,080 |
| canonical:real | 4.6% | 373 | 0 | — | 8,080 |
| **ours** (relevant_state:real) | **4.7%** | 359 | 23 | **0 / 23** | 8,079 |
| ours without read tracking | 5.2% | 357 | 63 | 10 / 63 (16%) | 8,070 |

Without read tracking the wrong hits are real stale reads: for example `cat results.txt` returning
the file's old contents after `python3 airline_analysis.py` rewrote it. The 9–11 exact hits per mode
that differ from the uncached run (TVCache's own mode included) are outputs that change between
runs anyway: `ls -la` timestamps, `pip install` progress, a backgrounded `move` race.

The offline simulation (`python -m fuzzytv.eval.ceiling trace.json`) applies the same canonicalizer
and state rules without containers; it predicted 362 exact and 22 fuzzy hits. Qwen3-4B ceiling:

| | share of calls |
|---|---|
| exact (TVCache) | 4.4% |
| ours | 4.7% |
| unsafe bound (unknown writes ignored) | 7.1% |
| same command in the same directory, any state | 76.2% |

Pending: the full SkyRL-SQL replay (Perlmutter job 60910831); replace the pilot row when it lands.
