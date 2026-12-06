# terminal-bench on Docker (owner: Kevin)

`fuzzytv.terminal.docker_sandbox_class(image)` is the terminal environment adapter. It is an
ordinary upstream `Sandbox` that meets the terminal contract (R1–R6 in `interfaces.md`), so it
plugs into `RelevantStateExecutor(command_results=True, initial_cwd=...)` with `BashCall`.

## How it works

- A live sandbox is one container of the task image running `sleep infinity`, with a fixed host
  name.
- Each command runs as `docker exec -w <cwd> ... bash -c` with `LC_ALL=C`, `TERM=dumb`,
  `COLUMNS=80`. Its stdout and stderr share one pipe. An EXIT trap reports the exit status and
  `$PWD` on a separate stream, so nothing is parsed out of the output (R2–R4).
- A snapshot is `docker commit`, as in container-manager's fork pipeline. The cwd is stored as
  the image label `fuzzytv.cwd`, so the task's filesystem is unchanged (R5). `stop()` removes
  containers and snapshot images.
- A command that exceeds the timeout returns `Failed to execute: timed out`, and the container is
  restarted to kill it. Files and cwd are kept (R1).

Why not container-manager's tmux server: `/get_pane_logs` returns the whole pane (not
call-local), and `/execute` rewrites multi-line commands with ` && `. The adapter runs the same
task images with the same snapshot mechanism and none of those problems.

Differences from the tmux environment an agent normally sees:

- Each command gets a fresh shell, so `export`, `source`, aliases and background jobs don't
  carry over to the next call. Persisting them would need the environment in `CallContext`,
  which is still an open question in `interfaces.md`. Commands that use them analyze as unknown,
  so the gap costs fidelity, not correctness.
- No TTY: interactive programs (`vim`, `less`, prompts) get EOF on stdin.
- Single-container tasks only (`docker-compose.yaml` with just the `client` service). Compose
  volumes for logs are not mounted.

## Setup

Any machine with Docker (Docker Desktop works for testing; Perlmutter compute nodes have no
Docker). Task directories come from the advisor's container-manager
(`bhaskar792/container-manager-public`, `tasks_easy_network_skip/`). Keep the clone outside
this repo.

```bash
git clone --depth 1 https://github.com/bhaskar792/container-manager-public $SCRATCH/cm
# On Apple Silicon, task images are x86-only:
export DOCKER_DEFAULT_PLATFORM=linux/amd64
python -m fuzzytv.terminal.tbench --conformance $SCRATCH/cm/tasks_easy_network_skip/hello-world
```

For each task this builds the image, runs `check_terminal_sandbox` in the task's working
directory, runs `solution.sh` as one command with no caching, copies `run-tests.sh` and `tests/`
to `/tests` as terminal-bench does, and runs the tests. It prints one JSON line per task.

Tests: `tests/integration/test_docker_sandbox.py` (contract, timeout, failure cases) and the
`docker` variant of `tests/integration/test_terminal_integration.py` (rollouts through
`RelevantStateExecutor` and a real TVCache server). Both skip without a Docker daemon.

## Selected tasks

Source: `tasks_easy_network_skip/` (51 tasks). A task is usable when it has a single `client`
service and a `solution.sh`. Seven tasks (e.g. `fix-permissions`, `fix-git`, `broken-python`)
ship `solution.yaml` instead, and four use several compose services (`ancient-puzzle`,
`debug-long-program`, `security-vulhub-minio`, `sql-injection-attack`); the runner reports both
as unsupported.

Verified on 2026-12-01/02 (Docker Desktop, amd64 emulation): `check_terminal_sandbox` passes in
the task image, `solution.sh` exits 0 with no caching, and the task's tests pass. Wall time
includes the image build.

| Task | Contract | Solution | Tests | Wall time |
|---|---|---|---|---|
| `hello-world` | ok | 0 | pass | 17 s |
| `jq-data-processing` | ok | 0 | pass | 32 s |
| `csv-to-parquet` | ok | 0 | pass | 46 s |
| `heterogeneous-dates` | ok | 0 | pass | 61 s |
| `jsonl-aggregator` | ok | 0 | pass | 35 s |
| `analyze-access-logs` | ok | 0 | pass | 19 s |
| `pandas-etl` | ok | 0 | pass | 35 s |
| `processing-pipeline` | ok | 0 | pass | 26 s |
| `sha-puzzle` | ok | 0 | pass | 23 s |
| `schedule-vacation` | ok | 0 | pass | 94 s |
| `recover-obfuscated-files` | ok | 0 | pass | 20 s |

These 11 tasks are the selected set for rollout collection. Task images are large (Python/ML
base images); use a host with plenty of disk and remove the `fuzzytv-tb-*` images between
batches.

## Collecting agent rollouts

`python -m fuzzytv.terminal.rollouts` records agent rollouts on these tasks as harness traces
for the eval, in the same way `fuzzytv.eval.skyrl_sql` does for SQL. The agent is a minimal loop
over any OpenAI-compatible endpoint (e.g. `vllm serve`):

- The model gets the task instruction and answers each turn with one ```` ```bash ```` block, or
  `TASK_COMPLETE` when it's done.
- The command runs in the Docker sandbox. The model sees the exit code, the cwd and the output,
  cut to 4000 characters.
- The prompt keeps the system message, the task and the 12 most recent turns.
- An episode ends on `TASK_COMPLETE`, after 30 turns, or on a model error. The task's tests then
  give the reward (1 = pass).

Defaults follow the SkyRL-SQL collection: 5 samples per task, temperature 0.6, top-p 0.95.
Terminal-bench's Terminus-2 agent types keystrokes into tmux, so it can't use this sandbox. This
loop is the closest equivalent that does.

```bash
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --port 8000 --max-model-len 32768 &
python -m fuzzytv.terminal.rollouts $SCRATCH/cm/tasks_easy_network_skip/{hello-world,...} \
    --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-Coder-7B-Instruct \
    --samples 5 --passes 1 --concurrency 4 --out $OUT/tbench-qwen7b.json
```

`--agent terminus` uses the response format of terminal-bench's Terminus-2 agent, which the
TVCache paper used: each turn is a JSON object with `analysis`, `plan`, `commands` (a list of
`{"keystrokes", "duration"}`) and `task_complete`. Keystrokes are typed in order and each newline
submits a command, which runs as one call; multi-line keystrokes run line by line unless a line
continues (heredoc, open quote, `\`, compound command). Control keys such as `C-c` clear the typed
text. The model sees the turn's output as a terminal shows it (`cwd$ command`, then output, cut to
10000 bytes), and must confirm `task_complete` on the next turn. Default temperature 0.7, as in
Terminus-2. Paper setup (TVCache, Table 1): Qwen3-4B-Instruct-2507, 8 rollouts per task, all
easy tasks; it reports a 20.2% exact hit rate there.

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000 --max-model-len 32768 &
python -m fuzzytv.terminal.rollouts $SCRATCH/cm/tasks_easy_network_skip/*/ \
    --agent terminus --base-url http://localhost:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507 \
    --samples 8 --passes 1 --concurrency 8 --out $OUT/tbench-terminus-qwen3-4b.json
```

It produces two files:

- `tbench-qwen7b.json` is a `Workload` of kind `terminal-bench`. It has one task per
  terminal-bench task, with `initial_state` = task, image and workdir. Each rollout is a list of
  bash `Step`s (`oracle` is null), and each step records the cwd the command ran in.
- `tbench-qwen7b.json.rollouts.jsonl` holds every trajectory's messages, commands, stop reason,
  reward and wall time.

The progress log prints one JSON line per finished rollout.

`--seed` gives rollout (pass p, sample s) the sampling seed `seed + 1000 * p + s`. Before
2026-12-03 every request carried the same seed, and vLLM then returns the same sample for the
same prompt: the first `tbench-qwen7b` collection has only 1–2 distinct rollouts per task. Recollect
before using it for hit rates.

## Replaying traces in the eval

The eval's `terminal-bench` sandbox is this adapter with operation counts. Missing task images
are built from `$FUZZYTV_TBENCH_TASKS/<task>`. Values are encoded `CommandResult`s, so
`relevant_state` modes run the executor's terminal mode (cwd from results, starting at the
trace's `workdir`). There are no oracle analyses for agent traces: use the `real` and
`real-loose` canonicalizers, with read-only hints off.

```bash
export DOCKER_DEFAULT_PLATFORM=linux/amd64 FUZZYTV_TBENCH_TASKS=$SCRATCH/cm/tasks_easy_network_skip
python -m fuzzytv.eval run $OUT/tbench-qwen7b.json --latency-scale 0 --read-only-hints off \
    --modes none exact canonical:real relevant_state:real relevant_state:real-loose \
    --out $OUT --name tbench-replay --plot
```

`relevant_state:real-observed` is `relevant_state:real` with writes of unanalyzed commands measured
in the container instead of ending fuzzy reuse (`state-tracking.md`, "Observed writes"). It costs two
filesystem listings per such command. Check the probe first with
`pytest -q tests/integration/test_docker_sandbox.py`.

Snapshot images are removed after each task. Real commands are not always deterministic
(timestamps, download progress), so the summary's `mismatched_executions` (a reference run
disagreeing with an uncached execution) is the noise floor for the false-hit count.

Tests: `tests/unit/test_tbench_rollouts.py` uses a scripted model and a fake sandbox. An end-to-end
check against Docker with a stub endpoint on `hello-world` (2 samples) recorded 3 commands per
rollout, and both rollouts passed the task's tests.
