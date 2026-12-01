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
