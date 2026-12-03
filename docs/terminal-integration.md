# Terminal-cache integration handoff

Author: Harshaan Chugh.

This slice joins Kevin's terminal adapter, Etienne's filesystem canonicalizer, and the
relevant-state executor. Rohan owns workload collection/replay in the evaluation runner,
four-mode benchmarks, figures, and final experimental reporting. These tests are fixed-trace
correctness checks; they do not run an agent, measure RL reward, or establish a speedup.

## Constructing a terminal executor

The Docker host needs the repository's pinned TVCache client/server, Python development
dependencies, a working Docker CLI/daemon, and the selected task image. Use a dedicated server.
The terminal contract and supported environment are in `interfaces.md` and
`terminal-bench.md`. Every command gets a fresh shell; files and logical cwd persist.
Only supported single-container, non-interactive tasks are covered.

```python
from fuzzytv.cache import RelevantStateExecutor
from fuzzytv.fs import FsCanonicalizer
from fuzzytv.interfaces import CacheScope
from fuzzytv.terminal import BashCall, docker_sandbox_class

# Supply the immutable image ID and its actual initial working directory.
sandbox_class = docker_sandbox_class(image_id, workdir=initial_cwd)
executor = RelevantStateExecutor(
    sandbox_class,
    BashCall,
    task_id,
    canonicalizer=FsCanonicalizer(),
    scope=CacheScope(image_id, "fs-terminal-reliability-v2"),
    command_results=True,
    initial_cwd=initial_cwd,
    host=cache_host,
    port=cache_port,
)

async with executor:
    history = []
    for command in commands:
        history.append(BashCall(command))
        value = await executor.lookup_or_execute(history.copy())
        # decode_result(value) exposes output, exit_code and logical cwd.
        # executor.last_decision identifies exact, fuzzy or executed results.
```

Task ID must also isolate initial state for upstream exact lookup. Policy version must
identify canonicalization, dependencies, eligibility and output format. Pass every logical call
in order, including exact/fuzzy hits. Canonical strings are never executed.

## Correctness checks

Run `pytest -q` for the server-free suite. Integration resources are explicitly opt-in,
including Docker contract tests, so having Docker installed does not start containers during
the unit run.

With a dedicated running TVCache server:

```bash
pytest -q -s --run-tvcache-integration \
    tests/integration/test_cache_integration.py \
    tests/integration/test_docker_sandbox.py \
    tests/integration/test_terminal_integration.py
```

On Perlmutter, `slurm/cache-integration.sbatch` runs server checks on a compute node.
The reference Bash variant needs bubblewrap/user namespaces. Docker variants skip without
a daemon; a successful Bash run does not establish Docker compatibility.

The combined regressions cover:

- Unrelated mutations preserve a read's key; relevant mutations force a miss.
- `mkdir`, read-only `&&` chains, and compound writes use the production canonicalizer.
- Failed chains preserve partial filesystem/cwd effects and conservatively disable reuse.
- Unsupported commands disable fuzzy reuse; failed understood reads do not.
- Exact/fuzzy hits update logical cwd without advancing the live sandbox.
- A later miss restores files/cwd, checks replay results, and observes lineage only once.
- A divergent replay aborts before the divergent result or subsequent calls are cached.
- Cancellation and failed timeout recovery discard uncertain environments.

Every ordinary result is compared against an independent fresh sandbox executing the original
commands, including output, exit status and cwd. Policy and reference execution are separate.
The result digest guards detect replay drift but do not prove equality of live file contents.

## One selected task image

Keep the advisor's task repository outside this repository, preferably under scratch.
Set `FUZZYTV_TASK_DIR` to a supported task such as `hello-world`. Its Dockerfile and metadata
are used unchanged. The test builds the image, checks the terminal contract, and runs a
short fixed trace in both upstream exact and relevant-state modes:

```bash
export FUZZYTV_TASK_DIR=/path/to/container-manager/tasks_easy_network_skip/hello-world
pytest -q -s --run-tvcache-integration \
    tests/integration/test_terminal_task.py
```

The trace creates a private directory in the task image's working directory. It checks
unrelated/relevant mutations, conditional writes, cached cwd, snapshot replay, partial failure
and unsupported-command fallback. Each JSON progress line names the task, mode and decision
sequence. The trace does not solve or score the original benchmark task. Test-owned snapshots
are removed after live containers close; the reusable base image is kept.

Real model rollouts from Kevin's collector are a separate input to Rohan's evaluation.
The runner will need its own `terminal-bench` backend and terminal-result/context handling.
No files under `src/fuzzytv/eval/` are changed by this integration slice.

## Contribution review

The contribution consists of a Python wrapper around the pinned upstream executor: exact
lookup first, then the value-only secondary index, with upstream handling sandbox acquisition,
replay, insertion and snapshots. The reliability changes add pre-insertion replay verification,
strict terminal-entry acceptance, and cancellation/recovery cleanup.

The wrapper uses the pinned private `_execute_and_insert` hook to identify the physical replay
suffix without copying upstream source. Any upstream API change needs integration review.
Neither upstream submodule nor the StateTracker algorithm is modified. A contribution PR
should include unit results, real-server results, Docker-runtime provenance, and the selected
task-image trace. Runtime-specific skips or compatibility-engine results must be reported
separately from a run against an actual Docker daemon.

## Verification for this review

The server-free suite completed with **571 passed, 24 skipped, 1 expected failure**.
The expected failure is the pre-existing stretch goal for safe SQL table-alias normalization.

| Check | Result | Compute evidence |
|---|---|---|
| Cache/server, adapter contract, combined terminal traces and selected task | 10 passed | Job 62470666 |
| Final live cancellation and snapshot-cleanup checks, plus combined traces | 6 passed | Job 62471028 |
| Existing memory/server parity across SQL/fs, snapshot policies and read hints | All 8 parameter cases verified | Jobs 62470461 and 62471097 |

The first parity job reached its 10-minute allocation after five cases had completed.
Only its three remaining cases were rerun; all three passed in job 62471097. Per-job counts
overlap where a changed integration fixture was retested, and are not a count of unique tests.
Logs are under `$SCRATCH/fuzzy-tvcache/{integration,terminal-containers,server-parity}/<job-id>/`.

Container validation used Podman 5.8.2 through a temporary Docker-CLI compatibility launcher
with networking/cgroups disabled and transient node-local image layers. This exercised the
production adapter code but was **not** a run against a Docker daemon.
The benchmark task source was container-manager-public commit
`51a90bb0154b9c0b4246fb47e1d15f53def9699b`, task `hello-world`.
Its fixed traces passed in upstream exact and relevant-state modes with independent output,
exit-status and cwd comparison. The native Docker commands above remain the reproduction
instructions for a Docker-capable host.
