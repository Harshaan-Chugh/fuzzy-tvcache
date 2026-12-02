"""Run terminal-bench tasks on the Docker sandbox, without caching.

    python -m fuzzytv.terminal.tbench TASK_DIR [TASK_DIR ...] [--conformance]

For each task directory (Dockerfile, docker-compose.yaml, solution.sh,
run-tests.sh, tests/): build the image, optionally run the terminal contract
check in the task's working directory, run solution.sh as one command in a
fresh sandbox, copy run-tests.sh and tests/ to /tests as terminal-bench does,
and run the tests. Prints one JSON line per task. A task is usable when
`tests_passed` is true.

On an ARM machine, set DOCKER_DEFAULT_PLATFORM=linux/amd64 for x86-only images.
"""

import argparse
import asyncio
import json
import re
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

from fuzzytv.interfaces import decode_result
from fuzzytv.terminal.conformance import check_terminal_sandbox
from fuzzytv.terminal.docker import docker_checked, docker_sandbox_class
from fuzzytv.terminal.sandbox import BashCall

TEST_DIR = "/tests"


def compose_services(task_dir: Path) -> list[str]:
    """Service names in the task's docker-compose.yaml (two-space indented keys)."""
    compose = task_dir / "docker-compose.yaml"
    text = compose.read_text() if compose.exists() else ""
    block = re.search(r"^services:\n((?:[ \t]+.*\n?|\n)*)", text, re.M)
    return re.findall(r"^  ([\w.-]+):", block.group(1), re.M) if block else []


def task_timeout(task_dir: Path, field: str, default: float) -> float:
    found = re.search(rf"^{field}:\s*([\d.]+)", (task_dir / "task.yaml").read_text(), re.M)
    return float(found.group(1)) if found else default


def task_instruction(task_dir: Path) -> str:
    """The `instruction: |-` block of task.yaml (no YAML dependency)."""
    found = re.search(r"^instruction:\s*\|-?\n((?:[ \t]+.*\n|[ \t]*\n)*)",
                      (task_dir / "task.yaml").read_text(), re.M)
    if found is None:
        raise ValueError(f"{task_dir}: no block instruction in task.yaml")
    return textwrap.dedent(found.group(1)).strip()


def task_usable(task_dir: Path) -> str | None:
    """Why the task can't run on the Docker sandbox, or None if it can."""
    services = compose_services(task_dir)
    if services != ["client"]:
        return f"unsupported compose services: {services}"
    if not (task_dir / "solution.sh").exists():  # solution.yaml tasks script tmux keystrokes
        return "no solution.sh"
    return None


async def run_tests(sandbox: Any, task_dir: Path, timeout: float) -> tuple[bool, str]:
    """Copy the task's tests to /tests as terminal-bench does and run them."""
    await docker_checked("exec", sandbox.env_id, "mkdir", "-p", TEST_DIR)
    await docker_checked("cp", str(task_dir / "run-tests.sh"), f"{sandbox.env_id}:{TEST_DIR}/")
    if (task_dir / "tests").is_dir():
        await docker_checked("cp", f"{task_dir / 'tests'}/.", f"{sandbox.env_id}:{TEST_DIR}/")
    sandbox.timeout_seconds = timeout
    value = await sandbox.execute(BashCall(f"TEST_DIR={TEST_DIR} bash {TEST_DIR}/run-tests.sh"))
    result = decode_result(value)
    return bool(result and result.exit_code == 0), result.output if result else value


async def build_task_image(task_dir: Path) -> str:
    tag = f"fuzzytv-tb-{task_dir.name.lower()}"
    await docker_checked("build", "-q", "-t", tag, str(task_dir))
    return tag


async def run_task(task_dir: Path, conformance: bool = False) -> dict[str, Any]:
    report: dict[str, Any] = {"task": task_dir.name}
    start = time.perf_counter()
    problem = task_usable(task_dir)
    if problem:
        return {**report, "error": problem}
    try:
        image = await build_task_image(task_dir)
    except RuntimeError as error:
        return {**report, "error": str(error)}
    report["build_seconds"] = round(time.perf_counter() - start, 1)

    agent_timeout = task_timeout(task_dir, "max_agent_timeout_sec", 900)
    test_timeout = task_timeout(task_dir, "max_test_timeout_sec", 180)
    sandbox_class = docker_sandbox_class(image, timeout_seconds=agent_timeout)
    if conformance:
        probe = sandbox_class(task_name=task_dir.name)
        await probe.start()
        workdir = probe.cwd
        await probe.stop()
        try:
            await check_terminal_sandbox(sandbox_class, BashCall, workdir=workdir)
            report["conformance"] = "ok"
        except AssertionError as error:
            report["conformance"] = str(error)

    sandbox = sandbox_class(task_name=task_dir.name)
    await sandbox.start()
    try:
        report["workdir"] = sandbox.cwd
        solution = (task_dir / "solution.sh").read_text()
        value = await sandbox.execute(BashCall(solution))
        result = decode_result(value)
        report["solution_exit"] = result.exit_code if result else value[:200]

        report["tests_passed"], output = await run_tests(sandbox, task_dir, test_timeout)
        if not report["tests_passed"]:
            report["test_output_tail"] = output[-500:]
    finally:
        await sandbox.stop()
    report["seconds"] = round(time.perf_counter() - start, 1)
    return report


async def _main(task_dirs: list[Path], conformance: bool) -> int:
    failures = 0
    for task_dir in task_dirs:
        report = await run_task(task_dir, conformance)
        failures += not report.get("tests_passed")
        print(json.dumps(report), flush=True)
    return failures


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fuzzytv.terminal.tbench")
    parser.add_argument("task_dirs", nargs="+", type=Path)
    parser.add_argument("--conformance", action="store_true",
                        help="also run check_terminal_sandbox in each task image")
    args = parser.parse_args(argv)
    sys.exit(1 if asyncio.run(_main(args.task_dirs, args.conformance)) else 0)


if __name__ == "__main__":
    main()
