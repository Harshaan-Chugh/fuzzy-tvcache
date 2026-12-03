"""Collect agent rollouts on terminal-bench tasks as harness traces (for the eval).

    python -m fuzzytv.terminal.rollouts TASK_DIR [TASK_DIR ...] \\
        --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-Coder-7B-Instruct \\
        --samples 5 --passes 1 --out $OUT/tbench.json

The agent is a minimal loop, like `fuzzytv.eval.skyrl_sql`: the model sees the
task instruction, answers with one ```bash block per turn (or TASK_COMPLETE),
the command runs in the Docker sandbox, and the observation (exit code, cwd,
output) goes back as the next user message. When the episode ends the task's
own tests give the reward. Any OpenAI-compatible endpoint works (e.g.
`vllm serve`).

Output: a harness trace (`Workload`, kind "terminal-bench") with one rollout
per trajectory and one bash `Step` per executed command, plus
`<out>.rollouts.jsonl` with the messages, stop reason and reward of each.
"""

import argparse
import asyncio
import json
import re
import time
import urllib.request
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fuzzytv.eval.workloads import Step, Task, Workload
from fuzzytv.interfaces import bash_call, decode_result
from fuzzytv.terminal.docker import docker_sandbox_class
from fuzzytv.terminal.sandbox import BashCall
from fuzzytv.terminal.tbench import (
    build_task_image,
    run_tests,
    task_instruction,
    task_timeout,
    task_usable,
)

MAX_TURNS = 30
COMMAND_TIMEOUT = 120.0
MAX_OBSERVATION = 4000  # characters of output shown to the model per turn
KEEP_TURNS = 12  # recent assistant/observation pairs kept in the prompt
TEMPERATURE = 0.6
TOP_P = 0.95
MAX_TOKENS = 2048
DONE = "TASK_COMPLETE"

SYSTEM = f"""You are an AI agent solving a task in a Linux terminal.
Each turn, think briefly, then give exactly one shell command in a ```bash block.
It runs with bash -c in the current directory; you then see its exit code, the
new working directory and its output (stdout and stderr together).

Rules:
- Every command starts a fresh shell: `cd` carries over, but exported variables,
  `source`, aliases and background jobs do not. Chain with && when needed.
- There is no TTY: do not run interactive programs (vim, less, nano, prompts).
- Commands time out after {int(COMMAND_TIMEOUT)} seconds.
- When the task is fully done, reply with {DONE} and no command."""

_BASH_BLOCK = re.compile(r"```(?:bash|sh|shell)?[ \t]*\n(.*?)```", re.S)

Chat = Callable[[list[dict[str, str]]], Awaitable[str]]


def parse_action(reply: str) -> str | None:
    """The first ```bash block's command, DONE, or None if there is neither."""
    block = _BASH_BLOCK.search(reply)
    if block and block.group(1).strip():
        return block.group(1).strip()
    return DONE if DONE in reply else None


def observation(value: str) -> str:
    result = decode_result(value)
    if result is None:  # FAILED_PREFIX: timeout or sandbox error
        return value
    output = result.output
    if len(output) > MAX_OBSERVATION:
        half = MAX_OBSERVATION // 2
        output = f"{output[:half]}\n[... {len(output) - MAX_OBSERVATION} chars cut ...]\n{output[-half:]}"
    return f"exit code: {result.exit_code}\ncwd: {result.cwd}\noutput:\n{output}"


def window(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """System prompt and task, then only the most recent turns."""
    return messages[:2] + messages[2:][-2 * KEEP_TURNS:]


def openai_chat(base_url: str, model: str, *, api_key: str = "EMPTY",
                temperature: float = TEMPERATURE, top_p: float = TOP_P,
                max_tokens: int = MAX_TOKENS, seed: int | None = None) -> Chat:
    """Chat completions against an OpenAI-compatible server, without extra deps."""
    url = base_url.rstrip("/") + "/chat/completions"

    def post(messages: list[dict[str, str]], request_seed: int | None) -> str:
        body = {"model": model, "messages": messages, "temperature": temperature,
                "top_p": top_p, "max_tokens": max_tokens}
        if request_seed is not None:
            body["seed"] = request_seed
        request = urllib.request.Request(
            url, json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)["choices"][0]["message"]["content"] or ""

    async def chat(messages: list[dict[str, str]], *, seed: int | None = seed) -> str:
        # A per-request seed makes vLLM sample deterministically, so every
        # rollout must pass its own; one shared seed gives identical samples.
        return await asyncio.to_thread(post, messages, seed)

    return chat


@dataclass
class Rollout:
    task: str
    sample: int
    pass_index: int
    workdir: str = ""
    calls: list[tuple[str, str]] = field(default_factory=list)  # (command, cwd before)
    messages: list[dict[str, str]] = field(default_factory=list)
    turns: int = 0
    stop_reason: str = ""
    reward: float = 0.0
    seconds: float = 0.0
    seed: int | None = None  # sampling seed sent with every request of this rollout


async def run_rollout(
    task_dir: Path, sandbox_class: type, chat: Chat, rollout: Rollout, *,
    max_turns: int = MAX_TURNS,
) -> Rollout:
    start = time.perf_counter()
    sandbox = sandbox_class(task_name=task_dir.name)
    await sandbox.start()
    try:
        rollout.workdir = sandbox.cwd
        rollout.messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content":
                f"Task:\n{task_instruction(task_dir)}\n\nCurrent directory: {sandbox.cwd}"},
        ]
        while True:
            if rollout.turns >= max_turns:
                rollout.stop_reason = "max_turns"
                break
            try:
                reply = await (chat(window(rollout.messages)) if rollout.seed is None
                               else chat(window(rollout.messages), seed=rollout.seed))
            except Exception as error:  # endpoint down, context overflow, ...
                rollout.stop_reason = f"model error: {error}"[:300]
                break
            rollout.turns += 1
            rollout.messages.append({"role": "assistant", "content": reply})
            action = parse_action(reply)
            if action == DONE:
                rollout.stop_reason = "done"
                break
            if action is None:
                feedback = f"No command found. Reply with one ```bash block, or {DONE}."
            else:
                rollout.calls.append((action, sandbox.cwd))
                feedback = observation(await sandbox.execute(BashCall(action)))
            rollout.messages.append({"role": "user", "content": feedback})
        passed, _ = await run_tests(
            sandbox, task_dir, task_timeout(task_dir, "max_test_timeout_sec", 180)
        )
        rollout.reward = float(passed)
    finally:
        await sandbox.stop()
    rollout.seconds = round(time.perf_counter() - start, 1)
    return rollout


async def collect(
    task_dirs: list[Path], chat: Chat, *, samples: int = 5, passes: int = 1,
    concurrency: int = 4, max_turns: int = MAX_TURNS, seed: int | None = None,
    sandbox_class_for: Callable[[str], type] | None = None,
    on_done: Callable[[Rollout], None] | None = None,
) -> tuple[list[Rollout], dict[str, str]]:
    """Run samples × passes rollouts per task, at most `concurrency` at a time.

    With `seed`, rollout (pass p, sample s) samples with seed + 1000 * p + s, so
    samples differ from each other but a rerun reproduces them. Returns the
    rollouts and the image of each task. Unusable tasks are skipped
    with a message. `sandbox_class_for(image)` is for tests.
    """
    make_class = sandbox_class_for or (
        lambda image: docker_sandbox_class(image, timeout_seconds=COMMAND_TIMEOUT)
    )
    images: dict[str, str] = {}
    jobs = []
    for task_dir in task_dirs:
        problem = task_usable(task_dir)
        if problem:
            print(f"skip {task_dir.name}: {problem}", flush=True)
            continue
        images[task_dir.name] = image = await build_task_image(task_dir)
        jobs += [(task_dir, make_class(image), Rollout(
                    task_dir.name, s, p,
                    seed=None if seed is None else seed + 1000 * p + s))
                 for p in range(passes) for s in range(samples)]

    limit = asyncio.Semaphore(concurrency)

    async def one(task_dir: Path, sandbox_class: type, rollout: Rollout) -> Rollout:
        async with limit:
            try:
                await run_rollout(task_dir, sandbox_class, chat, rollout, max_turns=max_turns)
            except Exception as error:  # docker failure: keep the rest of the batch
                rollout.stop_reason = f"sandbox error: {error}"[:300]
        if on_done:
            on_done(rollout)
        return rollout

    rollouts = await asyncio.gather(*(one(*job) for job in jobs))
    return list(rollouts), images


def to_workload(name: str, rollouts: list[Rollout], images: dict[str, str],
                params: dict[str, Any]) -> Workload:
    tasks = []
    for task, image in images.items():
        mine = sorted((r for r in rollouts if r.task == task),
                      key=lambda r: (r.pass_index, r.sample))
        tasks.append(Task(
            task_id=f"tbench-{task}",
            initial_state={"task": task, "image": image,
                           "workdir": mine[0].workdir if mine else ""},
            rollouts=[
                [Step(call=bash_call(command), cwd=cwd, database=None, oracle=None,
                      intent="agent") for command, cwd in r.calls]
                for r in mine
            ],
        ))
    return Workload(name, "terminal-bench", params.get("seed", 0), params, tasks)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fuzzytv.terminal.rollouts")
    parser.add_argument("task_dirs", nargs="+", type=Path)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    chat = openai_chat(args.base_url, args.model, api_key=args.api_key)

    def progress(r: Rollout) -> None:
        print(json.dumps({"task": r.task, "sample": r.sample, "pass": r.pass_index,
                          "commands": len(r.calls), "turns": r.turns,
                          "stop": r.stop_reason, "reward": r.reward,
                          "seconds": r.seconds}), flush=True)

    rollouts, images = asyncio.run(collect(
        args.task_dirs, chat, samples=args.samples, passes=args.passes,
        concurrency=args.concurrency, max_turns=args.max_turns, seed=args.seed,
        on_done=progress,
    ))
    params = {"model": args.model, "samples": args.samples, "passes": args.passes,
              "max_turns": args.max_turns, "temperature": TEMPERATURE, "top_p": TOP_P,
              "seed": args.seed, "will_mutate_state": True}
    to_workload(args.out.stem, rollouts, images, params).save(args.out)
    with open(str(args.out) + ".rollouts.jsonl", "w") as handle:
        for r in rollouts:
            handle.write(json.dumps(asdict(r)) + "\n")
    calls = sum(len(r.calls) for r in rollouts)
    solved = sum(r.reward for r in rollouts)
    print(f"{args.out}: {len(images)} tasks, {len(rollouts)} rollouts, {calls} commands, "
          f"{solved:.0f} solved")


if __name__ == "__main__":
    main()
