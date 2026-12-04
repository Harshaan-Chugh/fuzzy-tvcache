"""Rollout collector with a scripted model and a fake sandbox (no Docker, no model)."""

import asyncio
import json
from pathlib import Path

from fuzzytv.eval.workloads import Workload
from fuzzytv.interfaces import FAILED_PREFIX, CommandResult, encode_result
from fuzzytv.terminal import rollouts
from fuzzytv.terminal.rollouts import DONE, observation, parse_action, window
from fuzzytv.terminal.tbench import task_instruction


def make_task(root: Path, name: str = "demo") -> Path:
    task = root / name
    task.mkdir()
    (task / "task.yaml").write_text(
        "# canary\ninstruction: |-\n  Create hello.txt.\n\n  Write hi to it.\n"
        "max_test_timeout_sec: 30.0\n"
    )
    (task / "docker-compose.yaml").write_text("services:\n  client:\n    build: .\n")
    (task / "solution.sh").write_text("echo hi > hello.txt\n")
    return task


class FakeSandbox:
    """Records commands; `cd DIR` changes cwd, everything else echoes."""

    log: list[tuple[str, str]] = []

    def __init__(self, task_name: str, env_id: str | None = None) -> None:
        self.task_name, self.env_id, self.cwd = task_name, env_id, None

    async def start(self) -> None:
        self.env_id, self.cwd = "fake", "/app"

    async def execute(self, call) -> str:
        command = call.to_dict()["command"]
        FakeSandbox.log.append((command, self.cwd))
        if command.startswith("cd "):
            self.cwd = command[3:]
        return encode_result(CommandResult(f"ran {command}\n", 0, self.cwd))

    async def stop(self) -> None:
        self.env_id = None


def scripted(replies: list[str]):
    seen: list[list[dict[str, str]]] = []

    async def chat(messages):
        seen.append(messages)
        return replies[len(seen) - 1]

    return chat, seen


def test_parse_action():
    assert parse_action("Look first.\n```bash\nls -la\n```") == "ls -la"
    assert parse_action("```\ncat a\n```\n```bash\nrm a\n```") == "cat a"
    assert parse_action(f"All done. {DONE}") == DONE
    assert parse_action("I think we should list files.") is None
    assert parse_action("```bash\n\n```") is None


def test_observation_and_window():
    text = observation(encode_result(CommandResult("x" * 10_000, 2, "/tmp")))
    assert text.startswith("exit code: 2\ncwd: /tmp\noutput:\n")
    assert "chars cut" in text and len(text) < 4200
    assert observation(f"{FAILED_PREFIX}: timed out") == f"{FAILED_PREFIX}: timed out"
    messages = [{"role": "system"}, {"role": "user"}] + [{"n": i} for i in range(100)]
    kept = window(messages)
    assert kept[:2] == messages[:2] and kept[-1] == {"n": 99}
    assert len(kept) == 2 + 2 * rollouts.KEEP_TURNS


def test_task_instruction(tmp_path):
    assert task_instruction(make_task(tmp_path)) == "Create hello.txt.\n\nWrite hi to it."


async def test_collect_records_commands_and_writes_trace(tmp_path, monkeypatch):
    task = make_task(tmp_path)
    no_solution = make_task(tmp_path, "no-solution")
    (no_solution / "solution.sh").unlink()

    async def fake_build(task_dir):
        return f"fuzzytv-tb-{task_dir.name}"

    async def fake_tests(sandbox, task_dir, timeout):
        return True, "passed"

    monkeypatch.setattr(rollouts, "build_task_image", fake_build)
    monkeypatch.setattr(rollouts, "run_tests", fake_tests)
    FakeSandbox.log = []
    chat, seen = scripted([
        "```bash\ncd /app/sub\n```",
        "thinking without a command",
        "```bash\necho hi > hello.txt\n```",
        DONE,
    ])
    result, images = await rollouts.collect(
        [task, no_solution], chat, samples=1, sandbox_class_for=lambda image: FakeSandbox,
    )

    assert images == {"demo": "fuzzytv-tb-demo"}
    [r] = result
    assert r.stop_reason == "done" and r.turns == 4 and r.reward == 1.0
    assert r.calls == [("cd /app/sub", "/app"), ("echo hi > hello.txt", "/app/sub")]
    assert r.calls == FakeSandbox.log
    assert "Create hello.txt." in seen[0][1]["content"]
    assert "Current directory: /app" in seen[0][1]["content"]
    assert seen[1][-1]["content"] == "exit code: 0\ncwd: /app/sub\noutput:\nran cd /app/sub\n"
    assert seen[2][-1]["content"].startswith("No command found.")

    out = tmp_path / "trace.json"
    rollouts.to_workload("t", result, images, {"seed": 0}).save(out)
    workload = Workload.load(out)
    assert workload.kind == "terminal-bench" and workload.total_calls == 2
    [step0, step1] = workload.tasks[0].rollouts[0]
    assert step0.call == {"tool": "bash", "command": "cd /app/sub"} and step0.cwd == "/app"
    assert step1.cwd == "/app/sub" and step1.oracle is None
    assert workload.tasks[0].initial_state["workdir"] == "/app"
    json.dumps(workload.tasks[0].initial_state)


async def test_rollout_stops_at_max_turns_and_on_model_error(tmp_path, monkeypatch):
    task = make_task(tmp_path)

    async def fake_build(task_dir):
        return "img"

    async def fake_tests(sandbox, task_dir, timeout):
        return False, "failed"

    monkeypatch.setattr(rollouts, "build_task_image", fake_build)
    monkeypatch.setattr(rollouts, "run_tests", fake_tests)
    chat, _ = scripted(["```bash\nls\n```"] * 10)
    [r], _ = await rollouts.collect([task], chat, samples=1, max_turns=3,
                                    sandbox_class_for=lambda image: FakeSandbox)
    assert r.stop_reason == "max_turns" and len(r.calls) == 3 and r.reward == 0.0

    async def broken(messages):
        raise OSError("connection refused")

    [r], _ = await rollouts.collect([task], broken, samples=1,
                                    sandbox_class_for=lambda image: FakeSandbox)
    assert r.stop_reason.startswith("model error") and r.calls == []


async def test_each_rollout_samples_with_its_own_seed(tmp_path, monkeypatch):
    # One shared per-request seed made vLLM return identical samples.
    task = make_task(tmp_path)

    async def fake_build(task_dir):
        return "img"

    async def fake_tests(sandbox, task_dir, timeout):
        return False, "failed"

    monkeypatch.setattr(rollouts, "build_task_image", fake_build)
    monkeypatch.setattr(rollouts, "run_tests", fake_tests)
    seeds: list[int | None] = []

    async def chat(messages, seed=None):
        seeds.append(seed)
        return DONE

    result, _ = await rollouts.collect([task], chat, samples=3, passes=2, seed=7,
                                       sandbox_class_for=lambda image: FakeSandbox)
    assert sorted(seeds) == [7, 8, 9, 1007, 1008, 1009]
    assert sorted(r.seed for r in result) == sorted(seeds)


def test_openai_chat_sends_the_rollout_seed(monkeypatch):
    bodies = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

    def fake_urlopen(request, timeout):
        bodies.append(json.loads(request.data))
        return Response()

    monkeypatch.setattr(rollouts.urllib.request, "urlopen", fake_urlopen)
    chat = rollouts.openai_chat("http://x/v1", "m")
    asyncio.run(chat([{"role": "user", "content": "hi"}]))
    asyncio.run(chat([{"role": "user", "content": "hi"}], seed=12))
    assert "seed" not in bodies[0] and bodies[1]["seed"] == 12


def terminus(*keystrokes: str, complete: bool = False) -> str:
    return "Sure.\n" + json.dumps({
        "analysis": "a", "plan": "p",
        "commands": [{"keystrokes": k, "duration": 0.1} for k in keystrokes],
        "task_complete": complete,
    })


def test_parse_terminus_keystrokes():
    turn = rollouts.parse_terminus(terminus(
        "ls -la\n", "cd sub\ncat a.txt\n", "cat <<EOF > f\nhi\nEOF\n",
        "for f in *; do echo $f\ndone\n", "vim", "C-c", "echo ", "done\n", "typed only",
    ))
    assert turn.commands == [
        "ls -la", "cd sub", "cat a.txt", "cat <<EOF > f\nhi\nEOF",
        "for f in *; do echo $f\ndone", "echo done",
    ]
    assert not turn.complete and turn.error is None
    assert rollouts.parse_terminus(terminus(complete=True)).complete
    assert rollouts.parse_terminus("no json here").error
    assert rollouts.parse_terminus('{"commands": "ls"}').error


async def test_terminus_rollout_runs_each_command_and_confirms(tmp_path, monkeypatch):
    task = make_task(tmp_path)

    async def fake_build(task_dir):
        return "img"

    async def fake_tests(sandbox, task_dir, timeout):
        return True, "passed"

    monkeypatch.setattr(rollouts, "build_task_image", fake_build)
    monkeypatch.setattr(rollouts, "run_tests", fake_tests)
    FakeSandbox.log = []
    chat, seen = scripted([
        terminus("cd /app/sub\n", "ls\n"),
        "oops, not json",
        terminus("echo hi > hello.txt\n", complete=True),
        terminus("cat hello.txt\n"),  # not confirmed: keep going
        terminus(complete=True),
        terminus(complete=True),
    ])
    [r], _ = await rollouts.collect([task], chat, samples=1, agent="terminus",
                                    sandbox_class_for=lambda image: FakeSandbox)
    assert r.stop_reason == "done" and r.turns == 6 and r.reward == 1.0
    assert r.calls == [("cd /app/sub", "/app"), ("ls", "/app/sub"),
                       ("echo hi > hello.txt", "/app/sub"), ("cat hello.txt", "/app/sub")]
    assert seen[0][0]["content"] == rollouts.TERMINUS_SYSTEM
    assert seen[1][-1]["content"] == "/app$ cd /app/sub\nran cd /app/sub\n/app/sub$ ls\nran ls\n"
    assert seen[2][-1]["content"].startswith("Previous response had parsing errors")
    assert seen[3][-1]["content"].startswith("Current terminal state:")
    assert "Are you sure" in seen[5][-1]["content"]
