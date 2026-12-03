"""Docker terminal sandbox: terminal-bench task images under the terminal contract.

One live sandbox is one container that only runs `sleep infinity`. Each command
runs in a fresh `docker exec ... bash -c`, like the reference sandbox, so output
is call-local (R2) without parsing a tmux pane. The command's stdout and stderr
share one pipe; the shell reports its exit status and `$PWD` on the original
stderr from an EXIT trap.

A snapshot is `docker commit` of the container, the same mechanism the advisor's
container-manager uses for forks. The cwd travels as an image label, so nothing
is added to the task's filesystem. Shell variables, functions and background
processes do not survive between calls (R5 allows this).

Requires the `docker` CLI and a running daemon. Only single-container tasks are
supported (no docker-compose services besides the task image).
"""

import asyncio
import json
import re
import shutil
import subprocess
from functools import cache

from tvclient.sandbox import Sandbox
from tvclient.tool_call import ToolCall

from fuzzytv.interfaces import BASH_TOOL, FAILED_PREFIX, CommandResult, encode_result

_CWD_LABEL = "fuzzytv.cwd"
_SNAPSHOT_PREFIX = "sha256:"  # `docker commit` prints image IDs in this form
# $1 is the command. fd 3 keeps the real stderr for the status line; the
# command's own stderr joins stdout so the two stay interleaved.
_SCRIPT = (
    "exec 3>&2 2>&1\n"
    "trap 'printf \"%d\\n%s\" \"$?\" \"$PWD\" >&3' EXIT\n"
    'eval "$1"'
)
_STATUS = re.compile(r"(-?\d+)\n(/.*)", re.S)
# Fixed locale, terminal and host name keep equal states printing equal bytes (R6).
_ENV = {"LC_ALL": "C", "TERM": "dumb", "COLUMNS": "80"}


async def _docker(*args: str, timeout: float | None = None) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        "docker", *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(process.communicate(), timeout)
    except BaseException:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.wait()
        raise
    return process.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


async def docker_checked(*args: str) -> str:
    code, out, err = await _docker(*args)
    if code != 0:
        raise RuntimeError(f"docker {args[0]} failed: {err.strip()}")
    return out.strip()


@cache
def docker_available() -> bool:
    """True if the docker CLI is installed and its daemon answers."""
    if shutil.which("docker") is None:
        return False
    try:
        probe = subprocess.run(["docker", "info"], capture_output=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def docker_sandbox_class(
    image: str,
    *,
    workdir: str | None = None,
    timeout_seconds: float = 180.0,
    run_args: tuple[str, ...] = (),
) -> type[Sandbox]:
    """A Sandbox class whose fresh instances are containers of `image`.

    The shell starts in `workdir`, or the image's WORKDIR, or `/`. `run_args`
    are extra `docker run` options (e.g. `("--network", "none")`).
    """

    default_timeout = timeout_seconds

    class DockerSandbox(Sandbox):
        cwd: str | None = None
        timeout_seconds: float = default_timeout  # per command; settable per instance

        async def start(self) -> None:
            if self.env_id is None:
                source = image
                self.cwd = workdir or await docker_checked(
                    "image", "inspect", "-f", "{{.Config.WorkingDir}}", image
                ) or "/"
            else:
                source = self.env_id
                labels = await docker_checked(
                    "image", "inspect", "-f", "{{json .Config.Labels}}", source
                )
                self.cwd = json.loads(labels)[_CWD_LABEL]
            self.env_id = await docker_checked(
                "run", "-d", "--init", "--hostname", "fuzzytv", *run_args,
                "--entrypoint", "sleep", source, "infinity",
            )

        async def fork(self) -> Sandbox:
            label = f"LABEL {_CWD_LABEL}={json.dumps(self.cwd)}"
            snapshot = await docker_checked("commit", "-c", label, self.env_id)
            return DockerSandbox(self.task_name, snapshot)

        async def execute(self, tool_call: ToolCall) -> str:
            call = tool_call.to_dict()
            command = call.get("command")
            if call.get("tool") != BASH_TOOL or not isinstance(command, str):
                return f"{FAILED_PREFIX}: not a bash call"
            if self.cwd is None or self.env_id is None:
                return f"{FAILED_PREFIX}: sandbox is not running"
            env = [f"--env={k}={v}" for k, v in {**_ENV, "PWD": self.cwd}.items()]
            try:
                _, output, status = await _docker(
                    "exec", "-w", self.cwd, *env, self.env_id,
                    "bash", "--noprofile", "--norc", "-c", _SCRIPT, "bash", command,
                    timeout=self.timeout_seconds,
                )
            except asyncio.TimeoutError:
                # The command may still be running inside the container; a restart
                # kills it and keeps the files. Its effects are unknown (R1).
                code, _, _ = await _docker("restart", "-t", "0", self.env_id)
                if code != 0:
                    await self.stop()
                    return f"{FAILED_PREFIX}: timed out; container recovery failed"
                return f"{FAILED_PREFIX}: timed out after {self.timeout_seconds}s"
            except asyncio.CancelledError:
                # Killing the docker CLI alone does not kill its command in
                # the container. Remove that container before propagating.
                await self.stop()
                raise
            match = _STATUS.fullmatch(status)
            if match is None:  # docker error, missing bash, or the command wrote to fd 3
                return f"{FAILED_PREFIX}: no status from shell: {status[-200:]!r}"
            self.cwd = match.group(2)
            return encode_result(CommandResult(output, int(match.group(1)), self.cwd))

        async def stop(self) -> None:
            if self.env_id is None:
                return
            if self.env_id.startswith(_SNAPSHOT_PREFIX):
                await _docker("rmi", "-f", self.env_id)
            else:
                await _docker("rm", "-f", self.env_id)
            self.env_id = None
            self.cwd = None

    return DockerSandbox
