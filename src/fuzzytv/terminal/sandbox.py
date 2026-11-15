"""Reference terminal sandbox: real bash over a private directory tree.

A small stand-in for the Docker terminal environment that satisfies the
terminal contract in docs/interfaces.md. It needs bubblewrap (`bwrap`) and
unprivileged user namespaces, both available on Perlmutter nodes.

Sandbox state is exactly: the trees mounted at /app and /tmp, plus the shell's
cwd. Every command runs in a fresh `bash -c`, so shell variables, functions
and background jobs do not survive a call. That makes a live sandbox and one
restored from a snapshot indistinguishable, which is the restoration property
the cache relies on. The rest of the filesystem is read-only.

Handles are directories under `base_dir`, so snapshots can be restored by any
process that constructs the class with the same `base_dir`.
"""

import asyncio
import os
import shutil
import signal
import subprocess
from functools import cache
from pathlib import Path
from uuid import uuid4

from tvclient.sandbox import Sandbox
from tvclient.tool_call import ToolCall

from fuzzytv.interfaces import (
    BASH_TOOL,
    FAILED_PREFIX,
    CommandResult,
    bash_call,
    encode_result,
)

_SYSTEM_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc")
_STATE_DIRS = ("app", "tmp")
_STATUS_DIR = "/run/fuzzytv"
# $1 is the command. The EXIT trap also reports commands that call `exit`.
_SCRIPT = (
    f"trap 'printf \"%d\\n%s\" \"$?\" \"$PWD\" > {_STATUS_DIR}/status' EXIT\n"
    'eval "$1"'
)
_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "HOME": "/app", "TERM": "dumb"}


class BashCall(ToolCall):
    """One terminal command, in the shared `bash_call` schema."""

    def __init__(self, command: str, mutating: bool = True) -> None:
        self.command = command
        self.mutating = mutating

    def to_dict(self) -> dict:
        return bash_call(self.command)

    def will_mutate_state(self) -> bool:
        return self.mutating


def _mounts() -> list[str]:
    arguments: list[str] = []
    for path in _SYSTEM_DIRS:
        if os.path.islink(path):
            arguments += ["--symlink", os.readlink(path), path]
        elif os.path.isdir(path):
            arguments += ["--ro-bind", path, path]
    return arguments + ["--dev", "/dev", "--proc", "/proc"]


@cache
def bwrap_available() -> bool:
    """True if this host can run the reference sandbox."""
    executable = shutil.which("bwrap")
    if executable is None:
        return False
    try:
        probe = subprocess.run(
            [executable, *_mounts(), "--unshare-pid", "true"],
            capture_output=True, timeout=10, env=_ENV,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def bash_sandbox_class(
    base_dir: Path,
    initial_files: dict[str, str] | None = None,
    *,
    timeout_seconds: float = 30.0,
) -> type[Sandbox]:
    """A Sandbox class whose fresh instances start with `initial_files`.

    `initial_files` maps absolute paths under /app or /tmp to text. The shell
    starts in /app.
    """
    base_dir = Path(base_dir)
    files = dict(initial_files or {})
    for path in files:
        if not path.startswith(("/app/", "/tmp/")):
            raise ValueError(f"initial files must live under /app or /tmp: {path!r}")

    def copy_state(source: Path, target: Path) -> None:
        target.mkdir(parents=True)
        for name in _STATE_DIRS:
            shutil.copytree(source / name, target / name, symlinks=True)
        shutil.copy(source / "cwd", target / "cwd")

    def create_initial(target: Path) -> None:
        for name in _STATE_DIRS:
            (target / name).mkdir(parents=True)
        for path, text in files.items():
            destination = target / path.lstrip("/")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(text, encoding="utf-8")
        (target / "cwd").write_text("/app", encoding="utf-8")

    class BashSandbox(Sandbox):
        @property
        def _root(self) -> Path:
            return base_dir / self.env_id

        async def start(self) -> None:
            target = base_dir / f"live-{uuid4().hex}"
            if self.env_id is None:
                await asyncio.to_thread(create_initial, target)
            else:
                await asyncio.to_thread(copy_state, self._root, target)
            (target / "status").mkdir()
            self.env_id = target.name

        async def fork(self) -> Sandbox:
            target = base_dir / f"snapshot-{uuid4().hex}"
            await asyncio.to_thread(copy_state, self._root, target)
            return BashSandbox(self.task_name, target.name)

        async def execute(self, tool_call: ToolCall) -> str:
            call = tool_call.to_dict()
            command = call.get("command")
            if call.get("tool") != BASH_TOOL or not isinstance(command, str):
                return f"{FAILED_PREFIX}: not a bash call"
            root = self._root
            if not (root / "status").is_dir():
                return f"{FAILED_PREFIX}: sandbox is not running"
            cwd = (root / "cwd").read_text(encoding="utf-8")
            status = root / "status" / "status"
            status.unlink(missing_ok=True)
            process = await asyncio.create_subprocess_exec(
                "bwrap", *_mounts(),
                "--bind", str(root / "app"), "/app",
                "--bind", str(root / "tmp"), "/tmp",
                "--bind", str(root / "status"), _STATUS_DIR,
                "--unshare-pid", "--die-with-parent", "--chdir", cwd,
                "bash", "--noprofile", "--norc", "-c", _SCRIPT, "bash", command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env={**_ENV, "PWD": cwd},
                start_new_session=True,
            )
            try:
                raw, _ = await asyncio.wait_for(process.communicate(), timeout_seconds)
            except BaseException as error:
                # Timeout or cancellation: the command's effects are unknown.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await process.wait()
                if isinstance(error, asyncio.TimeoutError):
                    return f"{FAILED_PREFIX}: timed out after {timeout_seconds}s"
                raise
            try:
                code_text, new_cwd = status.read_text(encoding="utf-8").split("\n", 1)
                exit_code = int(code_text)
            except (OSError, ValueError):
                return f"{FAILED_PREFIX}: shell did not report a status"
            if new_cwd != cwd:
                (root / "cwd").write_text(new_cwd, encoding="utf-8")
            return encode_result(
                CommandResult(raw.decode("utf-8", "replace"), exit_code, new_cwd)
            )

        async def stop(self) -> None:
            if self.env_id is not None:
                await asyncio.to_thread(shutil.rmtree, self._root, True)

    return BashSandbox
