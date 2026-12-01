"""Terminal integration support: reference and Docker sandboxes, contract checks."""

from fuzzytv.terminal.conformance import check_terminal_sandbox
from fuzzytv.terminal.docker import docker_available, docker_sandbox_class
from fuzzytv.terminal.sandbox import BashCall, bash_sandbox_class, bwrap_available

__all__ = [
    "BashCall",
    "bash_sandbox_class",
    "bwrap_available",
    "check_terminal_sandbox",
    "docker_available",
    "docker_sandbox_class",
]
