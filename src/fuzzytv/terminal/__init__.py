"""Terminal integration support: reference sandbox and contract checks."""

from fuzzytv.terminal.conformance import check_terminal_sandbox
from fuzzytv.terminal.sandbox import BashCall, bash_sandbox_class, bwrap_available

__all__ = ["BashCall", "bash_sandbox_class", "bwrap_available", "check_terminal_sandbox"]
