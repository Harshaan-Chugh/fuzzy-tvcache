"""Tool-call dict schema used by the evaluation workloads (owner: Rohan).

The schema itself now lives in `fuzzytv.interfaces`, where the terminal
adapter shares it. Evaluation traces and the canonicalizer acceptance tests
keep importing it from here.
"""

from fuzzytv.interfaces import BASH_TOOL, SQL_TOOL, bash_call, sql_call

__all__ = ["BASH_TOOL", "SQL_TOOL", "bash_call", "sql_call"]
