"""Relevant-state reuse with execution and replay delegated to upstream."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from tvclient.client import TVCacheClient
from tvclient.executor import TvcacheToolExecutor
from tvclient.sandbox import Sandbox
from tvclient.tool_call import ToolCall

from fuzzytv.cache.adapters import (
    SECONDARY_ERRORS,
    LookupAdapter,
    observed_sandbox_class,
)
from fuzzytv.cache.index import FuzzyIndex
from fuzzytv.interfaces import (
    CWD,
    FAILED_PREFIX,
    CacheDecision,
    CacheScope,
    CacheStats,
    CallAnalysis,
    CallContext,
    Canonicalizer,
    decode_result,
    encode_result,
    unknown,
)
from fuzzytv.state.tracker import StateTracker


class RelevantStateExecutor(TvcacheToolExecutor):
    """One sequential rollout with exact-first relevant-state reuse.

    For exact mode, construct upstream TvcacheToolExecutor directly.
    context_provider must describe logical state, which may be ahead of the
    live sandbox. The workload must explicitly confirm call-local outputs.

    command_results=True is the terminal mode: the sandbox returns encoded
    CommandResult values (docs/interfaces.md, "Terminal contract"). That
    contract makes results call-local, and the executor then tracks the
    logical cwd itself from every returned result, starting at initial_cwd.
    context_provider is optional in this mode and its cwd is ignored.
    """

    def __init__(
        self,
        tool_call_env_class: type[Sandbox],
        tool_call_class: type[ToolCall],
        task_id: str,
        *,
        canonicalizer: Canonicalizer,
        scope: CacheScope,
        context_provider: Callable[[], CallContext] | None = None,
        call_local_results: bool = False,
        command_results: bool = False,
        initial_cwd: str | None = None,
        host: str = "127.0.0.1",
        port: int = 7878,
        **executor_options: Any,
    ) -> None:
        self.index = FuzzyIndex(TVCacheClient(host, port), task_id, scope)
        self.tracker = StateTracker(self.index.namespace)
        self.stats = CacheStats()
        self.canonicalizer = canonicalizer
        if context_provider is None and not command_results:
            raise ValueError("context_provider is required without command_results")
        self.context_provider = context_provider
        self.command_results = command_results
        self.call_local_results = call_local_results or command_results
        self.cwd = initial_cwd  # logical cwd; meaningful only with command_results
        self.last_decision: CacheDecision | None = None
        self._history: list[tuple[str, bool]] = []
        self._in_lookup = False
        super().__init__(
            observed_sandbox_class(tool_call_env_class, self._disable),
            tool_call_class, task_id, host=host, port=port, **executor_options,
        )
        self._lookup = LookupAdapter(self.client, self.index, self.stats)
        if command_results:
            self._lookup.accept = lambda value: decode_result(value) is not None
        self.client = self._lookup

    def _disable(self, reason: str) -> None:
        self.tracker.observe(unknown(reason))

    def _context(self) -> CallContext:
        context = self.context_provider() if self.context_provider else CallContext()
        return replace(context, cwd=self.cwd) if self.command_results else context

    def _settle_command(
        self, value: str, source: str, analysis: CallAnalysis
    ) -> tuple[str, str | None, bool]:
        """Apply one terminal result: (returned value, index value, observe?).

        Justified in docs/state-tracking.md, "Terminal results".
        """
        result = decode_result(value)
        if result is None:
            if not value.startswith(FAILED_PREFIX):
                self._disable("sandbox result is not an encoded CommandResult")
            self.cwd = None
            return value, None, True
        if source == "fuzzy":
            # Index entries carry no cwd, and an eligible call cannot move it.
            return encode_result(replace(result, cwd=self.cwd)), None, True
        observe = True
        may_move = CWD in analysis.writes or analysis.writes_unknown
        if not may_move and self.cwd is not None and result.cwd != self.cwd:
            self._disable("cwd changed by a call not analyzed as writing it")
        if result.exit_code != 0 and analysis.writes and not analysis.writes_unknown:
            if (
                analysis.writes == {CWD}
                and self.cwd is not None
                and result.cwd == self.cwd
            ):
                observe = False  # a failed cd verifiably changed nothing
            else:
                self._disable("known write exited non-zero")
        self.cwd = result.cwd
        stored = (
            encode_result(replace(result, cwd=None))
            if result.exit_code == 0 else None
        )
        return value, stored, observe

    async def lookup_or_execute(self, tool_commands: list[ToolCall]) -> str:
        if not tool_commands:
            raise ValueError("at least one tool call is required")
        if self._in_lookup:
            raise RuntimeError("one executor cannot process concurrent calls")
        self._in_lookup = True
        self.last_decision = None
        try:
            signatures = [
                (call.serialize(), call.will_mutate_state()) for call in tool_commands
            ]
            if (
                len(signatures) != len(self._history) + 1
                or signatures[:-1] != self._history
            ):
                self._disable("tool history is not a sequential append")
            current = tool_commands[-1]
            try:
                analysis = self.canonicalizer.analyze(
                    current.to_dict(), self._context()
                )
                if not isinstance(analysis, CallAnalysis):
                    analysis = unknown("canonicalizer returned an invalid analysis")
            except Exception:
                analysis = unknown("canonicalizer or context provider failed")
            if (
                (analysis.writes or analysis.writes_unknown)
                and not current.will_mutate_state()
            ):
                self._disable("upstream omitted a potentially mutating call from replay")
            key = self.tracker.fuzzy_key(analysis) if self.call_local_results else None
            if self.command_results and self.cwd is None:
                key = None  # a hit could not report where it leaves the shell
            self._lookup.key = key
            self._lookup.source = "execute"
            try:
                value = await super().lookup_or_execute(tool_commands)
            except BaseException:
                self._disable("lookup or execution did not complete")
                raise

            if value.startswith(FAILED_PREFIX):
                self._disable("call returned an execution failure")
            source = self._lookup.source
            stored: str | None = value
            observe = True
            if self.command_results:
                cwd_known = self.cwd is not None
                value, stored, observe = self._settle_command(value, source, analysis)
            # Logical observation happens once; replay only reports failures.
            if observe:
                self.tracker.observe(analysis)
            self._history = signatures
            if source == "exact":
                self.stats.exact_hits += 1
            elif source == "fuzzy":
                self.stats.fuzzy_hits += 1
            else:
                self.stats.misses += 1
            reason = self.tracker.disabled_reason or analysis.reason
            if not self.call_local_results:
                reason = reason or "call-local result semantics not confirmed"
            elif self.command_results and not cwd_known:
                reason = reason or "logical cwd unknown"
            elif stored is None and source != "fuzzy":
                reason = reason or "non-zero exit is not reusable"
            self.last_decision = CacheDecision(
                source=source, fuzzy_key=key, reason=reason
            )
            if (
                key is not None
                and stored is not None
                and not self.tracker.fuzzy_disabled
                and source != "fuzzy"
            ):
                try:
                    await self.index.put(key, stored, self.ttl)
                except SECONDARY_ERRORS:
                    self.stats.secondary_errors += 1
            return value
        finally:
            self._lookup.key = None
            self._in_lookup = False

    async def close(self) -> None:
        try:
            await super().close()
        finally:
            await self.index.close()
