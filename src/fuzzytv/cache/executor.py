"""Relevant-state reuse with execution and replay delegated to upstream."""

import hashlib
import re
from collections import deque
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
    ObservedWrites,
    decode_result,
    encode_result,
    unknown,
)
from fuzzytv.state.tracker import StateTracker


# The timestamp column of one `ls -l` line (GNU default, long-iso, full-iso).
_LS_LONG_TIME = re.compile(
    r"^([-bcdlps][-rwxsStT]{9}[.+@]?\s+\d+\s+\S+\s+\S+\s+(?:\d+,\s*)?\d+\s+)"
    r"(?:[A-Z][a-z]{2}\s+\d{1,2}\s+(?:\d{1,2}:\d{2}|\d{4})"
    r"|\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(?::\d{2}(?:\.\d+)?\s+[-+]\d{4})?"
    r"|\d{2}-\d{2}\s+\d{2}:\d{2})"
    r"(?=\s)",
    re.MULTILINE,
)


def replay_digest(value: str) -> bytes | None:
    """Digest of a terminal result for replay checks, ignoring `ls -l` times.

    Timestamps differ between containers (`..` is the container's creation
    time; replayed writes get new mtimes). No call the fs canonicalizer can
    reuse reads timestamps (`ls` with any flag is not analyzed), so time-only
    drift cannot reach an indexed result. docs/state-tracking.md, rule 9.
    """
    result = decode_result(value)
    if result is None:
        return None
    output = _LS_LONG_TIME.sub(r"\1<time>", result.output)
    normalized = encode_result(replace(result, output=output))
    return hashlib.sha256(normalized.encode("utf-8")).digest()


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

    reusable_result, for call-local results that are not CommandResults,
    says which values may be stored under or served from a fuzzy key. Pass it
    when failures can echo the call's spelling (SQLite errors name aliases as
    typed): such a value is correct only for the exact text that produced it,
    which the exact tree still reuses.

    observe_writes=True (terminal mode only) asks the sandbox to measure what
    each executed command the canonicalizer can't analyze changed, instead of
    turning fuzzy reuse off after it. The sandbox class must provide
    `execute_observed`; docs/state-tracking.md, "Observed writes".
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
        reusable_result: Callable[[str], bool] | None = None,
        observe_writes: bool = False,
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
        if observe_writes and not command_results:
            raise ValueError("observe_writes needs command_results")
        self.observe_writes = observe_writes
        self._observe_call: ToolCall | None = None
        self._observation: ObservedWrites | str | None = None
        # Set once a measured write is in this rollout's lineage. From then on
        # the live sandbox must be the one that was measured.
        self._measured = False
        self.command_results = command_results
        self.call_local_results = call_local_results or command_results
        self.cwd = initial_cwd  # logical cwd; meaningful only with command_results
        self.last_decision: CacheDecision | None = None
        self._history: list[tuple[str, bool]] = []
        # Observe results, not live file/table contents. Digests bound memory
        # while retaining output, exit-code and cwd checks for physical replay.
        self._result_digests: list[bytes | None] = []
        self._stateful_replays: list[bytes | None] | None = None
        self._pending_replays: deque[bytes | None] = deque()
        self._in_lookup = False
        super().__init__(
            observed_sandbox_class(
                tool_call_env_class, self._disable, self._check_replayed_result,
                observe=lambda call: call is self._observe_call,
                on_observed=self._record_observation,
            ),
            tool_call_class, task_id, host=host, port=port, **executor_options,
        )
        self._lookup = LookupAdapter(self.client, self.index, self.stats)
        self.reusable_result = reusable_result
        if command_results:
            self._lookup.accept = self._valid_terminal_entry
        elif reusable_result is not None:
            self._lookup.accept = reusable_result
        self.client = self._lookup

    def _disable(self, reason: str) -> None:
        self.tracker.observe(unknown(reason))

    def _record_observation(self, observed: ObservedWrites | str) -> None:
        self._observation = observed

    def _replace_rollout_environment(
        self, environment: Sandbox, sandbox_history: list[str]
    ) -> None:
        if self._measured and environment is not self.rollout_sandbox:
            # A fork or fresh replay re-ran (or another rollout ran) the
            # measured commands; its files may differ from what was measured.
            self._disable("sandbox replaced after a measured write")
        super()._replace_rollout_environment(environment, sandbox_history)

    def _context(self) -> CallContext:
        context = self.context_provider() if self.context_provider else CallContext()
        return replace(context, cwd=self.cwd) if self.command_results else context

    @staticmethod
    def _valid_terminal_entry(value: str) -> bool:
        result = decode_result(value)
        return result is not None and result.exit_code == 0 and result.cwd is None

    def _check_replayed_result(self, call: ToolCall, value: str) -> None:
        if not self._pending_replays:
            return
        expected = self._pending_replays.popleft()
        if (
            expected is None
            or replay_digest(value) != expected
        ):
            # The live sandbox no longer matches what this rollout observed
            # (e.g. `ls -l` timestamps differ per container). It is still a
            # real execution of the exact-tree path, so the rest of the
            # rollout degrades to upstream exact behavior: fuzzy reuse is off
            # for good and later replays are not checked against it.
            self._disable("terminal replay diverged from the observed logical result")
            self._pending_replays.clear()

    async def _execute_and_insert(
        self, environment: Sandbox, path: list[str],
        suffix_calls: list[ToolCall], resume_depth: int,
    ) -> str:
        if self.command_results and self._stateful_replays is not None:
            self._pending_replays = deque(self._stateful_replays[resume_depth:])
        try:
            return await super()._execute_and_insert(
                environment, path, suffix_calls, resume_depth
            )
        finally:
            self._pending_replays.clear()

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
            history_matches = (
                len(signatures) == len(self._history) + 1
                and signatures[:-1] == self._history
            )
            if not history_matches:
                self._disable("tool history is not a sequential append")
            self._stateful_replays = (
                [
                    self._result_digests[index]
                    for index, (_, mutating) in enumerate(signatures[:-1])
                    if mutating
                ]
                if (
                    self.command_results
                    and history_matches
                    and not self.tracker.fuzzy_disabled
                )
                else None
            )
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
            self._observation = None
            self._observe_call = (
                current
                if self.observe_writes
                and analysis.writes_unknown
                and not self.tracker.fuzzy_disabled
                else None
            )
            cwd_before = self.cwd
            try:
                value = await super().lookup_or_execute(tool_commands)
            except BaseException:
                self._disable("lookup or execution did not complete")
                if self.command_results:
                    self.cwd = None
                    # Upstream catches Exception, but CancelledError is a
                    # BaseException and can leave a partially changed live env.
                    if self.rollout_sandbox is not None:
                        self._schedule_stop(self.rollout_sandbox)
                        self.rollout_sandbox = None
                        self.sandbox_history = []
                        self.snapshot_policy.reset()
                raise

            if value.startswith(FAILED_PREFIX):
                self._disable("call returned an execution failure")
            source = self._lookup.source
            stored: str | None = value
            if self.reusable_result is not None and not self.command_results:
                stored = value if self.reusable_result(value) else None
            observe = True
            if self.command_results:
                cwd_known = self.cwd is not None
                value, stored, observe = self._settle_command(value, source, analysis)
            # Logical observation happens once; replay only reports failures.
            if observe and self._observe_call is not None:
                observed = self._observation
                if source == "execute" and isinstance(observed, ObservedWrites):
                    moved = self.cwd if self.cwd != cwd_before else None
                    self.tracker.observe_writes(observed, moved)
                    self._measured = True
                else:
                    why = (
                        "not executed here (an exact hit)" if source != "execute"
                        else observed or "not measured"
                    )
                    self.tracker.observe(replace(
                        analysis, reason=f"{analysis.reason}; writes not measured: {why}"
                    ))
            elif observe:
                self.tracker.observe(analysis)
            self._history = signatures
            if self.command_results:
                digest = replay_digest(value)
                if not history_matches:
                    self._result_digests = [None] * (len(signatures) - 1)
                self._result_digests.append(digest)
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
                # After a measured write an exact hit's value may come from a
                # rollout whose measured files differed.
                and not (self._measured and source == "exact")
            ):
                try:
                    await self.index.put(key, stored, self.ttl)
                except SECONDARY_ERRORS:
                    self.stats.secondary_errors += 1
            return value
        finally:
            self._lookup.key = None
            self._observe_call = None
            self._in_lookup = False

    async def close(self) -> None:
        try:
            await super().close()
        finally:
            await self.index.close()
