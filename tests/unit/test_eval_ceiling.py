from fuzzytv.eval.ceiling import ceiling


def trace(*rollouts: list[str]) -> dict:
    steps = [[{"call": {"tool": "bash", "command": c}, "cwd": "/app"} for c in r]
             for r in rollouts]
    return {"tasks": [{"task_id": "t", "rollouts": steps}]}


def test_counts_each_kind_of_reuse() -> None:
    result = ceiling(trace(
        ["cat a", "echo x > b", "cat a"],
        ["cat a", "echo y > b", "cat a"],   # exact, then a fuzzy hit after an unrelated write
        ["pip install z", "cat a"],          # unknown write: only the unsafe bound reuses
        ["pip install z"],                   # same history as rollout 3: exact
    ))
    assert result["calls"] == 9
    assert result["exact_hits"] == 2          # rollout 2's `cat a`, rollout 4's `pip install z`
    assert result["fuzzy_hits"] == 2          # last `cat a` of rollouts 1 and 2
    assert result["unsafe_fuzzy_bound"] == 3  # + rollout 3's `cat a` after `pip`
    assert result["repeated_non_exact"] == 3  # those three `cat a`
    assert result["rollouts_with_unknown_write"] == 2
    assert result["rollouts_unknown_write_first"] == 2
    assert result["first_blockers"] == [("pip", 2)]
