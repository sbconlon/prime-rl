"""Online branching (plan/arm-redesign Phase 4e, O-9) -- the rollout filters do
not read the steps the policy did not generate in this rollout: the forced step
(its prefilled opening can be improbable by design) and the prefix (filtered
with its own rollout)."""

from __future__ import annotations

import math

from prime_rl.orchestrator.filters import GibberishFilter, RepetitionFilter, apply_filters

RARE = 120_000
LOW = -30.0


def _step(ids, logprobs, branch=None):
    extras = {"admissible_actions": ["look"], "executed_action": "look"}
    if branch is not None:
        extras["branch"] = branch
    return {
        "tokens": {
            "completion_ids": list(ids),
            "completion_logprobs": list(logprobs),
            "completion_mask": [1] * len(ids),
        },
        "extras": extras,
    }


def _gibberish():
    return GibberishFilter(name="gibberish", token_id_threshold=100_000, logprob_threshold=-math.log(151_000) - 2.0, enforce=True)


def test_gibberish_filter_skips_the_forced_step_and_the_prefix():
    forced = _step([RARE, 5], [LOW, -0.1], branch={"forced": True, "online": True})
    prefix = _step([RARE], [LOW], branch={"prefix": True})
    cont = _step([7, 8], [-0.2, -0.3])
    rollout = {"trajectory": [prefix, forced, cont], "metrics": {}}
    assert _gibberish().check(rollout).detected is False
    metrics = apply_filters([_gibberish()], [rollout])
    assert metrics["filter/gibberish_count"] == 0.0
    assert forced["tokens"]["completion_mask"] == [1, 1]


def test_gibberish_in_the_continuation_is_still_caught():
    forced = _step([5, 6], [-0.1, -0.1], branch={"forced": True, "online": True})
    cont = _step([RARE], [LOW])
    rollout = {"trajectory": [forced, cont], "metrics": {}}
    assert _gibberish().check(rollout).detected is True


def test_the_offline_forced_step_is_read_as_before():
    # no "online" mark: an ordinary step for the filters
    forced = _step([RARE], [LOW], branch={"forced": True, "block_source": "elicited"})
    assert _gibberish().check({"trajectory": [forced]}).detected is True


def test_repetition_filter_skips_synthetic_steps():
    filt = RepetitionFilter(name="repetition", window=3, logprob_threshold=math.log(0.99), enforce=True)
    sure = [-0.001] * 3
    assert filt.check({"trajectory": [_step([1, 2, 3], sure)]}).detected is True
    assert filt.check({"trajectory": [_step([1, 2, 3], sure, branch={"forced": True, "online": True})]}).detected is False
    assert filt.check({"trajectory": [_step([1, 2, 3], sure, branch={"prefix": True})]}).detected is False
