"""Online branching (plan/arm-redesign Phase 4b) -- the planner. Pure, no I/O."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from prime_rl.orchestrator.branch_planner import (
    Candidate,
    ScoredRollout,
    ScoredTurn,
    candidates_from,
    contrast_accuracy,
    natural_pairs,
    plan_branches,
    process_numbers,
)
from prime_rl.transport.types import ROLE_FORCED, ROLE_PREFIX

ACTS = ["a", "b", "c", "d"]


def _turn(i, executed, regret=None, role=0, q=None, v=0.4, admissible=None, scored=True):
    admissible = list(admissible or ACTS)
    if not scored:
        return ScoredTurn(step_idx=i, role=role, admissible=admissible, executed=executed)
    regret = list(regret) if regret is not None else [0.0] * len(admissible)
    q = list(q) if q is not None else [v + r for r in regret]
    return ScoredTurn(i, role, admissible, executed, q_plus=q, v=v, regret=regret, anchor=0.3)


def _rollout(idx, turns, game="g0", reward=0.0, depth=0, root_source_action=None):
    return ScoredRollout(idx=idx, game=game, reward=reward, turns=turns, depth=depth, root_source_action=root_source_action)


def _cand(key, regret, tried=("a",), anchor=0.3):
    return Candidate(
        state_key=(key, ()),
        game=key,
        rollout_idx=0,
        step_idx=0,
        admissible=list(ACTS),
        executed="a",
        q_plus=[0.4 + r for r in regret],
        v=0.4,
        regret=list(regret),
        anchor=anchor,
        depth=0,
        outcome=0.0,
        tried=set(tried),
    )


def test_counts_and_mix():
    kinds = Counter()
    for seed in range(200):
        cands = [_cand(f"g{i}", [0.0, 0.3, 0.2, 0.1]) for i in range(12)]
        choices, stats = plan_branches(cands, 8, 0.25, random.Random(seed))
        assert len(choices) == 8 and stats.confident + stats.uniform == 8
        assert stats.fellthrough == 0
        kinds.update(c.state_source for c in choices)
    share = kinds["uniform"] / sum(kinds.values())
    assert 0.21 < share < 0.29  # the explore share, over 1,600 draws


def test_confident_states_are_drawn_by_the_push_they_will_get():
    # S_untried / (S + anchor): 0.9 / 1.5 = 0.6 and 0.075 / 0.375 = 0.2
    def pair():
        # "a" is tried: S 1.2, untried 0.9
        return _cand("strong", [0.3, 0.9, 0.0, 0.0]), _cand("weak", [0.0, 0.075, 0.0, 0.0])

    strong, weak = pair()
    assert strong.s_untried() / (strong.s_total + 0.3) == pytest.approx(0.6)
    assert weak.s_untried() / (weak.s_total + 0.3) == pytest.approx(0.2)
    counts = Counter()
    for seed in range(4000):
        (choice,), _ = plan_branches(list(pair()), 1, 0.0, random.Random(seed))
        counts[choice.candidate.game] += 1
    assert counts["strong"] / counts["weak"] == pytest.approx(3.0, rel=0.12)


def test_confident_action_is_drawn_from_pi_rm_over_untried_actions():
    counts = Counter()
    for seed in range(4000):
        cand = _cand("g", [0.5, 0.3, 0.1, 0.0])  # "a" (0.5) is tried; "d" has no cleared regret
        (choice,), _ = plan_branches([cand], 1, 0.0, random.Random(seed))
        counts[choice.action] += 1
        assert choice.action_source == "pi_rm" and choice.state_source == "confident"
    assert set(counts) == {"b", "c"}  # never the tried action, never one without regret
    assert counts["b"] / counts["c"] == pytest.approx(3.0, rel=0.12)


def test_never_repeats_an_action_at_a_state():
    cand = _cand("g", [0.0, 0.3, 0.2, 0.1], tried=("a",))
    choices, stats = plan_branches([cand], 8, 0.25, random.Random(1))
    # three untried actions exist: three branches, each a different action
    assert sorted(c.action for c in choices) == ["b", "c", "d"]
    assert stats.distinct_states == 1 and cand.untried() == []
    # a state with nothing untried is never drawn
    full = _cand("full", [0.9, 0.9, 0.9, 0.9], tried=tuple(ACTS))
    assert plan_branches([full], 4, 0.25, random.Random(0))[0] == []


def test_shared_state_across_trunks_counts_both_actions_as_tried():
    t0 = _rollout(0, [_turn(0, "a", [0.0, 0.2, 0.2, 0.2]), _turn(1, "b")])
    t1 = _rollout(1, [_turn(0, "c", [0.0, 0.2, 0.2, 0.2]), _turn(1, "b")])
    cands, tried = candidates_from([t0, t1], max_turns=15)
    first = [c for c in cands if c.state_key == ("g0", ())]
    assert len(first) == 1  # one candidate for the shared first state
    assert first[0].tried == {"a", "c"} and first[0].untried() == ["b", "d"]
    # after different first actions the two are in different states
    assert {c.state_key for c in cands} == {("g0", ()), ("g0", ("a",)), ("g0", ("c",))}
    assert tried[("g0", ("a",))] == {"b"}


def test_no_branch_where_no_turn_can_follow():
    turns = [_turn(i, "a", [0.0, 0.5, 0.0, 0.0]) for i in range(15)]
    cands, _ = candidates_from([_rollout(0, turns)], max_turns=15)
    # the forced action at turn 14 would never be executed
    assert [c.step_idx for c in cands] == list(range(14))
    cands, _ = candidates_from([_rollout(0, turns)], max_turns=None)
    assert len(cands) == 15


def test_prefix_turns_are_not_candidates_and_the_root_knows_its_sources_action():
    branch = _rollout(
        3,
        [
            _turn(0, "a", role=ROLE_PREFIX, scored=False),
            _turn(1, "b", role=ROLE_PREFIX, scored=False),
            _turn(2, "c", [0.0, 0.0, 0.0, 0.4], role=ROLE_FORCED),
            _turn(3, "a", [0.0, 0.3, 0.0, 0.0]),
        ],
        depth=1,
        root_source_action="d",
    )
    cands, tried = candidates_from([branch], max_turns=15)
    assert [c.step_idx for c in cands] == [2, 3]
    # the role decides, not the missing values: a prefix turn that carries
    # values (it should not) is still not a candidate
    branch.turns[1] = _turn(1, "b", [0.0, 0.0, 0.9, 0.0], role=ROLE_PREFIX)
    assert [c.step_idx for c in candidates_from([branch], max_turns=15)[0]] == [2, 3]
    assert all(c.depth == 1 for c in cands)
    root = cands[0]
    assert root.state_key == ("g0", ("a", "b"))
    # the forced action and the source's own action both have an outcome
    assert root.tried == {"c", "d"} and root.untried() == ["a", "b"]
    # the prefix turns' actions count as tried at their states
    assert tried[("g0", ())] == {"a"} and tried[("g0", ("a",))] == {"b"}


def test_falls_through_to_uniform_when_nothing_clears_the_margin():
    cands = [_cand(f"g{i}", [0.0, 0.0, 0.0, 0.0]) for i in range(6)]
    choices, stats = plan_branches(cands, 8, 0.0, random.Random(3))
    assert len(choices) == 8
    assert all(c.state_source == "uniform" and c.action_source == "uniform" for c in choices)
    assert all(c.fell_through for c in choices) and stats.fellthrough == 8
    assert stats.candidates_with_regret == 0 and stats.confident == 0


def test_an_explore_draw_is_not_a_fall_through():
    cands = [_cand(f"g{i}", [0.0, 0.3, 0.0, 0.0]) for i in range(6)]
    choices, stats = plan_branches(cands, 6, 1.0, random.Random(3))
    assert stats.uniform == 6 and stats.fellthrough == 0
    assert not any(c.fell_through for c in choices)


def test_fewer_candidates_than_places():
    cand = _cand("g", [0.0, 0.3, 0.0, 0.0], tried=("a", "c", "d"))
    choices, stats = plan_branches([cand], 8, 0.25, random.Random(0))
    assert [c.action for c in choices] == ["b"]
    assert plan_branches([], 8, 0.25, random.Random(0))[0] == []


def test_deterministic_given_seed():
    def run(seed):
        cands = [_cand(f"g{i}", [0.0, 0.3, 0.2, 0.1]) for i in range(10)]
        return [(c.candidate.game, c.action, c.state_source) for c in plan_branches(cands, 8, 0.25, random.Random(seed))[0]]

    assert run(7) == run(7)
    assert run(7) != run(8)


def test_provenance_recorded():
    cand = _cand("g", [0.2, 0.6, 0.0, 0.2])  # S = 1.0
    (choice,), _ = plan_branches([cand], 1, 0.0, random.Random(5))
    assert choice.state_source == "confident" and choice.action_source == "pi_rm"
    assert choice.pi_rm_weight == pytest.approx({"b": 0.6, "d": 0.2}[choice.action])
    assert choice.candidate.s_total == pytest.approx(1.0) and choice.candidate.depth == 0


def test_original_rule_without_cleared_regrets():
    turn = ScoredTurn(0, 0, list(ACTS), "a", q_plus=[0.5, 0.7, 0.3, 0.4], v=0.4, regret=None, anchor=None)
    (cand,), _ = candidates_from([_rollout(0, [turn])], default_anchor=0.3)
    assert cand.regret == pytest.approx([0.1, 0.3, 0.0, 0.0]) and cand.anchor == 0.3


def test_process_numbers():
    # state 1: both of its actions with cleared regret are tried; state 2: one of two
    t0 = _rollout(0, [_turn(0, "a", [0.3, 0.1, 0.0, 0.0]), _turn(1, "a", [0.2, 0.2, 0.0, 0.0])])
    t1 = _rollout(1, [_turn(0, "b", [0.3, 0.1, 0.0, 0.0])])
    cands, tried = candidates_from([t0, t1], max_turns=15)
    numbers = process_numbers(cands, tried)
    # two states scored; the first has two actions tried
    assert numbers["two_action_state_frac"] == pytest.approx(1 / 2)
    assert numbers["pi_rm_weight_with_outcome"] == pytest.approx((1.0 + 0.5) / 2)
    assert process_numbers([], {}) == {}


def test_natural_pairs_from_shared_states():
    # same game, same first action, different second action
    t0 = _rollout(0, [_turn(0, "a"), _turn(1, "b", q=[0.1, 0.7, 0.2, 0.3], v=0.4), _turn(2, "a")], reward=1.0)
    t1 = _rollout(1, [_turn(0, "a"), _turn(1, "d"), _turn(2, "c")], reward=0.0)
    other = _rollout(2, [_turn(0, "c")], game="g1", reward=1.0)
    (pair,) = natural_pairs([t0, t1, other])
    assert pair["turn"] == 1 and pair["actions_prefix"] == ["a"]
    assert (pair["source_action"], pair["forced_action"]) == ("b", "d")
    assert (pair["q_source"], pair["q_forced"], pair["v"]) == (0.7, 0.3, 0.4)
    assert (pair["source_outcome"], pair["forced_outcome"]) == (1.0, 0.0)
    assert pair["action_source"] == "trunk"
    # identical action sequences never part: no pair
    assert natural_pairs([t0, _rollout(5, list(t0.turns), reward=0.0)]) == []
    # a forced turn at the parting state is not the policy's own choice
    forced = _rollout(6, [_turn(0, "a"), _turn(1, "d", role=ROLE_FORCED)], reward=0.0)
    assert natural_pairs([t0, forced]) == []


def test_contrast_accuracy():
    def pair(qs, qf, os_, of):
        return {"q_source": qs, "q_forced": qf, "source_outcome": os_, "forced_outcome": of}

    pairs = [
        pair(0.2, 0.6, 0.0, 1.0),  # forced better, ranked higher: right
        pair(0.7, 0.3, 1.0, 0.0),  # source better, ranked higher: right
        pair(0.6, 0.2, 0.0, 1.0),  # wrong
        pair(0.5, 0.5, 0.0, 1.0),  # a tie in Q+ counts as wrong
        pair(0.1, 0.9, 1.0, 1.0),  # same outcome: not a contrast pair
        pair(0.1, 0.9, 0.0, 0.0),
    ]
    acc, n = contrast_accuracy(pairs)
    assert n == 4 and acc == pytest.approx(2 / 4)
    assert contrast_accuracy(pairs[4:]) == (None, 0)
