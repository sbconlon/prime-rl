"""Online branching (plan/arm-redesign Phase 4a, 4d, 4f) -- jobs, the prefix
splice, the planner's view of a scored record, pair records and their numbers."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest

from prime_rl.configs.orchestrator import BranchingConfig
from prime_rl.orchestrator.branch_planner import Candidate, Choice
from prime_rl.orchestrator.branching import (
    BranchingRuntime,
    branch_job_id,
    drop_prefix_only_samples,
    make_job,
    pair_metrics,
    pair_record,
    scored_rollout,
    slim_prefix_step,
    splice_branch,
)
from prime_rl.orchestrator.trajectories import interleave_rollout
from prime_rl.transport.types import ROLE_FORCED, ROLE_PREFIX, DecisionPoint, TrainingSample

from ._branch_fakes import ADM, MAX_TURNS, actions_of, game_example, obs_text, play, reward_of, tok


def _trunk(i=0, seed=0):
    return play(game_example(i), random.Random(seed))


def _choice(rollout, t, action=None, depth=0, state_source="confident", action_source="pi_rm"):
    actions = actions_of(rollout)
    action = action or next(a for a in ADM if a != actions[t])
    game = rollout["info"]["game_file"]
    cand = Candidate(
        state_key=(game, tuple(actions[:t])),
        game=game,
        rollout_idx=0,
        step_idx=t,
        admissible=list(ADM),
        executed=actions[t],
        q_plus=[0.5, 0.6, 0.7],
        v=0.4,
        regret=[0.1, 0.2, 0.3],
        anchor=0.3,
        depth=depth,
        outcome=float(rollout["reward"]),
        tried={actions[t]},
    )
    return Choice(cand, action, state_source, action_source, cand.pi_rm_weight(action))


def _played(job, seed=7):
    """The branch as the env returns it: forced step, then the continuation."""
    return play(job.example, random.Random(seed))


def _diag(n_actions=3, v=0.4, q=None, regret=None):
    q = q or [0.5, 0.6, 0.7][:n_actions]
    return SimpleNamespace(q_plus=q, v=v, regret=regret or [max(0.0, x - v) for x in q], anchor=0.3)


def test_make_job_builds_the_seed_the_example_and_the_saved_numbers():
    trunk = _trunk()
    actions = actions_of(trunk)
    choice = _choice(trunk, 2)
    job = make_job(choice, trunk, "s4-j1", 4)
    seed = job.example["info"]["branch_seed"]
    assert seed == {
        "job_id": "s4-j1",
        "actions_prefix": actions[:2],
        "expected_obs": obs_text("g0", actions[:2]),
        "forced_action": choice.action,
        "turn": 2,
    }
    # the game as a trunk's, with the root's windowed prompt in place of the first one
    assert job.example["example_id"] == 0 and job.example["task"] == trunk["task"]
    assert job.example["info"]["game_file"] == "g0"
    assert job.example["prompt"] == trunk["trajectory"][2]["prompt"]
    assert job.root_prompt_ids == trunk["trajectory"][2]["tokens"]["prompt_ids"]
    assert (job.root_turn, job.forced_action, job.planned_step, job.depth) == (2, choice.action, 4, 1)
    i_src, i_forced = ADM.index(actions[2]), ADM.index(choice.action)
    assert job.saved == {
        "source_action": actions[2],
        "source_outcome": trunk["reward"],
        "q_source": [0.5, 0.6, 0.7][i_src],
        "q_forced": [0.5, 0.6, 0.7][i_forced],
        "v": 0.4,
        "regret_forced": [0.1, 0.2, 0.3][i_forced],
    }
    assert job.provenance["state_source"] == "confident" and job.provenance["action_source"] == "pi_rm"
    assert job.provenance["s_total"] == pytest.approx(0.6) and job.provenance["turn"] == 2
    # the source rollout is not touched
    assert "branch_seed" not in trunk["info"] and "branch" not in trunk["trajectory"][0]["extras"]


def test_prefix_steps_are_slim_copies_marked_as_prefix():
    trunk = _trunk()
    job = make_job(_choice(trunk, 3), trunk, "s0-j0", 0)
    assert len(job.prefix_steps) == 3
    for src, got in zip(trunk["trajectory"], job.prefix_steps):
        assert got["extras"]["branch"] == {"prefix": True}
        assert got["extras"]["executed_action"] == src["extras"]["executed_action"]
        assert got["extras"]["admissible_actions"] == src["extras"]["admissible_actions"]
        assert got["extras"]["pi_hat"] == src["extras"]["pi_hat"]
        assert got["tokens"] == src["tokens"] and got["tokens"] is not src["tokens"]
        assert got["tokens"]["completion_ids"] is not src["tokens"]["completion_ids"]
        assert got["prompt"] == [] and got["completion"] == [] and got["response"] is None
    assert slim_prefix_step({"extras": {}})["tokens"] is None


def test_make_job_refuses_a_source_it_cannot_replay():
    trunk = _trunk()
    trunk["trajectory"][2]["tokens"] = None
    # the damaged step would sit in the prefix, or be the root itself
    assert make_job(_choice(trunk, 3), trunk, "s0-j0", 0) is None
    assert make_job(_choice(trunk, 2), trunk, "s0-j0", 0) is None
    # a root in front of it is fine
    assert make_job(_choice(trunk, 1), trunk, "s0-j0", 0) is not None
    trunk = _trunk()
    trunk["trajectory"][2]["prompt"] = []
    assert make_job(_choice(trunk, 2), trunk, "s0-j0", 0) is None


def test_splice_puts_the_prefix_in_front_and_the_record_is_one_sample():
    trunk = _trunk()
    job = make_job(_choice(trunk, 2), trunk, "s0-j0", 0)
    branch = _played(job)
    assert branch_job_id(branch) == "s0-j0" and branch_job_id(trunk) is None
    # as returned by the env: the forced step first
    assert actions_of(branch)[0] == job.forced_action and len(branch["trajectory"]) == MAX_TURNS - 2
    assert splice_branch(branch, job) is True
    actions = actions_of(branch)
    assert len(actions) == MAX_TURNS and actions[:2] == actions_of(trunk)[:2] and actions[2] == job.forced_action
    assert branch["reward"] == reward_of(actions)
    # the forced step was scored under the source's own prompt tokens, so the
    # whole record still interleaves into one sample
    (sample,) = interleave_rollout(branch)
    assert [dp.role for dp in sample.decision_points] == [1, 1, 2] + [0] * (MAX_TURNS - 3)
    forced = sample.decision_points[2]
    text = f"<think>I will now {job.forced_action}</think><{job.forced_action}>"
    assert sample.completion_ids[forced.response_start : forced.response_end] == tok(text)
    assert all(sample.completion_mask[forced.response_start : forced.response_end])
    for dp in sample.decision_points[:2]:
        assert not any(sample.completion_mask[dp.response_start : dp.response_end])


def test_splice_reports_a_prompt_that_does_not_match_the_source():
    trunk = _trunk()
    job = make_job(_choice(trunk, 2), trunk, "s0-j0", 0)
    branch = _played(job)
    job.root_prompt_ids = list(job.root_prompt_ids) + [1]
    assert splice_branch(branch, job) is False
    assert len(branch["trajectory"]) == MAX_TURNS  # spliced all the same


def test_a_branch_of_a_branch():
    trunk = _trunk()
    first = make_job(_choice(trunk, 1), trunk, "s0-j0", 0)
    record = _played(first)
    splice_branch(record, first)
    # a root on the first branch's continuation, one deeper
    second = make_job(_choice(record, 3, depth=first.depth), record, "s1-j0", 1)
    assert second.depth == 2 and second.root_turn == 3
    # the earlier forced turn sits in the new prefix and is prefix there
    assert [s["extras"]["branch"] for s in second.prefix_steps] == [{"prefix": True}] * 3
    assert second.example["info"]["branch_seed"]["actions_prefix"] == actions_of(record)[:3]
    assert second.example["info"]["branch_seed"]["job_id"] == "s1-j0"
    deeper = _played(second)
    assert deeper["error"] is None
    splice_branch(deeper, second)
    (sample,) = interleave_rollout(deeper)
    assert [dp.role for dp in sample.decision_points] == [1, 1, 1, 2] + [0] * (MAX_TURNS - 4)


def _sample(roles):
    n = len(roles)
    return TrainingSample(
        prompt_ids=[1],
        prompt_mask=[False],
        completion_ids=list(range(2 * n)),
        completion_mask=[True] * (2 * n),
        completion_logprobs=[0.0] * (2 * n),
        completion_temperatures=[1.0] * (2 * n),
        decision_points=[DecisionPoint(2 * i, 2 * i + 2, list(ADM), 0, pi_hat=0.5, role=r) for i, r in enumerate(roles)],
    )


def test_drop_prefix_only_samples():
    only_prefix, mixed, plain = _sample([1, 1]), _sample([1, 2, 0]), _sample([0, 0])
    assert drop_prefix_only_samples([only_prefix, mixed, plain]) == [mixed, plain]
    no_dps = _sample([])
    no_dps.decision_points = None
    assert drop_prefix_only_samples([no_dps]) == [no_dps]


def test_scored_rollout_lines_up_turn_by_turn():
    trunk = _trunk()
    job = make_job(_choice(trunk, 2), trunk, "s0-j0", 0)
    branch = _played(job)
    splice_branch(branch, job)
    samples = interleave_rollout(branch)
    diags = [_diag() for _ in range(MAX_TURNS - 2)]  # forced turn and continuation
    view = scored_rollout(5, branch, samples, diags, job)
    assert view.idx == 5 and view.game == "g0" and view.depth == 1
    assert view.root_source_action == actions_of(trunk)[2]
    assert [t.role for t in view.turns] == [1, 1, 2] + [0] * (MAX_TURNS - 3)
    assert [t.executed for t in view.turns] == actions_of(branch)
    assert view.turns[0].q_plus is None and view.turns[2].q_plus == [0.5, 0.6, 0.7]
    assert view.turns[2].regret == pytest.approx([0.1, 0.2, 0.3])
    # a record that does not line up is left out of planning, not guessed at
    assert scored_rollout(5, branch, samples, diags[:-1], job) is None
    assert scored_rollout(5, branch, samples[:0], diags, job) is None
    # a trunk
    trunk_view = scored_rollout(0, trunk, interleave_rollout(trunk), [_diag() for _ in range(MAX_TURNS)], None)
    assert trunk_view.depth == 0 and trunk_view.root_source_action is None
    assert all(t.role == 0 for t in trunk_view.turns)


def test_pair_record_fields():
    trunk = _trunk()
    job = make_job(_choice(trunk, 2, state_source="uniform", action_source="uniform"), trunk, "s3-j2", 3)
    branch = _played(job)
    splice_branch(branch, job)
    rec = pair_record(job, branch, 4)
    assert rec["schema"] == 1 and rec["job_id"] == "s3-j2"
    assert (rec["step_planned"], rec["step_played"]) == (3, 4)
    assert rec["game"] == "g0" and rec["turn"] == 2 and rec["actions_prefix"] == actions_of(trunk)[:2]
    assert rec["source_action"] == actions_of(trunk)[2] and rec["forced_action"] == job.forced_action
    assert rec["q_source"] == job.saved["q_source"] and rec["q_forced"] == job.saved["q_forced"]
    assert rec["v"] == 0.4 and rec["source_outcome"] == trunk["reward"]
    assert rec["forced_outcome"] == branch["reward"]
    assert rec["state_source"] == "uniform" and rec["action_source"] == "uniform"
    assert rec["depth"] == 1 and rec["s_total"] == pytest.approx(0.6)
    assert rec["prefilled"] is True and rec["p_accept"] == 0.9 and rec["block_source"] == "elicited"
    assert rec["pi_hat"] == 0.05 and rec["continuation_turns"] == MAX_TURNS - 3
    json.dumps(rec)


def test_pair_metrics_and_the_provenance_split():
    def pair(source, qs, qf, os_, of, prefilled=True, p=0.8, depth=1):
        return {
            "action_source": source, "q_source": qs, "q_forced": qf, "source_outcome": os_,
            "forced_outcome": of, "prefilled": prefilled, "p_accept": p, "depth": depth,
        }

    pairs = [
        pair("pi_rm", 0.2, 0.6, 0.0, 1.0),  # forced better, ranked higher
        pair("pi_rm", 0.2, 0.6, 1.0, 1.0, p=0.6),  # a tie in outcome
        pair("uniform", 0.6, 0.2, 0.0, 1.0, prefilled=False, depth=3),  # forced better, ranked lower
        pair("uniform", 0.6, 0.2, 1.0, 0.0, p=0.4),  # source better, ranked higher
    ]
    m = pair_metrics(pairs)
    assert m["pairs"] == 4 and m["contrast_pairs"] == 3
    assert m["contrast_acc"] == pytest.approx(2 / 3)
    assert m["forced_better_frac/pi_rm"] == pytest.approx(1 / 2)
    assert m["forced_better_frac/uniform"] == pytest.approx(1 / 2)
    assert m["prefilled_frac"] == pytest.approx(3 / 4)
    assert m["p_accept_mean"] == pytest.approx((0.8 + 0.6 + 0.8 + 0.4) / 4)
    assert m["depth_mean"] == pytest.approx(1.5) and m["depth_max"] == 3
    assert pair_metrics([]) == {"pairs": 0.0, "contrast_pairs": 0.0}


def test_runtime_step_cycle(tmp_path):
    runtime = BranchingRuntime(BranchingConfig(enabled=True, seed=3), tmp_path, batch_size=16, max_turns=MAX_TURNS)
    assert runtime.places == 8 and runtime.dir == tmp_path / "branches"

    # step 0: eight trunks, scored
    trunks = [play(game_example(i // 2), random.Random(i)) for i in range(8)]
    assert runtime.begin_step(trunks, {}) == [None] * 8
    for i, r in enumerate(trunks):
        samples = interleave_rollout(r)
        assert runtime.samples_to_score(i, samples) is samples
        runtime.add_scored(i, r, samples, [_diag() for _ in range(MAX_TURNS)])
    jobs, metrics = runtime.end_step(0)
    assert len(jobs) == 8 and metrics["branch/planned"] == 8
    assert metrics["branch/pairs"] == 0 and metrics["branch/dp_ordinary"] == 8 * MAX_TURNS
    assert metrics["branch/confident"] + metrics["branch/uniform"] == 8
    assert [j.job_id for j in jobs] == [f"s0-j{i}" for i in range(8)]
    # never the source's own action, never a root on the last turn
    for job in jobs:
        assert job.forced_action != job.saved["source_action"] and job.root_turn + 1 < MAX_TURNS
    # two rollouts of one game that part give a natural pair, written with the step
    assert metrics["branch/natural_pairs"] >= 1
    lines = [json.loads(x) for x in (tmp_path / "branches" / "step_0.jsonl").read_text().splitlines()]
    assert lines and all(p["action_source"] == "trunk" and p["step_played"] == 0 for p in lines)

    # step 1: the branches come back
    played = {j.job_id: j for j in jobs}
    branches = [play(j.example, random.Random(100 + i)) for i, j in enumerate(jobs)]
    assert runtime.begin_step(branches, played) == jobs
    for i, r in enumerate(branches):
        samples = interleave_rollout(r)
        kept = runtime.samples_to_score(i, samples)
        labelled = sum(1 for s in kept for dp in s.decision_points if dp.role != ROLE_PREFIX)
        runtime.add_scored(i, r, samples, [_diag() for _ in range(labelled)])
    new_jobs, metrics = runtime.end_step(1)
    assert metrics["branch/pairs"] == 8 and metrics["branch/dp_forced"] == 8
    assert metrics["branch/dp_prefix"] == sum(j.root_turn for j in jobs)
    assert metrics["branch/prefilled_frac"] == 1.0 and metrics["branch/depth_max"] == 1
    assert metrics["branch/unreadable_records"] == 0 and metrics["branch/prompt_mismatch"] == 0
    assert metrics["branch/seam_split"] == 0
    lines = [json.loads(x) for x in (tmp_path / "branches" / "step_1.jsonl").read_text().splitlines()]
    forced = [p for p in lines if p.get("job_id")]
    assert len(forced) == 8 and {p["job_id"] for p in forced} == set(played)
    assert all(p["step_planned"] == 0 and p["step_played"] == 1 for p in forced)
    # branches of branches: the next plan may root on this step's branches, one deeper
    assert new_jobs and all(j.depth == 2 for j in new_jobs)


def test_runtime_counts_a_record_it_cannot_read(tmp_path):
    runtime = BranchingRuntime(BranchingConfig(enabled=True), tmp_path, batch_size=16, max_turns=MAX_TURNS)
    trunk = _trunk()
    runtime.begin_step([trunk], {})
    runtime.add_scored(0, trunk, interleave_rollout(trunk), [_diag()])  # five diagnostics short
    jobs, metrics = runtime.end_step(0)
    assert jobs == [] and metrics["branch/unreadable_records"] == 1 and metrics["branch/candidates"] == 0


def test_role_constants_used_by_the_runtime():
    assert (ROLE_PREFIX, ROLE_FORCED) == (1, 2)


def test_runtime_counts_a_forced_turn_its_continuation_did_not_merge_with(tmp_path):
    runtime = BranchingRuntime(BranchingConfig(enabled=True), tmp_path, batch_size=16, max_turns=MAX_TURNS)
    trunk = _trunk()
    job = make_job(_choice(trunk, 2), trunk, "s0-j0", 0)
    branch = _played(job)
    # the turns after the forced one are rendered differently from it, as they
    # would be if the forced step's tokens did not match the chat template's
    for step in branch["trajectory"][1:]:
        step["tokens"]["prompt_ids"] = [7] + list(step["tokens"]["prompt_ids"])[1:]
    runtime.begin_step([branch], {"s0-j0": job})
    samples = interleave_rollout(branch)
    assert len(samples) == 2
    runtime.add_scored(0, branch, samples, [])
    _, metrics = runtime.end_step(1)
    assert metrics["branch/seam_split"] == 1
