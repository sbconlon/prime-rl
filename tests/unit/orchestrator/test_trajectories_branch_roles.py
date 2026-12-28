"""Online branching (plan/arm-redesign Phase 4d) -- roles in interleave_rollout.

A branch record is the source's turns up to the root (prefix), the forced turn
and the continuation. The role of each turn is read from the step extras; the
prefix leaves the policy loss, the forced turn is read at temperature 1 (its
log-probabilities come from a teacher-forced scoring pass), and a trunk is
unchanged.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import msgspec
import verifiers as vf

from prime_rl.orchestrator.trajectories import interleave_rollout, step_role
from prime_rl.transport.types import ROLE_FORCED, ROLE_ORDINARY, ROLE_PREFIX, DecisionPoint

ADM = ["go to desk 1", "look"]
PREFIX = {"prefix": True}
FORCED = {"forced": True, "online": True, "prefilled": True, "p_accept": 0.9}


def _step(prompt_ids, completion_ids, *, branch=None, pi_hat=0.5, logprobs=None):
    n = len(completion_ids)
    extras = {"admissible_actions": list(ADM), "executed_action": ADM[0], "pi_hat": pi_hat}
    if branch is not None:
        extras["branch"] = dict(branch)
    return vf.TrajectoryStep(
        prompt=[{"role": "user", "content": "U"}],
        completion=[{"role": "assistant", "content": "A"}],
        response=MagicMock(),
        tokens=vf.TrajectoryStepTokens(
            prompt_ids=list(prompt_ids),
            prompt_mask=[0] * len(prompt_ids),
            completion_ids=list(completion_ids),
            completion_mask=[1] * n,
            completion_logprobs=logprobs or [-0.1] * n,
            overlong_prompt=False,
            is_truncated=False,
        ),
        reward=None,
        advantage=None,
        is_truncated=False,
        trajectory_id="1",
        extras=extras,
    )


def _output(steps, temperature=0.8):
    return vf.RolloutOutput(
        example_id=0, trajectory=steps, sampling_args={"temperature": temperature}, error=None
    )


def _branch_steps():
    # prompt [1,2]; prefix turns [3,4] and [6,7]; forced turn [9,10,11]; two
    # continuation turns. Every prompt extends the previous prompt + completion.
    return [
        _step([1, 2], [3, 4], branch=PREFIX),
        _step([1, 2, 3, 4, 5], [6, 7], branch=PREFIX),
        _step([1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11], branch=FORCED, pi_hat=0.04, logprobs=[-2.0, -1.5, -0.2]),
        _step([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [13, 14]),
        _step([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], [16]),
    ]


def test_step_role_reads_the_extras():
    assert step_role(None) == ROLE_ORDINARY
    assert step_role({}) == ROLE_ORDINARY
    assert step_role({"branch": PREFIX}) == ROLE_PREFIX
    assert step_role({"branch": FORCED}) == ROLE_FORCED
    # the offline collect's forced step has no "online" mark: ordinary, as before
    assert step_role({"branch": {"forced": True, "block_source": "elicited"}}) == ROLE_ORDINARY
    # a forced turn of an earlier branch that now sits in front of a new root
    assert step_role({"branch": {"forced": True, "online": True, "prefix": True}}) == ROLE_PREFIX


def test_roles_of_a_branch_record():
    (sample,) = interleave_rollout(_output(_branch_steps()))
    assert [dp.role for dp in sample.decision_points] == [1, 1, 2, 0, 0]
    assert sample.decision_points[2].pi_hat == 0.04


def test_a_trunk_is_all_ordinary_and_unchanged():
    steps = [_step([1, 2], [3, 4]), _step([1, 2, 3, 4, 5], [6, 7])]
    (sample,) = interleave_rollout(_output(steps))
    assert [dp.role for dp in sample.decision_points] == [0, 0]
    assert sample.completion_mask == [True, True, False, True, True]
    assert sample.completion_temperatures == [0.8] * 5
    # role is a trailing field with a default: a payload written before it
    # existed decodes to the same decision point
    dp = sample.decision_points[0]
    old = msgspec.msgpack.encode([dp.response_start, dp.response_end, dp.admissible_actions, dp.executed_action_idx, dp.pi_hat])
    assert msgspec.msgpack.decode(old, type=DecisionPoint) == dp


def test_prefix_tokens_leave_the_policy_loss_and_stay_as_context():
    (sample,) = interleave_rollout(_output(_branch_steps()))
    ids = sample.completion_ids
    mask = sample.completion_mask
    assert ids == [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    by_id = dict(zip(ids, mask))
    # prefix completions (3,4 and 6,7) and every bridge token are out
    assert [by_id[t] for t in (3, 4, 5, 6, 7, 8)] == [False] * 6
    # the forced turn, opening included, and the continuation are in
    assert [by_id[t] for t in (9, 10, 11)] == [True] * 3
    assert [by_id[t] for t in (13, 14, 16)] == [True] * 3
    assert by_id[12] is False and by_id[15] is False


def test_forced_turn_keeps_its_scored_logprobs_and_is_read_at_temperature_one():
    (sample,) = interleave_rollout(_output(_branch_steps(), temperature=0.8))
    dp = sample.decision_points[2]
    span = slice(dp.response_start, dp.response_end)
    assert sample.completion_ids[span] == [9, 10, 11]
    assert sample.completion_logprobs[span] == [-2.0, -1.5, -0.2]
    assert sample.completion_temperatures[span] == [1.0, 1.0, 1.0]
    # everything else keeps the rollout's temperature
    others = sample.completion_temperatures[: dp.response_start] + sample.completion_temperatures[dp.response_end :]
    assert set(others) == {0.8}


def test_roles_survive_a_window_drop():
    # the forced turn's prompt does not extend the prefix (a message was evicted):
    # a new sample starts at the forced turn
    steps = [
        _step([1, 2], [3, 4], branch=PREFIX),
        _step([1, 9, 9], [20, 21], branch=FORCED),
        _step([1, 9, 9, 20, 21, 22], [23]),
    ]
    first, second = interleave_rollout(_output(steps))
    assert [dp.role for dp in first.decision_points] == [ROLE_PREFIX]
    assert first.completion_mask == [False, False]
    assert [dp.role for dp in second.decision_points] == [ROLE_FORCED, ROLE_ORDINARY]
    assert second.completion_mask == [True, True, False, True]
    assert second.completion_temperatures == [1.0, 1.0, 0.8, 0.8]


def test_new_decision_point_round_trips_and_old_payload_decodes():
    dp = DecisionPoint(0, 2, ["a", "b"], 1, pi_hat=0.3, role=ROLE_FORCED)
    assert msgspec.msgpack.decode(msgspec.msgpack.encode(dp), type=DecisionPoint) == dp
    old = msgspec.msgpack.encode([0, 2, ["a", "b"], 1, 0.3])
    assert msgspec.msgpack.decode(old, type=DecisionPoint).role == ROLE_ORDINARY
    older = msgspec.msgpack.encode([0, 2, ["a", "b"], 1])
    got = msgspec.msgpack.decode(older, type=DecisionPoint)
    assert got.pi_hat is None and got.role == ROLE_ORDINARY
