"""Warm-start target assembly (Phase 1).

Converts a rollout's TrainingSamples (already carrying decision_points) plus the
episode's terminal reward into warm-start AdvantageTrainingSamples whose
decision_point_targets carry the Monte-Carlo return as BOTH the V and Q+ target
(v_target = q_plus_target = g_k). Reuses n_step_return_action_level for the return
and the existing wire types; the only new logic is the assembly.

n-step targets (plan value-architecture-search, step 4): with n_step shorter than the
episode the return ends in a bootstrap value, which the caller passes as `v_hat`
(see value_warmstart.bootstrap). Without it that case raises.
"""

from __future__ import annotations

from prime_rl.advantage_server.action_advantage import n_step_return_action_level
from prime_rl.transport.types import (
    AdvantageTrainingSample,
    DecisionPointTarget,
    TrainingSample,
)


def is_labelled(
    joint_idx: int, label_from_dp: int = 0, root_dp: int | None = None, root_only: bool = False
) -> bool:
    """Does the decision point at this JOINT index receive a target?"""
    if root_only and root_dp is not None:
        return joint_idx == root_dp
    return joint_idx >= label_from_dp


def labelled_joint_indices(
    samples: list[TrainingSample],
    *,
    label_from_dp: int = 0,
    root_dp: int | None = None,
    root_only: bool = False,
) -> list[list[int]]:
    """Per sample, the JOINT indices of the decision points that receive a target, in
    the order of that sample's decision_point_targets."""
    out: list[list[int]] = []
    joint_idx = 0
    for s in samples:
        mine: list[int] = []
        for _ in s.decision_points:
            if is_labelled(joint_idx, label_from_dp, root_dp, root_only):
                mine.append(joint_idx)
            joint_idx += 1
        out.append(mine)
    return out


def joint_returns(
    total_dps: int,
    episodic_reward: float,
    is_terminal: bool,
    *,
    gamma: float = 1.0,
    n_step: int | None = None,
    v_hat: list[float] | None = None,
) -> list[float]:
    """The return g_k of every JOINT decision point of one episode (terminal-only
    reward). n_step None is the final result at every decision point. A shorter
    n_step ends in v_hat[k + n_step] wherever the episode is still going there; it
    needs v_hat, because a missing value must never count as 0."""
    rewards = [0.0] * total_dps
    if is_terminal:
        rewards[-1] = float(episodic_reward)
    n = n_step if n_step is not None else total_dps
    if v_hat is None:
        if n < total_dps:
            raise ValueError(
                f"n_step={n} is shorter than the episode ({total_dps} decision points): "
                "the return needs v_hat, one bootstrap value per decision point."
            )
        v_hat = [0.0] * total_dps  # never read: every horizon reaches the end
    elif len(v_hat) != total_dps:
        raise ValueError(f"v_hat has {len(v_hat)} values for {total_dps} decision points.")
    return n_step_return_action_level(rewards, [float(v) for v in v_hat], gamma, n)


def build_warmstart_samples(
    samples: list[TrainingSample],
    episodic_reward: float,
    is_terminal: bool,
    *,
    gamma: float = 1.0,
    n_step: int | None = None,
    label_from_dp: int = 0,
    root_dp: int | None = None,
    root_v_weight: float = 0.0,
    root_only: bool = False,
    v_hat: list[float] | None = None,
) -> list[AdvantageTrainingSample]:
    """One rollout's TrainingSamples -> warm-start AdvantageTrainingSamples.

    `samples` is the full ordered list interleave_rollout produced for ONE rollout
    (len > 1 when truncation broke the extension property). Every sample must carry
    decision_points. The Monte-Carlo return g_k is computed over the JOINT episode
    decision-point sequence, so the terminal reward propagates across sample splits;
    it is assigned to both heads (v_target = q_plus_target = g_k). The default
    (gamma=1, n_step=None) is full MC: g_k = the terminal reward at every decision
    point.

    Branched dataset (plan branched-dataset D-10): `label_from_dp` is the first
    JOINT decision-point index that receives a target (a branch's pre-root prefix
    gets none); the target at joint index `root_dp` (the forced action) gets
    v_weight = root_v_weight (0.0: Q+ labelled, V not). Defaults reproduce the
    single-action output exactly. One output sample per input sample always; a
    sample whose decision points all precede label_from_dp is emitted with an
    empty decision_point_targets list.

    `root_only` (plan bulletproof-warm-start, Round 1: "the forced step only"): for
    a record with a root_dp, the forced step is the only decision point that gets a
    target; the turns of ordinary play after it get none. A record without a
    root_dp (a trunk) is not affected.

    `v_hat`: one bootstrap value per JOINT decision point, for an n_step shorter than
    the episode (joint_returns). Without it that case raises.
    """
    for s in samples:
        if s.decision_points is None:
            raise ValueError(
                "build_warmstart_samples requires action-level samples; found a "
                "TrainingSample with decision_points=None."
            )

    # Owning-sample index for each decision point, in joint episode order.
    dp_owner = [
        sample_idx for sample_idx, s in enumerate(samples) for _ in s.decision_points
    ]
    total_dps = len(dp_owner)
    if total_dps == 0:
        raise ValueError("build_warmstart_samples: rollout has no decision points.")

    if label_from_dp < 0 or label_from_dp > total_dps:
        raise ValueError(
            f"label_from_dp={label_from_dp} outside [0, {total_dps}] (joint decision points)."
        )
    if root_dp is not None and not (label_from_dp <= root_dp < total_dps):
        raise ValueError(
            f"root_dp={root_dp} must satisfy label_from_dp <= root_dp < {total_dps}."
        )

    g = joint_returns(
        total_dps, episodic_reward, is_terminal, gamma=gamma, n_step=n_step, v_hat=v_hat
    )

    # Split the joint returns back onto their owning samples, in order.
    per_sample_returns: list[list[float]] = [[] for _ in samples]
    for sample_idx, g_k in zip(dp_owner, g):
        per_sample_returns[sample_idx].append(g_k)

    out: list[AdvantageTrainingSample] = []
    joint_idx = 0
    for s, returns in zip(samples, per_sample_returns):
        targets: list[DecisionPointTarget] = []
        for dp, g_k in zip(s.decision_points, returns):
            if is_labelled(joint_idx, label_from_dp, root_dp, root_only):
                v_weight = root_v_weight if joint_idx == root_dp else 1.0
                targets.append(
                    DecisionPointTarget(
                        response_start=dp.response_start,
                        executed_action=dp.admissible_actions[dp.executed_action_idx],
                        v_target=g_k,
                        q_plus_target=g_k,
                        v_weight=v_weight,
                        q_weight=1.0,
                    )
                )
            joint_idx += 1
        out.append(
            AdvantageTrainingSample(
                prompt_ids=s.prompt_ids,
                prompt_mask=s.prompt_mask,
                completion_ids=s.completion_ids,
                completion_mask=s.completion_mask,
                decision_point_targets=targets,
            )
        )
    return out
