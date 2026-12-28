"""Online branching (plan/arm-redesign Phase 4d) -- label rules on the Advantage Server.

| turn of a branch | V   | Q+  | policy |
| prefix           | no  | no  | no     |
| forced           | no  | yes | yes    |
| continuation     | yes | yes | yes    |

Tiny CPU Qwen2 backbone + a char tokenizer, as test_compute_action.py.
"""

from __future__ import annotations

import msgspec
import pytest
import torch
from transformers import Qwen2Config, Qwen2Model

from prime_rl.advantage_server import compute as compute_mod
from prime_rl.advantage_server.action_advantage import (
    ActionAdvantageOutputs,
    difference_advantage,
    q_plus_target,
)
from prime_rl.advantage_server.compute import (
    _build_per_decision_point_value_tensors,
    arm_diag_extras,
    compute_advantages_and_targets_arm_action,
)
from prime_rl.configs.trainer import LoRAConfig
from prime_rl.orchestrator.value_networks import ValueNetworkBackbone
from prime_rl.transport.types import (
    ROLE_FORCED,
    ROLE_PREFIX,
    DecisionPoint,
    DecisionPointTarget,
    TrainingSample,
)

KW = dict(
    n_step=15,
    arm_phi_decay=0.9,
    arm_action_advantage_form="difference",
    arm_margin=0.0,
    arm_anchor=0.3,
    arm_target_form="average",
)


class _CharTok:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 256 for c in text]


@pytest.fixture
def backbone() -> ValueNetworkBackbone:
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
    )
    bb = ValueNetworkBackbone(Qwen2Model(cfg), lora_config=LoRAConfig(rank=8, alpha=16.0, dropout=0.0), polyak_tau=0.005)
    torch.manual_seed(1)
    for head in (bb.v_head, bb.q_plus_head, bb.v_target_head):
        head.linear.weight.data.normal_()
        head.linear.bias.data.normal_()
    return bb


ADM_PREFIX = ["go", "look", "open"]
ADM_FORCED = ["take", "look"]
ADM_CONT = ["put", "look", "go"]


def _branch_sample(prefix_role=ROLE_PREFIX, forced_role=ROLE_FORCED) -> TrainingSample:
    # prompt [1,2,3]; prefix turn [10,11]; bridge [12,13]; forced turn [20,21];
    # bridge [14]; continuation turn [30,31].
    return TrainingSample(
        prompt_ids=[1, 2, 3],
        prompt_mask=[False] * 3,
        completion_ids=[10, 11, 12, 13, 20, 21, 14, 30, 31],
        completion_mask=[False, False, False, False, True, True, False, True, True],
        completion_logprobs=[0.0] * 9,
        completion_temperatures=[1.0] * 9,
        decision_points=[
            DecisionPoint(0, 2, list(ADM_PREFIX), 0, pi_hat=0.5, role=prefix_role),
            DecisionPoint(4, 6, list(ADM_FORCED), 0, pi_hat=0.04, role=forced_role),
            DecisionPoint(7, 9, list(ADM_CONT), 1, pi_hat=0.6),
        ],
    )


def _count_q_actions(monkeypatch, backbone) -> list[int]:
    """Number of actions Q+ was asked to score, whichever read mode is used."""
    counted: list[int] = []
    naive = backbone.forward_q_plus_action
    shared = backbone.forward_q_plus_action_shared_o
    batched = backbone.forward_q_plus_action_batched

    def _naive(o_ids, a_ids):
        counted.append(1)
        return naive(o_ids, a_ids)

    def _shared(o_ids, actions):
        counted.append(len(actions))
        return shared(o_ids, actions)

    def _batched(o_ids, actions):
        counted.append(len(actions))
        return batched(o_ids, actions)

    monkeypatch.setattr(backbone, "forward_q_plus_action", _naive)
    monkeypatch.setattr(backbone, "forward_q_plus_action_shared_o", _shared)
    monkeypatch.setattr(backbone, "forward_q_plus_action_batched", _batched)
    return counted


def test_prefix_is_not_forwarded(backbone, monkeypatch):
    counted = _count_q_actions(monkeypatch, backbone)
    records = _build_per_decision_point_value_tensors([_branch_sample()], backbone, _CharTok())
    assert [r["role"] for r in records] == [ROLE_FORCED, 0]
    assert [r["response_start"] for r in records] == [4, 7]
    assert sum(counted) == len(ADM_FORCED) + len(ADM_CONT)


def test_a_trunk_scores_every_turn(backbone, monkeypatch):
    counted = _count_q_actions(monkeypatch, backbone)
    records = _build_per_decision_point_value_tensors([_branch_sample(0, 0)], backbone, _CharTok())
    assert len(records) == 3 and all(r["role"] == 0 for r in records)
    assert sum(counted) == len(ADM_PREFIX) + len(ADM_FORCED) + len(ADM_CONT)


def test_a_sample_of_prefix_turns_only_costs_no_forward(backbone, monkeypatch):
    calls = []
    v_all = backbone.forward_v_all_positions
    monkeypatch.setattr(backbone, "forward_v_all_positions", lambda ids: (calls.append(1), v_all(ids))[1])
    only_prefix = TrainingSample(
        prompt_ids=[1, 2],
        prompt_mask=[False, False],
        completion_ids=[10, 11],
        completion_mask=[False, False],
        completion_logprobs=[0.0, 0.0],
        completion_temperatures=[1.0, 1.0],
        decision_points=[DecisionPoint(0, 2, ["go", "look"], 0, pi_hat=0.5, role=ROLE_PREFIX)],
    )
    assert _build_per_decision_point_value_tensors([only_prefix], backbone, _CharTok()) == []
    assert calls == []
    paired = compute_advantages_and_targets_arm_action(
        samples=[only_prefix], episodic_reward=1.0, is_terminal=True, backbone=backbone, tokenizer=_CharTok(), **KW
    )
    ((llm, adv),) = paired
    assert llm.advantages == [0.0, 0.0] and adv.decision_point_targets is None


def test_labels_of_a_branch_record(backbone):
    paired, diags = compute_advantages_and_targets_arm_action(
        samples=[_branch_sample()],
        episodic_reward=1.0,
        is_terminal=True,
        backbone=backbone,
        tokenizer=_CharTok(),
        return_diagnostics=True,
        **KW,
    )
    ((llm, adv),) = paired
    forced_d, cont_d = diags
    assert [d.response_start for d in diags] == [4, 7]

    # targets: none for the prefix; the forced turn trains Q+ and not V
    forced_t, cont_t = adv.decision_point_targets
    assert (forced_t.response_start, forced_t.executed_action) == (4, "take")
    assert (forced_t.v_weight, forced_t.q_weight) == (0.0, 1.0)
    assert (cont_t.v_weight, cont_t.q_weight) == (1.0, 1.0)
    # both are labelled by the branch's own outcome
    assert forced_d.g_k == 1.0 and cont_d.g_k == 1.0
    assert forced_t.q_plus_target == pytest.approx(q_plus_target(forced_d.q_plus[0], forced_d.v, 1.0, 0.9, "average"))
    assert cont_t.v_target == 1.0

    # advantage: zero on the prefix and the bridges; the forced turn's comes from
    # the ordinary formula with the forced action and the node's pi_hat
    want_forced = difference_advantage(forced_d.regret[0], sum(forced_d.regret), 0.04, 0.3)
    want_cont = difference_advantage(cont_d.regret[1], sum(cont_d.regret), 0.6, 0.3)
    assert forced_d.adv_star == pytest.approx(want_forced)
    a = llm.advantages
    assert a[0:4] == [0.0] * 4 and a[6] == 0.0
    assert a[4:6] == [pytest.approx(want_forced)] * 2
    assert a[7:9] == [pytest.approx(want_cont)] * 2


def test_the_branch_outcome_never_labels_the_prefix(backbone):
    lost, _ = compute_advantages_and_targets_arm_action(
        samples=[_branch_sample()], episodic_reward=0.0, is_terminal=True, backbone=backbone,
        tokenizer=_CharTok(), return_diagnostics=True, **KW,
    )
    targets = lost[0][1].decision_point_targets
    assert [t.response_start for t in targets] == [4, 7]
    assert all(t.v_target == 0.0 for t in targets)


def test_a_trunk_only_record_is_unchanged(backbone):
    plain = _branch_sample(0, 0)
    plain.completion_mask = [True, True, False, False, True, True, False, True, True]
    ((llm, adv),) = compute_advantages_and_targets_arm_action(
        samples=[plain], episodic_reward=1.0, is_terminal=True, backbone=backbone, tokenizer=_CharTok(), **KW
    )
    assert len(adv.decision_point_targets) == 3
    for t in adv.decision_point_targets:
        assert (t.v_weight, t.q_weight) == (1.0, 1.0)
        # the same target as one written without weights
        old = msgspec.msgpack.encode([t.response_start, t.executed_action, t.v_target, t.q_plus_target])
        assert msgspec.msgpack.decode(old, type=DecisionPointTarget) == t
    assert isinstance(adv.decision_point_targets[0], DecisionPointTarget)


def test_v_bias_skips_the_forced_turn():
    out = ActionAdvantageOutputs(
        advantage=[0.2, 0.0, -0.1],
        v_target_out=[1.0, 1.0, 1.0],
        q_plus_target_out=[0.5, 0.5, 0.5],
        pi_rm=[[1.0], [1.0], [1.0]],
        g=[1.0, 1.0, 1.0],
        regret=[[0.2], [0.0], [0.1]],
    )
    records = [
        {"v": 0.1, "q_plus": [0.3], "role": ROLE_FORCED},
        {"v": 0.6, "q_plus": [0.6], "role": 0},
        {"v": 0.8, "q_plus": [0.9], "role": 0},
    ]
    extras = arm_diag_extras(out, records)
    assert extras["v_bias"] == pytest.approx(((1.0 - 0.6) + (1.0 - 0.8)) / 2)
    assert extras["n_forced"] == 1.0
    # without a forced turn the numbers and the keys are as before
    for r in records:
        r["role"] = 0
    plain = arm_diag_extras(out, records)
    assert plain["v_bias"] == pytest.approx(((1.0 - 0.1) + (1.0 - 0.6) + (1.0 - 0.8)) / 3)
    assert set(plain) == {"adv_zero_frac", "v_bias", "s_mean"}


def test_arm_diag_line_gains_n_forced_only_with_a_forced_turn(backbone, caplog):
    import logging

    caplog.set_level(logging.INFO, logger=compute_mod._LOGGER.name)
    compute_advantages_and_targets_arm_action(
        samples=[_branch_sample()], episodic_reward=1.0, is_terminal=True, backbone=backbone, tokenizer=_CharTok(), **KW
    )
    line = [r.getMessage() for r in caplog.records if r.getMessage().startswith("ARM_DIAG ")][-1]
    assert line.startswith("ARM_DIAG n_dp=2 ") and line.endswith(" n_forced=1")
    caplog.clear()
    compute_advantages_and_targets_arm_action(
        samples=[_branch_sample(0, 0)], episodic_reward=1.0, is_terminal=True, backbone=backbone, tokenizer=_CharTok(), **KW
    )
    line = [r.getMessage() for r in caplog.records if r.getMessage().startswith("ARM_DIAG ")][-1]
    assert line.startswith("ARM_DIAG n_dp=3 ") and "n_forced" not in line
