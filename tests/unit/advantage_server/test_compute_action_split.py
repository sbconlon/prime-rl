"""Adapters split by position (testbed architecture 3) in the Advantage Server.

The server has to read Q+ the way the warm start trained it: the context through V's
adapter, Q+'s adapter on the action's tokens alone. Checked here against plain
row-by-row forwards, the trainer's block-masked pass and the warm-start scorer, for
every Q+ mode. The batched kernel cannot read this layout: "auto" avoids it and an
explicit request fails, at start-up in the server. The readings that send the context
through Q+'s adapter refuse, and with the switch off nothing changes.
"""

from __future__ import annotations

import io
import logging

import pytest
import torch
from fastapi.testclient import TestClient
from transformers import Qwen2Config, Qwen2Model

import prime_rl.advantage_server.compute as compute
import prime_rl.orchestrator.value_networks_q_plus_kernel as kernel
from prime_rl.advantage_server.action_advantage import tokenize_action
from prime_rl.advantage_server.compute import (
    _build_per_decision_point_value_tensors,
    _resolve_q_plus_mode,
    compute_advantages_and_targets,
    compute_advantages_and_targets_arm,
    compute_advantages_and_targets_ppo,
)
from prime_rl.advantage_server.server import create_app
from prime_rl.advantage_trainer.ckpt import AdvantageCheckpointManager
from prime_rl.configs.advantage_server import AdvantageServerConfig
from prime_rl.configs.trainer import CheckpointConfig, LoRAConfig
from prime_rl.orchestrator.value_networks import Q_PLUS_SLOT, ValueNetworkBackbone
from prime_rl.transport.types import DecisionPoint, TrainingSample
from prime_rl.value_warmstart.push_eval import build_value_fn

CPU = torch.device("cpu")
LORA = LoRAConfig(rank=8, alpha=16.0, dropout=0.0)
ENV = "PRIME_RL_ADV_Q_PLUS_MODE"


class _CharTok:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 256 for c in text]


def _tiny():
    torch.manual_seed(0)
    return Qwen2Model(
        Qwen2Config(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128,
        )
    )


def _bb(split: bool = True) -> ValueNetworkBackbone:
    """The same weights whatever `split` is: only the reading differs."""
    bb = ValueNetworkBackbone(_tiny(), lora_config=LORA, split_adapters=split)
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in bb.named_parameters():
            if "lora_" in name or "head" in name:
                p.copy_(torch.randn_like(p) * 0.1)
    return bb


def _sample() -> TrainingSample:
    # prompt 6 tokens; turn 0 answers at completion[0:2], turn 1 at completion[5:8]
    return TrainingSample(
        prompt_ids=[1, 2, 3, 4, 5, 6],
        prompt_mask=[False] * 6,
        completion_ids=[10, 11, 12, 13, 14, 20, 21, 22],
        completion_mask=[True, True, False, False, False, True, True, True],
        completion_logprobs=[0.0] * 8,
        completion_temperatures=[1.0] * 8,
        decision_points=[
            DecisionPoint(0, 2, ["go", "look", "take mug"], 0, pi_hat=0.5),
            DecisionPoint(5, 8, ["take mug", "open drawer"], 1, pi_hat=0.3),
        ],
    )


def _context(sample: TrainingSample, response_start: int) -> torch.Tensor:
    return torch.tensor([sample.prompt_ids + sample.completion_ids[:response_start]], dtype=torch.long)


def _plain(bb: ValueNetworkBackbone, sample: TrainingSample, dp: DecisionPoint) -> list[float]:
    """Q+ of each action of one decision point, one plain forward per action."""
    o = _context(sample, dp.response_start)
    with torch.no_grad():
        return [
            float(bb.forward_q_plus_action(o, torch.tensor([tokenize_action(_CharTok(), a)]))[0])
            for a in dp.admissible_actions
        ]


def _block(bb: ValueNetworkBackbone, sample: TrainingSample, dp: DecisionPoint) -> list[float]:
    """The same values from the block-masked pass the warm start trains with."""
    acts = [torch.tensor(tokenize_action(_CharTok(), a)) for a in dp.admissible_actions]
    with torch.no_grad():
        return bb.forward_q_plus_action_set(_context(sample, dp.response_start), acts).tolist()


# ---------------------------------------------------------------- the reading


@pytest.mark.parametrize("mode", [None, "naive", "shared_o"])
def test_server_values_equal_plain_forwards_and_the_block_pass(mode, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    bb, sample = _bb(), _sample()
    records = _build_per_decision_point_value_tensors([sample], bb, _CharTok(), q_plus_mode=mode)
    assert len(records) == 2
    for record, dp in zip(records, sample.decision_points):
        o = _context(sample, dp.response_start)
        assert record["q_plus"] == pytest.approx(_plain(bb, sample, dp), abs=1e-5)
        assert record["q_plus"] == pytest.approx(_block(bb, sample, dp), abs=1e-5)
        with torch.no_grad():
            assert record["v"] == pytest.approx(float(bb.forward_v(o)[0]), abs=1e-5)
            assert record["v_target"] == pytest.approx(float(bb.forward_v_target(o)[0]), abs=1e-5)


def test_the_split_reading_is_not_the_plain_one():
    """Same weights, the two layouts: V agrees (one adapter either way), Q+ does not."""
    sample = _sample()
    for mode in ("naive", "shared_o"):
        split = _build_per_decision_point_value_tensors([sample], _bb(), _CharTok(), q_plus_mode=mode)
        plain = _build_per_decision_point_value_tensors([sample], _bb(split=False), _CharTok(), q_plus_mode=mode)
        for a, b in zip(split, plain):
            assert a["v"] == pytest.approx(b["v"], abs=1e-6)
            assert max(abs(x - y) for x, y in zip(a["q_plus"], b["q_plus"])) > 1e-3


def test_server_reading_equals_the_warm_start_scorer():
    """What push_eval scores (and the gate judged) is what the server serves."""
    bb, sample, tok = _bb(), _sample(), _CharTok()
    records = _build_per_decision_point_value_tensors([sample], bb, tok)
    score = build_value_fn(bb, tok, CPU)
    for record, dp in zip(records, sample.decision_points):
        v, q = score(_context(sample, dp.response_start)[0].tolist(), dp.admissible_actions)
        assert record["v"] == pytest.approx(v, abs=1e-5)
        assert record["q_plus"] == pytest.approx(q, abs=1e-5)


def test_the_whole_action_path_runs_on_the_split_reading():
    bb, sample = _bb(), _sample()
    paired, diagnostics = compute_advantages_and_targets(
        samples=[sample], episodic_reward=1.0, is_terminal=True, algorithm="arm", backbone=bb,
        tokenizer=_CharTok(), return_diagnostics=True, gamma=1.0, n_step=15, arm_phi_decay=0.9,
        arm_action_advantage_form="difference", arm_margin=0.1, arm_anchor=0.3, arm_target_form="average",
    )
    assert len(paired) == 1 and len(diagnostics) == 2
    for diag, dp in zip(diagnostics, sample.decision_points):
        assert diag.q_plus == pytest.approx(_plain(bb, sample, dp), abs=1e-5)
    targets = paired[0][1].decision_point_targets
    assert [t.executed_action for t in targets] == ["go", "open drawer"]
    assert all(t.v_target == pytest.approx(1.0) for t in targets)  # the real outcome, n_step = 15


# ---------------------------------------------------------------- the Q+ mode


def _ampere_with_flash(monkeypatch) -> torch.device:
    """Make "auto" see what it sees on an A100 with flash-attn installed."""
    monkeypatch.setattr(kernel, "_HAS_FLASH_ATTN", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    return torch.device("cuda")


def test_auto_avoids_the_kernel_and_says_so_once(monkeypatch, caplog):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(compute, "_SPLIT_READING_LOGGED", False)
    gpu = _ampere_with_flash(monkeypatch)
    assert _resolve_q_plus_mode(None, gpu) == "kernel"  # as before, without split adapters
    with caplog.at_level(logging.INFO, logger="prime_rl.advantage_server"):
        assert _resolve_q_plus_mode(None, gpu, split_adapters=True) == "shared_o"
        assert _resolve_q_plus_mode("auto", gpu, True) == "shared_o"
        assert _resolve_q_plus_mode(None, CPU, True) == "shared_o"
    lines = [r.getMessage() for r in caplog.records if "split adapters" in r.getMessage()]
    assert len(lines) == 1 and "'shared_o'" in lines[0] and "kernel cannot read" in lines[0]


def test_an_explicit_kernel_is_refused_and_the_other_modes_are_kept(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    with pytest.raises(NotImplementedError, match="cannot read split adapters"):
        _resolve_q_plus_mode("kernel", CPU, True)
    with pytest.raises(NotImplementedError, match="cannot read split adapters"):
        _build_per_decision_point_value_tensors([_sample()], _bb(), _CharTok(), q_plus_mode="kernel")
    monkeypatch.setenv(ENV, "kernel")
    with pytest.raises(NotImplementedError, match="cannot read split adapters"):
        _build_per_decision_point_value_tensors([_sample()], _bb(), _CharTok())
    for mode in ("naive", "shared_o"):
        assert _resolve_q_plus_mode(mode, CPU, True) == mode
        monkeypatch.setenv(ENV, mode)
        assert _resolve_q_plus_mode(None, CPU, True) == mode
    with pytest.raises(ValueError, match="Unknown q_plus_mode"):
        _resolve_q_plus_mode("fast", CPU, True)


def test_without_split_adapters_the_modes_resolve_as_before(monkeypatch, caplog):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(compute, "_SPLIT_READING_LOGGED", False)
    with caplog.at_level(logging.INFO, logger="prime_rl.advantage_server"):
        for mode in ("naive", "shared_o", "kernel"):
            assert _resolve_q_plus_mode(mode, CPU) == mode
            assert _resolve_q_plus_mode(mode, CPU, False) == mode
        assert _resolve_q_plus_mode(None, CPU) == "shared_o"
        assert _resolve_q_plus_mode(None, _ampere_with_flash(monkeypatch)) == "kernel"
    assert not [r for r in caplog.records if "split adapters" in r.getMessage()]
    assert compute._SPLIT_READING_LOGGED is False


# ---------------------------------------------------------------- refusals


def test_readings_that_send_the_context_through_q_plus_refuse():
    bb, ids, t = _bb(), torch.arange(1, 9)[None], torch.ones(1, dtype=torch.long)
    refused = [
        lambda: bb.forward_q_plus(ids, 7),
        lambda: bb.forward_q_plus_sampled_all_positions(ids),
        lambda: bb.forward_q_plus_sampled_all_positions(ids, use_flex_attn=False),
        lambda: bb.forward_q_plus_action_batched(ids, [t]),
        lambda: bb._forward_base(ids, Q_PLUS_SLOT),
        lambda: bb._forward_all_positions(ids, Q_PLUS_SLOT, bb.q_plus_head),
        lambda: kernel.forward_q_plus_sampled_all_positions_flex_kernel(bb, ids),
    ]
    for call in refused:
        with pytest.raises(NotImplementedError, match="Q\\+ adapter"):
            call()
    with pytest.raises(NotImplementedError, match="one row"):
        bb.forward_q_plus_action(torch.arange(6).view(2, 3), torch.arange(4).view(2, 2))


def test_token_level_arm_refuses_and_ppo_reads_v_alone():
    sample = _sample()
    with pytest.raises(NotImplementedError, match="token-level ARM"):
        compute_advantages_and_targets_arm([sample], 1.0, True, _bb())
    # PPO reads V and V_target only: one adapter each, the same in both layouts
    split = compute_advantages_and_targets_ppo([sample], 1.0, True, _bb())
    plain = compute_advantages_and_targets_ppo([sample], 1.0, True, _bb(split=False))
    assert split[0][0].advantages == pytest.approx(plain[0][0].advantages, abs=1e-6)


def test_the_same_readings_still_work_without_split_adapters():
    bb, ids = _bb(split=False), torch.arange(1, 9)[None]
    with torch.no_grad():
        assert bb.forward_q_plus(ids, 7).shape == (1,)
        assert bb.forward_q_plus_sampled_all_positions(ids, use_flex_attn=False)[0].shape == (1, 8)
        assert bb._forward_base(ids, Q_PLUS_SLOT).shape == (1, 8, 64)


# ---------------------------------------------------------------- the server process


def _app(monkeypatch, **kw):
    from prime_rl.advantage_server import server as server_module

    class _TinyAutoModel:
        @staticmethod
        def from_pretrained(name, **kwargs):  # noqa: ARG004
            return _tiny()

    monkeypatch.setattr(server_module, "AutoModel", _TinyAutoModel)
    return create_app(AdvantageServerConfig(model_name="tiny", lora=LORA, n_step=15, **kw))


def _weights(bb: ValueNetworkBackbone) -> bytes:
    buf = io.BytesIO()
    torch.save({n: p.detach().cpu() for n, p in bb.named_parameters() if p.requires_grad}, buf)
    return buf.getvalue()


def _warm(tmp_path, split: bool) -> str:
    mgr = AdvantageCheckpointManager(tmp_path / f"warm-{split}", CheckpointConfig(skip_optimizer=True))
    mgr.save(0, _bb(split=split), None)
    return str(mgr.get_ckpt_path(0) / "value_state.pt")


def test_the_switch_reaches_the_served_backbone(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert AdvantageServerConfig.model_fields["split_adapters"].default is False
    with TestClient(_app(monkeypatch)) as client:
        assert client.app.state.backbone.split_adapters is False
    with TestClient(_app(monkeypatch, split_adapters=True)) as client:
        assert client.app.state.backbone.split_adapters is True


def test_the_server_refuses_the_kernel_at_start_up(monkeypatch):
    monkeypatch.setenv(ENV, "kernel")
    with pytest.raises(NotImplementedError, match="cannot read split adapters"):
        with TestClient(_app(monkeypatch, split_adapters=True)):
            pass
    # without split adapters the same setting is a normal start
    with TestClient(_app(monkeypatch)) as client:
        assert client.get("/health").status_code == 200
    monkeypatch.setenv(ENV, "shared_o")
    with TestClient(_app(monkeypatch, split_adapters=True)) as client:
        assert client.get("/health").status_code == 200


@pytest.mark.parametrize("server_split", [False, True])
def test_weights_of_the_other_layout_are_refused(monkeypatch, server_split):
    monkeypatch.delenv(ENV, raising=False)
    body = _weights(_bb())
    with TestClient(_app(monkeypatch, split_adapters=server_split)) as client:
        live = dict(client.app.state.backbone.named_parameters())
        before = {n: p.detach().clone() for n, p in live.items() if p.requires_grad}
        wrong = {} if server_split else {"split_adapters": "1"}
        r = client.post("/update_weights", content=body, params=wrong)
        assert r.status_code == 409 and "split_adapters mismatch" in r.json()["error"]
        assert all(torch.equal(before[n], live[n]) for n in before)  # nothing was loaded
        assert client.get("/weight_status").json() == {"weight_step": 0}

        right = {"split_adapters": "1"} if server_split else {}
        assert client.post("/update_weights", content=body, params=right).status_code == 200
        assert client.get("/weight_status").json() == {"weight_step": 1}
        assert not all(torch.equal(before[n], live[n]) for n in before)


def test_the_server_loads_warm_weights_of_its_own_layout_only(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV, raising=False)
    sample = _sample()
    with TestClient(_app(monkeypatch, split_adapters=True, warm_start_path=_warm(tmp_path, True))) as client:
        served = client.app.state.backbone
        assert served.split_adapters is True
        records = _build_per_decision_point_value_tensors([sample], served, _CharTok())
        assert records[0]["q_plus"] == pytest.approx(_plain(_bb(), sample, sample.decision_points[0]), abs=1e-5)
    for server_split in (False, True):
        with pytest.raises(ValueError, match="split_adapters"):
            with TestClient(
                _app(monkeypatch, split_adapters=server_split, warm_start_path=_warm(tmp_path, not server_split))
            ):
                pass
