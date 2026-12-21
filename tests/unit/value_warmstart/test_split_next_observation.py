"""Architecture 3 with architecture 7's first stage: the context goes through V's adapter, and
Q+'s adapter, on the action and on the observation behind it, first learns to predict that
observation. The loss must be the one of plain forwards with each position's own adapter, the
stage must move Q+'s adapter alone, and the values must train and score on top of it.
With next_observation_context the stage moves the context adapter (V's) as well, and nothing else."""

import json

import pytest
import torch
from transformers import Qwen2Model

import prime_rl.value_warmstart.train as tr
from prime_rl.advantage_trainer.ckpt import load_warm_start
from prime_rl.configs.trainer import LoRAConfig
from prime_rl.orchestrator.value_networks import ValueNetworkBackbone
from prime_rl.trainer.models.layers.lora.multi_linear import MultiLoRALinear
from prime_rl.value_warmstart.push_eval import build_value_fn
from tests.unit.value_warmstart.test_next_observation import CTX, OBS, _acts, _qwen
from tests.unit.value_warmstart.test_read_once import ACTS, _CharTok, _config, _file

CPU = torch.device("cpu")
AT = [12, 30, 21, 30]


def _bb(trained=False, split=True):
    torch.manual_seed(0)
    bb = ValueNetworkBackbone(
        Qwen2Model(_qwen()), lora_config=LoRAConfig(rank=8, alpha=16.0, dropout=0.0), split_adapters=split
    )
    if trained:
        with torch.no_grad():
            for n, p in bb.named_parameters():
                if "lora_" in n or "head" in n:
                    p.copy_(torch.randn_like(p) * 0.1)
    return bb.train()


def _hand_loss(bb, n, a, o):
    """Cross-entropy of o behind a behind CTX[:n], the adapters applied by hand: V's on the
    first n positions, Q+'s on all that follow (scale = alpha / rank = 2)."""
    hooks = []
    for m in bb.base_model.modules():
        if isinstance(m, MultiLoRALinear):

            def fwd(x, m=m):
                out = [
                    m.base_layer(part) + 2.0 * (part @ m.lora_A[k].T) @ m.lora_B[k].T
                    for k, part in ((0, x[:, :n]), (1, x[:, n:]))
                ]
                return torch.cat(out, dim=1)

            hooks.append((m, m.forward))
            m.forward = fwd
    try:
        ids = torch.cat([CTX[:n], a, o])
        hidden = bb.base_model(ids[None]).last_hidden_state[0]
        logp = (hidden @ bb.base_model.embed_tokens.weight.T).log_softmax(-1)
        return sum(-float(logp[k - 1, ids[k]]) for k in range(len(ids) - len(o), len(ids)))
    finally:
        for m, f in hooks:
            m.forward = f


def test_each_position_predicts_with_its_own_adapter():
    bb = _bb(trained=True)
    with torch.no_grad():
        want = sum(_hand_loss(bb, n, a, o) for n, a, o in zip(AT, _acts(), OBS))
        loss, n, _ = bb.next_observation_loss(CTX, _acts(), OBS, AT)
        assert float(loss) == pytest.approx(want, rel=1e-5) and n == 14
        # the same weights without the split read the context through Q+'s adapter: another number
        whole = _bb(trained=True, split=False)
        assert abs(float(whole.next_observation_loss(CTX, _acts(), OBS, AT)[0]) - want) > 1e-3


def test_the_loss_reaches_both_adapters_but_never_the_heads():
    bb = _bb(trained=True)
    loss, _, _ = bb.next_observation_loss(CTX, _acts(), OBS, AT)
    loss.backward()
    got = {n for n, p in bb.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert any(n.endswith(".lora_B.1") for n in got) and any(n.endswith(".lora_B.0") for n in got)
    assert not any("head" in n or n.endswith((".lora_A.2", ".lora_B.2")) for n in got)


def _run(tmp_path, out, passes, context=False):
    cfg = _config(
        tmp_path, tmp_path / "r.msgpack", out, max_epochs=3, v_learning_rate=3e-3, q_plus_learning_rate=3e-3,
        max_grad_norm=1.0, next_observation_passes=passes, next_observation_learning_rate=1e-2,
        next_observation_context=context,
    )
    cfg.model.split_adapters = True
    bb = _bb()
    return bb, tr.train(cfg, backbone=bb, tokenizer=_CharTok())


def test_the_stage_moves_q_plus_adapter_alone_and_the_values_train_on_top(tmp_path):
    _file(tmp_path)
    start = {n: p.clone() for n, p in _bb().named_parameters()}
    new, s1 = _run(tmp_path, "new", 20)
    curve = json.loads((tmp_path / "new/next_observation/curve.json").read_text())["curve"]
    assert curve[-1]["loss_per_token"] < 0.8 * curve[0]["loss_per_token"]
    # the stage's own result: only Q+'s adapter moved, though the loss reaches V's as well
    kept = torch.load(tmp_path / "new/next_observation/checkpoints/step_0/trainer/value_state.pt", weights_only=False)
    for n, p in kept["trainable_state_dict"].items():
        assert (not torch.equal(p, start[n])) == n.endswith((".lora_A.1", ".lora_B.1")), n
    # the values then train on top of it, to other numbers than without the stage
    plain, s0 = _run(tmp_path, "plain", 0)
    assert not (tmp_path / "plain/next_observation").exists()
    for e in s1["epochs"]:
        assert e["l_v"] == e["l_v"] and e["l_q"] == e["l_q"]
    assert s0["epochs"][-1]["l_q"] != s1["epochs"][-1]["l_q"]
    # with the split, V's adapter is trained by Q+'s loss too, so V differs as well
    assert s0["epochs"][-1]["l_v"] != s1["epochs"][-1]["l_v"]
    # the saved weights score alike
    score = lambda x: build_value_fn(x, _CharTok(), CPU)(CTX.tolist(), ACTS)
    again = _bb(trained=True)
    load_warm_start(again, tmp_path / "new/checkpoints/step_0/trainer/value_state.pt")
    (v1, q1), (v2, q2) = score(again), score(new)
    assert v1 == pytest.approx(v2, abs=1e-5) and q1 == pytest.approx(q2, abs=1e-5)


def test_with_the_context_flag_the_stage_moves_both_adapters_and_nothing_else(tmp_path):
    _file(tmp_path)
    start = {n: p.clone() for n, p in _bb().named_parameters()}
    both, s2 = _run(tmp_path, "both", 20, context=True)
    curve = json.loads((tmp_path / "both/next_observation/curve.json").read_text())["curve"]
    assert curve[-1]["loss_per_token"] < 0.8 * curve[0]["loss_per_token"]
    kept = torch.load(tmp_path / "both/next_observation/checkpoints/step_0/trainer/value_state.pt", weights_only=False)
    moved = {n for n, p in kept["trainable_state_dict"].items() if not torch.equal(p, start[n])}
    # V's adapter (the context) and Q+'s adapter (action and observation); no head, not V-hat's adapter
    assert all(n.endswith((".lora_A.0", ".lora_B.0", ".lora_A.1", ".lora_B.1")) for n in moved), moved
    for end in (".lora_A.0", ".lora_B.0", ".lora_A.1", ".lora_B.1"):
        assert any(n.endswith(end) for n in moved), end
    # the values train on top of it, to other numbers than with Q+'s adapter alone
    _, s1 = _run(tmp_path, "alone", 20)
    for e in s2["epochs"]:
        assert e["l_v"] == e["l_v"] and e["l_q"] == e["l_q"]
    assert s1["epochs"][-1]["l_q"] != s2["epochs"][-1]["l_q"] and s1["epochs"][-1]["l_v"] != s2["epochs"][-1]["l_v"]
    # the saved weights score alike
    score = lambda x: build_value_fn(x, _CharTok(), CPU)(CTX.tolist(), ACTS)
    again = _bb(trained=True)
    load_warm_start(again, tmp_path / "both/checkpoints/step_0/trainer/value_state.pt")
    (v1, q1), (v2, q2) = score(again), score(both)
    assert v1 == pytest.approx(v2, abs=1e-5) and q1 == pytest.approx(q2, abs=1e-5)


def test_the_context_flag_needs_the_stage_and_split_adapters(tmp_path):
    _file(tmp_path)
    with pytest.raises(ValueError, match="next_observation_context"):
        _run(tmp_path, "no-stage", 0, context=True)
    cfg = _config(
        tmp_path, tmp_path / "r.msgpack", "no-split", next_observation_passes=2, next_observation_context=True
    )
    with pytest.raises(ValueError, match="next_observation_context"):
        tr.train(cfg, backbone=_bb(split=False), tokenizer=_CharTok())


@pytest.mark.parametrize("context", [False, True])
def test_a_finished_stage_is_loaded_into_a_split_network(tmp_path, monkeypatch, context):
    _file(tmp_path)
    first, _ = _run(tmp_path, "out", 2, context)
    import shutil

    shutil.rmtree(tmp_path / "out/resume")
    monkeypatch.setattr(
        ValueNetworkBackbone, "next_observation_loss", lambda *a, **k: pytest.fail("the stage ran twice")
    )
    second, _ = _run(tmp_path, "out", 2, context)
    for (n, p), q in zip(first.named_parameters(), second.parameters()):
        assert torch.equal(p, q), n
