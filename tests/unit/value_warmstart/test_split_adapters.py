"""Architecture 3: the context goes through V's adapter, Q+'s adapter acts on the action's
tokens alone. One pass must give the same numbers and gradients as plain forwards."""

import pytest
import torch
from transformers import Qwen2Config, Qwen2Model

import prime_rl.value_warmstart.train as tr
from prime_rl.advantage_server.action_advantage import tokenize_action
from prime_rl.advantage_trainer.ckpt import load_warm_start
from prime_rl.advantage_trainer.shared import value_regression_backward_read_once
from prime_rl.configs.trainer import LoRAConfig
from prime_rl.orchestrator.value_networks import ValueNetworkBackbone, ValueNetworkConfig
from prime_rl.value_warmstart.data import BranchedDataset, ReadOnceDataset
from prime_rl.value_warmstart.push_eval import build_value_fn
from tests.unit.value_warmstart.test_read_once import ACTS, _CharTok, _config, _file

CPU = torch.device("cpu")


def _bb(split=True, heads=True):
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256,
    )
    bb = ValueNetworkBackbone(
        Qwen2Model(cfg), lora_config=LoRAConfig(rank=8, alpha=16.0, dropout=0.0), split_adapters=split
    )
    with torch.no_grad():
        for n, p in bb.named_parameters():
            if "lora_" in n:
                p.copy_(torch.randn_like(p) * 0.1)
            elif "head" in n and heads:
                p.copy_(torch.randn_like(p) * 0.1)
    return bb.train()


def _acts():
    return [torch.tensor(tokenize_action(_CharTok(), a)) for a in ACTS]


def _scramble(bb, slot):
    with torch.no_grad():
        for n, p in bb.named_parameters():
            if n.endswith((f"lora_A.{slot}", f"lora_B.{slot}")):
                p.copy_(torch.randn_like(p))


def _by_hand(bb, ids, n_ctx):
    """Q+ with the adapters applied by hand: the two halves of the row run through a hook
    that computes base + scale * B A x with the adapter that belongs to each position."""
    from prime_rl.trainer.models.layers.lora.multi_linear import MultiLoRALinear

    hooks = []
    for m in bb.base_model.modules():
        if isinstance(m, MultiLoRALinear):

            def fwd(x, m=m):
                out = [
                    m.base_layer(part) + 2.0 * (part @ m.lora_A[k].T) @ m.lora_B[k].T
                    for k, part in ((0, x[:, :n_ctx]), (1, x[:, n_ctx:]))
                ]
                return torch.cat(out, dim=1)

            hooks.append((m, m.forward))
            m.forward = fwd
    try:
        with torch.no_grad():
            return float(bb.q_plus_head(bb.base_model(ids).last_hidden_state[0, -1]))
    finally:
        for m, f in hooks:
            m.forward = f


def test_each_position_uses_its_own_adapter():
    bb, ids, a = _bb(), torch.arange(30, 60)[None], _acts()[1][None]
    with torch.no_grad():
        q = float(bb.forward_q_plus_action(ids, a)[0])
    assert q == pytest.approx(_by_hand(bb, torch.cat([ids, a], dim=1), 30), abs=1e-4)
    # and it is not what two separate networks give
    with torch.no_grad():
        assert abs(q - float(_bb(split=False).forward_q_plus_action(ids, a)[0])) > 1e-3


def test_both_adapters_matter_for_q_plus_and_only_one_for_v():
    ids, a = torch.arange(30, 60)[None], _acts()[0][None]
    for slot in (0, 1):
        bb = _bb()
        with torch.no_grad():
            v0, q0 = float(bb.forward_v(ids)[0]), float(bb.forward_q_plus_action(ids, a)[0])
            _scramble(bb, slot)
            v1, q1 = float(bb.forward_v(ids)[0]), float(bb.forward_q_plus_action(ids, a)[0])
        assert abs(q1 - q0) > 1e-3
        assert (abs(v1 - v0) > 1e-3) == (slot == 0)


def test_one_pass_gives_the_plain_numbers():
    bb, ids, acts = _bb(), torch.arange(30, 60), _acts()
    lengths = [12, 30, 30, 21]
    with torch.no_grad():
        v, q = bb.forward_v_and_actions(ids, acts, lengths)
        for i, (n, a) in enumerate(zip(lengths, acts)):
            assert float(v[n - 1]) == pytest.approx(float(bb.forward_v(ids[None, :n])[0]), abs=1e-5)
            assert float(q[i]) == pytest.approx(float(bb.forward_q_plus_action(ids[None, :n], a[None])[0]), abs=1e-5)
        assert torch.allclose(q, bb.forward_q_plus_action_set(ids, acts, lengths), atol=1e-6)
        # the scorer's GPU path: one prefill through V's adapter, then each action through Q+'s
        shared = bb.forward_q_plus_action_shared_o(ids[None], acts)
        plain = torch.stack([bb.forward_q_plus_action(ids[None], a[None])[0] for a in acts])
    assert torch.allclose(shared, plain, atol=1e-5)


def _grads(bb):
    return {n: p.grad.clone() for n, p in bb.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}


def test_losses_and_gradients_equal_plain_forwards(tmp_path):
    rows = BranchedDataset(_file(tmp_path))
    ds, tok, bb = ReadOnceDataset(rows), _CharTok(), _bb()
    items = [next(i for i in ds.items if i.stratum[0] == k) for k in (0, 1, 2)]
    new = [value_regression_backward_read_once(bb, it, tok, 0.1, CPU) for it in items]
    g_new = _grads(bb)
    bb.zero_grad()
    old = []
    for it in items:
        l_v = l_q = torch.zeros(())
        for n, a, g_v, w_v, g_q, w_q in it.targets:
            o = torch.tensor([it.token_ids[:n]])
            l_v = l_v + w_v * (bb.forward_v(o)[0] - g_v) ** 2
            l_q = l_q + w_q * (bb.forward_q_plus_action(o, torch.tensor([tokenize_action(tok, a)]))[0] - g_q) ** 2
        ((l_v + l_q) * 0.1).backward()
        old.append((float(l_v) * 0.1, float(l_q) * 0.1))
    g_old = _grads(bb)
    for a, b in zip(new, old):
        assert a == pytest.approx(b, rel=1e-4)
    assert new[0][0] == 0.0 and min(new[0][1], *new[1], *new[2]) > 0
    for part in (".lora_A.0", ".lora_B.0", ".lora_A.1", ".lora_B.1", "v_head", "q_plus_head"):
        assert any(part in k for k in g_old), part
    assert g_old.keys() == g_new.keys() and not any(k.endswith(".2") for k in g_old)
    for k in g_old:
        assert (g_new[k] - g_old[k]).abs().max() / g_old[k].abs().max() < 1e-3, k


def test_forced_steps_alone_train_the_shared_encoding(tmp_path):
    rows = BranchedDataset(_file(tmp_path), forced_step_only=True)
    bb = _bb()
    value_regression_backward_read_once(
        bb, next(i for i in ReadOnceDataset(rows).items if i.stratum[0] == 0), _CharTok(), 1.0, CPU
    )
    g = _grads(bb)
    assert any(".lora_B.0" in k for k in g) and any(".lora_B.1" in k for k in g) and not any("v_head" in k for k in g)


def _cfg(tmp_path, out="out", **kw):
    cfg = _config(tmp_path, tmp_path / "r.msgpack", out, **kw)
    cfg.model.split_adapters = True
    return cfg


def test_training_end_to_end_and_the_saved_weights_score_alike(tmp_path):
    _file(tmp_path)
    cfg = _cfg(tmp_path, max_epochs=8, v_learning_rate=3e-3, q_plus_learning_rate=3e-3)
    bb = _bb(heads=False)
    s = tr.train(cfg, backbone=bb, tokenizer=_CharTok())
    assert s["epochs"][-1]["l_q"] < s["epochs"][0]["l_q"] and s["epochs"][-1]["l_v"] < s["epochs"][0]["l_v"]
    again, ids = _bb(), list(range(30, 60))
    score = lambda b: build_value_fn(b, _CharTok(), CPU)(ids, ACTS)
    assert abs(score(again)[0] - score(bb)[0]) > 1e-3
    load_warm_start(again, tmp_path / "out/checkpoints/step_0/trainer/value_state.pt")
    (v1, q1), (v2, q2) = score(again), score(bb)
    assert v1 == pytest.approx(v2, abs=1e-5) and q1 == pytest.approx(q2, abs=1e-5)


def test_it_refuses_what_it_cannot_do(tmp_path):
    _file(tmp_path)
    with pytest.raises(ValueError, match="needs data.read_once"):
        tr.train(_cfg(tmp_path, data={"read_once": False}), backbone=_bb(), tokenizer=_CharTok())
    with pytest.raises(ValueError, match="disagree"):
        tr.train(_cfg(tmp_path), backbone=_bb(split=False), tokenizer=_CharTok())
    with pytest.raises(NotImplementedError, match="one row"):
        _bb().forward_q_plus_action(torch.arange(6).view(2, 3), torch.arange(4).view(2, 2))
    with pytest.raises(NotImplementedError, match="kernel"):
        _bb().forward_q_plus_action_batched(torch.arange(5)[None], _acts())
    with pytest.raises(ValueError, match="split_adapters = True"):
        _bb(split=False).forward_v_and_actions(torch.arange(5), _acts())
    assert ValueNetworkConfig(base_model_name="x", lora=LoRAConfig()).split_adapters is False
