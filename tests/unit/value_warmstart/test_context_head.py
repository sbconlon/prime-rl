"""Architecture 4: Q+ adds what the action's last token finds when it attends to the whole
context. It must start as today's design, and every path must give the same numbers."""

import math

import pytest
import torch
from transformers import Qwen2Config, Qwen2Model

import prime_rl.value_warmstart.train as tr
from prime_rl.advantage_server.action_advantage import tokenize_action
from prime_rl.advantage_trainer.ckpt import load_warm_start
from prime_rl.advantage_trainer.shared import setup_value_optimizer, value_regression_backward_read_once
from prime_rl.configs.trainer import LoRAConfig
from prime_rl.orchestrator.value_networks import ContextHead, ValueNetworkBackbone, ValueNetworkConfig
from prime_rl.value_warmstart.data import BranchedDataset, ReadOnceDataset
from prime_rl.value_warmstart.push_eval import build_value_fn
from tests.unit.value_warmstart.test_read_once import ACTS, _CharTok, _config, _file

CPU = torch.device("cpu")
DIM = 16


def _bb(dim=DIM, trained=True):
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256,
    )
    bb = ValueNetworkBackbone(
        Qwen2Model(cfg), lora_config=LoRAConfig(rank=8, alpha=16.0, dropout=0.0), context_head_dim=dim
    )
    if trained:
        with torch.no_grad():
            for n, p in bb.named_parameters():
                if "lora_" in n or n.endswith("head.linear.weight") or n == "context_head.out.weight":
                    p.copy_(torch.randn_like(p) * 0.1)
    return bb.train()


def _acts():
    return [torch.tensor(tokenize_action(_CharTok(), a)) for a in ACTS]


def _grads(bb):
    return {n: p.grad.clone() for n, p in bb.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}


def test_it_starts_as_todays_design():
    new, old = _bb(trained=False), _bb(dim=0, trained=False)
    state = new.state_dict()
    for k, v in old.state_dict().items():
        assert torch.equal(v, state[k]), k
    with torch.no_grad():  # any trained linear head and adapters: the added part is still zero
        for bb in (new, old):
            torch.manual_seed(5)
            for n, p in bb.named_parameters():
                if "lora_" in n or "q_plus_head" in n:
                    p.copy_(torch.randn_like(p) * 0.1)
        ids = torch.arange(30, 60)
        assert torch.equal(new.forward_q_plus_action_set(ids, _acts()), old.forward_q_plus_action_set(ids, _acts()))


def test_the_head_by_hand():
    torch.manual_seed(1)
    h = ContextHead(64, DIM)
    torch.nn.init.normal_(h.out.weight)
    ends, states = torch.randn(2, 64) * 3, torch.randn(5, 64) * 7
    keep = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    unit = lambda x: x / math.sqrt(float((x * x).mean()))
    want = []
    for i in range(2):
        q = h.query.weight @ unit(ends[i])
        seen = [unit(s) for s, k in zip(states, keep[i]) if k]
        read = []
        for part in range(4):
            cut = slice(part * DIM // 4, (part + 1) * DIM // 4)
            score = torch.stack([(h.key.weight @ s)[cut] @ q[cut] / math.sqrt(DIM // 4) for s in seen])
            w = score.exp() / score.exp().sum()
            read.append(sum(w_ * (h.value.weight @ s)[cut] for w_, s in zip(w, seen)))
        want.append(h.out.weight @ torch.nn.functional.gelu(h.mix.weight @ torch.cat([*read, q]) + h.mix.bias))
    assert torch.allclose(h(ends, states, keep), torch.cat(want), atol=1e-5)
    assert (h(ends, states, keep) - h(ends, states))[0].abs() > 1e-4


def test_all_paths_give_the_plain_numbers():
    bb, ids, acts = _bb(), torch.arange(30, 60), _acts()
    lengths = [12, 30, 30, 21]
    with torch.no_grad():
        plain = [float(bb.forward_q_plus_action(ids[None, :n], a[None])[0]) for n, a in zip(lengths, acts)]
        assert bb.forward_q_plus_action_set(ids, acts, lengths).tolist() == pytest.approx(plain, abs=1e-5)
        full = [float(bb.forward_q_plus_action(ids[None], a[None])[0]) for a in acts]
        assert bb.forward_q_plus_action_shared_o(ids[None], acts).tolist() == pytest.approx(full, abs=1e-5)
        # rows of one batch, padded on the right
        pad = torch.full((len(acts), max(len(a) for a in acts)), 7)
        for i, a in enumerate(acts):
            pad[i, : len(a)] = a
        rows = bb.forward_q_plus_action(ids.repeat(len(acts), 1), pad, torch.tensor([len(a) for a in acts]))
        assert rows.tolist() == pytest.approx(full, abs=1e-5)
        # the head is not a bystander
        bb.context_head.out.weight.zero_()
        assert max(abs(a - float(b)) for a, b in zip(full, bb.forward_q_plus_action_set(ids, acts))) > 1e-3


def test_v_is_untouched():
    ids = torch.arange(30, 60)[None]
    with torch.no_grad():
        bb = _bb()
        v = float(bb.forward_v(ids)[0])
        for p in bb.context_head.parameters():
            p.normal_()
        assert float(bb.forward_v(ids)[0]) == v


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
    for part in ("query.weight", "key.weight", "value.weight", "mix.weight", "mix.bias", "out.weight"):
        assert f"context_head.{part}" in g_old, part
    assert g_old.keys() == g_new.keys() and not any(k.endswith(".2") for k in g_old)
    for k in g_old:
        assert (g_new[k] - g_old[k]).abs().max() / g_old[k].abs().max() < 1e-3, k


def test_the_head_has_its_own_optimizer_group():
    bb = _bb()
    opt = setup_value_optimizer(bb, 1e-3, 2e-3, fp32_master=True, head_lr=1e-5, context_head_lr=3e-5)
    assert [g["lr"] for g in opt.param_groups] == [1e-3, 2e-3, 0.0, 1e-5, 1e-5, 3e-5]
    count = lambda ps: sum(p.numel() for p in ps)
    assert count(opt.param_groups[-1]["params"]) == count(bb.context_head.parameters())
    assert sum(count(g["params"]) for g in opt.param_groups) == count(p for p in bb.parameters() if p.requires_grad)
    bb.freeze_base_weights()
    for backbone, lr in ((bb, None), (_bb(dim=0), 3e-5)):
        with pytest.raises(ValueError, match="context_head_lr"):
            setup_value_optimizer(backbone, 1e-3, 1e-3, head_lr=1e-5, context_head_lr=lr)


def _cfg(tmp_path, out="out", dim=DIM, **kw):
    cfg = _config(tmp_path, tmp_path / "r.msgpack", out, context_head_learning_rate=1e-3 if dim else None, **kw)
    cfg.model.context_head_dim = dim
    return cfg


@pytest.mark.parametrize("head_lr", [None, 1e-3])
def test_training_end_to_end_and_the_saved_weights_score_alike(tmp_path, head_lr):
    _file(tmp_path)
    cfg = _cfg(
        tmp_path, max_epochs=8, v_learning_rate=3e-3, q_plus_learning_rate=3e-3,
        head_learning_rate=head_lr, max_grad_norm=1.0,
    )
    bb = _bb(trained=False)
    s = tr.train(cfg, backbone=bb, tokenizer=_CharTok())
    assert s["epochs"][-1]["l_q"] < s["epochs"][0]["l_q"] and s["epochs"][-1]["l_v"] < s["epochs"][0]["l_v"]
    assert bb.context_head.out.weight.abs().max() > 0
    again, ids = _bb(), list(range(30, 60))
    score = lambda b: build_value_fn(b, _CharTok(), CPU)(ids, ACTS)
    assert abs(score(again)[1][0] - score(bb)[1][0]) > 1e-3
    saved = tmp_path / "out/checkpoints/step_0/trainer/value_state.pt"
    load_warm_start(again, saved)
    (v1, q1), (v2, q2) = score(again), score(bb)
    assert v1 == pytest.approx(v2, abs=1e-5) and q1 == pytest.approx(q2, abs=1e-5)
    # weights with a head never load into a network without one, nor the other way round
    with pytest.raises(ValueError, match="disagree about the context head"):
        load_warm_start(_bb(dim=0), saved)


def test_it_refuses_what_it_cannot_do(tmp_path):
    _file(tmp_path)
    with pytest.raises(ValueError, match="disagree"):
        tr.train(_cfg(tmp_path), backbone=_bb(dim=0), tokenizer=_CharTok())
    tr.train(_cfg(tmp_path, out="plain", dim=0, max_epochs=1), backbone=_bb(dim=0), tokenizer=_CharTok())
    with pytest.raises(ValueError, match="disagree about the context head"):
        load_warm_start(_bb(), tmp_path / "plain/checkpoints/step_0/trainer/value_state.pt")
    with pytest.raises(NotImplementedError, match="kernel"):
        _bb().forward_q_plus_action_batched(torch.arange(5)[None], _acts())
    with pytest.raises(ValueError, match="multiple of 4"):
        ContextHead(64, 10)
    assert ValueNetworkConfig(base_model_name="x", lora=LoRAConfig()).context_head_dim == 0
