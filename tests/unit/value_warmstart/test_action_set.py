"""Architecture 5: all available actions of a state are scored together. It must start as today's
design, ignore the order of the actions, and never mix the actions of two turns."""

import pytest
import torch
from transformers import Qwen2Config, Qwen2Model

import prime_rl.value_warmstart.train as tr
from prime_rl.advantage_server.action_advantage import tokenize_action
from prime_rl.advantage_trainer.ckpt import load_warm_start
from prime_rl.advantage_trainer.shared import setup_value_optimizer, value_regression_backward_read_once
from prime_rl.configs.trainer import LoRAConfig
from prime_rl.orchestrator.value_networks import ValueNetworkBackbone, ValueNetworkConfig
from prime_rl.value_warmstart.data import BranchedDataset, ReadOnceDataset
from prime_rl.value_warmstart.push_eval import build_value_fn
from tests.unit.value_warmstart.test_read_once import ACTS, _CharTok, _config, _file

CPU = torch.device("cpu")
DIM = 16
CTX = torch.arange(30, 60)


def _bb(dim=DIM, trained=True):
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256,
    )
    bb = ValueNetworkBackbone(
        Qwen2Model(cfg), lora_config=LoRAConfig(rank=8, alpha=16.0, dropout=0.0), action_set_head_dim=dim
    )
    if trained:
        with torch.no_grad():
            for n, p in bb.named_parameters():
                if "lora_" in n or n.endswith("head.linear.weight") or n == "action_set_head.out.weight":
                    p.copy_(torch.randn_like(p) * 0.1)
    return bb.train()


def _tok(a):
    return torch.tensor(tokenize_action(_CharTok(), a))


def _acts(names=ACTS):
    return [_tok(a) for a in names]


def _plain(bb, ctx, names):
    """Q+ of all actions of one state, one ordinary forward per action, then the comparison."""
    from prime_rl.orchestrator.value_networks import Q_PLUS_SLOT, _adapter_routing

    ends = []
    for a in names:
        ids = torch.cat([ctx, _tok(a)])[None]
        with _adapter_routing(Q_PLUS_SLOT, ids.numel()):
            ends.append(bb.base_model(ids).last_hidden_state[0, -1])
    ends = torch.stack(ends)
    return bb.q_plus_head(ends) + bb.action_set_head(ends, ends)


def _grads(bb):
    return {n: p.grad.clone() for n, p in bb.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}


def test_it_starts_as_todays_design():
    new, old = _bb(trained=False), _bb(dim=0, trained=False)
    state = new.state_dict()
    for k, v in old.state_dict().items():
        assert torch.equal(v, state[k]), k
    with torch.no_grad():
        for bb in (new, old):
            torch.manual_seed(5)
            for n, p in bb.named_parameters():
                if "lora_" in n or "q_plus_head" in n:
                    p.copy_(torch.randn_like(p) * 0.1)
        q = old.forward_q_plus_action_set(CTX, _acts(), [12, 30, 30, 21])
        assert torch.equal(new.forward_q_plus_action_set(CTX, _acts(), [12, 30, 30, 21]), q)
        # and today's design still equals one plain forward per action (the mask was rewritten)
        for i, n in enumerate([12, 30, 30, 21]):
            one = old.forward_q_plus_action(CTX[None, :n], _acts()[i][None])[0]
            assert float(q[i]) == pytest.approx(float(one), abs=1e-5)


def test_all_paths_give_the_plain_numbers_and_turns_do_not_mix():
    bb = _bb()
    with torch.no_grad():
        at30, at12 = _plain(bb, CTX, ACTS), _plain(bb, CTX[:12], ACTS[1:])
        assert torch.allclose(bb.forward_q_plus_action_set(CTX, _acts()), at30, atol=1e-5)
        assert torch.allclose(bb.forward_q_plus_action_shared_o(CTX[None], _acts()), at30, atol=1e-5)
        # two turns in one pass, their actions interleaved
        names = [(12, ACTS[1]), (30, ACTS[0]), (12, ACTS[2]), (30, ACTS[1]), (30, ACTS[2]), (12, ACTS[3]), (30, ACTS[3])]
        q = bb.forward_q_plus_action_set(CTX, [_tok(a) for _, a in names], [n for n, _ in names])
        assert torch.allclose(q[[1, 3, 4, 6]], at30, atol=1e-5) and torch.allclose(q[[0, 2, 5]], at12, atol=1e-5)


def test_order_does_not_matter_but_the_other_actions_do():
    bb = _bb()
    with torch.no_grad():
        q = bb.forward_q_plus_action_set(CTX, _acts())
        turned = bb.forward_q_plus_action_set(CTX, _acts(ACTS[::-1]))
        fewer = bb.forward_q_plus_action_set(CTX, _acts(ACTS[:2]))
        assert torch.allclose(turned.flip(0), q, atol=1e-5)
        assert (fewer - q[:2]).abs().min() > 1e-4
        old = _bb(dim=0)
        assert torch.allclose(
            old.forward_q_plus_action_set(CTX, _acts(ACTS[:2])), old.forward_q_plus_action_set(CTX, _acts())[:2], atol=1e-5
        )


def test_every_target_knows_its_available_actions(tmp_path):
    rows = BranchedDataset(_file(tmp_path), with_options=True)
    ds = ReadOnceDataset(rows)
    for it in ds.items:
        assert it.options == {n: tuple(ACTS) for n in {t[0] for t in it.targets}}
        assert all(t[1] in it.options[t[0]] for t in it.targets)
    plain = ReadOnceDataset(BranchedDataset(_file(tmp_path)))
    assert [i.targets for i in plain.items] == [i.targets for i in ds.items] and not any(i.options for i in plain.items)


def test_losses_and_gradients_equal_plain_forwards(tmp_path):
    ds, tok, bb = ReadOnceDataset(BranchedDataset(_file(tmp_path), with_options=True)), _CharTok(), _bb()
    items = [next(i for i in ds.items if i.stratum[0] == k) for k in (0, 1, 2)]
    new = [value_regression_backward_read_once(bb, it, tok, 0.1, CPU) for it in items]
    g_new = _grads(bb)
    bb.zero_grad()
    old = []
    for it in items:
        l_v = l_q = torch.zeros(())
        for n, a, g_v, w_v, g_q, w_q in it.targets:
            o = torch.tensor(it.token_ids[:n])
            l_v = l_v + w_v * (bb.forward_v(o[None])[0] - g_v) ** 2
            l_q = l_q + w_q * (_plain(bb, o, ACTS)[ACTS.index(a)] - g_q) ** 2
        ((l_v + l_q) * 0.1).backward()
        old.append((float(l_v) * 0.1, float(l_q) * 0.1))
    g_old = _grads(bb)
    for a, b in zip(new, old):
        assert a == pytest.approx(b, rel=1e-4)
    for part in ("query.weight", "key.weight", "value.weight", "mix.weight", "mix.bias", "out.weight"):
        assert f"action_set_head.{part}" in g_old, part
    assert g_old.keys() == g_new.keys() and not any(k.endswith(".2") for k in g_old)
    for k in g_old:
        assert (g_new[k] - g_old[k]).abs().max() / g_old[k].abs().max() < 1e-3, k


def test_the_head_has_its_own_optimizer_group():
    bb = _bb()
    opt = setup_value_optimizer(bb, 1e-3, 2e-3, fp32_master=True, head_lr=1e-5, action_set_head_lr=3e-5)
    assert [g["lr"] for g in opt.param_groups] == [1e-3, 2e-3, 0.0, 1e-5, 1e-5, 3e-5]
    count = lambda ps: sum(p.numel() for p in ps)
    assert count(opt.param_groups[-1]["params"]) == count(bb.action_set_head.parameters())
    assert sum(count(g["params"]) for g in opt.param_groups) == count(p for p in bb.parameters() if p.requires_grad)
    bb.freeze_base_weights()
    for backbone, lr in ((bb, None), (_bb(dim=0), 3e-5)):
        with pytest.raises(ValueError, match="action_set_head_lr"):
            setup_value_optimizer(backbone, 1e-3, 1e-3, head_lr=1e-5, action_set_head_lr=lr)


def _cfg(tmp_path, out="out", dim=DIM, **kw):
    cfg = _config(tmp_path, tmp_path / "r.msgpack", out, action_set_head_learning_rate=1e-3 if dim else None, **kw)
    cfg.model.action_set_head_dim = dim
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
    assert bb.action_set_head.out.weight.abs().max() > 0
    again, ids = _bb(), CTX.tolist()
    score = lambda b: build_value_fn(b, _CharTok(), CPU)(ids, ACTS)
    with torch.no_grad():
        assert score(bb)[1] == pytest.approx(_plain(bb, CTX, ACTS).tolist(), abs=1e-5)
    assert abs(score(again)[1][0] - score(bb)[1][0]) > 1e-3
    saved = tmp_path / "out/checkpoints/step_0/trainer/value_state.pt"
    load_warm_start(again, saved)
    (v1, q1), (v2, q2) = score(again), score(bb)
    assert v1 == pytest.approx(v2, abs=1e-5) and q1 == pytest.approx(q2, abs=1e-5)
    with pytest.raises(ValueError, match="disagree about the action-set head"):
        load_warm_start(_bb(dim=0), saved)


def test_it_refuses_what_it_cannot_do(tmp_path):
    _file(tmp_path)
    with pytest.raises(ValueError, match="needs data.read_once"):
        tr.train(_cfg(tmp_path, data={"read_once": False}), backbone=_bb(), tokenizer=_CharTok())
    with pytest.raises(ValueError, match="disagree"):
        tr.train(_cfg(tmp_path), backbone=_bb(dim=0), tokenizer=_CharTok())
    with pytest.raises(ValueError, match="all available actions"):
        _bb().forward_q_plus_action(CTX[None], _acts()[0][None])
    with pytest.raises(NotImplementedError, match="kernel"):
        _bb().forward_q_plus_action_batched(CTX[None], _acts())
    assert ValueNetworkConfig(base_model_name="x", lora=LoRAConfig()).action_set_head_dim == 0
