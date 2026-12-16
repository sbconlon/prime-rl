"""Architecture 2: V and Q+ from one network, the advantage centred on the policy.
Checked against the definition written out with one plain forward per number."""

import json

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
from prime_rl.value_warmstart.push_eval import build_value_fn, rule_advantages, score_states
from tests.unit.value_warmstart.test_read_once import ACTS, _CharTok, _config, _file, _records

CPU = torch.device("cpu")
PI = [0.6, 0.25, 0.1, 0.03]  # 0.98 of the policy's weight is on available actions


def _bb(seed=0, centred=True, heads=True):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256,
    )
    bb = ValueNetworkBackbone(Qwen2Model(cfg), lora_config=LoRAConfig(rank=8, alpha=16.0, dropout=0.0), centred=centred)
    with torch.no_grad():
        for n, p in bb.named_parameters():
            if "lora_" in n:
                p.copy_(torch.randn_like(p) * 0.1)
            elif "head" in n and heads:
                p.copy_(torch.randn_like(p) * 0.1)
    return bb.train()


def _nodes(tmp_path, games=("g1", "g2", "g3"), turns=(0, 2), admissible=ACTS):
    """Policy probabilities as the collect writes them: block 0 is the greedy one and not used."""
    for g in games:
        for t in turns:
            d = tmp_path / "nodes" / g / f"{g}-t0"
            d.mkdir(parents=True, exist_ok=True)
            row = [p / sum(PI) for p in PI]
            blocks = [{"row": [1.0, 0.0, 0.0, 0.0], "mass": 1.0}] + [{"row": row, "mass": sum(PI)}] * 2
            (d / f"t{t}.json").write_text(json.dumps({"admissible": admissible, "blocks": blocks}))


def _data(tmp_path, **kw):
    _nodes(tmp_path, kw.pop("games", ("g1", "g2", "g3")), kw.pop("turns", (0, 2)))
    return BranchedDataset(_file(tmp_path), with_policy=True, **kw)


def _naive(bb, ids, n, action):
    """V(o) and Q+(o, a) from the definition, one forward per number."""
    o = torch.tensor([ids[:n]])
    v = bb.forward_v(o)[0]
    f = torch.stack([bb.forward_q_plus_action(o, torch.tensor([tokenize_action(_CharTok(), a)]))[0] for a in ACTS])
    pi = torch.tensor(PI) / sum(PI)
    return v, v + f[ACTS.index(action)] - (pi * f).sum()


def _grads(bb):
    return {n: p.grad.clone() for n, p in bb.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}


def test_which_turns_have_the_policy(tmp_path):
    ds = ReadOnceDataset(_data(tmp_path))
    for it in ds.items:
        kind, lengths = it.stratum[0], [t[0] for t in it.targets]
        if kind == 0:  # forced states: all of them
            assert list(it.policy) == sorted(set(lengths)) and len(it.policy) == 1
        elif kind == 1:  # ordinary play: turns 0 and 2 were measured, 1 and 3 were not
            assert sorted(it.policy) == [lengths[0], lengths[2]]
        else:  # after a forced step the game is another one: the trunk's numbers must not leak in
            assert it.policy == {}
        for actions, pi in it.policy.values():
            assert actions == ACTS and pi == pytest.approx([p / sum(PI) for p in PI])
    forced, trunk = 6 * 8, 3 * 4
    later = sum(len(it.targets) for it in ds.items if it.stratum[0] == 2)
    assert ds.action_targets() == (forced + 3 * 2, forced + trunk + later)


def test_q_plus_averages_to_v_under_the_policy():
    bb = _bb()
    ids = torch.arange(30, 60)
    acts = [torch.tensor(tokenize_action(_CharTok(), a)) for a in ACTS]
    pi = torch.tensor(PI) / sum(PI)
    v, adv = bb.forward_centred(ids, [(12, acts, pi), (30, acts, pi)])
    assert v.shape == (30,) and v.dtype == torch.float32
    for n, a in zip((12, 30), adv):
        assert float((pi * a).sum()) == pytest.approx(0.0, abs=1e-6) and a.abs().max() > 1e-3
        for i, text in enumerate(ACTS):
            v1, q1 = _naive(bb, ids.tolist(), n, text)
            assert float(v[n - 1]) == pytest.approx(float(v1), abs=1e-5)
            assert float(v[n - 1] + a[i]) == pytest.approx(float(q1), abs=1e-5)


def test_losses_and_gradients_equal_the_definition(tmp_path):
    ds, tok = ReadOnceDataset(_data(tmp_path, forced_step_only=True)), _CharTok()
    bb = _bb()
    items = [next(i for i in ds.items if i.stratum[0] == k) for k in (0, 1)]
    new = [value_regression_backward_read_once(bb, it, tok, 0.1, CPU) for it in items]
    g_new = _grads(bb)
    bb.zero_grad()
    old = []
    for it in items:
        l_v = l_q = torch.zeros(())
        for n, a, g_v, w_v, g_q, w_q in it.targets:
            v, q = _naive(bb, it.token_ids, n, a)
            l_v = l_v + w_v * (v - g_v) ** 2
            l_q = l_q + (w_q * (q - g_q) ** 2 if n in it.policy else 0.0)
        ((l_v + l_q) * 0.1).backward()
        old.append((float(l_v) * 0.1, float(l_q) * 0.1))
    g_old = _grads(bb)
    for a, b in zip(new, old):
        assert a == pytest.approx(b, rel=1e-4)
    assert new[0][0] == 0.0 and new[0][1] > 0 and new[1][0] > 0 and new[1][1] > 0
    # centring removes every constant, so the action head's bias has no gradient (rounding only)
    for g in (g_old, g_new):
        assert float(g.pop("q_plus_head.linear.bias", torch.zeros(1)).abs().max()) < 1e-6
    assert g_old.keys() == g_new.keys()
    for k in g_old:
        assert (g_new[k] - g_old[k]).abs().max() / g_old[k].abs().max() < 1e-3, k
    # one adapter and both heads; the Q+ and V_target adapters are out of it
    assert any(".lora_A.0" in k for k in g_old) and any("v_head" in k for k in g_old) and any("q_plus_head" in k for k in g_old)
    assert not any(k.endswith((".1", ".2")) for k in g_old)


def test_forced_outcomes_teach_v_the_policy_weighted_mean():
    """Four actions with known win rates, no V target at all: V must come out as the
    average under the policy (0.64), not the plain average over the tried actions (0.5)."""
    from prime_rl.value_warmstart.data import FORCED, Reading

    ids, rates = list(range(40, 52)), [1.0, 0.0, 0.4, 0.6]
    pi = [0.55, 0.3, 0.1, 0.05]
    reading = Reading(ids, [(12, a, 0.0, 0.0, r, 0.25) for a, r in zip(ACTS, rates)], 1.0, "branch", (FORCED, 0), {12: (ACTS, pi)})
    bb = _bb(heads=False)
    opt = torch.optim.Adam([p for p in bb.parameters() if p.requires_grad], lr=3e-3)
    for _ in range(300):
        opt.zero_grad()
        loss = value_regression_backward_read_once(bb, reading, _CharTok(), 1.0, CPU)
        opt.step()
    assert loss[1] < 1e-3
    want = sum(p * r for p, r in zip(pi, rates))
    assert want == pytest.approx(0.62) and float(bb.forward_v(torch.tensor([ids]))[0]) == pytest.approx(want, abs=0.03)


def test_a_turn_without_the_policy_trains_v_alone(tmp_path):
    ds = ReadOnceDataset(_data(tmp_path))
    later = next(i for i in ds.items if i.stratum[0] == 2)
    bb = _bb()
    l_v, l_q = value_regression_backward_read_once(bb, later, _CharTok(), 1.0, CPU)
    g = _grads(bb)
    assert l_v > 0 and l_q == 0.0 and any("v_head" in k for k in g) and not any("q_plus_head" in k for k in g)


def test_the_scorer_reads_the_same_numbers_as_training(tmp_path, monkeypatch):
    bb, ids = _bb(), list(range(30, 60))
    value_fn = build_value_fn(bb, _CharTok(), CPU)
    assert value_fn.needs_policy
    v, q = value_fn(ids, ACTS, PI)  # as the node file gives it: adds up to 0.98
    for i, a in enumerate(ACTS):
        v1, q1 = _naive(bb, ids, 30, a)
        assert v == pytest.approx(float(v1), abs=1e-5) and q[i] == pytest.approx(float(q1), abs=1e-5)
    # the GPU branch of the scorer (one prefill, then each action)
    acts = [torch.tensor(tokenize_action(_CharTok(), a)) for a in ACTS]
    with torch.no_grad():
        shared = bb.forward_q_plus_action_shared_o(torch.tensor([ids]), acts)
        plain = torch.stack([bb.forward_q_plus_action(torch.tensor([ids]), a[None])[0] for a in acts])
    assert torch.allclose(shared, plain, atol=1e-5)
    # V drops out of the rule: only the advantages decide
    push = rule_advantages(q, v, PI, margin=0.1, anchor=0.3)
    assert push == pytest.approx(rule_advantages([x - v for x in q], 0.0, PI, margin=0.1, anchor=0.3), abs=1e-6)


def test_score_states_hands_the_policy_to_a_centred_network():
    from prime_rl.value_warmstart.push_eval import GoldState

    st = GoldState("g", "t", 0, [1, 2, 3], ACTS, ACTS[0], {a: [1.0, 1.0] for a in ACTS})
    seen = []

    def fn(o, adm, pi):
        seen.append(pi)
        return 0.5, [0.5] * len(adm)

    fn.needs_policy = True
    assert score_states([st], fn, lambda s: PI)[0]["scored"] and seen == [PI]
    assert score_states([st], lambda o, adm: (0.5, [0.5] * len(adm)), lambda s: PI)[0]["scored"]


def _cfg(tmp_path, out="out", **kw):
    cfg = _config(tmp_path, tmp_path / "r.msgpack", out, **kw)
    cfg.model.centred = True
    return cfg


def test_training_end_to_end_and_the_saved_weights_score_alike(tmp_path):
    _nodes(tmp_path)
    _file(tmp_path)
    cfg = _cfg(tmp_path, max_epochs=8, v_learning_rate=3e-3, q_plus_learning_rate=3e-3, data={"forced_step_only": False, "thin_later_turns": 4})
    bb = _bb(heads=False)
    s = tr.train(cfg, backbone=bb, tokenizer=_CharTok())
    assert s["epochs"][-1]["l_q"] < s["epochs"][0]["l_q"] and s["epochs"][-1]["l_v"] < s["epochs"][0]["l_v"]
    again = _bb()  # the same frozen base, other adapters and heads
    ids = list(range(30, 60))
    assert abs(float(again.forward_v(torch.tensor([ids]))[0]) - float(bb.forward_v(torch.tensor([ids]))[0])) > 1e-3
    load_warm_start(again, tmp_path / "out/checkpoints/step_0/trainer/value_state.pt")
    with torch.no_grad():
        for m in (bb, again):
            m.eval()
        # V_target is a copy of the shared network's V
        assert float(again.forward_v_target(torch.tensor([ids]))[0]) == pytest.approx(float(bb.forward_v(torch.tensor([ids]))[0]), abs=1e-5)
    assert build_value_fn(again, _CharTok(), CPU)(ids, ACTS, PI)[1] == pytest.approx(build_value_fn(bb, _CharTok(), CPU)(ids, ACTS, PI)[1], abs=1e-5)


def test_it_refuses_what_it_cannot_do(tmp_path):
    _file(tmp_path)
    with pytest.raises(ValueError, match="there is no"):  # no nodes folder
        tr.train(_cfg(tmp_path), backbone=_bb(), tokenizer=_CharTok())
    _nodes(tmp_path, games=("g1", "g2"))  # a third of the forced states without probabilities
    with pytest.raises(ValueError, match="16 of 48 forced steps"):
        tr.train(_cfg(tmp_path), backbone=_bb(), tokenizer=_CharTok())
    with pytest.raises(ValueError, match="needs data.read_once"):
        tr.train(_cfg(tmp_path, data={"read_once": False}), backbone=_bb(), tokenizer=_CharTok())
    with pytest.raises(ValueError, match="disagree"):
        tr.train(_cfg(tmp_path), backbone=_bb(centred=False), tokenizer=_CharTok())
    with pytest.raises(ValueError, match="centred = True"):
        _bb(centred=False).forward_centred(torch.arange(5), [])


def test_switched_off_nothing_changes(tmp_path):
    rows = BranchedDataset(_file(tmp_path))
    assert rows.policies is None and all(it.policy == {} for it in ReadOnceDataset(rows).items)
    assert ValueNetworkConfig(base_model_name="x", lora=LoRAConfig()).centred is False
    bb = _bb(centred=False)
    assert not build_value_fn(bb, _CharTok(), CPU).needs_policy and bb.q_slot == 1
