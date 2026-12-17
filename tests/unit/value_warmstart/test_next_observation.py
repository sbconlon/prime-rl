"""Architecture 7: before the values, Q+'s adapter learns to predict the observation that follows
an action. The stored observations must be the right ones, the loss that of the language model,
and the stage must leave V exactly as it is without it."""

import json

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2Model

import prime_rl.value_warmstart.train as tr
from prime_rl.advantage_server.action_advantage import tokenize_action
from prime_rl.advantage_trainer.ckpt import load_warm_start
from prime_rl.configs.trainer import LoRAConfig
from prime_rl.orchestrator.value_networks import ValueNetworkBackbone
from prime_rl.transport.types import DecisionPoint, TrainingSample
from prime_rl.value_warmstart.data import BranchedDataset, ReadOnceDataset, next_observations
from prime_rl.value_warmstart.push_eval import build_value_fn
from tests.unit.value_warmstart.test_read_once import ACTS, _CharTok, _config, _file, _sample

CPU = torch.device("cpu")
CTX = torch.arange(30, 60)
OBS = [torch.tensor(x) for x in ([9, 8, 7], [5, 4, 3, 2, 1], [11, 12], [70, 71, 72, 73])]


def _qwen(tie=True):
    return Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=256, tie_word_embeddings=tie, initializer_range=0.2,
    )


def _bb(base=None, trained=False):
    torch.manual_seed(0)
    bb = ValueNetworkBackbone(base or Qwen2Model(_qwen()), lora_config=LoRAConfig(rank=8, alpha=16.0, dropout=0.0))
    if trained:
        with torch.no_grad():
            for n, p in bb.named_parameters():
                if "lora_" in n or "head" in n:
                    p.copy_(torch.randn_like(p) * 0.1)
    return bb.train()


def _acts():
    return [torch.tensor(tokenize_action(_CharTok(), a)) for a in ACTS]


def _turns(prompt, parts, starts):
    ids, dps = [], []
    for kind, tokens in parts:
        if kind == "r":
            dps.append(DecisionPoint(len(ids), len(ids) + len(tokens), ["go"], 0))
        ids += tokens
    n = len(ids)
    return TrainingSample(prompt, [False] * len(prompt), ids, [True] * n, [0.0] * n, [1.0] * n, decision_points=dps)


def test_what_followed_each_response_is_found():
    resp = lambda k: [200 + k, 1, 2, 3, 4, 5, 6, 7, 100 + k, 99]  # ends with its own action and an end mark
    a = _turns([1, 2], [("r", resp(0)), ("o", [50, 51, 52]), ("r", resp(1))], None)
    # the window moved: its prompt repeats the last response and goes on with the observation
    b = _turns([1, *resp(0), 50, 51, 52, *resp(1), 60, 61], [("r", resp(2))], None)
    assert next_observations([a, b], 0, 96) == {0: (99, 50, 51, 52), 13: (99, 60, 61)}
    assert next_observations([a, b], 0, 2) == {0: (99, 50), 13: (99, 60)}
    assert next_observations([a, b], 1, 96) == {}  # the episode ended
    # a prompt that does not repeat the response gives nothing rather than something wrong
    c = _turns([1, 60, 61], [("r", resp(2))], None)
    assert next_observations([a, c], 0, 96) == {0: (99, 50, 51, 52)}


def test_every_reading_holds_what_followed_its_targets(tmp_path):
    rows = BranchedDataset(_file(tmp_path), next_obs_tokens=96)
    ds, plain = ReadOnceDataset(rows), ReadOnceDataset(BranchedDataset(_file(tmp_path)))
    assert [(i.token_ids, i.targets, i.stratum) for i in ds.items] == [(i.token_ids, i.targets, i.stratum) for i in plain.items]
    assert not any(i.next_obs for i in plain.items)
    forced = [i for i in ds.items if i.stratum[0] == 0]
    for it in forced:  # two replays of each action, the same observation: kept once
        assert len(it.targets) == 2 * len(ACTS) and [a for _, a, _ in it.next_obs] == ACTS
    game, turn = 1, 2
    full = {a: _sample(f"g{game}", turn, k) for k, a in enumerate(ACTS)}
    it = next(i for i in forced if i.token_ids[:3] == [3, 4, 5 + game] and len(i.token_ids) == 3 + 3 * turn + 1)
    for n, a, o in it.next_obs:
        assert n == len(it.token_ids) and list(o) == full[a].completion_ids[3 * turn + 2 : 3 * turn + 4]
    for it in ds.items:  # ordinary turns: all but the episode's last
        if it.stratum[0] != 0:
            assert [f[:2] for f in it.next_obs] == [t[:2] for t in it.targets][:-1]
    assert rows.n_without_next_obs == sum(i.stratum[0] != 0 for i in ds.items)


def test_the_loss_is_the_language_models():
    torch.manual_seed(3)
    lm, at = Qwen2ForCausalLM(_qwen()), [12, 30, 21, 30]

    def plain(forward):
        total = 0.0
        for n, a, o in zip(at, _acts(), OBS):
            ids = torch.cat([CTX[:n], a, o])
            logp = forward(ids[None])[0].log_softmax(-1)
            total += sum(-float(logp[k - 1, ids[k]]) for k in range(len(ids) - len(o), len(ids)))
        return total

    with torch.no_grad():
        want = plain(lambda x: lm(x).logits)
        loss, n, right = _bb(lm.model).next_observation_loss(CTX, _acts(), OBS, at)
        assert float(loss) == pytest.approx(want, rel=1e-5) and n == 14 and right == 0
        # with a trained adapter: one ordinary forward per action through the same adapter
        from prime_rl.orchestrator.value_networks import Q_PLUS_SLOT, _adapter_routing

        bb = _bb(trained=True)

        def forward(x):
            with _adapter_routing(Q_PLUS_SLOT, x.numel()):
                return bb.base_model(x).last_hidden_state @ bb.base_model.embed_tokens.weight.T

        assert float(bb.next_observation_loss(CTX, _acts(), OBS, at)[0]) == pytest.approx(plain(forward), rel=1e-5)
        with pytest.raises(ValueError, match="output words"):
            _bb(Qwen2Model(_qwen(tie=False))).next_observation_loss(CTX, _acts(), OBS, at)


def test_the_actions_values_are_read_as_before():
    bb, at = _bb(trained=True), [12, 30, 21, 30]
    with torch.no_grad():
        q = [float(bb.forward_q_plus_action(CTX[None, :n], a[None])[0]) for n, a in zip(at, _acts())]
        assert bb.forward_q_plus_action_set(CTX, _acts(), at).tolist() == pytest.approx(q, abs=1e-5)


def _run(tmp_path, out, passes, **kw):
    cfg = _config(
        tmp_path, tmp_path / "r.msgpack", out, max_epochs=3, v_learning_rate=3e-3, q_plus_learning_rate=3e-3,
        max_grad_norm=1.0, next_observation_passes=passes, next_observation_learning_rate=1e-2, **kw,
    )
    bb = _bb()
    return bb, tr.train(cfg, backbone=bb, tokenizer=_CharTok())


def test_the_stage_learns_and_leaves_v_exactly_alone(tmp_path):
    _file(tmp_path)
    start = {n: p.clone() for n, p in _bb().named_parameters()}
    plain, s0 = _run(tmp_path, "plain", 0)
    new, s1 = _run(tmp_path, "new", 20)
    assert not (tmp_path / "plain/next_observation").exists()
    curve = json.loads((tmp_path / "new/next_observation/curve.json").read_text())["curve"]
    assert curve[-1]["loss_per_token"] < 0.7 * curve[0]["loss_per_token"]
    # the stage's own result: only Q+'s adapter moved
    kept = torch.load(tmp_path / "new/next_observation/checkpoints/step_0/trainer/value_state.pt", weights_only=False)
    for n, p in kept["trainable_state_dict"].items():
        moved = not torch.equal(p, start[n])
        assert moved == n.endswith((".lora_A.1", ".lora_B.1")), n
    # then V trains to the same numbers, bit by bit, and Q+ to others
    assert [e["l_v"] for e in s0["epochs"]] == [e["l_v"] for e in s1["epochs"]]
    a, b = dict(plain.named_parameters()), dict(new.named_parameters())
    for n in a:
        if n.startswith("v_head") or n.endswith((".lora_A.0", ".lora_B.0")):
            assert torch.equal(a[n], b[n]), n
    assert s0["epochs"][-1]["l_q"] != s1["epochs"][-1]["l_q"]
    # the saved weights score alike
    score = lambda x: build_value_fn(x, _CharTok(), CPU)(CTX.tolist(), ACTS)
    again = _bb(trained=True)
    load_warm_start(again, tmp_path / "new/checkpoints/step_0/trainer/value_state.pt")
    assert score(again)[1] == pytest.approx(score(new)[1], abs=1e-5)


def test_large_readings_are_split_without_changing_the_gradient(tmp_path, monkeypatch):
    items = [(1, "a", (0,) * n) for n in (3, 4, 2, 9, 1, 1)]
    groups = tr._in_groups(items, 7)
    assert [[len(i[2]) for i in g] for g in groups] == [[3, 4], [2], [9], [1, 1]] and tr._in_groups([], 7) == []
    _file(tmp_path)
    first, _ = _run(tmp_path, "whole", 1)
    calls, plain = [], ValueNetworkBackbone.next_observation_loss
    monkeypatch.setattr(
        ValueNetworkBackbone, "next_observation_loss", lambda *a: calls.append(len(a[2])) or plain(*a)
    )
    monkeypatch.setattr(tr, "NEXT_OBS_TOKENS_AT_ONCE", 3)
    second, _ = _run(tmp_path, "split", 1)
    assert max(calls) == 1
    kept = [torch.load(tmp_path / f"{d}/next_observation/checkpoints/step_0/trainer/value_state.pt", weights_only=False)
            for d in ("whole", "split")]
    for n, p in kept[0]["trainable_state_dict"].items():
        assert torch.allclose(p, kept[1]["trainable_state_dict"][n], atol=2e-4), n


def test_a_finished_stage_is_not_repeated(tmp_path, monkeypatch):
    _file(tmp_path)
    first, _ = _run(tmp_path, "out", 2)
    import shutil

    shutil.rmtree(tmp_path / "out/resume")  # the values start again, as after a cut before their first save
    monkeypatch.setattr(
        ValueNetworkBackbone, "next_observation_loss", lambda *a, **k: pytest.fail("the stage ran twice")
    )
    second, _ = _run(tmp_path, "out", 2)
    for (n, p), q in zip(first.named_parameters(), second.parameters()):
        assert torch.equal(p, q), n


def test_it_needs_read_once(tmp_path):
    _file(tmp_path)
    with pytest.raises(ValueError, match="needs data.read_once"):
        _run(tmp_path, "out", 1, data={"read_once": False})
