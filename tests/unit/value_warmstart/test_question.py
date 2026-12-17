"""Architecture 6: V and Q+ are the model's own answer to a yes / no question. The numbers must be
the language model's probabilities, on every path, and nothing but the adapters may train."""

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2Model

import prime_rl.value_warmstart.train as tr
from prime_rl.advantage_server.action_advantage import tokenize_action
from prime_rl.advantage_trainer.ckpt import load_warm_start
from prime_rl.advantage_trainer.shared import setup_value_optimizer, value_regression_backward_read_once
from prime_rl.configs.trainer import LoRAConfig
from prime_rl.orchestrator.value_networks import AnswerHead, ValueNetworkBackbone, ValueNetworkConfig
from prime_rl.value_warmstart.data import BranchedDataset, ReadOnceDataset
from prime_rl.value_warmstart.push_eval import build_value_fn
from tests.unit.value_warmstart.test_read_once import ACTS, _CharTok, _config, _file

CPU = torch.device("cpu")
CTX = torch.arange(30, 60)
ASK = " ok? A:"


class _Tok(_CharTok):
    WORDS = {" Yes": 1, " yes": 2, " No": 6, " no": 7}

    def encode(self, text, add_special_tokens=False):
        return [self.WORDS[text]] if text in self.WORDS else super().encode(text)


def _qwen(tie=True):
    return Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=256, tie_word_embeddings=tie, initializer_range=0.2,
    )


def _bb(question=ASK, trained=True, base=None):
    torch.manual_seed(0)
    bb = ValueNetworkBackbone(
        base or Qwen2Model(_qwen()), lora_config=LoRAConfig(rank=8, alpha=16.0, dropout=0.0),
        question=question, tokenizer=_Tok(),
    )
    if trained:
        with torch.no_grad():
            for n, p in bb.named_parameters():
                if "lora_" in n or n.endswith("head.linear.weight"):
                    p.copy_(torch.randn_like(p) * 0.1)
    return bb.train()


def _act(a):
    return torch.tensor(tokenize_action(_Tok(), a))


def _grads(bb):
    return {n: p.grad.clone() for n, p in bb.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}


def test_untrained_values_are_the_language_models_own_probabilities():
    torch.manual_seed(3)
    lm = Qwen2ForCausalLM(_qwen())
    ask = torch.tensor(_Tok().encode(ASK))

    def answer(ids):
        p = lm(torch.cat([ids, ask])[None]).logits[0, -1].softmax(-1)
        return float((p[1] + p[2]) / (p[1] + p[2] + p[6] + p[7]))

    with torch.no_grad():
        v = answer(CTX)
        q = [answer(torch.cat([CTX, _act(a)])) for a in ACTS]
        assert max(q) - min(q) > 1e-2
        bb = _bb(trained=False, base=lm.model)
        assert float(bb.forward_v(CTX[None])[0]) == pytest.approx(v, abs=1e-5)
        assert float(bb.forward_v_target(CTX[None])[0]) == pytest.approx(v, abs=1e-5)
        assert bb.forward_q_plus_action_set(CTX, [_act(a) for a in ACTS]).tolist() == pytest.approx(q, abs=1e-5)


def test_all_paths_agree_and_branches_do_not_mix():
    bb, acts, at = _bb(), [_act(a) for a in ACTS], [12, 30, 21, 30]
    with torch.no_grad():
        v = {n: float(bb.forward_v(CTX[None, :n])[0]) for n in at}
        assert len({round(x, 4) for x in v.values()}) == 3
        assert bb.forward_v_at(CTX, at).tolist() == pytest.approx([v[n] for n in at], abs=1e-5)
        q = [float(bb.forward_q_plus_action(CTX[None, :n], a[None])[0]) for n, a in zip(at, acts)]
        assert bb.forward_q_plus_action_set(CTX, acts, at).tolist() == pytest.approx(q, abs=1e-5)
        full = [float(bb.forward_q_plus_action(CTX[None], a[None])[0]) for a in acts]
        assert bb.forward_q_plus_action_shared_o(CTX[None], acts).tolist() == pytest.approx(full, abs=1e-5)
        value, scored = build_value_fn(bb, _Tok(), CPU)(CTX.tolist(), ACTS)
        assert value == pytest.approx(v[30], abs=1e-5) and scored == pytest.approx(full, abs=1e-5)


def test_without_a_question_nothing_changed():
    bb, acts, at = _bb(question=""), [_act(a) for a in ACTS], [12, 30, 21, 30]
    with torch.no_grad():
        assert torch.equal(bb.forward_v_at(CTX, at), bb.forward_v_all_positions(CTX[None])[0][0, torch.tensor(at) - 1])
        q = [float(bb.forward_q_plus_action(CTX[None, :n], a[None])[0]) for n, a in zip(at, acts)]
        assert bb.forward_q_plus_action_set(CTX, acts, at).tolist() == pytest.approx(q, abs=1e-5)
    # the adapters of both designs start from the same random numbers
    new, old = _bb(trained=False).state_dict(), _bb(question="", trained=False).state_dict()
    assert all(torch.equal(v, old[k]) for k, v in new.items())
    assert {k.split(".")[0] for k in old.keys() - new.keys()} == {"v_head", "q_plus_head", "v_target_head"}


def test_losses_and_gradients_equal_plain_forwards(tmp_path):
    ds, tok, bb = ReadOnceDataset(BranchedDataset(_file(tmp_path))), _Tok(), _bb()
    items = [next(i for i in ds.items if i.stratum[0] == k) for k in (0, 1, 2)]
    new = [value_regression_backward_read_once(bb, it, tok, 0.1, CPU) for it in items]
    g_new = _grads(bb)
    bb.zero_grad()
    old = []
    for it in items:
        l_v = l_q = torch.zeros(())
        for n, a, g_v, w_v, g_q, w_q in it.targets:
            o = torch.tensor(it.token_ids[:n])[None]
            l_v = l_v + w_v * (bb.forward_v(o)[0] - g_v) ** 2
            l_q = l_q + w_q * (bb.forward_q_plus_action(o, _act(a)[None])[0] - g_q) ** 2
        ((l_v + l_q) * 0.1).backward()
        old.append((float(l_v) * 0.1, float(l_q) * 0.1))
    g_old = _grads(bb)
    for a, b in zip(new, old):
        assert a == pytest.approx(b, rel=1e-4)
    assert g_old.keys() == g_new.keys() and all("lora_" in k and not k.endswith(".2") for k in g_old)
    for k in g_old:
        assert (g_new[k] - g_old[k]).abs().max() / g_old[k].abs().max() < 1e-3, k


def test_only_the_adapters_train():
    bb = _bb()
    assert not list(bb.q_plus_head.parameters()) and isinstance(bb.v_head, AnswerHead)
    bb.freeze_base_weights()
    opt = setup_value_optimizer(bb, 1e-3, 2e-3, fp32_master=True)
    assert [g["lr"] for g in opt.param_groups] == [1e-3, 2e-3, 0.0]
    with pytest.raises(ValueError, match="head_lr"):
        setup_value_optimizer(bb, 1e-3, 1e-3, head_lr=1e-5)


def _cfg(tmp_path, question=ASK, **kw):
    cfg = _config(tmp_path, tmp_path / "r.msgpack", "out", **kw)
    cfg.model.question = question
    return cfg


def test_training_end_to_end_and_the_saved_weights_score_alike(tmp_path):
    _file(tmp_path)
    bb = _bb(trained=False)
    words = bb.base_model.embed_tokens.weight.clone()
    cfg = _cfg(tmp_path, max_epochs=8, v_learning_rate=3e-3, q_plus_learning_rate=3e-3, max_grad_norm=1.0)
    s = tr.train(cfg, backbone=bb, tokenizer=_Tok())
    assert s["epochs"][-1]["l_q"] < s["epochs"][0]["l_q"] and s["epochs"][-1]["l_v"] < s["epochs"][0]["l_v"]
    assert torch.equal(words, bb.base_model.embed_tokens.weight)
    score = lambda b: build_value_fn(b, _Tok(), CPU)(CTX.tolist(), ACTS)
    again = _bb()
    assert abs(score(again)[1][0] - score(bb)[1][0]) > 1e-3
    saved = tmp_path / "out/checkpoints/step_0/trainer/value_state.pt"
    load_warm_start(again, saved)
    (v1, q1), (v2, q2) = score(again), score(bb)
    assert v1 == pytest.approx(v2, abs=1e-5) and q1 == pytest.approx(q2, abs=1e-5)
    with pytest.raises(ValueError, match="disagree about the linear value heads"):
        load_warm_start(_bb(question=""), saved)
    linear = {"trainable_state_dict": {n: p for n, p in _bb(question="").named_parameters() if p.requires_grad}}
    torch.save(linear, tmp_path / "linear.pt")
    with pytest.raises(ValueError, match="disagree about the linear value heads"):
        load_warm_start(_bb(), tmp_path / "linear.pt")


def test_it_refuses_what_it_cannot_do(tmp_path):
    _file(tmp_path)
    bb, cache = _bb(), None
    with pytest.raises(ValueError, match="needs data.read_once"):
        tr.train(_cfg(tmp_path, data={"read_once": False}), backbone=bb, tokenizer=_Tok())
    with pytest.raises(ValueError, match="disagree"):
        tr.train(_cfg(tmp_path), backbone=_bb(question=""), tokenizer=_Tok())
    with pytest.raises(ValueError, match="needs the tokenizer"):
        ValueNetworkBackbone(Qwen2Model(_qwen()), lora_config=LoRAConfig(), question=ASK)
    with pytest.raises(ValueError, match="one token each"):
        ValueNetworkBackbone(Qwen2Model(_qwen()), lora_config=LoRAConfig(), question=ASK, tokenizer=_CharTok())
    with pytest.raises(ValueError, match="output words"):
        ValueNetworkBackbone(Qwen2Model(_qwen(tie=False)), lora_config=LoRAConfig(), question=ASK, tokenizer=_Tok())
    ids, act = CTX[None], _act(ACTS[0])
    for call in (
        lambda: bb.forward_q_plus(ids, 5),
        lambda: bb.forward_v_all_positions(ids),
        lambda: bb.forward_v_target_all_positions(ids),
        lambda: bb.forward_q_plus_sampled_all_positions(ids),
        lambda: bb.forward_q_plus_candidates_at_position(cache, act, 3),
        lambda: bb.forward_q_plus_candidates_batched(cache, act[None], act[:1]),
        lambda: bb.forward_q_plus_action_batched(ids, [act]),
        lambda: bb.forward_q_plus_action(ids, act[None], torch.tensor([2])),
    ):
        with pytest.raises(NotImplementedError):
            call()
    assert ValueNetworkConfig(base_model_name="x", lora=LoRAConfig()).question == ""
