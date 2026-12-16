"""forward_q_plus_action_set reads a context once for many actions. Its values and its
gradients must equal the naive one-forward-per-action loop (tiny CPU model)."""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen2Config, Qwen2Model

from prime_rl.configs.trainer import LoRAConfig
from prime_rl.orchestrator.value_networks import ValueNetworkBackbone


def _backbone() -> ValueNetworkBackbone:
    torch.manual_seed(0)
    base = Qwen2Model(
        Qwen2Config(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        )
    )
    bb = ValueNetworkBackbone(base, lora_config=LoRAConfig(rank=8, alpha=16.0, dropout=0.0), polyak_tau=0.005)
    with torch.no_grad():
        for name, p in bb.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                p.copy_(torch.randn_like(p) * 0.1)
        bb.q_plus_head.linear.weight.data.normal_()
        bb.q_plus_head.linear.bias.data.normal_()
    return bb


def _grads(bb):
    return {n: p.grad.clone() for n, p in bb.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}


@pytest.mark.parametrize("lengths", [None, [4, 9, 23, 23, 12]])
def test_values_and_gradients_equal_the_naive_loop(lengths):
    bb = _backbone()
    torch.manual_seed(1)
    ctx = torch.randint(0, 256, (1, 23))
    actions = [torch.randint(0, 256, (n,)) for n in (3, 1, 6, 2, 4)]
    targets = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0])
    weights = torch.tensor([0.1, 0.3, 0.2, 0.25, 0.15])
    ns = lengths or [23] * 5

    one = bb.forward_q_plus_action_set(ctx, actions, lengths)
    (weights * (one - targets) ** 2).sum().backward()
    g_one = _grads(bb)
    bb.zero_grad()
    naive = []
    for a, n, t, w in zip(actions, ns, targets, weights):
        q = bb.forward_q_plus_action(ctx[:, :n], a.unsqueeze(0))[0]
        (w * (q - t) ** 2).backward()
        naive.append(q.detach())
    g_naive = _grads(bb)

    assert torch.allclose(one.detach(), torch.stack(naive), atol=1e-5)
    assert g_one.keys() == g_naive.keys() and any("lora" in n for n in g_one)
    # float32 only (the LoRA kernel has no double): differences are measured against the size
    # of each gradient. Rounding of this model is of the order 1e-6.
    for n in g_naive:
        rel = (g_one[n] - g_naive[n]).abs().max() / g_naive[n].abs().max()
        assert rel < 1e-5, (n, float(rel))


def test_actions_do_not_see_each_other():
    bb = _backbone()
    ctx = torch.arange(10, 22).unsqueeze(0)
    a, b, c = torch.tensor([5, 6]), torch.tensor([7]), torch.tensor([90, 91, 92])
    with torch.no_grad():
        ab = bb.forward_q_plus_action_set(ctx, [a, b])
        cb = bb.forward_q_plus_action_set(ctx, [c, b])
        ba = bb.forward_q_plus_action_set(ctx, [b, a])
    assert torch.allclose(ab[1], cb[1], atol=1e-5)
    assert torch.allclose(ab, ba.flip(0), atol=1e-5)
    assert not torch.allclose(ab[0], cb[0], atol=1e-3)


def test_bad_input_is_refused():
    bb = _backbone()
    ctx = torch.arange(6)
    assert bb.forward_q_plus_action_set(ctx, []).numel() == 0
    with pytest.raises(ValueError):
        bb.forward_q_plus_action_set(ctx, [torch.tensor([1])], [7])
    with pytest.raises(ValueError):
        bb.forward_q_plus_action_set(ctx, [torch.tensor([1])], [3, 4])
