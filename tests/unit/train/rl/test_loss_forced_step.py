"""Online branching (plan/arm-redesign Phase 4e) -- what the policy loss does with
a branch record. The loss itself is unchanged; these pin the two properties the
design rests on:

- the push reaches the *opening* of a forced step (D-16): once the reasoning
  argues for an action the model picks it anyway, so the update has to make the
  model more likely to start that reasoning;
- the prefix contributes nothing, to the loss or to its normaliser.
"""

from __future__ import annotations

import torch

from prime_rl.configs.trainer import DefaultLossConfig
from prime_rl.trainer.rl.loss import LossInputs, default_loss_fn

VOCAB = 12
# a branch record: 4 prefix tokens, a forced step of 6 tokens whose first 3 are
# the prefilled opening, 4 continuation tokens
PREFIX = slice(0, 4)
OPENING = slice(4, 7)
FORCED = slice(4, 10)
CONT = slice(10, 14)
SEQ = 14


def _setup(advantage_forced: float, advantage_cont: float = 0.0):
    torch.manual_seed(0)
    logits = torch.nn.Parameter(torch.randn(SEQ, VOCAB) * 0.3)
    tokens = torch.randint(0, VOCAB, (SEQ,))
    advantages = torch.zeros(SEQ)
    advantages[FORCED] = advantage_forced
    advantages[CONT] = advantage_cont
    loss_mask = torch.ones(SEQ, dtype=torch.bool)
    loss_mask[PREFIX] = False
    return logits, tokens, advantages, loss_mask


def _logprobs(logits, tokens):
    return torch.log_softmax(logits, dim=-1)[torch.arange(SEQ), tokens]


def _loss(logits, tokens, advantages, loss_mask, inference_logprobs):
    inputs = LossInputs(
        trainer_logprobs=_logprobs(logits, tokens),
        inference_logprobs=inference_logprobs,
        teacher_logprobs=None,
        advantages=advantages,
        loss_mask=loss_mask,
    )
    return default_loss_fn(inputs, DefaultLossConfig())


def test_gradient_reaches_the_opening_and_raises_its_probability():
    logits, tokens, advantages, loss_mask = _setup(advantage_forced=0.5)
    before = _logprobs(logits, tokens).detach()
    # the scoring pass gives the rollout policy's log-probabilities of the same
    # tokens, so the ratio is 1 at the moment of the update
    out = _loss(logits, tokens, advantages, loss_mask, before.clone())
    out.loss.backward()
    grad = logits.grad
    assert grad[OPENING].abs().sum() > 0  # the prefilled tokens are trained
    assert grad[FORCED].abs().sum(dim=-1).min() > 0  # every token of the forced step
    with torch.no_grad():
        logits -= 1.0 * grad
    after = _logprobs(logits, tokens).detach()
    assert (after[OPENING] > before[OPENING]).all()
    assert (after[FORCED] > before[FORCED]).all()


def test_a_negative_advantage_lowers_the_forced_step():
    logits, tokens, advantages, loss_mask = _setup(advantage_forced=-0.5)
    before = _logprobs(logits, tokens).detach()
    _loss(logits, tokens, advantages, loss_mask, before.clone()).loss.backward()
    with torch.no_grad():
        logits -= 1.0 * logits.grad
    assert (_logprobs(logits, tokens).detach()[FORCED] < before[FORCED]).all()


def test_prefix_contributes_nothing():
    logits, tokens, advantages, loss_mask = _setup(advantage_forced=0.5, advantage_cont=-0.2)
    inference = _logprobs(logits, tokens).detach() - 0.05
    out = _loss(logits, tokens, advantages, loss_mask, inference.clone())
    out.loss.backward()
    assert logits.grad[PREFIX].abs().sum() == 0  # no gradient on a prefix position

    # changing the prefix's tokens' probabilities changes neither the loss nor
    # the means taken over the trainable tokens
    changed = logits.detach().clone()
    changed[PREFIX] += torch.randn(4, VOCAB)
    changed_inference = inference.clone()
    changed_inference[PREFIX] -= 3.0
    other = _loss(torch.nn.Parameter(changed), tokens, advantages, loss_mask, changed_inference)
    assert torch.allclose(other.loss, out.loss)
    for key in ("mismatch_kl", "adv_abs_mean", "pg_loss_abs_mean"):
        assert torch.allclose(other.metrics[key], out.metrics[key])


def test_a_zero_advantage_forced_step_gives_no_policy_push():
    logits, tokens, advantages, loss_mask = _setup(advantage_forced=0.0)
    same = _logprobs(logits, tokens).detach()
    _loss(logits, tokens, advantages, loss_mask, same.clone()).loss.backward()
    # ratio 1 and advantage 0: neither the push nor the KL penalty moves anything
    assert logits.grad.abs().sum() == 0
