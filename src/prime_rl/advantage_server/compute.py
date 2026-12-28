"""Advantage Server compute logic.

Given a `list[TrainingSample]` from a single rollout (post-`interleave_rollout`,
each with `advantages=None`) plus rollout metadata (`episodic_reward`,
`is_terminal`), produce paired `(TrainingSample, AdvantageTrainingSample)`
outputs.

Phase 6.5 implementation: optimized forward path. Three prefix forwards
(V, V_target, Q+) populate per-adapter caches and produce all-positions
values. ARM additionally evaluates K candidates per position via batched
forward with the cloned-cropped-tiled Q+ cache. The advantage functions
themselves (Phase 2/3) are unchanged -- they consume the same per-token
V/V_target/Q+ tensors as before.

Phase 6's naive per-position forwards on `ValueNetworkBackbone` are
retained as the correctness oracle for the optimized path; see
`test_optimized_compute_*_matches_naive_compute_*` in test_compute.py.

Sample-type note: Phase 6's wire type is `TrainingSample` (the canonical
sample type from Phase 1); the master plan's `LLMTrainingSample` rename is
a deferred edit pass.
"""

from __future__ import annotations

import logging
import os
from typing import Literal

import torch

_LOGGER = logging.getLogger("prime_rl.advantage_server")

from prime_rl.orchestrator.per_token_advantage import (
    ArmAdvantageInputs,
    PerTokenAdvantageOutputs,
    PpoAdvantageInputs,
    arm_regret_matching_advantage_fn,
    ppo_gae_advantage_fn,
)
from prime_rl.advantage_server.action_advantage import (
    ActionAdvantageInputs,
    action_advantage_fn,
    tokenize_action,
)
from prime_rl.orchestrator.value_networks import ValueNetworkBackbone
from prime_rl.orchestrator.advantage_server_client import DecisionPointDiagnostics
from prime_rl.advantage_server._prof import prof
from prime_rl.transport.types import (
    AdvantageTrainingSample,
    DecisionPointTarget,
    TrainingSample,
)
from prime_rl.transport.types import ROLE_FORCED, ROLE_PREFIX


def compute_advantages_and_targets_ppo(
    samples: list[TrainingSample],
    episodic_reward: float,
    is_terminal: bool,
    backbone: ValueNetworkBackbone,
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> list[tuple[TrainingSample, AdvantageTrainingSample]]:
    """PPO GAE per-token advantages + v_targets for one rollout, optimized path.

    Two adapter-prefix forwards (V, V_target) over the per-sample sequence
    produce all-position V / V_target values. The Phase 2 advantage function
    consumes those tensors and returns advantages and v_targets. The naive
    per-position-forward path is preserved on `ValueNetworkBackbone` as a
    correctness oracle for tests.
    """
    v_all, v_target_all, _, _ = _build_per_token_value_tensors(
        samples=samples, backbone=backbone, need_q_plus=False
    )
    inputs = PpoAdvantageInputs(
        samples=samples,
        episodic_reward=episodic_reward,
        is_terminal=is_terminal,
        v_all=v_all,
        v_target_all=v_target_all,
        gamma=gamma,
        lam=lam,
    )
    out = ppo_gae_advantage_fn(inputs)
    return _build_paired_outputs(samples, out)


def compute_advantages_and_targets_arm(
    samples: list[TrainingSample],
    episodic_reward: float,
    is_terminal: bool,
    backbone: ValueNetworkBackbone,
    *,
    gamma: float = 0.99,
    n_step: int = 5,
    arm_phi_decay: float = 1.0,
    arm_advantage_formula: str = "regret_matching",
) -> list[tuple[TrainingSample, AdvantageTrainingSample]]:
    """ARM regret-matching per-token advantages + v_targets + q_plus_targets,
    optimized path.

    Three adapter-prefix forwards (V, V_target, Q+) plus per-position batched
    K-candidate evaluation against a cloned-cropped-tiled Q+ cache. The
    Phase 3 advantage function consumes the resulting tensors.
    """
    if getattr(backbone, "split_adapters", False):
        raise NotImplementedError(
            "token-level ARM reads the context through the Q+ adapter; split adapters are "
            "wired for the action-level path only"
        )
    n_samples = len(samples)
    total_completion = sum(len(s.completion_ids) for s in samples)
    total_active = sum(sum(s.completion_mask) for s in samples)
    with prof(
        "compute.arm.TOTAL",
        n_samples=n_samples,
        total_completion=total_completion,
        total_active=total_active,
    ):
        with prof("compute.arm.build_value_tensors", sync_cuda=True):
            v_all, v_target_all, q_plus_sampled_all, q_plus_candidates = _build_per_token_value_tensors(
                samples=samples, backbone=backbone, need_q_plus=True
            )
        assert q_plus_sampled_all is not None and q_plus_candidates is not None
        inputs = ArmAdvantageInputs(
            samples=samples,
            episodic_reward=episodic_reward,
            is_terminal=is_terminal,
            v_all=v_all,
            v_target_all=v_target_all,
            q_plus_sampled_all=q_plus_sampled_all,
            q_plus_candidates=q_plus_candidates,
            gamma=gamma,
            n_step=n_step,
            arm_phi_decay=arm_phi_decay,
            arm_advantage_formula=arm_advantage_formula,
        )
        # Job B canary (postmortem 2026-05-12): Q+ discrimination metrics
        # over the top-K candidates, computed before advantage normalization
        # so we see raw network discrimination + the resulting regret
        # distribution's concentration. Look for ARM_DISCRIM_DIAG lines.
        _log_q_plus_distribution(q_plus_candidates, v_all)
        with prof("compute.arm.regret_matching"):
            out = arm_regret_matching_advantage_fn(inputs)
        # Phase 10 diagnostic: per-request advantage + target magnitudes.
        # Catches the case where regret-matching produces ~0 (cold start,
        # or normalization that eats signal) before that signal reaches the
        # LLM trainer. Look for this line in advantage_server.log.
        _log_advantage_magnitudes(out)
        with prof("compute.arm.build_paired_outputs"):
            return _build_paired_outputs(samples, out)


# ---------------------------------------------------------------------------
# Action-level ARM (this branch's production "arm" path)
# ---------------------------------------------------------------------------


def _resolve_q_plus_mode(mode: str | None, device: torch.device, split_adapters: bool = False) -> str:
    """Resolve the AdvServer Q+ evaluation mode (Phase 8).

    Precedence: explicit arg > PRIME_RL_ADV_Q_PLUS_MODE env var > "auto".
    "auto" picks the flash continuation kernel on an Ampere+ CUDA device (max
    throughput) and the arch-agnostic HF shared-o-cache path otherwise (CPU /
    pre-Ampere). Modes: "naive" | "shared_o" | "kernel" | "auto".

    split_adapters (testbed architecture 3): "naive" and "shared_o" read the context
    through V's adapter and the action through Q+'s, as the warm start trained them.
    The kernel's prefill sends the context through Q+'s adapter, so it cannot be used:
    "auto" then picks "shared_o", as it does wherever the kernel is not available, and
    an explicit "kernel" is an error.
    """
    if mode is None:
        mode = os.environ.get("PRIME_RL_ADV_Q_PLUS_MODE", "auto")
    if split_adapters:
        if mode == "auto":
            _log_split_reading_once()
            return "shared_o"
        if mode == "kernel":
            raise NotImplementedError(
                "q_plus_mode 'kernel' cannot read split adapters: its prefill sends the context "
                "through the Q+ adapter. Use 'auto' or 'shared_o' (or 'naive')."
            )
    if mode == "auto":
        from prime_rl.orchestrator.value_networks_q_plus_kernel import _HAS_FLASH_ATTN

        if _HAS_FLASH_ATTN and device.type == "cuda":
            # The flash continuation kernel needs Ampere+ (sm_80); flash_attn
            # raises at runtime on older GPUs (e.g. Turing sm_75). Gate on the
            # compute capability so "auto" picks the kernel on A100s but the
            # arch-agnostic HF shared-o path on pre-Ampere / CPU.
            try:
                major = torch.cuda.get_device_capability(device)[0]
            except Exception:
                major = 0
            if major >= 8:
                return "kernel"
        return "shared_o"
    if mode not in ("naive", "shared_o", "kernel"):
        raise ValueError(f"Unknown q_plus_mode {mode!r}")
    return mode


_SPLIT_READING_LOGGED = False


def _log_split_reading_once() -> None:
    """One log line per process: which Q+ reading "auto" picks with split adapters."""
    global _SPLIT_READING_LOGGED
    if _SPLIT_READING_LOGGED:
        return
    _SPLIT_READING_LOGGED = True
    _LOGGER.info(
        "split adapters: q_plus_mode 'auto' reads Q+ with 'shared_o' (one prefill of the context "
        "through V's adapter, each action through Q+'s adapter); the batched kernel cannot read "
        "split adapters"
    )


def _build_per_decision_point_value_tensors(
    samples: list[TrainingSample],
    backbone: ValueNetworkBackbone,
    tokenizer,
    *,
    q_plus_mode: str | None = None,
) -> list[dict]:
    """Per decision point of the rollout (in order across samples): V(o), V_target(o)
    via the all-positions forwards indexed at the o-boundary, and Q+(o, a) over the
    admissible set via the multi-token append-and-read (Phase 5). Returns one record
    per decision point carrying the value reads plus the routing/splay metadata.

    o excludes the reasoning block: o = prompt_ids + completion_ids[:response_start].
    V(o_k) is read at full-input position prompt_len + response_start - 1 (the token
    before the response begins), matching the per-token V convention.
    """
    backbone.eval()
    device = next(backbone.parameters()).device
    mode = _resolve_q_plus_mode(q_plus_mode, device, bool(getattr(backbone, "split_adapters", False)))
    records: list[dict] = []
    with torch.no_grad():
        for s_idx, sample in enumerate(samples):
            dps = sample.decision_points
            if not dps:
                continue
            # Online branching: a prefix turn (the source's turns in front of a
            # branch root) was scored with its own rollout. It gets no forward,
            # no target and no advantage here; its tokens stay as context.
            dps = [dp for dp in dps if getattr(dp, "role", 0) != ROLE_PREFIX]
            if not dps:
                continue
            prompt_len = len(sample.prompt_ids)
            full_ids = torch.tensor(
                [list(sample.prompt_ids) + list(sample.completion_ids)],
                dtype=torch.long,
                device=device,
            )
            v_all_seq, _ = backbone.forward_v_all_positions(full_ids)
            v_target_all_seq, _ = backbone.forward_v_target_all_positions(full_ids)
            for dp in dps:
                read_pos = prompt_len + dp.response_start - 1
                v_k = float(v_all_seq[0, read_pos])
                v_target_k = float(v_target_all_seq[0, read_pos])
                o_ids = torch.tensor(
                    [list(sample.prompt_ids) + list(sample.completion_ids[: dp.response_start])],
                    dtype=torch.long,
                    device=device,
                )
                if mode == "naive":
                    # Naive oracle: |A| full [o, a] forwards (Phase 5/6).
                    q_plus_k = []
                    for a in dp.admissible_actions:
                        a_ids = torch.tensor(
                            [tokenize_action(tokenizer, a)], dtype=torch.long, device=device
                        )
                        q_plus_k.append(float(backbone.forward_q_plus_action(o_ids, a_ids)[0]))
                else:
                    # Phase 8: prefill o once, continue the |A| actions off the
                    # shared cache. "kernel" batches all |A| into one flash
                    # continuation (Ampere); "shared_o" does |A| HF continuations.
                    action_ids_list = [
                        torch.tensor(tokenize_action(tokenizer, a), dtype=torch.long, device=device)
                        for a in dp.admissible_actions
                    ]
                    if mode == "kernel":
                        q_vals = backbone.forward_q_plus_action_batched(o_ids, action_ids_list)
                    else:  # "shared_o"
                        q_vals = backbone.forward_q_plus_action_shared_o(o_ids, action_ids_list)
                    q_plus_k = [float(x) for x in q_vals]
                records.append(
                    {
                        "sample_idx": s_idx,
                        "response_start": dp.response_start,
                        "response_end": dp.response_end,
                        "executed_idx": dp.executed_action_idx,
                        "role": int(getattr(dp, "role", 0)),
                        "pi_hat": dp.pi_hat,
                        "executed_action": dp.admissible_actions[dp.executed_action_idx],
                        "q_plus": q_plus_k,
                        "v": v_k,
                        "v_target": v_target_k,
                    }
                )
    return records


def compute_advantages_and_targets_arm_action(
    samples: list[TrainingSample],
    episodic_reward: float,
    is_terminal: bool,
    backbone: ValueNetworkBackbone,
    tokenizer,
    *,
    gamma: float = 1.0,
    n_step: int = 1,
    arm_phi_decay: float = 1.0,
    return_diagnostics: bool = False,
    arm_action_advantage_form: str = "log_ratio",
    arm_margin: float = 0.0,
    arm_anchor: float = 0.0,
    arm_target_form: str = "sum",
) -> (
    list[tuple[TrainingSample, AdvantageTrainingSample]]
    | tuple[list[tuple[TrainingSample, AdvantageTrainingSample]], list[DecisionPointDiagnostics]]
):
    """Action-level ARM: A(a*) = log pi_RM(a*|o) - log pi_hat(a*|o) per decision
    point, plus the action-level V/Q+ regression targets. Same four-step skeleton
    as the token-level path, regrained from per-token to per-decision-point.

    plan/arm-redesign Phase 1: ``arm_action_advantage_form="difference"`` swaps the
    advantage for anchored regret matching (``arm_margin``, ``arm_anchor``) and
    ``arm_target_form="average"`` swaps the Q+ target; see action_advantage.py.
    The defaults reproduce the rule above exactly.

    pi_hat is shipped from the rollout (Phase 4) on DecisionPoint.pi_hat. The
    decision points of all samples form one episode sequence, so the n-step return
    is computed once over the whole sequence (terminal reward propagates across
    truncation splits). The advantage broadcasts across each decision point's
    response span (per-token), while the V/Q+ regression targets are per-decision-
    point (DecisionPointTarget) -- the AdvTrainer regresses at the o-boundary and
    the action terminal, not per token.

    return_diagnostics (training-probe, D-8): when True, return
    ``(paired, diagnostics)`` where diagnostics is one DecisionPointDiagnostics per
    record (decision-point order) -- a view over ``records`` and ``out``, no extra
    forward. When False (the training path) the return value is exactly the
    paired list as before.
    """
    records = _build_per_decision_point_value_tensors(samples, backbone, tokenizer)
    K = len(records)

    if K == 0:
        # No decision points (e.g. GRPO sample mistakenly routed here): emit
        # zero advantages and no targets, preserving the paired-output shape.
        paired_empty = [
            (
                __import__("msgspec").structs.replace(s, advantages=[0.0] * len(s.completion_ids)),
                AdvantageTrainingSample(
                    prompt_ids=list(s.prompt_ids),
                    prompt_mask=list(s.prompt_mask),
                    completion_ids=list(s.completion_ids),
                    completion_mask=list(s.completion_mask),
                ),
            )
            for s in samples
        ]
        return (paired_empty, []) if return_diagnostics else paired_empty

    rewards = [0.0] * K
    if is_terminal:
        rewards[-1] = float(episodic_reward)

    pi_hat_raw = [r["pi_hat"] for r in records]
    # Placeholder for missing pi_hat (e.g. error turns where Phase 4 skipped
    # scoring); the resulting advantage is zeroed below so no LLM update flows.
    pi_hat_star = [ph if ph is not None else 1.0 for ph in pi_hat_raw]

    inputs = ActionAdvantageInputs(
        q_plus=[r["q_plus"] for r in records],
        v=[r["v"] for r in records],
        executed_idx=[r["executed_idx"] for r in records],
        pi_hat_star=pi_hat_star,
        rewards=rewards,
        v_target=[r["v_target"] for r in records],
        gamma=gamma,
        n_step=n_step,
        phi_decay=arm_phi_decay,
        advantage_form=arm_action_advantage_form,
        margin=arm_margin,
        anchor=arm_anchor,
        target_form=arm_target_form,
    )
    _log_q_plus_distribution_action(records)
    out = action_advantage_fn(inputs)
    for k, ph in enumerate(pi_hat_raw):
        if ph is None:
            out.advantage[k] = 0.0
    _log_advantage_magnitudes_action(out, records)

    paired = _build_paired_outputs_action(samples, records, out)
    if return_diagnostics:
        return paired, _build_diagnostics_action(records, out, anchor=arm_anchor)
    return paired


def _build_diagnostics_action(
    records: list[dict], out, anchor: float | None = None
) -> list[DecisionPointDiagnostics]:
    """training-probe (Phase 2, D-8): one DecisionPointDiagnostics per record, in
    ``records`` order (decision-point order across the rollout's samples, the same
    order _build_paired_outputs_action relies on). Pure view over the values the
    action path already computed: no forward, no mutation. ``adv_star`` is
    ``out.advantage[k]`` after the missing-pi_hat zeroing, so a None pi_hat yields a
    record with adv_star == 0.0, as on the training path.
    """
    if out.pi_rm is None or out.g is None:
        raise ValueError("action_advantage_fn outputs lack pi_rm / g (needed for diagnostics)")
    if not (len(records) == len(out.advantage) == len(out.pi_rm) == len(out.g)):
        raise ValueError(
            f"diagnostics length mismatch: records={len(records)} advantage={len(out.advantage)} "
            f"pi_rm={len(out.pi_rm)} g={len(out.g)}"
        )
    regret_rows = getattr(out, "regret", None)
    if regret_rows is not None and len(regret_rows) != len(records):
        raise ValueError(f"diagnostics length mismatch: records={len(records)} regret={len(regret_rows)}")
    diagnostics: list[DecisionPointDiagnostics] = []
    for k, r in enumerate(records):
        if len(out.pi_rm[k]) != len(r["q_plus"]):
            raise ValueError(
                f"decision point {k}: |pi_rm|={len(out.pi_rm[k])} != |q_plus|={len(r['q_plus'])}"
            )
        diagnostics.append(
            DecisionPointDiagnostics(
                sample_idx=int(r["sample_idx"]),
                response_start=int(r["response_start"]),
                q_plus=[float(x) for x in r["q_plus"]],
                v=float(r["v"]),
                v_target=float(r["v_target"]),
                pi_rm=[float(x) for x in out.pi_rm[k]],
                adv_star=float(out.advantage[k]),
                g_k=float(out.g[k]),
                q_plus_target_star=float(out.q_plus_target_out[k]),
                # plan/arm-redesign Phase 1: cleared regrets and the anchor,
                # difference form only (None, and off the wire, under the
                # original rule).
                regret=([float(x) for x in regret_rows[k]] if regret_rows is not None else None),
                anchor=(float(anchor) if regret_rows is not None and anchor is not None else None),
            )
        )
    return diagnostics


def _build_paired_outputs_action(
    samples: list[TrainingSample],
    records: list[dict],
    out,
) -> list[tuple[TrainingSample, AdvantageTrainingSample]]:
    """Splay action-level outputs back: the per-decision-point advantage broadcasts
    across its response span on TrainingSample.advantages; the V/Q+ targets become
    one DecisionPointTarget per decision point on AdvantageTrainingSample."""
    import msgspec.structs

    per_sample_adv: list[list[float]] = [[0.0] * len(s.completion_ids) for s in samples]
    per_sample_dpt: list[list[DecisionPointTarget]] = [[] for _ in samples]
    for k, r in enumerate(records):
        si = r["sample_idx"]
        for pos in range(r["response_start"], r["response_end"]):
            per_sample_adv[si][pos] = out.advantage[k]
        # A forced action never teaches V: V(o) is the value when the policy
        # picks the action, and this outcome followed an imposed one.
        forced = r.get("role", 0) == ROLE_FORCED
        per_sample_dpt[si].append(
            DecisionPointTarget(
                response_start=r["response_start"],
                executed_action=r["executed_action"],
                v_target=out.v_target_out[k],
                q_plus_target=out.q_plus_target_out[k],
                v_weight=0.0 if forced else 1.0,
            )
        )

    paired: list[tuple[TrainingSample, AdvantageTrainingSample]] = []
    for i, sample in enumerate(samples):
        new_llm_sample = msgspec.structs.replace(sample, advantages=per_sample_adv[i])
        adv_sample = AdvantageTrainingSample(
            prompt_ids=list(sample.prompt_ids),
            prompt_mask=list(sample.prompt_mask),
            completion_ids=list(sample.completion_ids),
            completion_mask=list(sample.completion_mask),
            v_targets=None,
            q_plus_targets=None,
            decision_point_targets=per_sample_dpt[i] or None,
        )
        paired.append((new_llm_sample, adv_sample))
    return paired


def _log_q_plus_distribution_action(records: list[dict]) -> None:
    """ARM_DISCRIM_DIAG for action-level: Q+ discrimination over the admissible set
    (variable |A| per decision point). Logs mean std of (Q+ - V) across actions and
    the mean effective action count of the regret distribution."""
    if not records:
        return
    import math

    stds: list[float] = []
    eff_ks: list[float] = []
    for r in records:
        v = r["v"]
        regrets = [max(0.0, q - v) for q in r["q_plus"]]
        n = len(regrets)
        if n == 0:
            continue
        mean = sum(regrets) / n
        var = sum((x - mean) ** 2 for x in regrets) / n
        stds.append(var ** 0.5)
        total = sum(regrets)
        if total > 0:
            p = [x / total for x in regrets]
            entropy = -sum(pi * math.log(pi) for pi in p if pi > 0)
            eff_ks.append(math.exp(entropy))
        else:
            eff_ks.append(float(n))  # uniform fallback
    q_plus_std_mean = sum(stds) / len(stds) if stds else 0.0
    eff_k_mean = sum(eff_ks) / len(eff_ks) if eff_ks else 0.0
    _LOGGER.info(
        "ARM_DISCRIM_DIAG n_dp=%d q_plus_std_mean=%.6f eff_k_mean=%.4f",
        len(records), q_plus_std_mean, eff_k_mean,
    )


def arm_diag_extras(out, records: list[dict] | None) -> dict[str, float]:
    """plan/arm-redesign Phase 2: per-rollout numbers appended to ARM_DIAG (pure).

    ``v_bias`` (property 4, tracking): mean of g - V over the decision points.
    The server forwards V and builds g before the Advantage Trainer sees the
    batch, so this is "outcome minus V, before training on it". Above zero: the
    policy improved faster than V followed; below zero: V is stale high. It is
    also the inflow that would build a common offset between Q+ and V.
    ``adv_zero_frac``: share of exactly zero advantages. ``s_mean``: mean total
    positive stored regret per decision point (cleared regret under the
    difference form, max(0, Q+ - V) summed under the original rule).
    """
    n = len(out.advantage)
    extras = {"adv_zero_frac": sum(1 for a in out.advantage if a == 0.0) / n if n else 0.0}
    if records is not None and out.g is not None and len(records) == n and n:
        # V is not trained at a forced turn (its outcome followed an imposed
        # action), so the forced turns stay out of the V bias.
        own = [(g, r) for g, r in zip(out.g, records) if r.get("role", 0) != ROLE_FORCED]
        if own:
            extras["v_bias"] = sum(float(g) - float(r["v"]) for g, r in own) / len(own)
        if len(own) != n:
            extras["n_forced"] = float(n - len(own))
        regret_rows = getattr(out, "regret", None)
        if regret_rows is not None:
            extras["s_mean"] = sum(sum(row) for row in regret_rows) / n
        else:
            extras["s_mean"] = sum(sum(max(0.0, q - r["v"]) for q in r["q_plus"]) for r in records) / n
    return extras


def _log_advantage_magnitudes_action(out, records: list[dict] | None = None) -> None:
    """ARM_DIAG for action-level: advantage / target magnitudes per rollout.

    The first five keys keep their order and format (log parsers match them as a
    prefix); plan/arm-redesign Phase 2 appends v_bias, adv_zero_frac and s_mean.
    """
    adv = out.advantage
    if not adv:
        return
    n = len(adv)
    abs_adv = [abs(a) for a in adv]
    extras = arm_diag_extras(out, records)
    # n_forced is appended only for a record that holds a forced turn, so the
    # line of every trunk is unchanged.
    n_forced = int(extras.get("n_forced", 0))
    _LOGGER.info(
        "ARM_DIAG n_dp=%d adv_mean=%.6f adv_absmax=%.6f vtg_mean=%.6f qtg_mean=%.6f"
        " v_bias=%.6f adv_zero_frac=%.4f s_mean=%.6f%s",
        n,
        sum(adv) / n,
        max(abs_adv),
        sum(out.v_target_out) / n,
        sum(out.q_plus_target_out) / n,
        extras.get("v_bias", float("nan")),
        extras["adv_zero_frac"],
        extras.get("s_mean", float("nan")),
        f" n_forced={n_forced}" if n_forced else "",
    )


def _log_q_plus_distribution(
    q_plus_candidates: "torch.Tensor",
    v_all: "torch.Tensor",
) -> None:
    """Emit per-request Q+ discrimination metrics across the K-candidate set.

    The Job B canary per the 2026-05-12 postmortem:

      q_plus_std_mean / max -- direct measure of the value network's
          discrimination ability across the K candidates, independent of
          where V(o) happens to sit. Closest thing to "is Job B working?"
          we can compute.

      eff_k_{mean,min,max}  -- effective candidate count exp(entropy(p))
          where p_k = max(0, Q+_k - V) / sum_k. Low eff_k => regret is
          concentrated (discrimination); eff_k -> K => regret is uniform
          (no signal).

      degenerate_frac       -- fraction of positions where ALL candidates
          satisfy Q+ <= V, so sum(max(0, Q+ - V)) ~= 0 and the regret
          distribution is undefined. ARM defaults to no-update there;
          high values indicate cold-start or Phase-3 collapse.

    q_plus_candidates: [N_active, K]
    v_all:             [N_active]
    """
    import math
    n_active, K = q_plus_candidates.shape
    if n_active == 0:
        _LOGGER.info("ARM_DISCRIM_DIAG n_active=0 K=%d", K)
        return

    # Primary: Q+ spread across the K candidates, reduced over positions.
    q_std = q_plus_candidates.float().std(dim=1)  # [N_active]
    q_std_mean = q_std.mean().item()
    q_std_max = q_std.max().item()

    # Secondary: effective candidate count from the regret-matching distribution.
    q_vals = torch.clamp(
        q_plus_candidates.float() - v_all.float().unsqueeze(1), min=0.0
    )  # [N_active, K]
    total = q_vals.sum(dim=1)  # [N_active]
    eps = 1e-8
    nondeg = total >= eps
    degenerate_frac = float((~nondeg).sum().item()) / float(n_active)

    if nondeg.any():
        p = q_vals[nondeg] / total[nondeg].unsqueeze(1)  # [N_nondeg, K]
        # Stable entropy: only sum over nonzero entries (0 * log(0) -> 0).
        p_log_p = torch.where(p > 0, p * torch.log(p), torch.zeros_like(p))
        entropy = -p_log_p.sum(dim=1)  # [N_nondeg]
        eff_k = torch.exp(entropy)
        eff_k_mean = eff_k.mean().item()
        eff_k_min = eff_k.min().item()
        eff_k_max = eff_k.max().item()
    else:
        eff_k_mean = float("nan")
        eff_k_min = float("nan")
        eff_k_max = float("nan")

    _LOGGER.info(
        "ARM_DISCRIM_DIAG n_active=%d K=%d "
        "q_plus_std_mean=%.4e q_plus_std_max=%.4e "
        "eff_k_mean=%.3f eff_k_min=%.3f eff_k_max=%.3f "
        "degenerate_frac=%.3f",
        n_active, K,
        q_std_mean, q_std_max,
        eff_k_mean, eff_k_min, eff_k_max,
        degenerate_frac,
    )


def _log_advantage_magnitudes(out: PerTokenAdvantageOutputs) -> None:
    """Emit per-request advantage / v_target / q_plus_target magnitudes."""
    import math
    adv_flat = [a for sample in out.advantages for a in sample]
    v_flat = [v for sample in out.v_targets for v in sample]
    if not adv_flat:
        _LOGGER.info("ARM_DIAG advantages=empty")
        return
    adv_abs = [abs(a) for a in adv_flat]
    v_abs = [abs(v) for v in v_flat]
    msg = (
        f"ARM_DIAG n_tokens={len(adv_flat)} "
        f"adv_abs_mean={sum(adv_abs)/len(adv_abs):.4e} "
        f"adv_abs_max={max(adv_abs):.4e} "
        f"v_target_abs_mean={sum(v_abs)/len(v_abs):.4e}"
    )
    if out.q_plus_targets is not None:
        q_flat = [q for sample in out.q_plus_targets for q in sample]
        q_abs = [abs(q) for q in q_flat]
        msg += f" q_plus_target_abs_mean={sum(q_abs)/len(q_abs):.4e}"
    _LOGGER.info(msg)


def compute_advantages_and_targets(
    samples: list[TrainingSample],
    episodic_reward: float,
    is_terminal: bool,
    algorithm: Literal["ppo", "arm"],
    backbone: ValueNetworkBackbone,
    tokenizer=None,
    return_diagnostics: bool = False,
    **kwargs: float | int | str,
) -> (
    list[tuple[TrainingSample, AdvantageTrainingSample]]
    | tuple[list[tuple[TrainingSample, AdvantageTrainingSample]], list[DecisionPointDiagnostics]]
):
    """Dispatch to the per-algorithm compute path.

    On this (action-level) branch "arm" routes to the *action-level* path
    (compute_advantages_and_targets_arm_action), which needs `tokenizer` to
    tokenize admissible actions for Q+. The token-level compute_advantages_and_targets_arm
    stays as tested dead code, callable directly but no longer on the dispatch path.

    return_diagnostics (training-probe, D-8) threads to the action path; with it
    the return is ``(paired, diagnostics)``. PPO has no decision points, so it
    returns ``(paired, [])`` under the flag.
    """
    if algorithm == "ppo":
        paired = compute_advantages_and_targets_ppo(
            samples=samples,
            episodic_reward=episodic_reward,
            is_terminal=is_terminal,
            backbone=backbone,
            **kwargs,
        )
        return (paired, []) if return_diagnostics else paired
    if algorithm == "arm":
        if tokenizer is None:
            raise ValueError(
                "action-level ARM requires a tokenizer to tokenize admissible actions"
            )
        return compute_advantages_and_targets_arm_action(
            samples=samples,
            episodic_reward=episodic_reward,
            is_terminal=is_terminal,
            backbone=backbone,
            tokenizer=tokenizer,
            return_diagnostics=return_diagnostics,
            **kwargs,
        )
    raise ValueError(f"Unsupported algorithm: {algorithm!r}")


# ---------------------------------------------------------------------------
# Internal helpers (Phase 6.5 optimized path)
# ---------------------------------------------------------------------------


def _build_per_token_value_tensors(
    samples: list[TrainingSample],
    backbone: ValueNetworkBackbone,
    need_q_plus: bool,
) -> tuple[
    torch.Tensor,                  # v_all,           shape [N_active]
    torch.Tensor,                  # v_target_all,    shape [N_active]
    torch.Tensor | None,           # q_plus_sampled_all, shape [N_active] or None
    torch.Tensor | None,           # q_plus_candidates, shape [N_active, K] or None
]:
    """Build per-token V/V_target (and optionally Q+) tensors using the
    optimized forward methods on `ValueNetworkBackbone`.

    Strategy:
      For each sample i, run three (or two for PPO) prefix forwards
      separately over `prompt_ids + completion_ids`. Collect per-token V /
      V_target / Q+_sampled values. For ARM, also evaluate K candidates per
      mask=True position using the cloned+cropped+tiled Q+ cache.

    Per-sample forwards rather than one joint forward across samples: each
    sample has its own prompt_ids that may differ (different turn boundaries
    in fragmented rollouts). The Phase 2/3 advantage functions concatenate
    the resulting per-token tensors before the GAE / regret-matching
    recursion, so the joint trajectory view is preserved at the math layer.

    Output shapes are length `N_active = sum(sum(s.completion_mask) for s in samples)`,
    matching what the Phase 2/3 advantage functions expect. Mask=False
    positions inside `completion_ids` (e.g. injected next-turn prompts in
    fragmented rollouts) are skipped here.
    """
    backbone.eval()
    device = next(backbone.parameters()).device

    v_chunks: list[torch.Tensor] = []
    v_target_chunks: list[torch.Tensor] = []
    q_plus_sampled_chunks: list[torch.Tensor] = []
    q_plus_candidates_chunks: list[torch.Tensor] = []

    with torch.no_grad():
        for sample in samples:
            prompt_len = len(sample.prompt_ids)
            completion_len = len(sample.completion_ids)
            full_input_ids = torch.tensor(
                [list(sample.prompt_ids) + list(sample.completion_ids)],
                dtype=torch.long,
                device=device,
            )

            # ----- V all-positions -----
            with prof(
                "build_value_tensors.forward_v_all",
                sync_cuda=True,
                prompt_len=prompt_len,
                completion_len=completion_len,
            ):
                v_all_seq, _v_cache = backbone.forward_v_all_positions(full_input_ids)
            # v_all_seq[0, k] is V at observation o_k = first k tokens of input.
            # We need V(o_k) for k = (prompt_len-1, ..., prompt_len + completion_len - 2)
            # because position 0 of completion is "before completion[0] is sampled,
            # the model has just observed prompt's last token". That's
            # v_all_seq[0, prompt_len - 1].
            # In general V at completion position j (0-indexed within completion)
            # is read at full-input position `prompt_len - 1 + j`.
            # See compute.py PHASE 6 for the same convention.
            v_per_completion = v_all_seq[0, prompt_len - 1 : prompt_len - 1 + completion_len]

            # ----- V_target all-positions -----
            with prof(
                "build_value_tensors.forward_v_target_all",
                sync_cuda=True,
                prompt_len=prompt_len,
                completion_len=completion_len,
            ):
                v_target_all_seq, _vt_cache = backbone.forward_v_target_all_positions(full_input_ids)
            v_target_per_completion = v_target_all_seq[
                0, prompt_len - 1 : prompt_len - 1 + completion_len
            ]

            if need_q_plus:
                # ----- Q+ all-positions (sampled) + K-candidate per active position -----
                with prof(
                    "build_value_tensors.forward_q_plus_sampled_all",
                    sync_cuda=True,
                    prompt_len=prompt_len,
                    completion_len=completion_len,
                ):
                    q_plus_all_seq, q_plus_cache = backbone.forward_q_plus_sampled_all_positions(
                        full_input_ids
                    )
                # Q+ at the sampled action a_k = completion_ids[k] is read at the
                # full-input position right AFTER token a_k, i.e. position
                # `prompt_len + k`. (One position later than V, because Q+
                # represents "after observing the action.")
                q_plus_sampled_per_completion = q_plus_all_seq[
                    0, prompt_len : prompt_len + completion_len
                ]

                # K candidates per active (mask=True) position. Plan §4.5
                # batched path: all (j, c) pairs run through a single
                # forward_q_plus_candidates_batched call sharing the same
                # physical q_plus_cache via cache_batch_idx=zeros(N_active * K).
                # Replaces the per-position loop that previously dominated
                # ~95% of request latency in the canary.
                K = (
                    len(sample.completion_top_k_token_ids[0])
                    if sample.completion_top_k_token_ids
                    else 0
                )
                if K == 0:
                    raise ValueError(
                        "ARM compute requires sample.completion_top_k_token_ids "
                        "to be populated (Phase 5 toggle 'return_top_k_token_ids' on)."
                    )

                # Collect active positions in compact layout (Phase 5 Option C).
                active_local_js = [
                    j for j, m in enumerate(sample.completion_mask) if m
                ]
                n_active = len(active_local_js)

                if n_active > 0:
                    # Build candidate tensors. completion_top_k_token_ids is
                    # in compact layout: index i corresponds to the i-th
                    # mask=True position.
                    candidate_token_ids = torch.tensor(
                        [
                            list(sample.completion_top_k_token_ids[i])
                            for i in range(n_active)
                        ],
                        dtype=torch.long,
                        device=device,
                    )  # [N_active, K]
                    candidate_positions = torch.tensor(
                        [prompt_len + j for j in active_local_js],
                        dtype=torch.int32,
                        device=device,
                    )  # [N_active]

                    with prof(
                        "build_value_tensors.candidates_batched",
                        sync_cuda=True,
                        n_active=n_active,
                        K=K,
                    ):
                        q_for_all = backbone.forward_q_plus_candidates_batched(
                            prefix_cache=q_plus_cache,
                            candidate_token_ids=candidate_token_ids,
                            candidate_positions=candidate_positions,
                        )  # [N_active, K]

                    # Q+ at the sampled action for each active position:
                    # gather from the per-completion sampled tensor.
                    active_js_tensor = torch.tensor(
                        active_local_js, dtype=torch.long, device=device
                    )
                    per_position_sampled = q_plus_sampled_per_completion[active_js_tensor]
                    q_plus_sampled_chunks.append(per_position_sampled)
                    q_plus_candidates_chunks.append(q_for_all)

            # Splay V / V_target into mask=True positions only (compact form).
            for j, mask_bit in enumerate(sample.completion_mask):
                if not mask_bit:
                    continue
                v_chunks.append(v_per_completion[j].detach().cpu().float())
                v_target_chunks.append(v_target_per_completion[j].detach().cpu().float())

    if not v_chunks:
        # No mask=True positions across all samples -- return empty tensors.
        empty = torch.zeros(0, dtype=torch.float32)
        if need_q_plus:
            return empty, empty, empty, torch.zeros(0, 0, dtype=torch.float32)
        return empty, empty, None, None

    v_all = torch.stack(v_chunks).to(dtype=torch.float32)
    v_target_all = torch.stack(v_target_chunks).to(dtype=torch.float32)
    if need_q_plus:
        q_plus_sampled_all = (
            torch.cat(q_plus_sampled_chunks).detach().cpu().float()
        )
        q_plus_candidates = (
            torch.cat(q_plus_candidates_chunks).detach().cpu().float()
        )
        return v_all, v_target_all, q_plus_sampled_all, q_plus_candidates
    return v_all, v_target_all, None, None


def _build_paired_outputs(
    samples: list[TrainingSample],
    advantage_out: PerTokenAdvantageOutputs,
) -> list[tuple[TrainingSample, AdvantageTrainingSample]]:
    """Splay the per-sample advantage outputs into paired
    (TrainingSample with advantages populated, AdvantageTrainingSample) tuples.
    """
    import msgspec.structs

    paired: list[tuple[TrainingSample, AdvantageTrainingSample]] = []
    for i, sample in enumerate(samples):
        advantages = advantage_out.advantages[i]
        v_targets = advantage_out.v_targets[i]
        q_plus_targets: list[float] | None = (
            advantage_out.q_plus_targets[i]
            if advantage_out.q_plus_targets is not None
            else None
        )

        new_llm_sample = msgspec.structs.replace(sample, advantages=advantages)
        adv_sample = AdvantageTrainingSample(
            prompt_ids=list(sample.prompt_ids),
            prompt_mask=list(sample.prompt_mask),
            completion_ids=list(sample.completion_ids),
            completion_mask=list(sample.completion_mask),
            v_targets=v_targets,
            q_plus_targets=q_plus_targets,
        )
        paired.append((new_llm_sample, adv_sample))
    return paired
