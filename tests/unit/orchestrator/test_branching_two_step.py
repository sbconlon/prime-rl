"""Online branching (plan/arm-redesign Phase 4f section 7) -- two steps, end to end.

The real Scheduler, BranchingRuntime, interleave_rollout and Advantage Server
math (tiny CPU backbone), on a fake rollout runner. The driver below makes the
same calls in the same order as the orchestrator's main loop:

    generate_batch -> begin_step -> interleave_rollout -> samples_to_score
    -> compute_with_diagnostics -> add_scored -> end_step -> enqueue_branch_jobs

Step 0 has trunks only and plans branches; step 1 plays them, and each reaches
both trainers' batches with the labels of Phase 4d.
"""

from __future__ import annotations

import asyncio
import inspect
import json

import msgspec
import pytest
import torch
from transformers import Qwen2Config, Qwen2Model

from prime_rl.advantage_server.compute import compute_advantages_and_targets
from prime_rl.advantage_trainer.data import prepare_action_advantage_samples
from prime_rl.configs.orchestrator import BranchingConfig
from prime_rl.configs.trainer import LoRAConfig
from prime_rl.orchestrator import orchestrator as orchestrator_mod
from prime_rl.orchestrator import scheduler as scheduler_mod
from prime_rl.orchestrator.advantage_server_client import DiagnosticsResult
from prime_rl.orchestrator.branching import BranchingRuntime, branch_job_id
from prime_rl.orchestrator.trajectories import interleave_rollout
from prime_rl.orchestrator.value_networks import ValueNetworkBackbone
from prime_rl.transport.types import ROLE_FORCED, ROLE_ORDINARY, ROLE_PREFIX

from ._branch_fakes import MAX_TURNS, CharTok, FakeRunner, actions_of, is_branch, make_scheduler

KW = dict(
    gamma=1.0,
    n_step=15,
    arm_phi_decay=0.9,
    arm_action_advantage_form="difference",
    arm_margin=0.0,
    arm_anchor=0.3,
    arm_target_form="average",
)


def _backbone() -> ValueNetworkBackbone:
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
    )
    bb = ValueNetworkBackbone(Qwen2Model(cfg), lora_config=LoRAConfig(rank=8, alpha=16.0, dropout=0.0), polyak_tau=0.005)
    torch.manual_seed(1)
    for head in (bb.v_head, bb.q_plus_head, bb.v_target_head):
        head.linear.weight.data.normal_()
        head.linear.bias.data.normal_()
    return bb


class InProcessAdvantageServer:
    """The Advantage Server's compute, called directly (no HTTP)."""

    def __init__(self):
        self.backbone = _backbone()
        self.tok = CharTok()
        self.calls = 0

    def _compute(self, samples, episodic_reward, is_terminal, algorithm, diagnostics):
        self.calls += 1
        return compute_advantages_and_targets(
            samples=samples,
            episodic_reward=episodic_reward,
            is_terminal=is_terminal,
            algorithm=algorithm,
            backbone=self.backbone,
            tokenizer=self.tok,
            return_diagnostics=diagnostics,
            **KW,
        )

    async def compute_advantages_and_targets(self, samples, episodic_reward, is_terminal, algorithm):
        return self._compute(samples, episodic_reward, is_terminal, algorithm, False)

    async def compute_with_diagnostics(self, samples, episodic_reward, is_terminal, algorithm):
        paired, diags = self._compute(samples, episodic_reward, is_terminal, algorithm, True)
        return DiagnosticsResult(paired=paired, diagnostics=diags, weight_step=0)


async def _run_steps(tmp_path, monkeypatch, *, branching: bool, n_steps: int = 2):
    """The main loop's branching-relevant sequence, for ``n_steps`` steps."""
    runner = FakeRunner()
    monkeypatch.setattr(scheduler_mod, "run_rollout", runner)
    scheduler = make_scheduler(tmp_path, branching=branching)
    server = InProcessAdvantageServer()
    runtime = (
        BranchingRuntime(BranchingConfig(enabled=True, seed=11), tmp_path, batch_size=16, max_turns=MAX_TURNS)
        if branching
        else None
    )
    steps = []
    for step in range(n_steps):
        rollouts = await scheduler.generate_batch(step)
        jobs = [None] * len(rollouts)
        if runtime is not None:
            jobs = runtime.begin_step(rollouts, scheduler.pop_played_branch_jobs())
        records = []
        for idx, rollout in enumerate(rollouts):
            all_samples = interleave_rollout(rollout)
            samples = all_samples
            if runtime is not None:
                samples = runtime.samples_to_score(idx, samples)
                scored = await server.compute_with_diagnostics(samples, float(rollout["reward"]), True, "arm")
                paired, diags = scored.paired, scored.diagnostics
                runtime.add_scored(idx, rollout, all_samples, diags)
            else:
                paired = await server.compute_advantages_and_targets(samples, float(rollout["reward"]), True, "arm")
                diags = None
            records.append(
                {
                    "rollout": rollout,
                    "job": jobs[idx],
                    "all_samples": all_samples,
                    "llm": [p[0] for p in paired],
                    "adv": [p[1] for p in paired],
                    "diags": diags,
                }
            )
        new_jobs, metrics = [], {}
        if runtime is not None:
            new_jobs, metrics = runtime.end_step(step)
            await scheduler.enqueue_branch_jobs(new_jobs)
        steps.append({"records": records, "new_jobs": new_jobs, "metrics": {**metrics, **scheduler.get_metrics()}})
    await scheduler.stop()
    return steps, runner


@pytest.fixture(scope="module")
def on_run(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    try:
        tmp = tmp_path_factory.mktemp("on")
        steps, runner = asyncio.run(_run_steps(tmp, mp, branching=True))
    finally:
        mp.undo()
    return steps, runner, tmp


def test_step_zero_is_trunks_only_and_plans_the_branches(on_run):
    steps, runner, tmp = on_run
    step0 = steps[0]
    assert len(step0["records"]) == 16 and not any(is_branch(r["rollout"]) for r in step0["records"])
    assert all(r["job"] is None for r in step0["records"])
    assert len(step0["new_jobs"]) == 8 and step0["metrics"]["branch/planned"] == 8
    assert step0["metrics"]["branch/queued"] == 8 and step0["metrics"]["branch/batch_branches"] == 0
    assert step0["metrics"]["branch/dp_ordinary"] == 16 * MAX_TURNS
    assert step0["metrics"]["branch/dp_forced"] == 0 and step0["metrics"]["branch/dp_prefix"] == 0


def test_step_one_holds_the_planned_branches_beside_new_trunks(on_run):
    steps, runner, tmp = on_run
    records = steps[1]["records"]
    branches = [r for r in records if r["job"] is not None]
    assert len(records) == 16 and len(branches) == 8
    assert {r["job"].job_id for r in branches} == {j.job_id for j in steps[0]["new_jobs"]}
    assert all(is_branch(r["rollout"]) == (r["job"] is not None) for r in records)
    m = steps[1]["metrics"]
    assert m["branch/played"] == 8 and m["branch/failed"] == 0
    assert m["branch/batch_branches"] == 8 and m["branch/batch_trunks"] == 8
    assert m["branch/dp_forced"] == 8
    assert m["branch/dp_prefix"] == sum(r["job"].root_turn for r in branches)
    assert m["branch/prompt_mismatch"] == 0 and m["branch/unreadable_records"] == 0


def test_each_branch_record_is_prefix_forced_continuation_with_the_right_labels(on_run):
    steps, runner, tmp = on_run
    for rec in [r for r in steps[1]["records"] if r["job"] is not None]:
        job, rollout = rec["job"], rec["rollout"]
        t = job.root_turn
        actions = actions_of(rollout)
        # the record: the source's turns, the forced turn, the continuation
        assert len(actions) == MAX_TURNS and actions[t] == job.forced_action
        assert actions[:t] == job.example["info"]["branch_seed"]["actions_prefix"]
        (sample,) = rec["all_samples"]
        roles = [dp.role for dp in sample.decision_points]
        assert roles == [ROLE_PREFIX] * t + [ROLE_FORCED] + [ROLE_ORDINARY] * (MAX_TURNS - t - 1)

        # LLM Trainer's sample
        (llm,) = rec["llm"]
        dps = llm.decision_points
        forced_d = rec["diags"][0]
        assert len(rec["diags"]) == MAX_TURNS - t
        for dp in dps[:t]:
            span = slice(dp.response_start, dp.response_end)
            assert not any(llm.completion_mask[span])  # out of the policy loss
            assert set(llm.advantages[span]) == {0.0}
        span = slice(dps[t].response_start, dps[t].response_end)
        assert all(llm.completion_mask[span])  # the opening included
        assert llm.advantages[span] == [pytest.approx(forced_d.adv_star)] * (span.stop - span.start)
        assert set(llm.completion_temperatures[span]) == {1.0}
        assert all(v == -0.5 for v in llm.completion_logprobs[span])
        for dp, d in zip(dps[t + 1 :], rec["diags"][1:]):
            span = slice(dp.response_start, dp.response_end)
            assert all(llm.completion_mask[span])
            assert llm.advantages[span] == [pytest.approx(d.adv_star)] * (span.stop - span.start)

        # Advantage Trainer's sample: no target for the prefix; the forced
        # turn teaches Q+ and not V; every label is the branch's own outcome
        (adv,) = rec["adv"]
        targets = adv.decision_point_targets
        assert len(targets) == MAX_TURNS - t
        assert targets[0].response_start == dps[t].response_start
        assert targets[0].executed_action == job.forced_action
        assert (targets[0].v_weight, targets[0].q_weight) == (0.0, 1.0)
        assert all((x.v_weight, x.q_weight) == (1.0, 1.0) for x in targets[1:])
        assert all(x.v_target == rollout["reward"] for x in targets)
        prep = prepare_action_advantage_samples([adv], CharTok())
        assert prep.v_weights[0].item() == 0.0 and prep.q_weights[0].item() > 0.0
        assert all(w > 0.0 for w in prep.v_weights[1:].tolist())


def test_pair_records_carry_the_values_saved_before_training(on_run):
    steps, runner, tmp = on_run
    lines = [json.loads(x) for x in (tmp / "branches" / "step_1.jsonl").read_text().splitlines()]
    forced = {p["job_id"]: p for p in lines if p.get("job_id")}
    by_job = {r["job"].job_id: r for r in steps[1]["records"] if r["job"] is not None}
    assert set(forced) == set(by_job) and len(forced) == 8
    for job_id, pair in forced.items():
        rec = by_job[job_id]
        assert pair["forced_outcome"] == rec["rollout"]["reward"]
        assert (pair["step_planned"], pair["step_played"]) == (0, 1)
        # the source: the step-0 trunk with this game, these first actions and this action at the root
        t = pair["turn"]
        sources = [
            r
            for r in steps[0]["records"]
            if r["rollout"]["info"]["game_file"] == pair["game"]
            and actions_of(r["rollout"])[: t + 1] == pair["actions_prefix"] + [pair["source_action"]]
        ]
        assert sources, "the pair's source is one of step 0's trunks"
        admissible = sources[0]["llm"][0].decision_points[t].admissible_actions
        matches = []
        for src in sources:
            d = src["diags"][t]
            matches.append(
                pair["q_source"] == pytest.approx(d.q_plus[admissible.index(pair["source_action"])])
                and pair["q_forced"] == pytest.approx(d.q_plus[admissible.index(pair["forced_action"])])
                and pair["v"] == pytest.approx(d.v)
            )
            if matches[-1]:
                assert pair["source_outcome"] == src["rollout"]["reward"]
        # step 0's own scoring of that state, not a later one
        assert any(matches)
    assert steps[1]["metrics"]["branch/pairs"] == 8


def test_the_trunks_of_a_run_with_branching_are_scored_as_without(on_run, tmp_path, monkeypatch):
    """Step 0 has no branch: its trunks must come out of the pipeline exactly
    as they do with branching off (the same games give the same episodes)."""
    steps_on, _, _ = on_run
    steps_off, runner_off = asyncio.run(_run_steps(tmp_path, monkeypatch, branching=False))
    assert runner_off.branch_calls == [] and not (tmp_path / "branches").exists()
    assert all(not any(k.startswith("branch/") for k in s["metrics"]) for s in steps_off)

    def keyed(records):
        out = {}
        for r in records:
            key = (r["rollout"]["info"]["game_file"], tuple(actions_of(r["rollout"])))
            out[key] = (msgspec.msgpack.encode(r["llm"]), msgspec.msgpack.encode(r["adv"]))
        return out

    on0, off0 = keyed(steps_on[0]["records"]), keyed(steps_off[0]["records"])
    assert set(on0) == set(off0) and len(off0) >= 8
    for key in off0:
        assert on0[key] == off0[key]
    # with branching off both steps are trunks only, as today
    assert all(not is_branch(r["rollout"]) for s in steps_off for r in s["records"])


def test_the_main_loop_makes_these_calls_in_this_order():
    """A guard on the wiring this file mirrors: the orchestrator's loop calls the
    same hooks, in the order the driver above does."""
    src = inspect.getsource(orchestrator_mod)
    hooks = [
        "scheduler.generate_batch(step=progress.step)",
        "branching.begin_step(train_rollouts, scheduler.pop_played_branch_jobs())",
        "apply_filters(rollout_filters, train_rollouts)",
        "interleave_rollout(rollout, vlm_cache=vlm_cache, cache_key=rollout_idx)",
        "branching.samples_to_score(rollout_idx, samples)",
        "advantage_server_client.compute_with_diagnostics(",
        "branching.add_scored(rollout_idx, rollout, all_samples, scored.diagnostics)",
        "training_batch_sender.send(training_batch)",
        "branching.end_step(progress.step)",
        "scheduler.enqueue_branch_jobs(new_jobs)",
    ]
    positions = [src.index(h) for h in hooks]
    assert positions == sorted(positions)
    # and nothing of it runs unless the config switches it on
    assert "if config.branching.enabled:" in src
    assert branch_job_id({"info": {"game_file": "g"}}) is None
