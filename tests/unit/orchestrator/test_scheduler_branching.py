"""Online branching (plan/arm-redesign Phase 4a) -- the scheduler path.

Branches planned from step n are played in step n+1's batch beside new trunks.
The real Scheduler on a fake rollout runner and a fake buffer.
"""

from __future__ import annotations

import asyncio

import pytest

from prime_rl.orchestrator import scheduler as scheduler_mod
from prime_rl.orchestrator.branch_planner import Candidate, Choice
from prime_rl.orchestrator.branching import branch_job_id, make_job

from ._branch_fakes import ADM, FakeRunner, actions_of, is_branch, make_scheduler


def _job(rollout: dict, t: int, job_id: str, step: int = 0):
    actions = actions_of(rollout)
    forced = next(a for a in ADM if a != actions[t])
    game = rollout["info"]["game_file"]
    cand = Candidate(
        state_key=(game, tuple(actions[:t])),
        game=game,
        rollout_idx=0,
        step_idx=t,
        admissible=list(ADM),
        executed=actions[t],
        q_plus=[0.5, 0.6, 0.7],
        v=0.4,
        regret=[0.1, 0.2, 0.3],
        anchor=0.3,
        depth=0,
        outcome=float(rollout["reward"]),
        tried={actions[t]},
    )
    return make_job(Choice(cand, forced, "confident", "pi_rm", 0.25), rollout, job_id, step)


def _jobs(batch: list[dict], n: int, step: int = 0):
    trunks = [r for r in batch if not is_branch(r)]
    return [_job(trunks[i % len(trunks)], 1 + i % 3, f"s{step}-j{i}", step) for i in range(n)]


@pytest.fixture
def runner(monkeypatch):
    fake = FakeRunner()
    monkeypatch.setattr(scheduler_mod, "run_rollout", fake)
    return fake


def _run(coro):
    return asyncio.run(coro)


def test_branching_off_is_todays_loop(tmp_path, runner):
    async def go():
        sched = make_scheduler(tmp_path, branching=False)
        assert sched.branching is None and sched.branch_places == 0
        batch0 = await sched.generate_batch(0)
        # a job handed to a scheduler without branching is ignored
        await sched.enqueue_branch_jobs(_jobs(batch0, 8))
        batch1 = await sched.generate_batch(1)
        metrics = sched.get_metrics()
        await sched.stop()
        return batch0, batch1, metrics

    batch0, batch1, metrics = _run(go())
    assert len(batch0) == 16 and len(batch1) == 16
    assert not any(is_branch(r) for r in batch0 + batch1)
    assert runner.branch_calls == []
    assert not any(k.startswith("branch/") for k in metrics)


def test_jobs_planned_at_n_play_at_n_plus_1(tmp_path, runner):
    async def go():
        sched = make_scheduler(tmp_path, branching=True)
        batch0 = await sched.generate_batch(0)
        assert sched.pop_played_branch_jobs() == {}
        jobs = _jobs(batch0, 8)
        await sched.enqueue_branch_jobs(jobs)
        batch1 = await sched.generate_batch(1)
        played = sched.pop_played_branch_jobs()
        metrics = sched.get_metrics()
        await sched.stop()
        return batch0, jobs, batch1, played, metrics

    batch0, jobs, batch1, played, metrics = _run(go())
    # step 0: trunks only, a full batch
    assert len(batch0) == 16 and not any(is_branch(r) for r in batch0)
    # step 1: every planned branch, and trunks for the places that are left
    branches = [r for r in batch1 if is_branch(r)]
    assert len(batch1) == 16 and len(branches) == 8
    assert {branch_job_id(r) for r in branches} == {j.job_id for j in jobs}
    # the seed reached the env in info, and names the forced action only
    for seed in runner.branch_calls:
        assert set(seed) == {"job_id", "actions_prefix", "expected_obs", "forced_action", "turn"}
    # the orchestrator can join each finished branch to its job
    assert set(played) == {j.job_id for j in jobs}
    for r in branches:
        job = played[branch_job_id(r)]
        assert job.saved["q_forced"] == 0.5 + 0.1 * ADM.index(job.forced_action)
        assert job.provenance["action_source"] == "pi_rm"
        # the env returns the forced step and the continuation, not the prefix
        assert r["trajectory"][0]["extras"]["branch"]["forced"] is True
        assert r["trajectory"][0]["extras"]["executed_action"] == job.forced_action
    assert metrics["branch/queued"] == 8 and metrics["branch/played"] == 8
    assert metrics["branch/batch_branches"] == 8 and metrics["branch/batch_trunks"] == 8
    assert metrics["branch/failed"] == 0 and metrics["branch/dropped_overflow"] == 0


def test_share_respected(tmp_path, runner):
    async def go(n_jobs):
        sched = make_scheduler(tmp_path, branching=True)
        batch0 = await sched.generate_batch(0)
        await sched.enqueue_branch_jobs(_jobs(batch0, n_jobs))
        batch1 = await sched.generate_batch(1)
        metrics = sched.get_metrics()
        await sched.stop()
        return batch1, metrics

    # more jobs than places: 8 are played, the rest are dropped and counted
    batch1, metrics = _run(go(12))
    assert sum(is_branch(r) for r in batch1) == 8 and len(batch1) == 16
    assert metrics["branch/dropped_overflow"] == 4 and metrics["branch/queued"] == 12
    # fewer jobs than places: trunks fill the rest, nothing waits for jobs that do not exist
    batch1, metrics = _run(go(3))
    assert sum(is_branch(r) for r in batch1) == 3 and len(batch1) == 16
    assert metrics["branch/batch_trunks"] == 13


def test_no_jobs_gives_a_batch_of_trunks(tmp_path, runner):
    async def go():
        sched = make_scheduler(tmp_path, branching=True)
        await sched.generate_batch(0)
        batch1 = await sched.generate_batch(1)  # the planner returned nothing
        await sched.stop()
        return batch1

    batch1 = _run(go())
    assert len(batch1) == 16 and not any(is_branch(r) for r in batch1)


def test_stale_jobs_are_dropped_not_played(tmp_path, monkeypatch):
    slow = FakeRunner(branch_delay=5.0)  # still in flight when the late batch starts
    monkeypatch.setattr(scheduler_mod, "run_rollout", slow)

    async def go():
        sched = make_scheduler(tmp_path, branching=True)
        batch0 = await sched.generate_batch(0)
        await sched.enqueue_branch_jobs(_jobs(batch0, 8, step=0))
        # two steps later (max_age_steps = 1): planned too long ago
        batch = await sched.generate_batch(2)
        metrics = sched.get_metrics()
        played = sched.pop_played_branch_jobs()
        await sched.stop()
        return batch, metrics, played

    batch, metrics, played = _run(go())
    assert len(batch) == 16 and not any(is_branch(r) for r in batch)
    assert metrics["branch/dropped_stale"] == 8 and metrics["branch/played"] == 0
    assert played == {}


def test_failed_branch_frees_its_place(tmp_path, monkeypatch):
    def fail(seed):
        n = int(seed["job_id"].split("-j")[1])
        if n == 0:
            return "replay invariant failed: the observation at the root differs"
        if n == 1:
            return "no forced step: no attempt gave a reasoning"
        if n == 2:
            return "something else"
        return None

    fake = FakeRunner(fail=fail)
    monkeypatch.setattr(scheduler_mod, "run_rollout", fake)

    async def go():
        sched = make_scheduler(tmp_path, branching=True)
        batch0 = await sched.generate_batch(0)
        await sched.enqueue_branch_jobs(_jobs(batch0, 8))
        batch1 = await sched.generate_batch(1)
        metrics = sched.get_metrics()
        played = sched.pop_played_branch_jobs()
        await sched.stop()
        return batch1, metrics, played

    batch1, metrics, played = _run(go())
    # the batch still reaches its target: trunks take the three freed places
    assert len(batch1) == 16
    assert sum(is_branch(r) for r in batch1) == 5 and len(played) == 5
    assert metrics["branch/failed"] == 3
    assert metrics["branch/failed/replay"] == 1
    assert metrics["branch/failed/no_step"] == 1
    assert metrics["branch/failed/other"] == 1
    # a failed branch is not retried
    assert len(fake.branch_calls) == 8


def test_branches_never_enter_the_buffer(tmp_path, runner):
    async def go():
        sched = make_scheduler(tmp_path, branching=True)
        batch0 = await sched.generate_batch(0)
        await sched.enqueue_branch_jobs(_jobs(batch0, 8))
        await sched.generate_batch(1)
        buffer = sched.buffer
        await sched.stop()
        return buffer

    buffer = _run(go())
    seen = [r for group in buffer.updated for r in group]
    assert seen and not any(is_branch(r) for r in seen)
    # trunks still arrive as whole groups of rollouts_per_example
    assert all(len(group) == 2 for group in buffer.updated)


def test_in_flight_never_exceeds_the_limit_and_places_stay_free(tmp_path, runner):
    async def go():
        sched = make_scheduler(tmp_path, branching=True)
        batch0 = await sched.generate_batch(0)
        # between batches: the trunks started for the next batch leave the branch places free
        between = sched._trunk_rollout_count()
        await sched.enqueue_branch_jobs(_jobs(batch0, 8))
        inflight_after_enqueue = sched.inflight_rollout_count
        await sched.generate_batch(1)
        between_1 = sched._trunk_rollout_count()
        await sched.stop()
        return between, inflight_after_enqueue, between_1

    between, inflight_after_enqueue, between_1 = _run(go())
    assert between <= 8 and between_1 <= 8
    assert inflight_after_enqueue <= 16
    assert runner.max_inflight <= 16


def test_step_zero_uses_every_place_for_trunks(tmp_path, runner):
    async def go():
        sched = make_scheduler(tmp_path, branching=True)
        await sched.generate_batch(0)
        await sched.stop()

    _run(go())
    # no branch exists yet, so the first batch is collected at full width
    assert runner.max_trunk_inflight == 16


def test_a_slow_branch_is_waited_for_and_early_trunks_are_held(tmp_path, monkeypatch):
    fake = FakeRunner(trunk_delay=0.001, branch_delays={"s0-j7": 0.08})
    monkeypatch.setattr(scheduler_mod, "run_rollout", fake)

    async def go():
        sched = make_scheduler(tmp_path, branching=True)
        batch0 = await sched.generate_batch(0)
        await sched.enqueue_branch_jobs(_jobs(batch0, 8))
        batch1 = await sched.generate_batch(1)
        held = sum(len(g) for g in sched.held_groups)
        trunk_count = sched._trunk_rollout_count()
        accepted_by_1 = sum(len(g) for g in sched.buffer.updated)
        batch2 = await sched.generate_batch(2)
        await sched.stop()
        return batch0, batch1, held, trunk_count, batch2, accepted_by_1

    batch0, batch1, held, trunk_count, batch2, accepted_by_1 = _run(go())
    # every trunk that entered a batch through the buffer is in that batch:
    # while the slow branch ran, no trunk was accepted beyond the places left
    assert accepted_by_1 == sum(not is_branch(r) for r in batch0 + batch1)
    # the slow branch is in its batch, and the batch did not fill up with trunks meanwhile
    assert "s0-j7" in {branch_job_id(r) for r in batch1}
    assert sum(is_branch(r) for r in batch1) == 8 and len(batch1) == 16
    # trunks that finished while it ran wait for the next batch, within the limit
    assert held > 0 and trunk_count <= 8
    assert len(batch2) == 16 and not any(is_branch(r) for r in batch2)


def test_restart_starts_with_trunks_only(tmp_path, runner):
    async def go():
        first = make_scheduler(tmp_path, branching=True)
        batch0 = await first.generate_batch(0)
        await first.enqueue_branch_jobs(_jobs(batch0, 8))
        await first.stop()
        # a new process: the queue is not kept
        second = make_scheduler(tmp_path, branching=True)
        batch = await second.generate_batch(1)
        await second.stop()
        return batch

    batch = _run(go())
    assert len(batch) == 16 and not any(is_branch(r) for r in batch)


def test_cancel_clears_the_branch_table(tmp_path, monkeypatch):
    fake = FakeRunner(branch_delay=5.0)
    monkeypatch.setattr(scheduler_mod, "run_rollout", fake)

    async def go():
        sched = make_scheduler(tmp_path, branching=True)
        batch0 = await sched.generate_batch(0)
        await sched.enqueue_branch_jobs(_jobs(batch0, 8))
        assert len(sched.branch_jobs) == 8
        await sched.cancel_inflight_rollouts()
        left = dict(sched.branch_jobs)
        await sched.stop()
        return left

    assert _run(go()) == {}
