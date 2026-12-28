"""Online branching, orchestrator side (plan/arm-redesign Phase 4a, 4d, 4f).

A trunk and a branch are the same object: they differ only in how the
orchestrator triggers the job and what the job is told at the start. A trunk's
job is a sampled game. A branch's job is the game, the source rollout's recorded
turns up to the chosen state, and the action to force there.

    step n    rollouts are played and scored; the planner picks (state, action)
              pairs from them; each becomes a BranchJob
    step n+1  the env replays the game to the state, builds the forced step and
              lets the policy play on; the orchestrator puts the source's turns
              back in front (the prefix) and scores the record with step n+1's
              value networks

Everything here is in-process and plain data, so it is testable without an env,
a client or a value network. The planner itself is branch_planner.py.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prime_rl.orchestrator.branch_planner import (
    Choice,
    ScoredRollout,
    ScoredTurn,
    candidates_from,
    contrast_accuracy,
    natural_pairs,
    plan_branches,
    process_numbers,
)
from prime_rl.transport.types import ROLE_FORCED, ROLE_ORDINARY, ROLE_PREFIX, TrainingSample

PAIR_SCHEMA = 1


@dataclass
class BranchJob:
    """One planned branch (in-process; never on the wire)."""

    job_id: str
    planned_step: int
    # the rollout input: the game, with the root's windowed prompt and the seed
    example: dict
    # the source's turns in front of the root, slimmed and marked as prefix
    prefix_steps: list[dict]
    root_turn: int
    forced_action: str
    game: str
    depth: int
    # how the state and the action were chosen
    provenance: dict = field(default_factory=dict)
    # the source's numbers at planning time, before anything trained on the pair
    saved: dict = field(default_factory=dict)
    root_prompt_ids: list[int] | None = None


def _content(message: Any) -> str:
    c = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
    return c if isinstance(c, str) else ""


def step_action(step: dict) -> str:
    return str(step["extras"]["executed_action"])


def game_of(rollout: dict) -> str:
    info = rollout.get("info") or {}
    game = info.get("game_file")
    return str(game) if game else f"{rollout.get('task')}:{rollout.get('example_id')}"


def branch_job_id(rollout: dict) -> str | None:
    """The job id of a branch rollout, None for a trunk."""
    seed = (rollout.get("info") or {}).get("branch_seed")
    if not isinstance(seed, dict):
        return None
    job_id = seed.get("job_id")
    return str(job_id) if job_id is not None else None


def slim_prefix_step(step: dict) -> dict:
    """A copy of a source step for the front of a branch record: the tokens and
    the decision-point metadata, marked as prefix. Messages and the raw response
    are left out; nothing downstream reads them on a prefix turn."""
    tokens = step.get("tokens")
    extras = step.get("extras") or {}
    return {
        "prompt": [],
        "completion": [],
        "response": None,
        "tokens": (
            {k: (list(v) if isinstance(v, list) else v) for k, v in tokens.items()} if tokens is not None else None
        ),
        "reward": None,
        "advantage": None,
        "is_truncated": bool(step.get("is_truncated", False)),
        "trajectory_id": step.get("trajectory_id"),
        "extras": {
            "admissible_actions": list(extras.get("admissible_actions") or []),
            "executed_action": extras.get("executed_action"),
            "pi_hat": extras.get("pi_hat"),
            "branch": {"prefix": True},
        },
    }


def make_job(choice: Choice, source: dict, job_id: str, step: int) -> BranchJob | None:
    """The job for one planned branch, or None when the source cannot be
    replayed from its record (a step without tokens or without a prompt)."""
    cand = choice.candidate
    steps = source["trajectory"]
    t = int(cand.step_idx)
    if not 0 <= t < len(steps):
        return None
    root = steps[t]
    prompt = list(root.get("prompt") or [])
    if not prompt or any(s.get("tokens") is None for s in steps[: t + 1]):
        return None
    seed = {
        "job_id": job_id,
        "actions_prefix": [step_action(s) for s in steps[:t]],
        # what the policy saw at the root: the replay must reproduce it
        "expected_obs": _content(prompt[-1]),
        "forced_action": choice.action,
        "turn": t,
    }
    info = {k: v for k, v in (source.get("info") or {}).items() if k != "branch_seed"}
    info["branch_seed"] = seed
    example = {
        "example_id": source["example_id"],
        "task": source["task"],
        # the source's windowed prompt at the root, so the env needs no prefix
        "prompt": prompt,
        "answer": source.get("answer", ""),
        "info": info,
    }
    i_src = cand.admissible.index(cand.executed)
    i_forced = cand.admissible.index(choice.action)
    return BranchJob(
        job_id=job_id,
        planned_step=int(step),
        example=example,
        prefix_steps=[slim_prefix_step(s) for s in steps[:t]],
        root_turn=t,
        forced_action=choice.action,
        game=cand.game,
        depth=cand.depth + 1,
        provenance={
            "state_source": choice.state_source,
            "action_source": choice.action_source,
            "pi_rm_weight": float(choice.pi_rm_weight),
            "s_total": float(cand.s_total),
            "fell_through": bool(choice.fell_through),
            "depth": cand.depth + 1,
            "turn": t,
        },
        saved={
            "source_action": cand.executed,
            "source_outcome": float(cand.outcome),
            "q_source": float(cand.q_plus[i_src]),
            "q_forced": float(cand.q_plus[i_forced]),
            "v": float(cand.v),
            "regret_forced": float(cand.regret[i_forced]),
        },
        root_prompt_ids=list(root["tokens"]["prompt_ids"]),
    )


def splice_branch(rollout: dict, job: BranchJob) -> bool:
    """Put the source's turns back in front of a finished branch, in place, so
    the record reads prefix, forced turn, continuation. Returns whether the
    forced turn was scored under the same prompt tokens as the source's root
    (False is survivable: the forced turn then starts a sample of its own)."""
    own = list(rollout.get("trajectory") or [])
    same_prompt = True
    if own and own[0].get("tokens") is not None and job.root_prompt_ids is not None:
        same_prompt = list(own[0]["tokens"]["prompt_ids"]) == list(job.root_prompt_ids)
    rollout["trajectory"] = [dict(s) for s in job.prefix_steps] + own
    return same_prompt


def drop_prefix_only_samples(samples: list[TrainingSample]) -> list[TrainingSample]:
    """A branch record's samples without those that hold prefix turns only (the
    root sat behind a context-window drop). They teach nothing a second time and
    are context for no labelled turn, so neither trainer needs them."""
    kept = []
    for sample in samples:
        dps = sample.decision_points or []
        if dps and all(dp.role == ROLE_PREFIX for dp in dps):
            continue
        kept.append(sample)
    return kept


def scored_rollout(
    idx: int,
    rollout: dict,
    samples: list[TrainingSample],
    diagnostics: list,
    job: BranchJob | None,
) -> ScoredRollout | None:
    """The planner's view of one scored record. ``samples`` are all the samples
    interleave_rollout gave for the record (prefix-only ones included);
    ``diagnostics`` holds one entry per labelled decision point, in order.
    None when the record does not line up turn by turn."""
    steps = rollout.get("trajectory") or []
    dps = [dp for s in samples for dp in (s.decision_points or [])]
    labelled = [dp for dp in dps if dp.role != ROLE_PREFIX]
    if len(dps) != len(steps) or len(labelled) != len(diagnostics):
        return None
    diag = iter(diagnostics)
    turns: list[ScoredTurn] = []
    for i, dp in enumerate(dps):
        executed = dp.admissible_actions[dp.executed_action_idx]
        if dp.role == ROLE_PREFIX:
            turns.append(ScoredTurn(i, dp.role, list(dp.admissible_actions), executed))
            continue
        d = next(diag)
        turns.append(
            ScoredTurn(
                step_idx=i,
                role=dp.role,
                admissible=list(dp.admissible_actions),
                executed=executed,
                q_plus=[float(x) for x in d.q_plus],
                v=float(d.v),
                regret=([float(x) for x in d.regret] if d.regret is not None else None),
                anchor=(float(d.anchor) if d.anchor is not None else None),
            )
        )
    return ScoredRollout(
        idx=idx,
        game=game_of(rollout),
        reward=float(rollout["reward"]),
        turns=turns,
        depth=job.depth if job is not None else 0,
        root_source_action=job.saved.get("source_action") if job is not None else None,
    )


def pair_record(job: BranchJob, rollout: dict, step: int) -> dict:
    """One line per finished branch: two actions at one state, each with a real
    outcome, and what Q+ said about both before it trained on either."""
    steps = rollout.get("trajectory") or []
    forced = steps[job.root_turn] if job.root_turn < len(steps) else {}
    extras = forced.get("extras") or {}
    mark = extras.get("branch") or {}
    return {
        "schema": PAIR_SCHEMA,
        "job_id": job.job_id,
        "step_planned": job.planned_step,
        "step_played": int(step),
        "game": job.game,
        "turn": job.root_turn,
        "actions_prefix": [step_action(s) for s in steps[: job.root_turn]],
        "source_action": job.saved.get("source_action"),
        "forced_action": job.forced_action,
        "q_source": job.saved.get("q_source"),
        "q_forced": job.saved.get("q_forced"),
        "v": job.saved.get("v"),
        "regret_forced": job.saved.get("regret_forced"),
        "source_outcome": job.saved.get("source_outcome"),
        "forced_outcome": float(rollout["reward"]),
        "state_source": job.provenance.get("state_source"),
        "action_source": job.provenance.get("action_source"),
        "pi_rm_weight": job.provenance.get("pi_rm_weight"),
        "s_total": job.provenance.get("s_total"),
        "fell_through": job.provenance.get("fell_through"),
        "depth": job.depth,
        "block_source": mark.get("block_source"),
        "prefilled": mark.get("prefilled"),
        "p_accept": mark.get("p_accept"),
        "pi_hat": extras.get("pi_hat"),
        "continuation_turns": max(0, len(steps) - job.root_turn - 1),
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def pair_metrics(pairs: list[dict]) -> dict[str, float]:
    """Per-step numbers over the forced pairs of the step (plan 4f section 2)."""
    out: dict[str, float] = {"pairs": float(len(pairs))}
    acc, n = contrast_accuracy(pairs)
    out["contrast_pairs"] = float(n)
    if acc is not None:
        out["contrast_acc"] = acc
    for source in ("pi_rm", "uniform"):
        own = [p for p in pairs if p.get("action_source") == source]
        if own:
            out[f"forced_better_frac/{source}"] = sum(
                1 for p in own if float(p["forced_outcome"]) > float(p["source_outcome"])
            ) / len(own)
    prefilled = [1.0 if p.get("prefilled") else 0.0 for p in pairs if p.get("prefilled") is not None]
    if prefilled:
        out["prefilled_frac"] = sum(prefilled) / len(prefilled)
    p_accept = _mean([float(p["p_accept"]) for p in pairs if p.get("p_accept") is not None])
    if p_accept is not None:
        out["p_accept_mean"] = p_accept
    depths = [float(p["depth"]) for p in pairs if p.get("depth") is not None]
    if depths:
        out["depth_mean"] = sum(depths) / len(depths)
        out["depth_max"] = max(depths)
    return out


class BranchingRuntime:
    """The orchestrator's branching state for a run: the step's scored records,
    the pair files, the planner's random stream and the running totals."""

    def __init__(self, config, output_dir: Path, batch_size: int, max_turns: int | None = None):
        self.config = config
        self.places = int(round(float(config.share) * int(batch_size)))
        self.max_turns = max_turns
        self.rng = random.Random(config.seed)
        self.dir = Path(output_dir) / config.output_subdir
        self._jobs: list[BranchJob | None] = []
        self._rollouts: list[dict] = []
        self._scored: list[ScoredRollout] = []
        self._roles = {ROLE_ORDINARY: 0, ROLE_PREFIX: 0, ROLE_FORCED: 0}
        self._unreadable = 0
        self._prompt_mismatch = 0
        self._seam_split = 0
        self.total_contrast_pairs = 0
        self.total_contrast_hits = 0.0

    # -- during a step -------------------------------------------------------

    def begin_step(self, rollouts: list[dict], played: dict[str, BranchJob]) -> list[BranchJob | None]:
        """Join the step's rollouts to their jobs and put each branch's prefix
        back in front, in place. Returns the job of each rollout (None: trunk)."""
        self._rollouts = list(rollouts)
        self._jobs = []
        self._scored = []
        self._roles = {ROLE_ORDINARY: 0, ROLE_PREFIX: 0, ROLE_FORCED: 0}
        self._unreadable = 0
        self._prompt_mismatch = 0
        self._seam_split = 0
        for rollout in rollouts:
            job_id = branch_job_id(rollout)
            job = played.get(job_id) if job_id is not None else None
            if job is not None and not splice_branch(rollout, job):
                self._prompt_mismatch += 1
            self._jobs.append(job)
        return list(self._jobs)

    def job_of(self, idx: int) -> BranchJob | None:
        return self._jobs[idx] if 0 <= idx < len(self._jobs) else None

    def samples_to_score(self, idx: int, samples: list[TrainingSample]) -> list[TrainingSample]:
        """The samples of record ``idx`` that go to the Advantage Server and the
        trainers. A trunk's are untouched."""
        if self.job_of(idx) is None:
            return samples
        return drop_prefix_only_samples(samples)

    def add_scored(self, idx: int, rollout: dict, samples: list[TrainingSample], diagnostics: list) -> None:
        """Record one scored rollout for planning. ``samples`` are all of the
        record's samples, as interleave_rollout gave them."""
        for sample in samples:
            dps = sample.decision_points or []
            for dp in dps:
                self._roles[dp.role] = self._roles.get(dp.role, 0) + 1
            # the forced turn closes its sample although the episode went on:
            # the continuation's prompt did not extend it
            if dps and dps[-1].role == ROLE_FORCED and sample is not samples[-1]:
                self._seam_split += 1
        view = scored_rollout(idx, rollout, samples, diagnostics, self.job_of(idx))
        if view is None:
            self._unreadable += 1
            return
        self._scored.append(view)

    # -- after the batches are sent ------------------------------------------

    def end_step(self, step: int) -> tuple[list[BranchJob], dict[str, float]]:
        """Write the step's pair records, read the step's numbers and plan the
        next step's branches."""
        metrics: dict[str, float] = {}

        # 1. finished branches: the pair each one closes
        forced = [
            pair_record(job, rollout, step)
            for job, rollout in zip(self._jobs, self._rollouts)
            if job is not None
        ]
        natural = natural_pairs(self._scored)
        for p in natural:
            p.update(schema=PAIR_SCHEMA, step_played=int(step), step_planned=int(step))
        if forced or natural:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.dir / f"step_{step}.jsonl", "w", encoding="utf-8") as f:
                for p in forced + natural:
                    f.write(json.dumps(p) + "\n")
        for k, v in pair_metrics(forced).items():
            metrics[f"branch/{k}"] = v
        acc, n = contrast_accuracy(forced)
        if n:
            self.total_contrast_pairs += n
            self.total_contrast_hits += float(acc) * n
        metrics["branch/contrast_pairs_total"] = float(self.total_contrast_pairs)
        if self.total_contrast_pairs:
            metrics["branch/contrast_acc_total"] = self.total_contrast_hits / self.total_contrast_pairs
        nat_acc, nat_n = contrast_accuracy(natural)
        metrics["branch/natural_pairs"] = float(len(natural))
        metrics["branch/natural_contrast_pairs"] = float(nat_n)
        if nat_acc is not None:
            metrics["branch/natural_contrast_acc"] = nat_acc

        # 2. process numbers, before the plan marks anything
        candidates, tried = candidates_from(self._scored, self.max_turns, default_anchor=self.config.anchor)
        for k, v in process_numbers(candidates, tried).items():
            metrics[f"branch/{k}"] = v

        # 3. next step's branches
        choices, stats = plan_branches(candidates, self.places, self.config.explore_share, self.rng)
        by_idx = dict(enumerate(self._rollouts))
        jobs: list[BranchJob] = []
        for choice in choices:
            job = make_job(choice, by_idx[choice.candidate.rollout_idx], f"s{step}-j{len(jobs)}", step)
            if job is not None:
                jobs.append(job)
        metrics.update(
            {
                "branch/planned": float(len(jobs)),
                "branch/confident": float(stats.confident),
                "branch/uniform": float(stats.uniform),
                "branch/fellthrough": float(stats.fellthrough),
                "branch/candidates": float(stats.candidates),
                "branch/candidates_with_regret": float(stats.candidates_with_regret),
                "branch/distinct_states": float(stats.distinct_states),
                "branch/dp_ordinary": float(self._roles.get(ROLE_ORDINARY, 0)),
                "branch/dp_prefix": float(self._roles.get(ROLE_PREFIX, 0)),
                "branch/dp_forced": float(self._roles.get(ROLE_FORCED, 0)),
                "branch/unreadable_records": float(self._unreadable),
                "branch/prompt_mismatch": float(self._prompt_mismatch),
                "branch/seam_split": float(self._seam_split),
            }
        )
        # the step's records are not needed any more
        self._rollouts, self._jobs, self._scored = [], [], []
        return jobs, metrics
