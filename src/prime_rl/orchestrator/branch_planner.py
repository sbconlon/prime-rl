"""Online branching: which states get a branch, and which action is forced there
(plan/arm-redesign Phase 4b, D-13). Pure functions, no I/O.

After a step's rollouts are scored the orchestrator knows, for every state they
visited, the admissible actions, the one that was played, Q+ of each, V, and how
much stored regret clears the margin (S). The planner turns that into the next
step's branches with one mix:

- *confident* (three in four by default): a state drawn in proportion to the
  strength of the push it is about to get, on what can still be tested there,
  ``S_untried / (S + anchor)``; the forced action is drawn from pi_RM over the
  untried actions. If Q+ is right the branch gives the policy its "more of
  that" example; if Q+ is wrong, the real outcome corrects it where the error
  does damage.
- *uniform* (one in four): a state drawn uniformly, an untried admissible action
  drawn uniformly. The only check on a wrong zero.

State identity: the games are deterministic given the game file, so a state is
the game plus the actions executed so far. The oracle is never consulted.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from prime_rl.transport.types import ROLE_FORCED, ROLE_ORDINARY, ROLE_PREFIX

StateKey = tuple


@dataclass
class ScoredTurn:
    """One trajectory step of a scored rollout record. ``q_plus`` / ``v`` /
    ``regret`` are None for a prefix turn (it was scored with its own rollout)."""

    step_idx: int
    role: int
    admissible: list[str]
    executed: str
    q_plus: list[float] | None = None
    v: float | None = None
    regret: list[float] | None = None
    anchor: float | None = None


@dataclass
class ScoredRollout:
    """A rollout record of the step, as the planner reads it. ``turns`` holds
    every trajectory step in order, so ``turns[i].step_idx == i`` is also the
    number of actions executed before that state."""

    idx: int
    game: str
    reward: float
    turns: list[ScoredTurn]
    # 0 for a trunk; a branch is one deeper than its source.
    depth: int = 0
    # A branch record: the action its source took at the root (it has an
    # outcome too, from the source's own episode).
    root_source_action: str | None = None


@dataclass
class Candidate:
    """A state a branch could start from."""

    state_key: StateKey
    game: str
    rollout_idx: int
    step_idx: int
    admissible: list[str]
    executed: str
    q_plus: list[float]
    v: float
    regret: list[float]
    anchor: float
    depth: int
    outcome: float
    # shared by every reader of this state: the actions with an outcome or a
    # planned branch
    tried: set[str] = field(default_factory=set)

    @property
    def s_total(self) -> float:
        return float(sum(self.regret))

    def untried(self) -> list[str]:
        seen: set[str] = set()
        out = []
        for a in self.admissible:
            if a not in self.tried and a not in seen:
                seen.add(a)
                out.append(a)
        return out

    def untried_with_regret(self) -> tuple[list[str], list[float]]:
        acts, weights = [], []
        seen: set[str] = set()
        for a, r in zip(self.admissible, self.regret):
            if r > 0.0 and a not in self.tried and a not in seen:
                seen.add(a)
                acts.append(a)
                weights.append(float(r))
        return acts, weights

    def s_untried(self) -> float:
        return float(sum(self.untried_with_regret()[1]))

    def pi_rm_weight(self, action: str) -> float:
        s = self.s_total
        if s <= 0.0 or action not in self.admissible:
            return 0.0
        return float(self.regret[self.admissible.index(action)]) / s

    def mark_tried(self, action: str) -> None:
        self.tried.add(action)


@dataclass
class Choice:
    """One planned branch, with how it was chosen."""

    candidate: Candidate
    action: str
    state_source: str  # "confident" | "uniform"
    action_source: str  # "pi_rm" | "uniform"
    pi_rm_weight: float
    # a confident draw that found no state with untried cleared regret
    fell_through: bool = False


@dataclass
class PlanStats:
    candidates: int = 0
    candidates_with_regret: int = 0
    confident: int = 0
    uniform: int = 0
    fellthrough: int = 0
    distinct_states: int = 0


def state_keys(rollout: ScoredRollout) -> list[StateKey]:
    """The state in front of each turn: the game and the actions before it."""
    keys = []
    done: list[str] = []
    for turn in rollout.turns:
        keys.append((rollout.game, tuple(done)))
        done.append(turn.executed)
    return keys


def candidates_from(
    rollouts: list[ScoredRollout],
    max_turns: int | None = None,
    default_anchor: float = 0.3,
) -> tuple[list[Candidate], dict[StateKey, set[str]]]:
    """Candidates and the table of tried actions for a step's scored rollouts.

    Every executed action counts as tried at its state, whichever rollout and
    whichever role it has; at the root of a branch record the source's own
    action counts too. A turn is a candidate when it was scored in this step
    (not a prefix turn) and at least one turn of budget follows it, so the
    forced action can still be executed. One candidate per state: two rollouts
    of one game share their states for as long as their actions coincide.
    """
    tried: dict[StateKey, set[str]] = {}
    for rollout in rollouts:
        for key, turn in zip(state_keys(rollout), rollout.turns):
            tried.setdefault(key, set()).add(turn.executed)
            if turn.role == ROLE_FORCED and rollout.root_source_action is not None:
                tried[key].add(rollout.root_source_action)

    out: list[Candidate] = []
    seen: set[StateKey] = set()
    for rollout in rollouts:
        for key, turn in zip(state_keys(rollout), rollout.turns):
            if turn.role == ROLE_PREFIX or turn.q_plus is None or turn.v is None:
                continue
            if max_turns is not None and max_turns > 0 and turn.step_idx + 1 >= max_turns:
                continue  # no turn can follow: the forced action would never be executed
            if key in seen:
                continue
            seen.add(key)
            if turn.regret is not None:
                regret = [float(r) for r in turn.regret]
            else:
                # the original rule reports no cleared regrets: no margin
                regret = [max(0.0, float(q) - float(turn.v)) for q in turn.q_plus]
            out.append(
                Candidate(
                    state_key=key,
                    game=rollout.game,
                    rollout_idx=rollout.idx,
                    step_idx=turn.step_idx,
                    admissible=list(turn.admissible),
                    executed=turn.executed,
                    q_plus=[float(q) for q in turn.q_plus],
                    v=float(turn.v),
                    regret=regret,
                    anchor=float(turn.anchor) if turn.anchor is not None else float(default_anchor),
                    depth=int(rollout.depth),
                    outcome=float(rollout.reward),
                    tried=tried[key],
                )
            )
    return out, tried


def plan_branches(
    candidates: list[Candidate],
    n: int,
    explore_share: float,
    rng: random.Random,
) -> tuple[list[Choice], PlanStats]:
    """Up to ``n`` branches from the candidates (D-13). Marks each chosen action
    as tried, so a state drawn twice gets two different actions."""
    stats = PlanStats(
        candidates=len(candidates),
        candidates_with_regret=sum(1 for c in candidates if c.s_total > 0.0),
    )
    out: list[Choice] = []
    for _ in range(max(0, int(n))):
        explore = rng.random() < explore_share
        confident = [c for c in candidates if c.s_untried() > 0.0] if not explore else []
        if confident:
            weights = [c.s_untried() / (c.s_total + c.anchor) for c in confident]
            cand = rng.choices(confident, weights=weights)[0]
            acts, regrets = cand.untried_with_regret()
            action = rng.choices(acts, weights=regrets)[0]
            choice = Choice(cand, action, "confident", "pi_rm", cand.pi_rm_weight(action))
            stats.confident += 1
        else:
            open_ = [c for c in candidates if c.untried()]
            if not open_:
                break
            cand = rng.choice(open_)
            action = rng.choice(cand.untried())
            choice = Choice(cand, action, "uniform", "uniform", cand.pi_rm_weight(action), fell_through=not explore)
            stats.uniform += 1
            stats.fellthrough += int(not explore)
        cand.mark_tried(action)
        out.append(choice)
    stats.distinct_states = len({c.candidate.state_key for c in out})
    return out, stats


# ---------------------------------------------------------------------------
# Process numbers and natural pairs (plan/arm-redesign Phase 4f)
# ---------------------------------------------------------------------------


def process_numbers(candidates: list[Candidate], tried: dict[StateKey, set[str]]) -> dict[str, float]:
    """Property 3's process numbers, read before any branch is planned.

    ``two_action_state_frac``: share of the states scored in this step with at
    least two actions tried ("Q+ regularly sees more than one action from the
    same state"). ``pi_rm_weight_with_outcome``: over the states with cleared
    regret, the share of pi_RM's weight on actions that have a real outcome.
    """
    out: dict[str, float] = {}
    if candidates:
        out["two_action_state_frac"] = sum(1 for c in candidates if len(tried.get(c.state_key, ())) >= 2) / len(candidates)
    with_regret = [c for c in candidates if c.s_total > 0.0]
    if with_regret:
        shares = []
        for c in with_regret:
            done = tried.get(c.state_key, set())
            shares.append(sum(r for a, r in zip(c.admissible, c.regret) if a in done) / c.s_total)
        out["pi_rm_weight_with_outcome"] = sum(shares) / len(shares)
    return out


def natural_pairs(rollouts: list[ScoredRollout]) -> list[dict]:
    """Pairs the policy made by itself: two rollouts of one game that share a
    state and took different actions there. Two rollouts part exactly once, so
    each pair of rollouts gives at most one pair, at the state where they part.
    Only turns the policy chose itself on both sides count (no forced turn, no
    prefix), and the Q+ values are the first rollout's, scored before either
    outcome was trained on."""
    by_game: dict[str, list[ScoredRollout]] = {}
    for r in rollouts:
        by_game.setdefault(r.game, []).append(r)
    pairs: list[dict] = []
    for game, group in by_game.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                for ta, tb in zip(a.turns, b.turns):
                    if ta.executed == tb.executed:
                        continue
                    ok = (
                        ta.role == ROLE_ORDINARY
                        and tb.role == ROLE_ORDINARY
                        and ta.q_plus is not None
                        and ta.v is not None
                        and tb.executed in ta.admissible
                    )
                    if ok:
                        pairs.append(
                            {
                                "game": game,
                                "turn": ta.step_idx,
                                "actions_prefix": [t.executed for t in a.turns[: ta.step_idx]],
                                "source_action": ta.executed,
                                "forced_action": tb.executed,
                                "q_source": float(ta.q_plus[ta.admissible.index(ta.executed)]),
                                "q_forced": float(ta.q_plus[ta.admissible.index(tb.executed)]),
                                "v": float(ta.v),
                                "source_outcome": float(a.reward),
                                "forced_outcome": float(b.reward),
                                "action_source": "trunk",
                                "state_source": "trunk",
                            }
                        )
                    break  # they have parted; later turns are different states
    return pairs


def contrast_accuracy(pairs: list[dict]) -> tuple[float | None, int]:
    """Online contrast accuracy (the third metric): over pairs whose outcomes
    differ, the share where the saved Q+ ranks the better outcome higher. A tie
    in Q+ counts as wrong. Returns (accuracy or None, number of contrast pairs)."""
    hits = 0
    n = 0
    for p in pairs:
        ds = float(p["forced_outcome"]) - float(p["source_outcome"])
        if ds == 0.0:
            continue
        n += 1
        dq = float(p["q_forced"]) - float(p["q_source"])
        hits += int(dq * ds > 0.0)
    return (hits / n if n else None), n
