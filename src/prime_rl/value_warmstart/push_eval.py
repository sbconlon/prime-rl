"""Push-direction score of a value_state.pt on a gold test set (plan
bulletproof-warm-start, the "ruler").

A gold *state* is a root of a branch collect run with `all_actions` and
`replays`: a context o_t on the starting policy's own play where every admissible
action, the played one included, was forced and played out several times. An
action's win rate over its replays is the truth; an action is judged against the
PLAYED action by comparing the two win rates.

Each state is sorted into one of three kinds:

* fine     -- no labelled action has a win rate above the played one's by more
              than `fine_gap`, and enough of the admissible set is labelled;
* beaten   -- some action's win rate exceeds the played one's by `clear_gap` or
              more ("clearly better");
* unclear  -- neither; left out of the score.

For a value network the advantage rule is applied exactly as the Advantage Server
applies it (cleared regrets with a margin, anchored target, difference form), with
the policy's probabilities taken from the node file the collect wrote. Then:

* harm  -- fine states where the push as a whole lowers the win rate: the sum
           over labelled actions of push x win rate is below -harm_loss. A push
           between equally good actions adds zero, so ties are not harm (decided
           2026-12-15). Before that, harm was "the played action is pushed down";
           that number is kept beside it as `harm_pushed_down`. Both are reported
           also for their two halves: "dead" states, where no labelled action ever
           won, and "live" ones, where the played action wins and nothing beats it;
* catch -- beaten states where the played action is pushed down;
* lift  -- beaten states where the most-lifted action is clearly better.

The pass line counts on the states where the task statement is still in the
context (decided 2026-11-28). The ALFWorld window drops its oldest message first,
and that message is the one stating the task; after the first drop neither the
policy nor the value networks, which read the same context, can know the target.
Those later states are scored apart: only "stays quiet" (harm) is read there. A
state's `window_drops` is the index of the trunk sample holding its turn, because
the trunk starts a new sample at every drop (checked against the decoded prompts
of gold set v1: the task line is gone from exactly the samples after the first).

Pure functions first (records -> states -> truth -> score); the CLI loads the
networks and writes gate/push.json. `truth_only` skips the networks and reports the
kinds and the label noise, which is what the pilot needs.

Two settings read the same states under another truth. `max_replays` keeps only
the first replays of each action, which gives a gold set the label noise of a
collect with fewer replays (a data round has one per action). `rows_from` takes
the networks' numbers from earlier push JSONs and works out only the truth and
the verdicts again, so no network is run. `game_stride` scores a spread sample
of the games.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Callable, Iterable

import torch
from pydantic import Field, model_validator

from prime_rl.advantage_server.action_advantage import cleared_regrets, difference_advantage, tokenize_action
from prime_rl.advantage_trainer.ckpt import load_warm_start
from prime_rl.configs.shared import LogConfig
from prime_rl.orchestrator.value_networks import ValueNetworkBackbone, ValueNetworkConfig
from prime_rl.utils.config import BaseConfig, cli
from prime_rl.utils.logger import setup_logger
from prime_rl.value_warmstart.contrast_eval import _episode_return, _joint_dp
from prime_rl.value_warmstart.dataset_io import BranchRecord, read_branch_records
from prime_rl.value_warmstart.merge_collects import read_sources

KINDS = ("fine", "beaten", "unclear")


class PushEvalConfig(BaseConfig):
    """Score a value_state.pt on a gold test set, or read the set's truth alone."""

    dataset: Annotated[
        Path | None, Field(description="records.msgpack of an all_actions collect (or use gold_dirs).")
    ] = None
    gold_dirs: Annotated[
        list[Path],
        Field(
            description=(
                "Collect folders of ONE gold set, read together without a merged copy: each holds "
                "records.msgpack and nodes/. A state's source is its folder's name. Use instead of dataset."
            )
        ),
    ] = []
    nodes_dir: Annotated[
        Path | None,
        Field(description="The collect's nodes/ directory (policy probabilities). None = next to the dataset."),
    ] = None
    value_state: Annotated[Path | None, Field(description="value_state.pt to score. Not needed with truth_only.")] = (
        None
    )
    model: Annotated[
        ValueNetworkConfig | None,
        Field(description="Value backbone config (same base model + LoRA as training)."),
    ] = None
    truth_only: Annotated[
        bool,
        Field(description="Skip the networks: report the kinds of state and the label noise (the pilot's read-out)."),
    ] = False
    holdout_only: Annotated[bool, Field(description="Use only records flagged holdout.")] = False
    include_trunk: Annotated[
        bool,
        Field(description="Count the trunk's own outcome as one more replay of the played action."),
    ] = True
    max_replays: Annotated[
        int | None,
        Field(
            ge=1,
            description=(
                "Keep at most this many forced replays of each action, lowest replay index first "
                "(None = all): the label noise of a collect with that many replays."
            ),
        ),
    ] = None
    game_stride: Annotated[
        int, Field(ge=1, description="Score every game_stride-th game of each folder (games sorted by id).")
    ] = 1
    game_offset: Annotated[int, Field(ge=0, description="The first game taken with game_stride.")] = 0
    rows_from: Annotated[
        list[Path],
        Field(
            description=(
                "Earlier push JSONs of the same states. The networks' numbers are taken from them and "
                "only the truth and the verdicts are worked out again; no network is run. One output "
                "per file, next to `out`: <out stem>__<file stem>.json."
            )
        ),
    ] = []
    # --- the advantage rule, as the run sets it ---
    margin: Annotated[float, Field(ge=0.0, description="delta: regret at or below it counts as zero.")] = 0.10
    anchor: Annotated[float, Field(gt=0.0, description="kappa: votes held by the current policy.")] = 0.3
    eps: Annotated[float, Field(ge=0.0, description="An advantage larger than this in size is a push.")] = 0.05
    harm_loss: Annotated[
        float, Field(ge=0.0, description="Harm: the push lowers the expected win rate by more than this.")
    ] = 0.05
    # --- the truth ---
    min_replays: Annotated[int, Field(ge=1, description="Replays an action needs before its win rate counts.")] = 2
    clear_gap: Annotated[
        float,
        Field(gt=0.0, le=1.0, description="Win-rate lead over the played action that makes an action clearly better."),
    ] = 0.5
    fine_gap: Annotated[
        float,
        Field(ge=0.0, lt=1.0, description="A state is fine only if no labelled action leads the played one by more."),
    ] = 0.0
    min_coverage: Annotated[
        float,
        Field(ge=0.0, le=1.0, description="Share of the admissible set that must be labelled for a state to be fine."),
    ] = 0.8
    # --- the pass line (plan section 3) ---
    harm_max: Annotated[float, Field(ge=0.0, le=1.0)] = 0.10
    catch_min: Annotated[float, Field(ge=0.0, le=1.0)] = 0.80
    lift_min: Annotated[float, Field(ge=0.0, le=1.0)] = 0.80
    bootstrap: Annotated[int, Field(ge=0, description="Resamples of games for the 95 % intervals (0 = none).")] = 2000
    seed: Annotated[int, Field(description="Seed of the resampling.")] = 0
    out: Annotated[Path, Field(description="Output JSON path.")] = Path("gate/push.json")
    log: Annotated[LogConfig, Field(description="Logging configuration.")] = LogConfig()

    @model_validator(mode="after")
    def _one_input(self) -> "PushEvalConfig":
        if (self.dataset is None) == (not self.gold_dirs):
            raise ValueError("set exactly one of dataset and gold_dirs")
        if self.gold_dirs and self.nodes_dir is not None:
            raise ValueError("nodes_dir goes with dataset; each of gold_dirs has its own nodes/")
        if self.game_offset >= self.game_stride:
            raise ValueError("game_offset must be below game_stride")
        if self.rows_from and self.truth_only:
            raise ValueError("rows_from and truth_only do not go together")
        return self


@dataclass
class GoldState:
    """One root with the outcomes of its forced actions."""

    game_id: str
    trunk_id: str
    turn: int
    o_ids: list[int]
    admissible: list[str]
    a_taken: str
    returns: dict[str, list[float]] = field(default_factory=dict)  # action -> one return per replay
    source: str = ""  # the gold folder the state came from (gold_dirs), else ""
    # Window drops before this turn (the index of the trunk sample holding it).
    # 0 = the first message, the task statement, is still in the context.
    window_drops: int = 0


@dataclass
class Truth:
    kind: str  # "fine" | "beaten" | "unclear"
    rate_taken: float | None
    rates: dict[str, float]  # labelled actions only (>= min_replays), the played one included
    better: list[str]  # clearly better than the played action
    coverage: float  # labelled share of the admissible set


# ---------------------------------------------------------------------------
# records -> states
# ---------------------------------------------------------------------------


_REPLAY = re.compile(r"-r(\d+)$")


def replay_index(branch_id: str | None) -> int:
    """The replay number in a branch id ("...-b3-r2" -> 2). A collect with one
    replay per action writes no "-r" part: that is replay 0."""
    m = _REPLAY.search(branch_id or "")
    return int(m.group(1)) if m else 0


def gold_states(
    records: Iterable[BranchRecord],
    *,
    holdout_only: bool = False,
    include_trunk: bool = True,
    max_replays: int | None = None,
) -> list[GoldState]:
    """Group forced branches by root (trunk_id, root_turn). The context, the
    admissible set and the played action come from the trunk's own decision point
    at that turn. Deterministic order: by (game_id, trunk_id, turn).

    `max_replays` keeps at most that many forced replays of each action, lowest
    replay index first (ties by branch id). The first replays of a gold set were
    all launched alike, while its second pass was chosen by outcome, so cutting by
    index gives the returns a collect with fewer replays would have seen. The
    trunk's own outcome, when counted, comes on top."""
    trunks: dict[str, BranchRecord] = {}
    by_root: dict[tuple[str, int], list[BranchRecord]] = defaultdict(list)
    for r in records:
        if holdout_only and not r.holdout:
            continue
        if not r.root_forced:
            trunks[r.trunk_id] = r
        elif r.root_dp is not None and r.root_turn is not None:
            by_root[(r.trunk_id, int(r.root_turn))].append(r)

    states: list[GoldState] = []
    for (trunk_id, turn), branches in by_root.items():
        trunk = trunks.get(trunk_id)
        found = _joint_dp(trunk, turn) if trunk is not None else None
        if found is None:
            continue
        s, dp = found
        admissible = [str(a) for a in dp.admissible_actions]
        state = GoldState(
            game_id=trunk.game_id,
            trunk_id=trunk_id,
            turn=turn,
            o_ids=list(s.prompt_ids) + list(s.completion_ids[: dp.response_start]),
            admissible=admissible,
            a_taken=admissible[dp.executed_action_idx],
            window_drops=next(i for i, x in enumerate(trunk.samples) if x is s),
        )
        forced: dict[str, list[tuple[int, str, float]]] = {}
        for b in branches:
            fb = _joint_dp(b, b.root_dp)
            if fb is None:
                continue
            _, bdp = fb
            action = str(bdp.admissible_actions[bdp.executed_action_idx])
            forced.setdefault(action, []).append(
                (replay_index(b.branch_id), str(b.branch_id or ""), _episode_return(b))
            )
        for action, got in forced.items():
            if max_replays is not None:
                got = sorted(got)[:max_replays]
            state.returns[action] = [g for _, _, g in got]
        if include_trunk:
            state.returns.setdefault(state.a_taken, []).append(_episode_return(trunk))
        states.append(state)
    states.sort(key=lambda st: (st.game_id, st.trunk_id, st.turn))
    return states


def sample_games(states: list[GoldState], stride: int = 1, offset: int = 0) -> list[GoldState]:
    """Every `stride`-th game, starting at `offset`, of the games sorted by id."""
    if stride <= 1:
        return states
    keep = set(sorted({st.game_id for st in states})[offset::stride])
    return [st for st in states if st.game_id in keep]


# ---------------------------------------------------------------------------
# truth
# ---------------------------------------------------------------------------


def truth_of(
    state: GoldState,
    *,
    min_replays: int = 2,
    clear_gap: float = 0.5,
    fine_gap: float = 0.0,
    min_coverage: float = 0.8,
) -> Truth:
    """Sort a state by comparing every labelled action's win rate with the played
    action's. Without enough replays of the played action nothing can be said."""
    rates = {a: sum(g) / len(g) for a, g in state.returns.items() if len(g) >= min_replays and a in state.admissible}
    coverage = len(rates) / len(state.admissible) if state.admissible else 0.0
    if state.a_taken not in rates:
        return Truth("unclear", None, rates, [], coverage)
    rt = rates[state.a_taken]
    leads = {a: r - rt for a, r in rates.items() if a != state.a_taken}
    better = sorted(a for a, d in leads.items() if d >= clear_gap - 1e-12)
    if better:
        return Truth("beaten", rt, rates, better, coverage)
    if coverage >= min_coverage - 1e-12 and all(d <= fine_gap + 1e-12 for d in leads.values()):
        return Truth("fine", rt, rates, [], coverage)
    return Truth("unclear", rt, rates, [], coverage)


def fine_kind(truth: Truth) -> str | None:
    """The two halves of the fine states: "dead" when no labelled action ever won
    (nothing can be learned there, a push is noise), "live" when the played action
    wins and nothing beats it (a push down removes a good action). None otherwise."""
    if truth.kind != "fine":
        return None
    return "live" if any(r > 0.0 for r in truth.rates.values()) else "dead"


def label_noise(states: list[GoldState], *, min_replays: int = 2) -> dict:
    """How often replays of the same (state, action) disagree: the pilot's question.

    Per (state, action) with at least `min_replays` returns: `mixed` when its
    returns are not all equal. `flip_rate` estimates the chance that two replays
    of the same action end differently, pooled over those actions."""
    n_actions = mixed = pairs = pair_diff = 0
    hist: dict[str, int] = defaultdict(int)
    for st in states:
        for g in st.returns.values():
            n = len(g)
            if n < min_replays:
                continue
            n_actions += 1
            wins = sum(1 for x in g if x > 0.0)
            hist[f"{wins}/{n}"] += 1
            if 0 < wins < n:
                mixed += 1
            if n >= 2:
                pairs += n * (n - 1) // 2
                pair_diff += wins * (n - wins)
    return {
        "actions_with_replays": n_actions,
        "mixed_share": (mixed / n_actions) if n_actions else None,
        "flip_rate": (pair_diff / pairs) if pairs else None,
        "wins_of_replays": dict(sorted(hist.items())),
    }


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------


def rule_advantages(q_plus: list[float], v: float, pi_hat: list[float], *, margin: float, anchor: float) -> list[float]:
    """The difference-form advantage of every action, as the Advantage Server computes it."""
    regret = cleared_regrets(q_plus, v, margin)
    total = sum(regret)
    return [difference_advantage(regret[i], total, pi_hat[i], anchor) for i in range(len(q_plus))]


def pi_hat_from_node(node: dict, admissible: list[str]) -> list[float] | None:
    """The policy's probability of each admissible action at a node, not
    renormalised: the mean over the SAMPLED blocks (block 0 is the greedy one) of
    the block's normalized row times its admissible mass. None when the node file
    does not cover the admissible set."""
    node_adm = [str(a) for a in node.get("admissible") or []]
    blocks = node.get("blocks") or []
    sampled = blocks[1:] if len(blocks) > 1 else blocks
    if not sampled or not node_adm:
        return None
    index = {a: i for i, a in enumerate(node_adm)}
    if any(a not in index for a in admissible):
        return None
    out = [0.0] * len(admissible)
    for b in sampled:
        mass = b.get("mass")
        scale = float(mass) if mass is not None else 1.0
        row = b["row"]
        for j, a in enumerate(admissible):
            out[j] += float(row[index[a]]) * scale
    return [x / len(sampled) for x in out]


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


def _truth_row(st: GoldState, truth: Truth) -> dict:
    """The half of a row that the truth decides."""
    return {
        "game_id": st.game_id,
        "trunk_id": st.trunk_id,
        "turn": st.turn,
        "a_taken": st.a_taken,
        "n_admissible": len(st.admissible),
        "kind": truth.kind,
        "fine_kind": fine_kind(truth),
        "source": st.source,
        "window_drops": st.window_drops,
        "task_in_context": st.window_drops == 0,
        "rate_taken": truth.rate_taken,
        "rates": truth.rates,
        "better": truth.better,
        "coverage": truth.coverage,
        "replays": {a: len(g) for a, g in st.returns.items()},
    }


def push_gain(adv: list[float], admissible: list[str], rates: dict[str, float]) -> float:
    """What the push does to the win rate, to first order: the sum over labelled
    actions of push x win rate. Moving weight between equally good actions adds 0."""
    return sum(p * rates[a] for p, a in zip(adv, admissible) if a in rates)


def _verdicts(truth: Truth, pushed_down: bool, lifted: str | None, gain: float, harm_loss: float) -> dict:
    """The verdicts of one state (None where a verdict does not apply)."""
    beaten = truth.kind == "beaten"
    fine = truth.kind == "fine"
    return {
        "gain": gain,
        "harm": (gain < -harm_loss) if fine else None,
        "harm_pushed_down": pushed_down if fine else None,
        "catch": pushed_down if beaten else None,
        "lift": (lifted in truth.better) if beaten else None,
        "lift_weak": (lifted is not None and truth.rates.get(lifted, -1.0) > (truth.rate_taken or 0.0))
        if beaten
        else None,
    }


# What the networks and the rule say about a state; the truth does not enter.
NETWORK_KEYS = ("v", "q_plus", "pi_hat", "adv", "adv_taken", "pushed_down", "lifted")


def score_states(
    states: list[GoldState],
    value_fn: Callable[[list[int], list[str]], tuple[float, list[float]]],
    pi_hat_fn: Callable[[GoldState], list[float] | None],
    *,
    margin: float = 0.10,
    anchor: float = 0.3,
    eps: float = 0.05,
    harm_loss: float = 0.05,
    min_replays: int = 2,
    clear_gap: float = 0.5,
    fine_gap: float = 0.0,
    min_coverage: float = 0.8,
) -> list[dict]:
    """One row per state: its truth, the networks' values, the rule's advantages,
    and the three verdicts (None where the verdict does not apply)."""
    rows: list[dict] = []
    for st in states:
        truth = truth_of(st, min_replays=min_replays, clear_gap=clear_gap, fine_gap=fine_gap, min_coverage=min_coverage)
        row = _truth_row(st, truth)
        pi_hat = pi_hat_fn(st)
        if pi_hat is None:
            row.update(scored=False, reason="no policy probabilities for this state")
            rows.append(row)
            continue
        if getattr(value_fn, "needs_policy", False):
            v, q_plus = value_fn(st.o_ids, st.admissible, pi_hat)
        else:
            v, q_plus = value_fn(st.o_ids, st.admissible)
        adv = rule_advantages(q_plus, v, pi_hat, margin=margin, anchor=anchor)
        i_taken = st.admissible.index(st.a_taken)
        top = max(range(len(adv)), key=lambda i: adv[i])
        lifted = st.admissible[top] if adv[top] > eps else None
        pushed_down = adv[i_taken] < -eps
        row.update(
            scored=True,
            v=v,
            q_plus=q_plus,
            pi_hat=pi_hat,
            adv=adv,
            adv_taken=adv[i_taken],
            pushed_down=pushed_down,
            lifted=lifted,
            **_verdicts(truth, pushed_down, lifted, push_gain(adv, st.admissible, truth.rates), harm_loss),
        )
        rows.append(row)
    return rows


def rescore_states(
    states: list[GoldState],
    earlier_rows: list[dict],
    *,
    harm_loss: float = 0.05,
    min_replays: int = 2,
    clear_gap: float = 0.5,
    fine_gap: float = 0.0,
    min_coverage: float = 0.8,
) -> list[dict]:
    """The rows of an earlier scoring under another truth. What the networks and
    the rule said (values, advantages, which action is pushed down or lifted) is
    taken as it is; the kind of each state and the three verdicts are worked out
    again from `states`. A state the earlier scoring does not hold is left unscored."""
    earlier = {(r["game_id"], r["trunk_id"], int(r["turn"])): r for r in earlier_rows}
    rows: list[dict] = []
    for st in states:
        truth = truth_of(st, min_replays=min_replays, clear_gap=clear_gap, fine_gap=fine_gap, min_coverage=min_coverage)
        row = _truth_row(st, truth)
        old = earlier.get((st.game_id, st.trunk_id, st.turn))
        if old is None:
            row.update(scored=False, reason="not in the earlier scoring")
        elif not old.get("scored"):
            row.update(scored=False, reason=old.get("reason", "not scored earlier"))
        elif old.get("a_taken") != st.a_taken or old.get("n_admissible") != len(st.admissible):
            row.update(scored=False, reason="the earlier scoring saw another state here")
        else:
            row.update(
                scored=True,
                **{k: old[k] for k in NETWORK_KEYS},
                **_verdicts(
                    truth, bool(old["pushed_down"]), old["lifted"],
                    push_gain(old["adv"], st.admissible, truth.rates), harm_loss,
                ),
            )
        rows.append(row)
    return rows


def rows_by_source(rows: list[dict], source_of: dict[str, str]) -> dict[str, list[dict]]:
    """The scored rows split by the source of their game (a merged gold set's
    sources.json). {} when the set has no sources; a game outside the map is "other"."""
    own = any(r.get("source") for r in rows)
    if not source_of and not own:
        return {}
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        out[r.get("source") or source_of.get(r["game_id"], "other")].append(r)
    return dict(out)


def breakdowns(rows: list[dict]) -> dict:
    """Plain rates (no intervals) for reading where the score comes from: harm on
    live and on dead fine states, and the three numbers turn by turn."""

    def cell(part: list[dict], key: str) -> dict:
        rate, n = _rate(part, key)
        return {"rate": rate, "n": n}

    scored = [r for r in rows if r.get("scored")]
    out: dict = {
        "harm_live": cell([r for r in scored if r.get("fine_kind") == "live"], "harm"),
        "harm_dead": cell([r for r in scored if r.get("fine_kind") == "dead"], "harm"),
        "by_turn": {},
    }
    for t in sorted({int(r["turn"]) for r in rows}):
        part = [r for r in rows if int(r["turn"]) == t]
        sc = [r for r in part if r.get("scored")]
        out["by_turn"][str(t)] = {
            "states": len(part),
            "kinds": {k: sum(1 for r in part if r["kind"] == k) for k in KINDS},
            "live": sum(1 for r in part if r.get("fine_kind") == "live"),
            "dead": sum(1 for r in part if r.get("fine_kind") == "dead"),
            "harm": cell(sc, "harm"),
            "catch": cell(sc, "catch"),
            "lift": cell(sc, "lift"),
        }
    return out


def _rate(rows: list[dict], key: str) -> tuple[float | None, int]:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return ((sum(1 for x in vals if x) / len(vals)) if vals else None), len(vals)


def mean_gain(rows: list[dict]) -> float | None:
    """Gain per state over the scored rows of every kind (fine, beaten, unclear)."""
    gains = [r["gain"] for r in rows if r.get("scored") and r.get("gain") is not None]
    return (sum(gains) / len(gains)) if gains else None


def summarize(
    rows: list[dict],
    *,
    harm_max: float = 0.10,
    catch_min: float = 0.80,
    lift_min: float = 0.80,
    bootstrap: int = 2000,
    seed: int = 0,
) -> dict:
    """The three numbers with their counts, a 95 % interval from resampling games,
    and the verdict against the pass line (the interval has to clear it)."""
    scored = [r for r in rows if r.get("scored")]
    out: dict = {
        "states": len(rows),
        "scored": len(scored),
        "kinds": {k: sum(1 for r in rows if r["kind"] == k) for k in KINDS},
        "games": len({r["game_id"] for r in rows}),
    }
    by_game: dict[str, list[dict]] = defaultdict(list)
    for r in scored:
        by_game[r["game_id"]].append(r)
    games = sorted(by_game)
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {"harm": [], "catch": [], "lift": [], "gain": []}
    for _ in range(bootstrap if len(games) > 1 else 0):
        sample = [r for g in (rng.choice(games) for _ in games) for r in by_game[g]]
        for key in ("harm", "catch", "lift"):
            rate, _ = _rate(sample, key)
            if rate is not None:
                draws[key].append(rate)
        mean = mean_gain(sample)
        if mean is not None:
            draws["gain"].append(mean)

    def interval(key: str) -> list[float] | None:
        xs = sorted(draws[key])
        if len(xs) < 40:
            return None
        return [xs[int(0.025 * (len(xs) - 1))], xs[int(round(0.975 * (len(xs) - 1)))]]

    lines = {"harm": ("max", harm_max), "catch": ("min", catch_min), "lift": ("min", lift_min)}
    verdicts = {}
    for key, (side, line) in lines.items():
        rate, n = _rate(scored, key)
        ci = interval(key)
        if rate is None:
            verdict = "NOT AVAILABLE"
        elif ci is None:
            verdict = "NO INTERVAL"
        elif side == "max":
            verdict = "PASS" if ci[1] <= line else "FAIL"
        else:
            verdict = "PASS" if ci[0] >= line else "FAIL"
        out[key] = {"rate": rate, "n": n, "interval95": ci, "line": line, "side": side, "verdict": verdict}
        verdicts[key] = verdict
    lift_weak, _ = _rate(scored, "lift_weak")
    out["lift_weak"] = lift_weak
    out["harm_pushed_down"], _ = _rate(scored, "harm_pushed_down")
    # the number designs are ranked by; harm, catch and lift stay the pass line
    out["gain_per_state"] = mean_gain(scored)
    out["gain_interval95"] = interval("gain")
    helpful = sum(1 for r in scored if r.get("catch"))
    harmful = sum(1 for r in scored if r.get("harm"))
    out["helpful_pushes"] = helpful
    out["harmful_pushes"] = harmful
    out["helpful_to_harmful"] = (helpful / harmful) if harmful else None
    out["passed"] = all(v == "PASS" for v in verdicts.values())
    return out


def rows_by_task(rows: list[dict]) -> dict[str, list[dict]]:
    """The rows split by whether the task statement is still in the context. A row
    without the flag (written before the split existed) counts as in the context."""
    out: dict[str, list[dict]] = {"in_context": [], "gone": []}
    for r in rows:
        out["in_context" if r.get("task_in_context", True) else "gone"].append(r)
    return out


def line_verdict(in_context: dict, gone: dict) -> dict:
    """The pass line on two summaries (see the module docstring): the three numbers
    count where the task is still in the context; where it is gone only harm is
    read, as the separate "stays quiet" check against the same harm line."""
    quiet = gone["harm"]
    return {
        "basis": "task_in_context",
        "harm": in_context["harm"],
        "catch": in_context["catch"],
        "lift": in_context["lift"],
        "passed": in_context["passed"],
        "quiet": quiet,
        "quiet_passed": None if quiet["rate"] is None else quiet["verdict"] == "PASS",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_value_fn(
    backbone: ValueNetworkBackbone, tokenizer, device
) -> Callable[[list[int], list[str]], tuple[float, list[float]]]:
    """(V(o), [Q+(o, a) for a in admissible]), eval mode, no grad. On a GPU the
    actions continue off one shared prefill of o, as in the Advantage Server."""
    backbone.eval()

    @torch.no_grad()
    def value_fn(
        o_ids: list[int], admissible: list[str], pi_hat: list[float] | None = None
    ) -> tuple[float, list[float]]:
        o = torch.tensor([list(o_ids)], dtype=torch.long, device=device)
        v = float(backbone.forward_v(o)[0].float().item())
        if device.type == "cuda":
            acts = [torch.tensor(tokenize_action(tokenizer, a), dtype=torch.long, device=device) for a in admissible]
            q = [float(x) for x in backbone.forward_q_plus_action_shared_o(o, acts).float()]
        else:
            q = []
            for a in admissible:
                a_ids = torch.tensor([tokenize_action(tokenizer, a)], dtype=torch.long, device=device)
                q.append(float(backbone.forward_q_plus_action(o, a_ids)[0].float().item()))
        if backbone.centred:
            # q holds raw action scores: Q+ = V + the score minus its mean under the policy
            mean = sum(p * x for p, x in zip(pi_hat, q)) / sum(pi_hat)
            q = [v + x - mean for x in q]
        return v, q

    value_fn.needs_policy = backbone.centred
    return value_fn


def node_pi_hat_fn(nodes_dir: Path | dict[str, Path]) -> Callable[[GoldState], list[float] | None]:
    """Policy probabilities from the collect's node files: nodes/<game>/<trunk>/t<turn>.json.
    With several gold folders, a dict {source: its nodes folder}."""

    def fn(state: GoldState) -> list[float] | None:
        base = nodes_dir.get(state.source) if isinstance(nodes_dir, dict) else nodes_dir
        if base is None:
            return None
        path = Path(base) / state.game_id / state.trunk_id / f"t{state.turn}.json"
        try:
            node = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return pi_hat_from_node(node, state.admissible)

    return fn


def load_gold(config: PushEvalConfig) -> tuple[list[GoldState], Path | dict[str, Path]]:
    """The gold states and where their node files are. With gold_dirs every state
    carries its folder's name as source; a game found in two folders is an error."""
    kw = dict(holdout_only=config.holdout_only, include_trunk=config.include_trunk, max_replays=config.max_replays)
    if not config.gold_dirs:
        states = sample_games(
            gold_states(read_branch_records(config.dataset), **kw), config.game_stride, config.game_offset
        )
        nodes = config.nodes_dir if config.nodes_dir is not None else Path(config.dataset).parent / "nodes"
        return states, nodes
    names = [Path(d).name for d in config.gold_dirs]
    if len(set(names)) != len(names):
        raise ValueError(f"gold_dirs must have different folder names: {names}")
    states: list[GoldState] = []
    nodes_by_source: dict[str, Path] = {}
    owner: dict[str, str] = {}
    for d, name in zip(config.gold_dirs, names):
        part = sample_games(
            gold_states(read_branch_records(Path(d) / "records.msgpack"), **kw),
            config.game_stride,
            config.game_offset,
        )
        for st in part:
            if owner.setdefault(st.game_id, name) != name:
                raise ValueError(f"game {st.game_id} is in both {owner[st.game_id]!r} and {name!r}")
            st.source = name
        states += part
        nodes_by_source[name] = Path(d) / "nodes"
    return states, nodes_by_source


def scored_parts(rows: list[dict], config: PushEvalConfig) -> dict:
    """Everything the payload says about scored rows: the summaries, the split by
    task statement with the verdict, the breakdowns and the split by folder."""
    line_kw = dict(
        harm_max=config.harm_max,
        catch_min=config.catch_min,
        lift_min=config.lift_min,
        bootstrap=config.bootstrap,
        seed=config.seed,
    )
    out: dict = {"summary": summarize(rows, **line_kw), "states": rows, "breakdowns": breakdowns(rows)}
    split = rows_by_task(rows)
    out["by_task"] = {name: summarize(part, **line_kw) for name, part in split.items()}
    out["breakdowns_in_context"] = breakdowns(split["in_context"])
    out["verdict"] = line_verdict(out["by_task"]["in_context"], out["by_task"]["gone"])
    merged_sources = {} if config.gold_dirs else read_sources(Path(config.dataset).parent)
    by_source = rows_by_source(rows, merged_sources)
    if by_source:
        out["by_source"] = {name: summarize(part, **line_kw) for name, part in by_source.items()}
        out["by_source_in_context"] = {
            name: summarize([r for r in part if r.get("task_in_context", True)], **line_kw)
            for name, part in by_source.items()
        }
    return out


def _score_line(payload: dict, dest: Path) -> str:
    s = payload["by_task"]["in_context"]
    quiet = payload["verdict"]["quiet"]

    def show(key: str) -> str:
        d = s[key]
        if d["rate"] is None:
            return f"{key} n/a"
        ci = d["interval95"]
        band = f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
        return f"{key} {d['rate']:.3f}{band} (n={d['n']}, {d['verdict']})"

    quiet_txt = "n/a" if quiet["rate"] is None else f"{quiet['rate']:.3f} (n={quiet['n']}, {quiet['verdict']})"
    return (
        f"push score, task in context: {show('harm')} | {show('catch')} | {show('lift')} | kinds {s['kinds']} | "
        f"passed={s['passed']} | task gone, harm {quiet_txt} | all states: "
        + ", ".join(
            f"{k} n/a" if payload["summary"][k]["rate"] is None else f"{k} {payload['summary'][k]['rate']:.3f}"
            for k in ("harm", "catch", "lift")
        )
        + f" -> {dest}"
    )


def push_eval(config: PushEvalConfig) -> dict:
    logger = setup_logger(config.log.level)
    states, nodes_dir = load_gold(config)
    where = [str(d) for d in config.gold_dirs] or str(config.dataset)
    if not states:
        raise ValueError(f"No gold states in {where} (holdout_only={config.holdout_only}).")
    truth_kw = dict(
        min_replays=config.min_replays,
        clear_gap=config.clear_gap,
        fine_gap=config.fine_gap,
        min_coverage=config.min_coverage,
    )
    payload: dict = {
        "schema": 2,
        "dataset": where,
        "settings": {
            "margin": config.margin,
            "anchor": config.anchor,
            "eps": config.eps,
            "harm_loss": config.harm_loss,
            "include_trunk": config.include_trunk,
            "max_replays": config.max_replays,
            "game_stride": config.game_stride,
            "game_offset": config.game_offset,
            **truth_kw,
        },
        "label_noise": label_noise(states, min_replays=config.min_replays),
    }
    if config.truth_only:
        truths = [truth_of(st, **truth_kw) for st in states]
        kinds = [t.kind for t in truths]
        fine_kinds = [fine_kind(t) for t in truths]
        payload["truth"] = {
            "states": len(states),
            "games": len({st.game_id for st in states}),
            "kinds": {k: kinds.count(k) for k in KINDS},
            "fine_live": fine_kinds.count("live"),
            "fine_dead": fine_kinds.count("dead"),
            "actions_per_state": sum(len(st.admissible) for st in states) / len(states),
            "labelled_per_state": sum(len(st.returns) for st in states) / len(states),
            "by_task": {
                name: {
                    "states": sum(1 for st in states if (st.window_drops == 0) == flag),
                    "kinds": {
                        k: sum(1 for st, kind in zip(states, kinds) if (st.window_drops == 0) == flag and kind == k)
                        for k in KINDS
                    },
                    "fine_live": sum(
                        1 for st, fk in zip(states, fine_kinds) if (st.window_drops == 0) == flag and fk == "live"
                    ),
                    "fine_dead": sum(
                        1 for st, fk in zip(states, fine_kinds) if (st.window_drops == 0) == flag and fk == "dead"
                    ),
                }
                for name, flag in (("in_context", True), ("gone", False))
            },
        }
        logger.success(f"truth only: {payload['truth']} | label noise: {payload['label_noise']}")
    elif config.rows_from:
        # The same scoring under another truth: no network is run.
        written: list[str] = []
        for src in config.rows_from:
            earlier = json.loads(Path(src).read_text(encoding="utf-8"))
            rows = rescore_states(states, earlier.get("states") or [], harm_loss=config.harm_loss, **truth_kw)
            part = {
                **payload,
                "rows_from": str(src),
                "value_state": earlier.get("value_state"),
                **scored_parts(rows, config),
            }
            dest = Path(config.out).parent / f"{Path(config.out).stem}__{Path(src).stem}.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "w") as f:
                json.dump(part, f, indent=2)
            logger.success(_score_line(part, dest))
            written.append(str(dest))
        payload["rescored"] = written
    else:
        if config.value_state is None or config.model is None:
            raise ValueError("value_state and [model] are required unless truth_only = true")
        from transformers import AutoModel, AutoTokenizer

        if torch.cuda.is_available():
            device, dtype = torch.device("cuda"), torch.bfloat16
        else:
            device, dtype = torch.device("cpu"), torch.float32
        logger.info(f"Loading value backbone from {config.model.base_model_name} ({device}, {dtype})")
        base = AutoModel.from_pretrained(config.model.base_model_name, dtype=dtype)
        backbone = ValueNetworkBackbone(
            base, lora_config=config.model.lora, polyak_tau=config.model.polyak_tau, centred=config.model.centred
        ).to(device=device, dtype=dtype)
        load_warm_start(backbone, config.value_state)
        tokenizer = AutoTokenizer.from_pretrained(config.model.base_model_name)
        logger.info(f"Scoring {len(states)} gold states (policy probabilities from {nodes_dir})")
        rows = score_states(
            states,
            build_value_fn(backbone, tokenizer, device),
            node_pi_hat_fn(nodes_dir),
            margin=config.margin,
            anchor=config.anchor,
            eps=config.eps,
            harm_loss=config.harm_loss,
            **truth_kw,
        )
        payload["value_state"] = str(config.value_state)
        payload.update(scored_parts(rows, config))
        logger.success(_score_line(payload, Path(config.out)))
    Path(config.out).parent.mkdir(parents=True, exist_ok=True)
    with open(config.out, "w") as f:
        json.dump(payload, f, indent=2)
    return payload


def main() -> None:
    """Entry point: `python -m prime_rl.value_warmstart.push_eval @ push.toml`."""
    push_eval(cli(PushEvalConfig))


if __name__ == "__main__":
    main()
