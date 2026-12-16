"""Warm-start dataset (Phase 3): reads the Phase-2 records and applies
build_warmstart_samples to produce a flat list of AdvantageTrainingSamples
(targets = MC returns) for the offline value regression."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from prime_rl.transport.types import AdvantageTrainingSample
from prime_rl.value_warmstart.dataset_io import read_branch_records, read_records
from prime_rl.value_warmstart.targets import build_warmstart_samples


class WarmStartDataset:
    """In-memory list of warm-start AdvantageTrainingSamples.

    Each WarmStartRecord is expanded via build_warmstart_samples (is_terminal =
    not is_truncated) and flattened. If the dataset does not fit in memory, swap
    this for a streaming variant with the same __len__ / __getitem__ contract.
    """

    def __init__(self, path: Path, *, gamma: float = 1.0, n_step: int | None = None):
        self._samples: list[AdvantageTrainingSample] = []
        for record in read_records(path):
            self._samples.extend(
                build_warmstart_samples(
                    record.samples,
                    episodic_reward=record.reward,
                    is_terminal=not record.is_truncated,
                    gamma=gamma,
                    n_step=n_step,
                )
            )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> AdvantageTrainingSample:
        return self._samples[idx]


class BranchedDataset:
    """In-memory list of AdvantageTrainingSamples from a branched (Job-B) dataset.

    Each BranchRecord is expanded via build_warmstart_samples with the record's
    label_from_dp / root_dp (plan branched-dataset D-10): a branch's pre-root
    prefix gets no targets, the forced root labels Q+ only (v_weight = 0). A
    legacy WarmStartRecord file loads too (trunk-like records, read_branch_records).

    Held-out games (record.holdout, or game_id in `holdout_ids`) are excluded
    unless include_holdout; their ids are kept in `holdout_game_ids` for
    holdout.json. Samples whose target list comes out empty (all decision points
    precede the root) are dropped: the legs would forward them for nothing, and no
    other sample depends on them (each row is forwarded independently).

    `provenance[i]` is "trunk" or "branch" for sample i (per-provenance loss
    logging in warmstart-train); `n_root_targets` counts forced roots kept.

    Several record files (plan bulletproof-warm-start, the data rounds): `extra`
    lists further files as (path, forced_step_only), read after `path`. With
    forced_step_only a forced episode gives one target, the forced step, and the
    turns after it none; trunks keep every turn. `sources` has one row per file
    with what it contributed.

    `with_policy`: also look up the policy's probabilities of all available actions
    (the collect's nodes/ folder next to each file). `policies[i]` maps the context
    length of a target of sample i to (available actions, probabilities adding up to
    1). Forced steps and ordinary play have them; the turns after a forced step do
    not, because the collect never measured the policy there.
    """

    def __init__(
        self,
        path: Path,
        *,
        gamma: float = 1.0,
        n_step: int | None = None,
        holdout_ids: set[str] | None = None,
        include_holdout: bool = False,
        min_p_accept: float | None = None,
        forced_step_only: bool = False,
        extra: list[tuple[Path, bool]] | tuple = (),
        only_games: set[str] | None = None,
        with_policy: bool = False,
    ):
        holdout_ids = set(holdout_ids or ())
        self._only_games = None if only_games is None else set(only_games)
        self.game_ids: set[str] = set()
        self.policies: list[dict[int, Policy]] | None = [] if with_policy else None
        self.n_roots_without_policy = 0
        self._samples: list[AdvantageTrainingSample] = []
        self.provenance: list[str] = []
        self.source_of: list[int] = []  # which file each sample came from (row of `sources`)
        self.holdout_game_ids: set[str] = set()
        self.n_records = 0
        self.n_holdout_records = 0
        self.n_root_targets = 0
        self.n_dropped_empty = 0
        # branch records dropped by min_p_accept (weakly accepted forced roots, D-17)
        self.n_dropped_low_p = 0
        self.sources: list[dict] = []
        for src_path, root_only in [(path, forced_step_only), *extra]:
            before = (self.n_records, len(self._samples), self.n_root_targets)
            self._read(
                Path(src_path),
                root_only=bool(root_only),
                gamma=gamma,
                n_step=n_step,
                holdout_ids=holdout_ids,
                include_holdout=include_holdout,
                min_p_accept=min_p_accept,
            )
            self.sources.append(
                {
                    "path": str(src_path),
                    "forced_step_only": bool(root_only),
                    "records": self.n_records - before[0],
                    "samples": len(self._samples) - before[1],
                    "root_targets": self.n_root_targets - before[2],
                }
            )

    def _read(
        self,
        path: Path,
        *,
        root_only: bool,
        gamma: float,
        n_step: int | None,
        holdout_ids: set[str],
        include_holdout: bool,
        min_p_accept: float | None,
    ) -> None:
        lookup = None if self.policies is None else _PolicyLookup(path.parent / "nodes")
        for record in read_branch_records(path):
            if self._only_games is not None and record.game_id not in self._only_games:
                continue
            self.n_records += 1
            is_holdout = bool(record.holdout) or record.game_id in holdout_ids
            if is_holdout:
                self.n_holdout_records += 1
                self.holdout_game_ids.add(record.game_id)
                if not include_holdout:
                    continue
            if (
                min_p_accept is not None
                and record.root_forced
                and record.p_accept is not None
                and record.p_accept < min_p_accept
            ):
                self.n_dropped_low_p += 1
                continue
            samples = build_warmstart_samples(
                record.samples,
                episodic_reward=record.reward,
                is_terminal=not record.is_truncated,
                gamma=gamma,
                n_step=n_step,
                label_from_dp=record.label_from_dp,
                root_dp=record.root_dp,
                root_only=root_only,
            )
            self.game_ids.add(record.game_id)
            prov = "branch" if record.root_forced else "trunk"
            if record.root_forced and record.root_dp is not None:
                self.n_root_targets += 1
            found = [{} for _ in samples] if lookup is None else lookup.of_record(record, samples)
            if lookup is not None and record.root_forced and not any(found):
                self.n_roots_without_policy += 1
            for s, policy in zip(samples, found):
                if not s.decision_point_targets:
                    self.n_dropped_empty += 1
                    continue
                self._samples.append(s)
                if self.policies is not None:
                    self.policies.append(policy)
                self.provenance.append(prov)
                self.source_of.append(len(self.sources))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> AdvantageTrainingSample:
        return self._samples[idx]


# the available actions of a state and the policy's probabilities of them (sum 1)
Policy = tuple[list[str], list[float]]


class _PolicyLookup:
    """Policy probabilities from a collect's node files: nodes/<game>/<trunk>/t<turn>.json."""

    def __init__(self, nodes_dir: Path):
        if not nodes_dir.is_dir():
            raise ValueError(f"the policy's probabilities are needed, but there is no {nodes_dir}")
        self._dir = nodes_dir
        self._cache: dict[tuple[str, str, int], Policy | None] = {}

    def at(self, game_id: str, trunk_id: str, turn: int) -> Policy | None:
        key = (game_id, trunk_id, turn)
        if key not in self._cache:
            # the same estimate as the scorer's
            from prime_rl.value_warmstart.push_eval import pi_hat_from_node

            policy = None
            path = self._dir / game_id / trunk_id / f"t{turn}.json"
            if path.is_file():
                node = json.loads(path.read_text(encoding="utf-8"))
                actions = [str(a) for a in node["admissible"]]
                pi = pi_hat_from_node(node, actions)
                if pi is not None and sum(pi) > 0:
                    policy = (actions, [p / sum(pi) for p in pi])
            self._cache[key] = policy
        return self._cache[key]

    def of_record(self, record, samples: list[AdvantageTrainingSample]) -> list[dict[int, Policy]]:
        """Per output sample of the record: context length -> policy, for its targets."""
        out: list[dict[int, Policy]] = []
        turn = 0
        for before, after in zip(record.samples, samples):
            wanted = {t.response_start: t.executed_action for t in after.decision_point_targets}
            found: dict[int, Policy] = {}
            for dp in before.decision_points:
                # a forced episode leaves the trunk at its root: later turns have no node
                if dp.response_start in wanted and (not record.root_forced or turn == record.root_dp):
                    policy = self.at(record.game_id, record.trunk_id, turn)
                    if policy is not None and wanted[dp.response_start] in policy[0]:
                        found[len(after.prompt_ids) + dp.response_start] = policy
                turn += 1
            out.append(found)
        return out


@dataclass
class Reading:
    """Token ids that are read once, and every target that continues from them.

    target = (context length, action text, v_target, v_weight, q_target, q_weight):
    V is read at the last token of the context, Q+ at the end of the action placed
    behind it. Weights are in units of one sample: a sample with K targets gives
    each of them 1/K, as value_regression_backward does. `weight` is the sum of the
    sample shares in this reading."""

    token_ids: list[int]
    targets: list[tuple[int, str, float, float, float, float]]
    weight: float
    provenance: str
    stratum: tuple[int, int]
    # context length -> policy at that turn; filled only when the dataset has it
    policy: dict[int, Policy] = field(default_factory=dict)


FORCED, TRUNK, LATER = 0, 1, 2


class ReadOnceDataset:
    """The samples of a BranchedDataset regrouped so that no context is read twice.

    * FORCED: the forced steps from one context (all actions tried in one state, and
      their replays) become ONE reading. Their V target has weight 0: V is not read.
    * TRUNK: each sample of ordinary play is one reading, with one target per turn.
    * LATER: the turns after a forced step, one reading per sample.

    The objective is that of the samples: the same targets with the same weights. What
    changes is which of them share an optimizer step.

    `thin` (one number per source file, default 1): the LATER readings of that file are
    dealt into `thin` equal parts and each pass takes the next part, with its weights
    multiplied by `thin`. The expected gradient stays the same at a fraction of the
    cost; only the sampling noise of these turns grows. Call set_epoch before a pass.
    """

    def __init__(self, rows: BranchedDataset, thin: list[int] | None = None, seed: int = 0):
        thin = list(thin or [1] * len(rows.sources))
        if len(thin) != len(rows.sources) or min(thin) < 1:
            raise ValueError(f"thin must give a number >= 1 for each of the {len(rows.sources)} files")
        fixed: list[Reading] = []
        later: list[list[Reading]] = [[] for _ in thin]
        by_context: dict[tuple[int, tuple[int, ...]], Reading] = {}
        policies = [{}] * len(rows) if rows.policies is None else rows.policies
        for sample, prov, src, policy in zip(rows._samples, rows.provenance, rows.source_of, policies):
            n_prompt = len(sample.prompt_ids)
            ids = list(sample.prompt_ids) + list(sample.completion_ids)
            share = 1.0 / len(sample.decision_point_targets)
            targets = [
                (
                    n_prompt + d.response_start,
                    d.executed_action,
                    float(d.v_target),
                    float(d.v_weight) * share,
                    float(d.q_plus_target),
                    float(d.q_weight) * share,
                )
                for d in sample.decision_point_targets
            ]
            if prov == "branch" and targets[0][3] == 0.0:
                root, targets = targets[0], targets[1:]
                key = (src, tuple(ids[: root[0]]))
                if key not in by_context:
                    by_context[key] = Reading(ids[: root[0]], [], 0.0, prov, (FORCED, src))
                    fixed.append(by_context[key])
                by_context[key].targets.append(root)
                by_context[key].weight += share
                by_context[key].policy.update({n: p for n, p in policy.items() if n == root[0]})
            if targets:
                kind = TRUNK if prov == "trunk" else LATER
                end = max(t[0] for t in targets)
                turns = {t[0] for t in targets}
                item = Reading(
                    ids[:end], targets, share * len(targets), prov, (kind, src),
                    {n: p for n, p in policy.items() if n in turns},
                )
                (later[src] if kind == LATER else fixed).append(item)
        self._fixed = fixed
        self._parts: list[list[list[Reading]]] = []
        for src, (items, k) in enumerate(zip(later, thin)):
            random.Random(f"{seed}-{src}").shuffle(items)
            size = len(items) // k
            if items and not size:
                raise ValueError(f"file {src}: {len(items)} later-turn readings cannot be dealt into {k} parts")
            for it in items if k > 1 else ():
                it.weight *= k
                it.targets = [(n, a, v, vw * k, q, qw * k) for n, a, v, vw, q, qw in it.targets]
            self._parts.append([items[i * size : (i + 1) * size] for i in range(k)])
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        """Choose the parts of the thinned turns for this pass. The length never changes."""
        self.items = self._fixed + [it for parts in self._parts for it in parts[epoch % len(parts)]]
        self.strata = [it.stratum for it in self.items]

    def action_targets(self) -> tuple[int, int]:
        """(action targets with the policy's probabilities, all action targets) of this pass."""
        rows = [(t[0] in it.policy) for it in self.items for t in it.targets if t[5] != 0.0]
        return sum(rows), len(rows)

    def counts(self) -> dict[str, int]:
        kinds = [s[0] for s in self.strata]
        return {"forced_states": kinds.count(FORCED), "trunk": kinds.count(TRUNK), "later_turns": kinds.count(LATER)}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Reading:
        return self.items[idx]
