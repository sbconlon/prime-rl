"""Warm-start dataset (Phase 3): reads the Phase-2 records and applies
build_warmstart_samples to produce a flat list of AdvantageTrainingSamples
(targets = MC returns) for the offline value regression."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from prime_rl.transport.types import AdvantageTrainingSample
from prime_rl.value_warmstart.dataset_io import read_branch_records, read_records
from prime_rl.value_warmstart.targets import (
    build_warmstart_samples,
    joint_returns,
    labelled_joint_indices,
)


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

    n-step targets (`n_step`, see value_warmstart.bootstrap): the samples are still
    built on final results. For every target whose recorded game is still going
    n_step turns later, the dataset keeps the token ids of that later state
    (`boot_units`, identical contexts once) and a slot for its value. apply_bootstrap
    then sets those targets to the n-step return, given V-hat for the slots.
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
    ):
        holdout_ids = set(holdout_ids or ())
        self._only_games = None if only_games is None else set(only_games)
        self._gamma = gamma
        self.n_step = n_step
        # token ids of the states V-hat is asked for, each cut at the longest context needed
        self.boot_units: list[np.ndarray] = []
        # slot -> (unit, context length): V-hat is read at the last token of that context
        self.boot_slots: list[tuple[int, int]] = []
        self._unit_ix: dict[bytes, int] = {}
        self._slot_ix: dict[tuple[int, int], int] = {}
        self._slot_of: dict[tuple[int, int], int] = {}  # (row, target) -> slot
        self._final: dict[tuple[int, int], float] = {}  # (row, target) -> its final-result target
        self._boot_records: list[tuple] = []
        self.game_ids: set[str] = set()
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
                n_step=None,  # final results; apply_bootstrap switches to n-step returns
                label_from_dp=record.label_from_dp,
                root_dp=record.root_dp,
                root_only=root_only,
            )
            self.game_ids.add(record.game_id)
            prov = "branch" if record.root_forced else "trunk"
            if record.root_forced and record.root_dp is not None:
                self.n_root_targets += 1
            row_of: list[int | None] = []
            for s in samples:
                if not s.decision_point_targets:
                    self.n_dropped_empty += 1
                    row_of.append(None)
                    continue
                row_of.append(len(self._samples))
                self._samples.append(s)
                self.provenance.append(prov)
                self.source_of.append(len(self.sources))
            if n_step is not None:
                self._plan_bootstrap(record, row_of, root_only, n_step)

    def _plan_bootstrap(self, record, row_of: list[int | None], root_only: bool, n: int) -> None:
        """Note, for each target of this record, the state n turns later in the same
        recorded game (if the game is still going there), and keep that state's tokens."""
        dps = [(si, dp) for si, s in enumerate(record.samples) for dp in s.decision_points]
        total = len(dps)
        labelled = labelled_joint_indices(
            record.samples, label_from_dp=record.label_from_dp, root_dp=record.root_dp, root_only=root_only
        )
        entries: list[tuple[int, int, int]] = []  # (row, target, joint index)
        where: dict[int, tuple[int, int]] = {}  # later joint index -> (its sample, context length)
        for si, mine in enumerate(labelled):
            row = row_of[si]
            if row is None:
                continue
            for k, j in enumerate(mine):
                if j + n < total:
                    s2, dp2 = dps[j + n]
                    where[j + n] = (s2, len(record.samples[s2].prompt_ids) + dp2.response_start)
                    entries.append((row, k, j))
        if not entries:
            return
        longest: dict[int, int] = defaultdict(int)
        for s2, length in where.values():
            longest[s2] = max(longest[s2], length)
        unit_of: dict[int, int] = {}
        for s2, length in longest.items():
            later = record.samples[s2]
            ids = np.asarray((list(later.prompt_ids) + list(later.completion_ids))[:length], dtype=np.int32)
            if len(ids) < length:
                raise ValueError("a decision point lies behind the end of its sample's tokens")
            key = hashlib.blake2b(ids.tobytes(), digest_size=16).digest()
            if key not in self._unit_ix:
                self._unit_ix[key] = len(self.boot_units)
                self.boot_units.append(ids)
            unit_of[s2] = self._unit_ix[key]
        slots: dict[int, int] = {}
        for j2, (s2, length) in where.items():
            key2 = (unit_of[s2], length)
            if key2 not in self._slot_ix:
                self._slot_ix[key2] = len(self.boot_slots)
                self.boot_slots.append(key2)
            slots[j2] = self._slot_ix[key2]
        for row, k, j in entries:
            self._slot_of[(row, k)] = slots[j + n]
            self._final[(row, k)] = float(self._samples[row].decision_point_targets[k].v_target)
        self._boot_records.append((total, float(record.reward), not record.is_truncated, entries, slots))

    @property
    def n_boot_targets(self) -> int:
        """Targets whose recorded game is still going n_step turns later."""
        return len(self._slot_of)

    def slot_of(self, row: int, target: int) -> int | None:
        """The slot whose V-hat this target's n-step return ends in; None: the game ends
        within n_step turns, the target stays the real result."""
        return self._slot_of.get((row, target))

    def final_result(self, row: int, target: int) -> float:
        """The target this decision point has without bootstrapping."""
        got = self._final.get((row, target))
        return float(self._samples[row].decision_point_targets[target].v_target) if got is None else got

    def apply_bootstrap(self, values: dict[int, float]) -> int:
        """Set v_target = q_plus_target = the n-step return for every target whose slot
        is in `values` (slot -> V-hat). Other targets are left as they are. Returns the
        number of targets set."""
        if self.n_step is None:
            raise ValueError("apply_bootstrap needs a dataset built with n_step")
        changed = 0
        for total, reward, terminal, entries, slots in self._boot_records:
            todo = [(row, k, j) for row, k, j in entries if slots[j + self.n_step] in values]
            if not todo:
                continue
            v_hat = [0.0] * total
            for j2, slot in slots.items():
                if slot in values:
                    v_hat[j2] = float(values[slot])
            g = joint_returns(total, reward, terminal, gamma=self._gamma, n_step=self.n_step, v_hat=v_hat)
            for row, k, j in todo:
                target = self._samples[row].decision_point_targets[k]
                target.v_target = g[j]
                target.q_plus_target = g[j]
                changed += 1
        return changed

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> AdvantageTrainingSample:
        return self._samples[idx]


@dataclass
class Reading:
    """Token ids that are read once, and every target that continues from them.

    target = (context length, action text, v_target, v_weight, q_target, q_weight):
    V is read at the last token of the context, Q+ at the end of the action placed
    behind it. Weights are in units of one sample: a sample with K targets gives
    each of them 1/K, as value_regression_backward does. `weight` is the sum of the
    sample shares in this reading. `origin` names each target's place in the
    sample-level dataset: (row, index in that sample's decision_point_targets)."""

    token_ids: list[int]
    targets: list[tuple[int, str, float, float, float, float]]
    weight: float
    provenance: str
    stratum: tuple[int, int]
    origin: list[tuple[int, int]] = field(default_factory=list)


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
        for row, (sample, prov, src) in enumerate(zip(rows._samples, rows.provenance, rows.source_of)):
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
            origin = [(row, k) for k in range(len(targets))]
            if prov == "branch" and targets[0][3] == 0.0:
                root, targets = targets[0], targets[1:]
                root_origin, origin = origin[0], origin[1:]
                key = (src, tuple(ids[: root[0]]))
                if key not in by_context:
                    by_context[key] = Reading(ids[: root[0]], [], 0.0, prov, (FORCED, src))
                    fixed.append(by_context[key])
                by_context[key].targets.append(root)
                by_context[key].origin.append(root_origin)
                by_context[key].weight += share
            if targets:
                kind = TRUNK if prov == "trunk" else LATER
                end = max(t[0] for t in targets)
                item = Reading(ids[:end], targets, share * len(targets), prov, (kind, src), origin)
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

    def refresh_targets(self, rows: BranchedDataset) -> None:
        """Take the value targets from `rows` again (after apply_bootstrap). Contexts,
        weights and the order of the readings stay as they are."""
        for it in [*self._fixed, *(r for parts in self._parts for part in parts for r in part)]:
            for i, (row, k) in enumerate(it.origin):
                d = rows[row].decision_point_targets[k]
                n, a, _, vw, _, qw = it.targets[i]
                it.targets[i] = (n, a, float(d.v_target), vw, float(d.q_plus_target), qw)

    def counts(self) -> dict[str, int]:
        kinds = [s[0] for s in self.strata]
        return {"forced_states": kinds.count(FORCED), "trunk": kinds.count(TRUNK), "later_turns": kinds.count(LATER)}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Reading:
        return self.items[idx]
