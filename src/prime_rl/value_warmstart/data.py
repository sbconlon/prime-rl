"""Warm-start dataset (Phase 3): reads the Phase-2 records and applies
build_warmstart_samples to produce a flat list of AdvantageTrainingSamples
(targets = MC returns) for the offline value regression."""

from __future__ import annotations

from dataclasses import dataclass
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
        self.game_ids: set[str] = set()
        self._samples: list[AdvantageTrainingSample] = []
        self.provenance: list[str] = []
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
                n_step=n_step,
                label_from_dp=record.label_from_dp,
                root_dp=record.root_dp,
                root_only=root_only,
            )
            self.game_ids.add(record.game_id)
            prov = "branch" if record.root_forced else "trunk"
            if record.root_forced and record.root_dp is not None:
                self.n_root_targets += 1
            for s in samples:
                if not s.decision_point_targets:
                    self.n_dropped_empty += 1
                    continue
                self._samples.append(s)
                self.provenance.append(prov)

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
    each of them 1/K, as value_regression_backward does."""

    token_ids: list[int]
    targets: list[tuple[int, str, float, float, float, float]]
    n_samples: int
    provenance: str


class ReadOnceDataset:
    """The samples of a BranchedDataset regrouped so that no context is read twice.

    * Forced steps from the same context (all actions tried in one state, and their
      replays) become ONE reading. Their V target has weight 0, so V is not read.
    * Every other sample keeps its own reading: the trajectory up to its last
      decision point, with one target per turn.

    The objective is unchanged: the same targets with the same weights. What changes
    is which of them share an optimizer step.
    """

    def __init__(self, rows: BranchedDataset):
        self.rows = rows
        self.items: list[Reading] = []
        by_context: dict[tuple[int, ...], Reading] = {}
        for sample, prov in zip(rows._samples, rows.provenance):
            n_prompt = len(sample.prompt_ids)
            dpts = sample.decision_point_targets
            share = 1.0 / len(dpts)
            end = n_prompt + max(d.response_start for d in dpts)
            ids = (list(sample.prompt_ids) + list(sample.completion_ids))[:end]
            targets = [
                (
                    n_prompt + d.response_start,
                    d.executed_action,
                    float(d.v_target),
                    float(d.v_weight) * share,
                    float(d.q_plus_target),
                    float(d.q_weight) * share,
                )
                for d in dpts
            ]
            if len(dpts) == 1 and float(dpts[0].v_weight) == 0.0:
                key = tuple(ids)
                if key in by_context:
                    by_context[key].targets.extend(targets)
                    by_context[key].n_samples += 1
                    continue
                by_context[key] = item = Reading(ids, targets, 1, prov)
            else:
                item = Reading(ids, targets, 1, prov)
            self.items.append(item)
        # one stratum for the states with many actions, one for the trajectories
        self.strata = [0 if all(t[3] == 0.0 for t in it.targets) else 1 for it in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Reading:
        return self.items[idx]
