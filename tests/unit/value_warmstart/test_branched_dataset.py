"""Branched dataset Phase 3: BranchedDataset reads BranchRecords (and legacy
WarmStartRecords), applies label_from_dp / root_dp, tags provenance, excludes
held-out games, and drops samples without targets.
"""

from prime_rl.transport.types import DecisionPoint, TrainingSample
from prime_rl.value_warmstart.data import BranchedDataset, WarmStartDataset
from prime_rl.value_warmstart.dataset_io import BranchRecord, RecordWriter, WarmStartRecord


def _sample(n_dps, prompt=(1, 2)):
    dps = [
        DecisionPoint(response_start=2 * k, response_end=2 * k + 2, admissible_actions=["a", "b"], executed_action_idx=k % 2)
        for k in range(n_dps)
    ]
    clen = 2 * n_dps
    return TrainingSample(
        prompt_ids=list(prompt),
        prompt_mask=[False] * len(prompt),
        completion_ids=list(range(10, 10 + clen)),
        completion_mask=[True] * clen,
        completion_logprobs=[0.0] * clen,
        completion_temperatures=[1.0] * clen,
        decision_points=dps,
    )


def _trunk(game, reward=1.0, n_dps=4, holdout=False):
    return BranchRecord(
        samples=[_sample(n_dps)], reward=reward, is_truncated=False,
        label_from_dp=0, root_dp=None, root_forced=False,
        game_id=game, trunk_id=f"{game}-t0", holdout=holdout,
    )


def _branch(game, t, reward, n_dps=4, split=False, holdout=False, bid="b"):
    samples = [_sample(t), _sample(n_dps - t)] if split else [_sample(n_dps)]
    return BranchRecord(
        samples=samples, reward=reward, is_truncated=False,
        label_from_dp=t, root_dp=t, root_forced=True,
        game_id=game, trunk_id=f"{game}-t0", branch_id=f"{game}-t0-{bid}",
        root_turn=t, action_source="own", block_source="sampled", p_accept=0.8,
        cont_len=n_dps - t - 1, holdout=holdout,
    )


def _write(path, records):
    with RecordWriter(path) as w:
        for r in records:
            w.write(r)


def test_reads_branch_records_with_label_rules(tmp_path):
    path = tmp_path / "b.msgpack"
    _write(path, [_trunk("g1"), _branch("g1", 2, 0.0)])
    ds = BranchedDataset(path)
    assert len(ds) == 2
    assert ds.provenance == ["trunk", "branch"]
    trunk, branch = ds[0], ds[1]
    assert len(trunk.decision_point_targets) == 4
    assert all(t.v_weight == 1.0 for t in trunk.decision_point_targets)
    assert [t.response_start for t in branch.decision_point_targets] == [4, 6]
    assert branch.decision_point_targets[0].v_weight == 0.0
    assert branch.decision_point_targets[1].v_weight == 1.0
    assert all(t.v_target == 0.0 for t in branch.decision_point_targets)
    assert ds.n_root_targets == 1


def test_split_branch_drops_empty_prefix_sample(tmp_path):
    path = tmp_path / "b.msgpack"
    _write(path, [_branch("g1", 2, 1.0, split=True)])
    ds = BranchedDataset(path)
    # the prefix sample (dps 0,1) has no targets and is dropped; the second keeps 2
    assert len(ds) == 1
    assert ds.n_dropped_empty == 1
    t = ds[0].decision_point_targets
    assert [x.response_start for x in t] == [0, 2]
    assert t[0].v_weight == 0.0


def test_reads_legacy_warmstart_file(tmp_path):
    path = tmp_path / "w.msgpack"
    _write(path, [WarmStartRecord(samples=[_sample(3)], reward=1.0, is_truncated=False)])
    ds = BranchedDataset(path)
    assert len(ds) == 1
    assert ds.provenance == ["trunk"]
    assert len(ds[0].decision_point_targets) == 3
    # and WarmStartDataset still reads it the same way
    assert len(WarmStartDataset(path)[0].decision_point_targets) == 3


def test_holdout_excluded_by_flag_and_ids(tmp_path):
    path = tmp_path / "b.msgpack"
    _write(
        path,
        [
            _trunk("g1"), _branch("g1", 1, 1.0),
            _trunk("g2", holdout=True), _branch("g2", 1, 0.0, holdout=True),
            _trunk("g3"), _branch("g3", 1, 0.0),
        ],
    )
    ds = BranchedDataset(path, holdout_ids={"g3"})
    assert len(ds) == 2
    assert ds.holdout_game_ids == {"g2", "g3"}
    assert ds.n_records == 6 and ds.n_holdout_records == 4
    ds_all = BranchedDataset(path, holdout_ids={"g3"}, include_holdout=True)
    assert len(ds_all) == 6
    assert ds_all.holdout_game_ids == {"g2", "g3"}


def test_min_p_accept_drops_weakly_accepted_branches(tmp_path):
    path = tmp_path / "p.msgpack"
    weak = _branch("g1", 1, 1.0, bid="weak")
    weak.p_accept = 0.02
    _write(path, [_trunk("g1"), _branch("g1", 2, 0.0, bid="strong"), weak])
    full = BranchedDataset(path)
    assert len(full) == 3 and full.n_dropped_low_p == 0 and full.n_root_targets == 2
    ds = BranchedDataset(path, min_p_accept=0.1)
    assert ds.n_dropped_low_p == 1
    assert ds.provenance == ["trunk", "branch"]
    assert ds.n_root_targets == 1


# ---------------------------------------------------------------------------
# Round 1: several record files; the forced step only
# ---------------------------------------------------------------------------


def test_root_only_labels_the_forced_step():
    from prime_rl.value_warmstart.targets import build_warmstart_samples

    kw = dict(episodic_reward=1.0, is_terminal=True, label_from_dp=1, root_dp=1)
    (every,) = build_warmstart_samples([_sample(4)], **kw)
    assert [t.response_start for t in every.decision_point_targets] == [2, 4, 6]
    (forced,) = build_warmstart_samples([_sample(4)], **kw, root_only=True)
    (t,) = forced.decision_point_targets
    assert (t.response_start, t.q_plus_target, t.v_weight, t.q_weight) == (2, 1.0, 0.0, 1.0)
    # a trunk has no forced step: root_only changes nothing
    (trunk,) = build_warmstart_samples([_sample(4)], episodic_reward=1.0, is_terminal=True, root_only=True)
    assert len(trunk.decision_point_targets) == 4
    # a forced step in a later sample: the earlier sample comes out empty, as before
    first, second = build_warmstart_samples(
        [_sample(2), _sample(2)], episodic_reward=0.0, is_terminal=True, label_from_dp=2, root_dp=2, root_only=True
    )
    assert first.decision_point_targets == [] and len(second.decision_point_targets) == 1


def test_forced_step_only_keeps_one_target_per_forced_episode(tmp_path):
    old, new = tmp_path / "old.msgpack", tmp_path / "new.msgpack"
    _write(old, [_trunk("g1"), _branch("g1", 1, 0.0)])
    _write(new, [_trunk("g2"), _branch("g2", 1, 1.0, bid="a"), _branch("g2", 2, 0.0, split=True, bid="b")])

    ds = BranchedDataset(old, extra=[(new, True)])
    n_targets = [len(ds[i].decision_point_targets) for i in range(len(ds))]
    # old file, every turn: trunk 4 targets, branch from its root on (turns 1..3)
    # new file, forced step only: trunk 4 targets, each forced episode exactly one
    assert n_targets == [4, 3, 4, 1, 1]
    assert ds.provenance == ["trunk", "branch", "trunk", "branch", "branch"]
    forced = ds[3].decision_point_targets[0]
    assert (forced.q_plus_target, forced.v_weight) == (1.0, 0.0)
    assert ds.sources == [
        {"path": str(old), "forced_step_only": False, "records": 2, "samples": 2, "root_targets": 1},
        {"path": str(new), "forced_step_only": True, "records": 3, "samples": 3, "root_targets": 2},
    ]
    assert ds.n_records == 5 and ds.n_root_targets == 3 and ds.n_dropped_empty == 1

    # the same new file read with every turn: more targets, same episodes
    both = BranchedDataset(old, extra=[(new, False)])
    assert [len(both[i].decision_point_targets) for i in range(len(both))] == [4, 3, 4, 3, 2]
    # the option on the main file
    main = BranchedDataset(new, forced_step_only=True)
    assert [len(main[i].decision_point_targets) for i in range(len(main))] == [4, 1, 1]
    # one file, no options: as before, with one source row
    plain = BranchedDataset(old)
    assert len(plain.sources) == 1 and plain.sources[0]["samples"] == 2


def test_held_out_games_stay_out_of_every_file(tmp_path):
    old, new = tmp_path / "old.msgpack", tmp_path / "new.msgpack"
    _write(old, [_trunk("g1"), _trunk("h1", holdout=True)])
    _write(new, [_trunk("g2"), _trunk("h2"), _branch("h2", 1, 1.0)])
    ds = BranchedDataset(old, holdout_ids={"h2"}, extra=[(new, True)])
    assert len(ds) == 2 and ds.holdout_game_ids == {"h1", "h2"}
    assert [s["samples"] for s in ds.sources] == [1, 1]


def test_trainer_config_passes_the_files_to_the_dataset(tmp_path):
    from types import SimpleNamespace

    import pytest

    from prime_rl.configs.value_warmstart import WarmStartDataConfig
    from prime_rl.value_warmstart.train import _load_dataset

    old, new = tmp_path / "old.msgpack", tmp_path / "new.msgpack"
    _write(old, [_trunk("g1"), _branch("g1", 1, 0.0)])
    _write(new, [_trunk("g2"), _branch("g2", 1, 1.0)])
    data = WarmStartDataConfig(path=old, kind="branched", extra=[{"path": new, "forced_step_only": True}])
    ds, provenance, holdout = _load_dataset(SimpleNamespace(data=data, model=SimpleNamespace(action_set_head_dim=0)))
    assert [len(ds[i].decision_point_targets) for i in range(len(ds))] == [4, 3, 4, 1]
    assert provenance == ["trunk", "branch", "trunk", "branch"] and holdout == []
    with pytest.raises(ValueError, match="kind = 'branched'"):
        WarmStartDataConfig(path=old, extra=[{"path": new}])
    with pytest.raises(ValueError, match="kind = 'branched'"):
        WarmStartDataConfig(path=old, forced_step_only=True)
