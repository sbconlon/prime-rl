"""n-step targets in the warm start (plan value-architecture-search, step 4).

Without n_step nothing changes. With it, a target is V-hat of the state n turns later in
the same recorded game, or the real result where the game ends within n turns; V-hat is
the run's own V at the end of the pass before, scored once and kept on disk."""

import json

import msgspec
import pytest
import torch

import prime_rl.value_warmstart.train as tr
from prime_rl.advantage_server.action_advantage import tokenize_action
from prime_rl.value_warmstart.bootstrap import read_table, sweep_v, table_path
from prime_rl.value_warmstart.data import BranchedDataset, ReadOnceDataset
from prime_rl.value_warmstart.dataset_io import BranchRecord
from prime_rl.value_warmstart.targets import build_warmstart_samples, joint_returns
from tests.unit.value_warmstart.test_read_once import ACTS, _CharTok, _config, _file, _records, _sample
from tests.unit.value_warmstart.test_split_adapters import _bb

CPU = torch.device("cpu")


def _targets(out):
    return [(t.v_target, t.q_plus_target) for s in out for t in s.decision_point_targets]


# ------------------------------------------------------------------ the return itself


def test_n_step_returns_by_hand():
    s, v_hat = [_sample("g1", n_dps=3)], [0.1, 0.2, 0.3]

    def build(**kw):
        return _targets(build_warmstart_samples(s, **kw))

    # one turn ahead: the next state's value; the last turn has no next state
    assert build(episodic_reward=1.0, is_terminal=True, n_step=1, v_hat=v_hat) == [(0.2, 0.2), (0.3, 0.3), (1.0, 1.0)]
    # two turns ahead: the game ends within two turns of the last two decision points
    assert build(episodic_reward=1.0, is_terminal=True, n_step=2, v_hat=v_hat) == [(0.3, 0.3), (1.0, 1.0), (1.0, 1.0)]
    # a lost game and a truncated one end in 0
    assert build(episodic_reward=0.0, is_terminal=True, n_step=1, v_hat=v_hat) == [(0.2, 0.2), (0.3, 0.3), (0.0, 0.0)]
    assert build(episodic_reward=1.0, is_terminal=False, n_step=1, v_hat=v_hat) == [(0.2, 0.2), (0.3, 0.3), (0.0, 0.0)]
    # a horizon as long as the game never reads v_hat
    assert build(episodic_reward=1.0, is_terminal=True, n_step=3, v_hat=v_hat) == [(1.0, 1.0)] * 3
    assert joint_returns(3, 1.0, True, n_step=1, v_hat=v_hat) == [0.2, 0.3, 1.0]


def test_a_missing_bootstrap_value_is_an_error_not_a_zero():
    s = [_sample("g1", n_dps=3)]
    with pytest.raises(ValueError, match="needs v_hat"):
        build_warmstart_samples(s, episodic_reward=1.0, is_terminal=True, n_step=1)
    with pytest.raises(ValueError, match="2 values for 3"):
        build_warmstart_samples(s, episodic_reward=1.0, is_terminal=True, n_step=1, v_hat=[0.1, 0.2])
    # the final result needs none, and is what the default gives
    full = build_warmstart_samples(s, episodic_reward=1.0, is_terminal=True, n_step=3)
    assert msgspec.msgpack.encode(full) == msgspec.msgpack.encode(
        build_warmstart_samples(s, episodic_reward=1.0, is_terminal=True)
    )


def test_the_forced_step_looks_n_turns_past_the_forced_action():
    s, v_hat = [_sample("g1", forced_turn=1, action=2, n_dps=4)], [0.1, 0.2, 0.3, 0.4]
    kw = dict(episodic_reward=1.0, is_terminal=True, label_from_dp=1, root_dp=1, root_only=True, v_hat=v_hat)
    (t,) = build_warmstart_samples(s, n_step=1, **kw)[0].decision_point_targets
    assert (t.v_target, t.q_plus_target, t.v_weight, t.q_weight) == (0.3, 0.3, 0.0, 1.0)
    (t,) = build_warmstart_samples(s, n_step=2, **kw)[0].decision_point_targets
    assert t.q_plus_target == 0.4
    (t,) = build_warmstart_samples(s, n_step=3, **kw)[0].decision_point_targets
    assert t.q_plus_target == 1.0  # the game ends within three turns of the forced step


# ------------------------------------------------------------------ the dataset


@pytest.mark.parametrize("forced_step_only", [True, False])
def test_without_values_the_dataset_is_todays(tmp_path, forced_step_only):
    path = _file(tmp_path)
    old = BranchedDataset(path, forced_step_only=forced_step_only)
    new = BranchedDataset(path, forced_step_only=forced_step_only, n_step=1)
    assert msgspec.msgpack.encode(old._samples) == msgspec.msgpack.encode(new._samples)
    assert old.n_boot_targets == 0 and not old.boot_units and new.n_boot_targets > 0
    a, b = ReadOnceDataset(old, [4], seed=1), ReadOnceDataset(new, [4], seed=1)
    for epoch in range(4):
        a.set_epoch(epoch), b.set_epoch(epoch)
        assert [(i.token_ids, i.targets, i.weight, i.stratum) for i in a.items] == [
            (i.token_ids, i.targets, i.weight, i.stratum) for i in b.items
        ]


def _context(sample, dp):
    ids = list(sample.prompt_ids) + list(sample.completion_ids)
    return ids[: len(sample.prompt_ids) + sample.decision_points[dp].response_start]


def _state(rows, row, k):
    slot = rows.slot_of(row, k)
    if slot is None:
        return None
    unit, length = rows.boot_slots[slot]
    return rows.boot_units[unit][:length].tolist()


@pytest.mark.parametrize("n", [1, 2])
def test_each_target_points_at_the_state_n_turns_later_in_its_own_game(tmp_path, n):
    records = _records()
    rows = BranchedDataset(_file(tmp_path, records), forced_step_only=True, n_step=n)
    assert len(rows) == len(records)  # one sample a record here: row i is record i
    n_boot = 0
    for row, rec in enumerate(records):
        (sample,) = rec.samples
        if rec.root_dp is None:  # ordinary play: every turn has a target
            for k in range(4):
                want = _context(sample, k + n) if k + n < 4 else None
                assert _state(rows, row, k) == want
                n_boot += want is not None
        else:  # a forced step: its one target looks past the forced action, in this record's continuation
            want = _context(sample, rec.root_dp + n) if rec.root_dp + n < 4 else None
            assert _state(rows, row, 0) == want
            n_boot += want is not None
    assert rows.n_boot_targets == n_boot
    # replays of one action in one state that read the same afterwards share a slot
    assert len(rows.boot_slots) < n_boot and len(rows.boot_units) <= len(rows.boot_slots)
    # what follows a forced action depends on the action
    forced = [r for r, rec in enumerate(records) if rec.game_id == "g1" and rec.root_dp == 0]
    assert len({rows.slot_of(r, 0) for r in forced}) == len(ACTS)


def test_the_later_state_may_lie_in_another_sample_of_the_record(tmp_path):
    first, second = _sample("g1", n_dps=2), _sample("g2", n_dps=1)
    rec = BranchRecord(samples=[first, second], reward=1.0, is_truncated=False, game_id="g1", trunk_id="t")
    rows = BranchedDataset(_file(tmp_path, [rec]), n_step=1)
    assert len(rows) == 2
    assert _state(rows, 0, 0) == _context(first, 1)
    assert _state(rows, 0, 1) == _context(second, 0)  # the turn after it opens the next sample
    assert _state(rows, 1, 0) is None  # the last turn of the game
    rows.apply_bootstrap({rows.slot_of(0, 0): 0.25, rows.slot_of(0, 1): 0.75})
    assert _targets(rows._samples) == [(0.25, 0.25), (0.75, 0.75), (1.0, 1.0)]


@pytest.mark.parametrize("forced_step_only", [True, False])
def test_apply_sets_the_n_step_return_and_leaves_real_results_alone(tmp_path, forced_step_only):
    path = _file(tmp_path)
    rows = BranchedDataset(path, forced_step_only=forced_step_only, n_step=1)
    final = {(r, k): t.v_target for r, s in enumerate(rows._samples) for k, t in enumerate(s.decision_point_targets)}
    weights = {(r, k): (t.v_weight, t.q_weight) for r, s in enumerate(rows._samples) for k, t in enumerate(s.decision_point_targets)}
    ds = ReadOnceDataset(rows, [4], seed=1)
    values = {slot: 0.05 + 0.9 * slot / len(rows.boot_slots) for slot in range(len(rows.boot_slots))}
    half = {s: v for s, v in values.items() if s % 2 == 0}
    rows.apply_bootstrap(half)  # a pass that needs only some states
    for (r, k), was in final.items():
        t, slot = rows[r].decision_point_targets[k], rows.slot_of(r, k)
        assert t.v_target == t.q_plus_target == (half[slot] if slot in half else was)
    assert rows.apply_bootstrap(values) == rows.n_boot_targets
    for (r, k), was in final.items():
        t, slot = rows[r].decision_point_targets[k], rows.slot_of(r, k)
        assert t.v_target == t.q_plus_target == (was if slot is None else values[slot])
        assert (t.v_weight, t.q_weight) == weights[(r, k)] and rows.final_result(r, k) == was
    # the readings take the new targets and nothing else: the same as building them anew
    ds.refresh_targets(rows)
    fresh = ReadOnceDataset(rows, [4], seed=1)
    for epoch in range(4):
        ds.set_epoch(epoch), fresh.set_epoch(epoch)
        assert [(i.token_ids, i.targets, i.weight, i.stratum, i.origin) for i in ds.items] == [
            (i.token_ids, i.targets, i.weight, i.stratum, i.origin) for i in fresh.items
        ]
    with pytest.raises(ValueError, match="built with n_step"):
        BranchedDataset(path).apply_bootstrap({})


# ------------------------------------------------------------------ the sweep


def _want(rows):
    want: dict = {}
    for unit, length in rows.boot_slots:
        want.setdefault(unit, []).append(length)
    return want


@pytest.mark.parametrize("split", [True, False])
def test_the_sweep_reads_the_v_of_the_training_forward(tmp_path, monkeypatch, split):
    rows = BranchedDataset(_file(tmp_path), forced_step_only=False, n_step=1)
    bb, want = _bb(split=split), _want(rows)
    before = {n: p.detach().clone() for n, p in bb.named_parameters()}
    got = sweep_v(bb, rows.boot_units, want, CPU, max_rows=4, max_tokens=40)
    assert set(got) == set(rows.boot_slots) and len(got) > 20
    assert bb.training and all(p.grad is None for p in bb.parameters())
    assert all(torch.equal(p, before[n]) for n, p in bb.named_parameters())
    acts = [torch.tensor(tokenize_action(_CharTok(), a)) for a in ACTS]
    for (unit, length), v in got.items():
        ids = torch.tensor(rows.boot_units[unit][:length].tolist())
        with torch.no_grad():
            if split:  # the pass the split design trains with: context and actions together
                seen = float(bb.forward_v_and_actions(ids, acts, [length] * len(acts))[0][length - 1])
            else:
                seen = float(bb.forward_v_all_positions(ids[None])[0][0, length - 1])
        assert v == pytest.approx(seen, abs=1e-5)
    # padding and batch size do not change a value
    alone = sweep_v(bb, rows.boot_units, want, CPU, max_rows=1)
    assert all(alone[k] == pytest.approx(got[k], abs=1e-5) for k in got)
    with pytest.raises(ValueError, match="outside"):
        sweep_v(bb, rows.boot_units, {0: [len(rows.boot_units[0]) + 1]}, CPU)
    # a batch that does not fit in memory is split, down to single rows
    real, sizes = bb.forward_v_all_positions, []

    def small_memory(ids):
        sizes.append(ids.shape[0])
        if ids.shape[0] > 1:
            raise torch.cuda.OutOfMemoryError("too large")
        return real(ids)

    monkeypatch.setattr(bb, "forward_v_all_positions", small_memory)
    split_up = sweep_v(bb, rows.boot_units, want, CPU, max_rows=4)
    assert max(sizes) == 4 and all(split_up[k] == pytest.approx(got[k], abs=1e-5) for k in got)


# ------------------------------------------------------------------ training


def _cfg(tmp_path, out, **kw):
    cfg = _config(tmp_path, tmp_path / "r.msgpack", out, **kw)
    cfg.model.split_adapters = True
    return cfg


def _same(a, b, exact=False):
    for (n, x), (_, y) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(x, y) if exact else torch.allclose(x, y, atol=1e-6), n


def test_pass_one_is_todays_and_later_passes_use_v_hat_of_the_pass_before(tmp_path):
    _file(tmp_path)
    tok = _CharTok()
    today, one = _bb(), _bb()
    tr.train(_cfg(tmp_path, "today", max_epochs=1), backbone=today, tokenizer=tok)
    s1 = tr.train(_cfg(tmp_path, "one", max_epochs=1, n_step=1), backbone=one, tokenizer=tok)
    _same(today, one, exact=True)
    assert "bootstrap" not in s1 and not (tmp_path / "one/bootstrap").exists()

    full = _bb()
    s = tr.train(_cfg(tmp_path, "full", max_epochs=3, n_step=1), backbone=full, tokenizer=tok)
    assert sorted(p.name for p in (tmp_path / "full/bootstrap").iterdir()) == ["epoch_1.json", "epoch_2.json"]
    assert [b["epoch"] for b in s["bootstrap"]] == [1, 2]
    for b in s["bootstrap"]:
        # a game: 4 turns of ordinary play (the last ends the game) and 16 forced steps
        assert b["targets"] == 3 * (4 + 16) and b["real_results"] == 3 and b["from_v_hat"] == 3 * (3 + 16)
        assert b["rms_change"] > 0.0
    assert s["bootstrap"][0]["global_step"] == 3 and s["bootstrap"][1]["global_step"] == 6
    # the table of pass two holds V of the weights as they stood after pass one
    table = read_table(table_path(tmp_path / "full", 1))
    rows = BranchedDataset(tmp_path / "r.msgpack", forced_step_only=True, n_step=1)
    want: dict = {}
    for slot in table["slots"]:
        unit, length = rows.boot_slots[slot]
        want.setdefault(unit, []).append(length)
    seen = sweep_v(one, rows.boot_units, want, CPU)
    for slot, value in zip(table["slots"], table["values"]):
        assert value == pytest.approx(min(1.0, max(0.0, seen[rows.boot_slots[slot]])), abs=1e-5)
    assert all(0.0 <= v <= 1.0 for v in table["values"])
    # and training on it is not training on final results
    plain = _bb()
    p = tr.train(_cfg(tmp_path, "plain", max_epochs=3), backbone=plain, tokenizer=tok)
    assert p["epochs"][0] == s["epochs"][0] and p["epochs"][1]["l_q"] != s["epochs"][1]["l_q"]
    assert "bootstrap" not in p


def test_a_resumed_job_reads_the_table_and_never_scores_with_later_weights(tmp_path, monkeypatch):
    _file(tmp_path)
    tok = _CharTok()
    full = _bb()
    tr.train(_cfg(tmp_path, "full", max_epochs=3, n_step=1), backbone=full, tokenizer=tok)

    real, calls = tr.value_regression_backward_read_once, {"n": 0}

    def dies(*a):
        calls["n"] += 1
        if calls["n"] == 9 + 5:  # inside the second batch of pass two
            raise KeyboardInterrupt
        return real(*a)

    monkeypatch.setattr(tr, "value_regression_backward_read_once", dies)
    with pytest.raises(KeyboardInterrupt):
        tr.train(_cfg(tmp_path, "cut", max_epochs=3, n_step=1), backbone=_bb(), tokenizer=tok)
    monkeypatch.setattr(tr, "value_regression_backward_read_once", real)
    table = table_path(tmp_path / "cut", 1)
    written = table.read_bytes()
    uncut = read_table(table_path(tmp_path / "full", 1))
    assert (json.loads(written)["slots"], json.loads(written)["values"]) == (uncut["slots"], uncut["values"])

    sweeps, real_sweep = [], tr.sweep_v

    def counted(*a, **kw):
        sweeps.append(1)
        return real_sweep(*a, **kw)

    monkeypatch.setattr(tr, "sweep_v", counted)
    again = _bb()
    s = tr.train(_cfg(tmp_path, "cut", max_epochs=3, n_step=1), backbone=again, tokenizer=tok)
    assert len(sweeps) == 1  # pass three's only; pass two's table was read
    assert table.read_bytes() == written
    assert [b["epoch"] for b in s["bootstrap"]] == [1, 2] and s["bootstrap"][0]["source"].startswith("read from")
    _same(full, again)

    # without the table there is no way back into the middle of a pass
    monkeypatch.setattr(tr, "value_regression_backward_read_once", dies)
    calls["n"] = 0
    with pytest.raises(KeyboardInterrupt):
        tr.train(_cfg(tmp_path, "lost", max_epochs=3, n_step=1), backbone=_bb(), tokenizer=tok)
    monkeypatch.setattr(tr, "value_regression_backward_read_once", real)
    # a table written for other settings is refused
    with pytest.raises(ValueError, match="other settings"):
        tr.train(_cfg(tmp_path, "lost", max_epochs=3, n_step=2), backbone=_bb(), tokenizer=tok)
    table_path(tmp_path / "lost", 1).unlink()
    with pytest.raises(ValueError, match="Cannot resume inside pass 2"):
        tr.train(_cfg(tmp_path, "lost", max_epochs=3, n_step=1), backbone=_bb(), tokenizer=tok)


def test_a_job_killed_during_the_sweep_scores_again_from_the_same_weights(tmp_path, monkeypatch):
    _file(tmp_path)
    tok = _CharTok()
    full = _bb()
    tr.train(_cfg(tmp_path, "full", max_epochs=2, n_step=1), backbone=full, tokenizer=tok)

    def dies(*a, **kw):
        raise KeyboardInterrupt

    real_sweep = tr.sweep_v
    monkeypatch.setattr(tr, "sweep_v", dies)
    with pytest.raises(KeyboardInterrupt):
        tr.train(_cfg(tmp_path, "cut", max_epochs=2, n_step=1), backbone=_bb(), tokenizer=tok)
    assert not table_path(tmp_path / "cut", 1).exists()
    monkeypatch.setattr(tr, "sweep_v", real_sweep)
    again = _bb()
    tr.train(_cfg(tmp_path, "cut", max_epochs=2, n_step=1), backbone=again, tokenizer=tok)
    _same(full, again)
    a, b = read_table(table_path(tmp_path / "cut", 1)), read_table(table_path(tmp_path / "full", 1))
    assert (a["slots"], a["values"]) == (b["slots"], b["values"])


def test_a_run_that_starts_over_does_not_use_the_tables_of_the_earlier_attempt(tmp_path):
    import shutil

    _file(tmp_path)
    tok = _CharTok()
    first = _bb()
    tr.train(_cfg(tmp_path, "out", max_epochs=3, n_step=1), backbone=first, tokenizer=tok)
    kept = {e: read_table(table_path(tmp_path / "out", e)) for e in (1, 2)}
    # the launcher keeps restart points on the node: a cut run starts from nothing
    shutil.rmtree(tmp_path / "out/resume")
    for e in (1, 2):
        wrong = dict(kept[e], values=[0.5] * len(kept[e]["values"]))
        table_path(tmp_path / "out", e).write_text(json.dumps(wrong))
    again = _bb()
    tr.train(_cfg(tmp_path, "out", max_epochs=3, n_step=1), backbone=again, tokenizer=tok)
    _same(first, again)
    for e in (1, 2):
        assert read_table(table_path(tmp_path / "out", e))["values"] == kept[e]["values"]


def test_the_options(tmp_path):
    with pytest.raises(ValueError, match="n_step needs"):
        _config(tmp_path, tmp_path / "x", data={"read_once": False}, n_step=1)
    with pytest.raises(ValueError):
        _config(tmp_path, tmp_path / "x", n_step=0)
    cfg = _config(tmp_path, tmp_path / "x", n_step=2)
    assert (cfg.n_step, cfg.bootstrap_from_epoch, cfg.bootstrap_clamp) == (2, 1, True)
    assert _config(tmp_path, tmp_path / "x").n_step is None
