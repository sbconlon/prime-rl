"""Training that reads each context once: same targets, same weights, same gradients as
the row-by-row trainer; every reading used once per epoch; resume at the exact batch."""

import json

import pytest
import torch

import prime_rl.value_warmstart.train as tr
from prime_rl.advantage_trainer.shared import value_regression_backward, value_regression_backward_read_once
from prime_rl.configs.trainer import LoRAConfig
from prime_rl.configs.value_warmstart import WarmStartDataConfig, WarmStartTrainConfig
from prime_rl.orchestrator.value_networks import ValueNetworkConfig
from prime_rl.transport.types import DecisionPoint, TrainingSample
from prime_rl.value_warmstart.data import BranchedDataset, ReadOnceDataset
from prime_rl.value_warmstart.dataset_io import BranchRecord, RecordWriter
from tests.unit.advantage_trainer.test_train_step_action import _backbone

ACTS = ["go", "look", "take pen", "open"]


class _CharTok:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 256 for c in text]


def _sample(game, forced_turn=None, action=0, n_dps=4):
    """Turns before and at the forced one read the same text; what follows differs by action."""
    g = int(game[1:])
    ids = []
    for k in range(n_dps):
        same = forced_turn is None or k < forced_turn
        ids += [(20 + 7 * g + 3 * k) % 256] + [(90 + k if same else 120 + 5 * action + k) % 256] * 2
    dps = [
        DecisionPoint(
            response_start=3 * k + 1, response_end=3 * k + 3, admissible_actions=ACTS,
            executed_action_idx=action if k == forced_turn else k % 2,
        )
        for k in range(n_dps)
    ]
    return TrainingSample(
        prompt_ids=[3, 4, 5 + g], prompt_mask=[False] * 3, completion_ids=ids, completion_mask=[True] * len(ids),
        completion_logprobs=[0.0] * len(ids), completion_temperatures=[1.0] * len(ids), decision_points=dps,
    )


def _records(games=("g1", "g2", "g3"), turns=(0, 2), replays=2):
    out = []
    for g in games:
        out.append(BranchRecord(samples=[_sample(g)], reward=1.0, is_truncated=False, game_id=g, trunk_id=f"{g}-t0"))
        for t in turns:
            for a in range(len(ACTS)):
                for r in range(replays):
                    out.append(
                        BranchRecord(
                            samples=[_sample(g, t, a)], reward=float((a + r + t) % 2), is_truncated=False,
                            label_from_dp=t, root_dp=t, root_forced=True, game_id=g, trunk_id=f"{g}-t0",
                            branch_id=f"{g}-{t}-{a}-{r}", root_turn=t, action_source="own", block_source="sampled",
                        )
                    )
    return out


def _file(tmp_path, records=None, name="r.msgpack"):
    path = tmp_path / name
    with RecordWriter(path) as w:
        for r in records or _records():
            w.write(r)
    return path


def _random_backbone():
    # fresh adapters and heads are zero, so they would pass no gradient to each other
    bb = _backbone()
    torch.manual_seed(5)
    with torch.no_grad():
        for n, p in bb.named_parameters():
            if "lora_" in n:
                p.copy_(torch.randn_like(p) * 0.1)
            elif "head" in n:
                p.copy_(torch.randn_like(p))
    return bb


def _grads(bb):
    return {n: p.grad.clone() for n, p in bb.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}


def test_all_actions_of_a_state_become_one_reading(tmp_path):
    rows = BranchedDataset(_file(tmp_path), forced_step_only=True)
    ds = ReadOnceDataset(rows)
    # 3 games x 2 forced states, plus 3 trajectories
    assert len(rows) == 3 * (1 + 2 * 4 * 2) and len(ds) == 3 * 2 + 3
    assert ds.counts() == {"forced_states": 6, "trunk": 3, "later_turns": 0}
    assert sum(it.weight for it in ds.items) == pytest.approx(len(rows))
    for it, (kind, _) in zip(ds.items, ds.strata):
        assert len(it.targets) == (8 if kind == 0 else 4) and it.provenance == ("branch" if kind == 0 else "trunk")
        assert max(t[0] for t in it.targets) == len(it.token_ids)


@pytest.mark.parametrize("forced_step_only", [True, False])  # False: the forced step is split off
def test_gradients_equal_the_row_by_row_trainer(tmp_path, forced_step_only):
    rows = BranchedDataset(_file(tmp_path), forced_step_only=forced_step_only)
    ds = ReadOnceDataset(rows)
    bb, tok, n = _random_backbone(), _CharTok(), len(rows)
    old = [value_regression_backward(bb, [rows[i]], tok, 1.0 / n, torch.device("cpu")) for i in range(n)]
    g_old = _grads(bb)
    bb.zero_grad()
    new = [value_regression_backward_read_once(bb, it, tok, 1.0 / n, torch.device("cpu")) for it in ds.items]
    g_new = _grads(bb)
    for leg in (0, 1):
        assert sum(x[leg] for x in new) == pytest.approx(sum(x[leg] for x in old), rel=1e-5)
    assert g_old.keys() == g_new.keys()
    # both networks, adapters and heads, are in the comparison
    for part in ("lora_A.0", "lora_B.0", "lora_A.1", "lora_B.1", "v_head", "q_plus_head"):
        assert any(part in k for k in g_old), part
    for k in g_old:
        assert (g_new[k] - g_old[k]).abs().max() / g_old[k].abs().max() < 1e-4, k


def _targets(ds):
    return [(tuple(it.token_ids), t) for it in ds.items for t in it.targets]


def test_thinned_later_turns_keep_the_objective_over_the_passes(tmp_path):
    rows = BranchedDataset(_file(tmp_path), forced_step_only=False)
    full, thin = ReadOnceDataset(rows), ReadOnceDataset(rows, [4], seed=1)
    later = full.counts()["later_turns"]
    assert later == 48 and thin.counts() == {**full.counts(), "later_turns": 12}
    total: dict = {}
    seen = []
    for epoch in range(4):
        thin.set_epoch(epoch)
        assert len(thin) == 6 + 3 + 12
        assert sum(it.weight for it in thin.items) == pytest.approx(len(rows), rel=0.05)
        for ids, (n, a, v, vw, q, qw) in _targets(thin):
            key = (ids, n, a, v, q)
            old = total.get(key, (0.0, 0.0))
            total[key] = (old[0] + vw / 4, old[1] + qw / 4)
        seen.append(sorted((tuple(i.token_ids), str(i.targets)) for i in thin.items if i.stratum[0] == 2))
    # over as many passes as parts, every target has had exactly its full weight
    want: dict = {}
    for ids, (n, a, v, vw, q, qw) in _targets(full):
        old = want.get((ids, n, a, v, q), (0.0, 0.0))
        want[(ids, n, a, v, q)] = (old[0] + vw, old[1] + qw)
    assert total.keys() == want.keys()
    for k in want:
        assert total[k] == pytest.approx(want[k]), k
    thin.set_epoch(4)
    assert sorted((tuple(i.token_ids), str(i.targets)) for i in thin.items if i.stratum[0] == 2) == seen[0]
    with pytest.raises(ValueError, match="dealt"):
        ReadOnceDataset(rows, [49])


def test_even_batches_use_everything_once_with_the_same_mix():
    strata = [0] * 20 + [1] * 80
    batches = list(tr._even_batches(strata, 10, seed=3))
    assert sorted(i for b in batches for i in b) == list(range(100))
    assert all(sum(strata[i] == 0 for i in b) in (1, 2, 3) for b in batches)
    assert batches == list(tr._even_batches(strata, 10, seed=3)) != list(tr._even_batches(strata, 10, seed=4))


def _config(tmp_path, path, out="out", **kw):
    data = dict(path=path, kind="branched", batch_size=3, forced_step_only=True, read_once=True)
    data.update(kw.pop("data", {}))
    return WarmStartTrainConfig(
        model=ValueNetworkConfig(base_model_name="tiny", lora=LoRAConfig(rank=8, alpha=16.0, dropout=0.0), polyak_tau=0.005),
        data=WarmStartDataConfig(**data), max_epochs=kw.pop("max_epochs", 2), ckpt_every_steps=1,
        output_dir=tmp_path / out, **kw,
    )


def test_resume_takes_up_the_right_part_of_the_thinned_turns(tmp_path):
    path, tok = _file(tmp_path), _CharTok()
    data = {"forced_step_only": False, "thin_later_turns": 4, "batch_size": 7}
    one = _backbone()
    tr.train(_config(tmp_path, path, "a", data=data, lr_decay="none"), backbone=one, tokenizer=tok)
    tr.train(_config(tmp_path, path, "b", data=data, max_epochs=1), backbone=_backbone(), tokenizer=tok)
    two = _backbone()
    s = tr.train(_config(tmp_path, path, "b", data=data), backbone=two, tokenizer=tok)
    assert s["readings"] == {"forced_states": 6, "trunk": 3, "later_turns": 12} and len(s["epochs"]) == 2
    for (n, a), (_, b) in zip(one.named_parameters(), two.named_parameters()):
        assert torch.allclose(a, b, atol=1e-6), n


def test_train_learns_and_resumes_at_the_exact_batch(tmp_path, monkeypatch):
    path, tok = _file(tmp_path), _CharTok()
    full = _backbone()
    s = tr.train(_config(tmp_path, path), backbone=full, tokenizer=tok)
    assert s["n_samples"] == 51 and s["n_readings"] == 9 and s["n_games"] == 3 and s["final"]["steps"] == 3
    by = s["final"]["by_provenance"]
    assert by["trunk"]["n_samples"] == pytest.approx(3) and by["branch"]["n_samples"] == pytest.approx(48)

    real, calls = tr.value_regression_backward_read_once, {"n": 0}

    def dies(*a):
        calls["n"] += 1
        if calls["n"] == 5:  # inside the second batch
            raise KeyboardInterrupt
        return real(*a)

    monkeypatch.setattr(tr, "value_regression_backward_read_once", dies)
    with pytest.raises(KeyboardInterrupt):
        tr.train(_config(tmp_path, path, "cut"), backbone=_backbone(), tokenizer=tok)
    monkeypatch.setattr(tr, "value_regression_backward_read_once", real)
    again = _backbone()
    s2 = tr.train(_config(tmp_path, path, "cut"), backbone=again, tokenizer=tok)
    assert s2["final"]["l_q"] == pytest.approx(s["final"]["l_q"], rel=1e-5)
    for (n, a), (_, b) in zip(full.named_parameters(), again.named_parameters()):
        assert torch.allclose(a, b, atol=1e-6), n


def test_a_copy_of_the_weights_is_kept_after_each_pass(tmp_path):
    cfg = _config(tmp_path, _file(tmp_path), max_epochs=3, milestone_each_pass=True, milestone_contrast=False)
    tr.train(cfg, backbone=_backbone(), tokenizer=_CharTok())
    kept = sorted(p.name for p in (tmp_path / "out/milestones/checkpoints").iterdir())
    assert kept == ["step_3", "step_6", "step_9"]
    assert all((tmp_path / f"out/milestones/checkpoints/{k}/trainer/value_state.pt").exists() for k in kept)


def test_only_the_listed_games_are_trained_on(tmp_path):
    path, games = _file(tmp_path), tmp_path / "games.json"
    games.write_text(json.dumps(["g1", "g3"]))
    s = tr.train(_config(tmp_path, path, max_epochs=1, data={"games_path": games}), backbone=_backbone(), tokenizer=_CharTok())
    assert s["n_games"] == 2 and s["n_samples"] == 34
    games.write_text(json.dumps(["g1", "g9"]))
    with pytest.raises(ValueError, match="1 of the 2 games"):
        tr.train(_config(tmp_path, path, "o2", data={"games_path": games}), backbone=_backbone(), tokenizer=_CharTok())


def test_the_options_need_branched_data(tmp_path):
    with pytest.raises(ValueError, match="thin_later_turns needs"):
        WarmStartDataConfig(path=tmp_path / "x", kind="branched", thin_later_turns=2)
    with pytest.raises(ValueError, match="read_once"):
        WarmStartDataConfig(path=tmp_path / "x", kind="warmstart", read_once=True)
