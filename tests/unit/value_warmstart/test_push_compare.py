"""Ranking by gain per state: paired by state, resampled by game."""

from __future__ import annotations

import pytest

from prime_rl.value_warmstart.push_compare import compare
from prime_rl.value_warmstart.push_eval import summarize


def _rows(gain_of, games=12, turns=3, **extra):
    return [
        {
            "game_id": f"g{g}", "trunk_id": f"g{g}-t0", "turn": t, "scored": True, "task_in_context": True,
            "kind": "unclear", "rates": {"a": 1.0, "b": 0.0}, "gain": gain_of(g, t), **extra,
        }
        for g in range(games)
        for t in range(turns)
    ]


def test_a_better_network_is_clear_and_an_equal_one_is_not():
    base = _rows(lambda g, t: 0.05 * g)
    up = compare(_rows(lambda g, t: 0.05 * g + 0.1 + 0.01 * (g % 2)), base)
    assert up["difference"] == pytest.approx(0.105) and up["clear"] is True
    assert (up["states"], up["games"]) == (36, 12)
    # pairing: the games differ a lot from each other, the networks by a constant
    assert up["interval95"][1] - up["interval95"][0] < 0.02
    noise = compare(_rows(lambda g, t: 0.05 * g + (0.1 if g % 2 else -0.1)), base)
    assert noise["difference"] == pytest.approx(0.0, abs=1e-9) and noise["clear"] is False


def test_states_without_the_task_and_unscored_ones_do_not_count():
    good, base = _rows(lambda g, t: 0.2), _rows(lambda g, t: 0.1)
    for rows, gain in ((good, 9.0), (base, -9.0)):
        rows.append(dict(rows[0], turn=14, task_in_context=False, gain=gain))
        rows.append(dict(rows[0], turn=13, scored=False, gain=None))
    out = compare(good, base)
    assert out["states"] == 36 and out["difference"] == pytest.approx(0.1)


def test_scorings_that_cannot_be_compared_are_refused():
    base = _rows(lambda g, t: 0.1)
    with pytest.raises(ValueError, match="different states"):
        compare(base[:-1], base)
    with pytest.raises(ValueError, match="different win rates"):
        compare(_rows(lambda g, t: 0.1, rates={"a": 0.5, "b": 0.0}), base)
    with pytest.raises(ValueError, match="without a gain"):
        compare(_rows(lambda g, t: None), base)


def test_summary_carries_the_gain_with_its_interval():
    out = summarize(_rows(lambda g, t: 0.01 * g), bootstrap=200)
    lo, hi = out["gain_interval95"]
    assert out["gain_per_state"] == pytest.approx(0.055) and lo < 0.055 < hi
