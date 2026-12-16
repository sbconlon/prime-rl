"""Rank value networks by gain per state (decided 2026-12-15).

Gain = the sum over labelled actions of push x win rate, averaged over the scored
states whose context still holds the task. Two networks are compared on the SAME
states, and whole games are resampled, because the states of one game are not
independent. Harm, catch and lift remain the pass line; they are only listed here.

    python -m prime_rl.value_warmstart.push_compare base=a.json 01-rank=b.json ...

The first file is the one the others are compared with.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from prime_rl.value_warmstart.push_eval import rows_by_task


def _by_state(rows: list[dict]) -> dict[tuple, dict]:
    rows = [r for r in rows_by_task(rows)["in_context"] if r.get("scored")]
    if any(r.get("gain") is None for r in rows):
        raise ValueError("rows without a gain: score them again, or re-read them with rows_from")
    out = {(r["game_id"], r["trunk_id"], int(r["turn"])): r for r in rows}
    if len(out) != len(rows):
        raise ValueError("the same state appears twice")
    return out


def compare(rows: list[dict], base: list[dict], *, bootstrap: int = 2000, seed: int = 0) -> dict:
    """Gain of `rows` minus gain of `base`, state by state, with a 95 % interval.

    Refuses two scorings of different states or of different truths: the difference
    would then not be about the networks."""
    a, b = _by_state(rows), _by_state(base)
    if a.keys() != b.keys():
        raise ValueError(f"different states: {len(a.keys() - b.keys())} only here, {len(b.keys() - a.keys())} only in base")
    if not a:
        raise ValueError("no scored state with the task in context")
    if any(a[k]["rates"] != b[k]["rates"] for k in a):
        raise ValueError("the two scorings use different win rates")
    per_game: dict[str, list[float]] = defaultdict(list)
    for k in sorted(a):
        per_game[k[0]].append(a[k]["gain"] - b[k]["gain"])
    games = sorted(per_game)
    diffs = [x for g in games for x in per_game[g]]
    rng = random.Random(seed)
    means = []
    for _ in range(bootstrap if len(games) > 1 else 0):
        xs = [x for g in rng.choices(games, k=len(games)) for x in per_game[g]]
        means.append(sum(xs) / len(xs))
    means.sort()
    ci = [means[int(0.025 * (len(means) - 1))], means[int(round(0.975 * (len(means) - 1)))]] if means else None
    return {
        "gain": sum(r["gain"] for r in a.values()) / len(a),
        "base_gain": sum(r["gain"] for r in b.values()) / len(b),
        "difference": sum(diffs) / len(diffs),
        "interval95": ci,
        "clear": None if ci is None else (ci[0] > 0 or ci[1] < 0),
        "states": len(a),
        "games": len(games),
    }


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2 or any("=" not in a for a in args):
        raise SystemExit(__doc__)
    loaded = []
    for arg in args:
        name, path = arg.split("=", 1)
        loaded.append((name, json.loads(Path(path).read_text(encoding="utf-8"))))
    base_name, base = loaded[0]
    lines = []
    for name, payload in loaded:
        c = compare(payload["states"], base["states"])
        inc = payload["by_task"]["in_context"]
        rates = " / ".join("n/a" if inc[k]["rate"] is None else f"{100 * inc[k]['rate']:.0f}" for k in ("harm", "catch", "lift"))
        diff = "the base" if name == base_name else (
            f"{100 * c['difference']:+.1f} [{100 * c['interval95'][0]:+.1f}, {100 * c['interval95'][1]:+.1f}]"
            f"{' clear' if c['clear'] else ''}" if c["interval95"] else f"{100 * c['difference']:+.1f}"
        )
        lines.append((c["gain"], f"{name:<20} gain {100 * c['gain']:5.1f}   vs {base_name}: {diff}   harm / catch / lift {rates}"))
    for _, line in sorted(lines, reverse=True):
        print(line)


if __name__ == "__main__":
    main()
