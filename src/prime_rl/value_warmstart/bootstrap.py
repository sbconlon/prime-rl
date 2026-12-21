"""n-step targets in the warm start: V-hat is a frozen copy of the run's own V.

The warm start regresses V and Q+ on the final result of each recorded game. With
`n_step` set, a pass from `bootstrap_from_epoch` on uses the n-step return of RL
training instead (n_step_return_action_level): the value V-hat gives the state n
turns later in the same recorded game, or the real result where the game ends
within n turns.

V-hat is the run's own V as it stood at the end of the pass before. One forward-only
sweep before the pass scores every state whose value that pass needs; the numbers
are written to output_dir/bootstrap/epoch_<e>.json. A resumed job reads that file:
the weights it resumes with are later ones and must not be used. A run that starts
over removes the files of the earlier attempt.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch


def _batches(want: dict[int, list[int]], max_rows: int, max_tokens: int) -> list[list[int]]:
    """Units of similar length together; a batch holds at most max_rows rows and
    max_tokens padded tokens (one row is always allowed)."""
    order = sorted(want, key=lambda u: (max(want[u]), u))
    out: list[list[int]] = []
    batch: list[int] = []
    for u in order:
        # ascending lengths: the newest row is the longest, so it sets the padded size
        if batch and (len(batch) >= max_rows or (len(batch) + 1) * max(want[u]) > max_tokens):
            out.append(batch)
            batch = []
        batch.append(u)
    if batch:
        out.append(batch)
    return out


@torch.no_grad()
def sweep_v(
    backbone,
    units: list[np.ndarray],
    want: dict[int, list[int]],
    device,
    *,
    max_rows: int = 16,
    max_tokens: int = 32_000,
    on_batch=None,
) -> dict[tuple[int, int], float]:
    """V of the current weights after the first `length` tokens of unit u, for every
    (u, length) in `want`. No gradient; the weights and the train / eval mode are left
    as they are, so the number is the one the training forward reads for that context.

    Rows are padded on the right. V reads causally, so the padding cannot reach a
    position before it. A batch that does not fit in memory is split in two.
    """

    def run(batch: list[int]) -> dict[tuple[int, int], float]:
        width = max(max(want[u]) for u in batch)
        ids = torch.zeros((len(batch), width), dtype=torch.long, device=device)
        for b, u in enumerate(batch):
            n = min(width, len(units[u]))
            ids[b, :n] = torch.from_numpy(units[u][:n].astype(np.int64)).to(device)
        too_large = False
        try:
            v_all, cache = backbone.forward_v_all_positions(ids)
            del cache
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            too_large = True
        if too_large:
            # outside the except block: there the failed pass would still hold its memory
            del ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            half = len(batch) // 2
            return {**run(batch[:half]), **run(batch[half:])}
        v_all = v_all.float().cpu()
        return {(u, n): float(v_all[b, n - 1]) for b, u in enumerate(batch) for n in want[u]}

    for u, lengths in want.items():
        if not lengths or min(lengths) < 1 or max(lengths) > len(units[u]):
            raise ValueError(f"unit {u}: lengths {lengths} outside 1..{len(units[u])}")
    out: dict[tuple[int, int], float] = {}
    batches = _batches(want, max_rows, max_tokens)
    for i, batch in enumerate(batches):
        out.update(run(batch))
        if on_batch is not None:
            on_batch(i + 1, len(batches))
    return out


def table_path(output_dir: Path, epoch: int) -> Path:
    return Path(output_dir) / "bootstrap" / f"epoch_{epoch}.json"


def write_table(path: Path, payload: dict) -> None:
    """Whole file or nothing: a job killed while writing must not leave half a table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def read_table(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)
