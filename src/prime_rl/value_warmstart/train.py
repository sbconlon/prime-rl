"""Offline warm-start training (Phase 3).

Loads ValueNetworkBackbone from the SFT base, runs SFT-style epochs over the
warm-start dataset using the shared V/Q+ regression legs (byte-identical to the
online Advantage Trainer), seeds V_target = V, and saves a weights-only
value_state.pt at step 0. See phase-03-training-pipeline.md.

Branched dataset (plan branched-dataset Phase 3): `data.kind = "branched"` reads
BranchRecords through BranchedDataset (pre-root prefix unlabelled, forced root
labels Q+ only), excludes held-out games, logs the losses split by provenance
(trunk vs branch episodes), and writes holdout.json + summary.json next to the
checkpoint.

Resume: every ckpt_every_steps optimizer steps and at each epoch end a full
checkpoint (trainable weights + optimizer state, step = global optimizer step)
is written under output_dir/resume, keeping only the latest, with the running
epoch's loss sums in resume/progress.json. With config.resume (default) a run
that finds one continues at the exact batch (the per-epoch shuffle depends only
on seed + epoch) and trains up to max_epochs in total, so a walltime-killed job
is simply resubmitted. The weights-only value_state.pt at checkpoints/step_0
(what the RL run and the gate read) is refreshed at every checkpoint.

Milestones (config.milestone_every_steps): a permanent weights-only copy under
output_dir/milestones, and with milestone_contrast the held-out contrast pairs
scored by the current Q+ (gate/contrast_step<N>.json, milestones/curve.jsonl).
Job 755044 reached its best losses in the first 2,000 steps, then degraded, and
the rolling resume checkpoints had already deleted the good states; the loss
alone also said nothing about the gate metric.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import torch
from transformers import AutoModel, AutoTokenizer

from prime_rl.advantage_trainer._prof import set_request_id
from prime_rl.advantage_server.action_advantage import tokenize_action
from prime_rl.advantage_trainer.ckpt import AdvantageCheckpointManager, load_warm_start
from prime_rl.configs.trainer import CheckpointConfig
from prime_rl.advantage_trainer.shared import (
    MasterWeightAdamW,
    setup_value_optimizer,
    value_regression_backward,
    value_regression_backward_read_once,
)
from prime_rl.configs.value_warmstart import WarmStartTrainConfig
from prime_rl.orchestrator.value_networks import ValueNetworkBackbone
from prime_rl.utils.config import cli
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.value_warmstart.contrast_eval import (
    build_q_fn,
    contrast_pairs,
    holdout_records,
    score_pairs,
)
from prime_rl.value_warmstart.data import BranchedDataset, ReadOnceDataset, WarmStartDataset

PROVENANCES = ("trunk", "branch")


def _shuffled_batches(n: int, batch_size: int, seed: int) -> Iterator[list[int]]:
    """Indices for one epoch: a fresh shuffle split into batches of `batch_size`."""
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator).tolist()
    for start in range(0, n, batch_size):
        yield perm[start : start + batch_size]


def _even_batches(strata: list, batch_size: int, seed: int) -> Iterator[list[int]]:
    """Like _shuffled_batches, but every stratum is spread evenly over the epoch, so
    each batch holds close to the same mix. With few, heavy readings (one state with
    all its actions) a plain shuffle gives some batches three and others none."""
    generator = torch.Generator().manual_seed(seed)
    keyed: list[tuple[float, int]] = []
    for s in sorted(set(strata)):
        members = [i for i, x in enumerate(strata) if x == s]
        order = torch.randperm(len(members), generator=generator).tolist()
        offset = float(torch.rand(1, generator=generator))
        keyed += [((rank + offset) / len(members), members[j]) for rank, j in enumerate(order)]
    perm = [i for _, i in sorted(keyed)]
    for start in range(0, len(perm), batch_size):
        yield perm[start : start + batch_size]


def _load_holdout_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    with open(path) as f:
        ids = json.load(f)
    if not isinstance(ids, list):
        raise ValueError(f"holdout_ids_path {path} must hold a JSON list of game ids.")
    return {str(i) for i in ids}


def _load_dataset(config: WarmStartTrainConfig):
    """The dataset for config.data.kind, plus its per-sample provenance list and
    the held-out game ids (empty for the single-action kind)."""
    if config.data.kind == "branched":
        only = None if config.data.games_path is None else _load_holdout_ids(config.data.games_path)
        ds = BranchedDataset(
            config.data.path,
            holdout_ids=_load_holdout_ids(config.data.holdout_ids_path),
            include_holdout=config.data.include_holdout,
            min_p_accept=config.data.min_p_accept,
            forced_step_only=config.data.forced_step_only,
            extra=[(e.path, e.forced_step_only) for e in config.data.extra],
            only_games=only,
            next_obs_tokens=config.next_observation_tokens if config.next_observation_passes else 0,
        )
        if only is not None and ds.game_ids != only:
            raise ValueError(f"{len(only - ds.game_ids)} of the {len(only)} games in games_path are not in the data")
        return ds, list(ds.provenance), sorted(ds.holdout_game_ids)
    ds = WarmStartDataset(config.data.path)
    return ds, ["trunk"] * len(ds), []


def _group_by_provenance(
    chunk_idx: list[int], provenance: list[str]
) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i in chunk_idx:
        groups[provenance[i]].append(i)
    return groups


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def lr_scale(
    step: int, warmup_steps: int, total_steps: int, decay: str = "none", final_scale: float = 0.1
) -> float:
    """Multiplier on the base learning rates at optimizer step `step` (0-based):
    linear warmup over the first warmup_steps, then `decay` (cosine or linear)
    down to final_scale at the last step, total_steps - 1."""
    warm = min(1.0, (step + 1) / warmup_steps) if warmup_steps else 1.0
    if decay == "none" or total_steps - 1 <= warmup_steps:
        return warm
    frac = min(1.0, max(0.0, (step - warmup_steps) / (total_steps - 1 - warmup_steps)))
    shape = 0.5 * (1.0 + math.cos(math.pi * frac)) if decay == "cosine" else 1.0 - frac
    return warm * (final_scale + (1.0 - final_scale) * shape)


# One reading can hold 4,000 tokens to predict, each over the whole vocabulary. It is then split, and
# the context read again for each group: the loss is a sum, so the gradient stays the same.
NEXT_OBS_TOKENS_AT_ONCE = 1536


def _in_groups(next_obs: list, limit: int) -> list[list]:
    """The observations in order, in groups of at most `limit` tokens (one that is longer stands alone)."""
    groups: list[list] = []
    room = 0
    for item in next_obs:
        if not groups or len(item[2]) > room:
            groups.append([])
            room = limit
        groups[-1].append(item)
        room -= len(item[2])
    return groups


def pretrain_next_observation(config: WarmStartTrainConfig, backbone, tokenizer, dataset: ReadOnceDataset, device) -> None:
    """Stage one of testbed architecture 7: Q+'s adapter alone learns to predict what follows an
    action, over the same readings as the values. Every token counts the same. The result is kept
    in output_dir/next_observation; when it is there, it is loaded instead.

    With next_observation_context (split adapters) the adapter that reads the context, V's, is
    trained by the same loss. Each adapter is a group of its own, so each is clipped on its own,
    as in the value passes."""
    logger = get_logger()
    folder = Path(config.output_dir) / "next_observation"
    keeper = AdvantageCheckpointManager(folder, CheckpointConfig(skip_optimizer=True))
    if config.resume and (folder / "done").exists():
        load_warm_start(backbone, keeper.get_ckpt_path(0) / "value_state.pt")
        logger.info(f"Next observation: already trained, loaded from {folder}")
        return
    # Q+'s adapter first: the logged norm and coherence of group 0 stay comparable between runs.
    slots = (1, 0) if config.next_observation_context else (1,)
    optimizer = MasterWeightAdamW(
        [
            {
                "params": [
                    p for n, p in backbone.named_parameters() if n.endswith((f".lora_A.{k}", f".lora_B.{k}"))
                ],
                "lr": config.next_observation_learning_rate,
            }
            for k in slots
        ]
    )
    passes, size = config.next_observation_passes, config.data.batch_size
    per_pass = -(-len(dataset) // size)
    total = passes * per_pass
    backbone.train()
    step, curve = 0, []
    sums = {"loss": 0.0, "tokens": 0, "right": 0, "observations": 0, "norm": 0.0, "steps": 0}
    for epoch in range(passes):
        dataset.set_epoch(epoch)
        tokens_per_batch = sum(len(o) for r in dataset.items for _, _, o in r.next_obs) / per_pass
        if not tokens_per_batch:
            raise ValueError("next_observation_passes: no target is followed by an observation")
        # another order than the values' passes
        for batch in _even_batches(dataset.strata, size, config.seed + 1000 + epoch):
            rate = config.next_observation_learning_rate * lr_scale(
                step, config.warmup_steps, total, config.lr_decay, config.lr_final_scale
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = rate
            backbone.zero_grad(set_to_none=True)
            for reading, group in (
                (dataset[i], g) for i in batch for g in _in_groups(dataset[i].next_obs, NEXT_OBS_TOKENS_AT_ONCE)
            ):
                lengths, actions, obs = zip(*group)
                loss, n, right = backbone.next_observation_loss(
                    torch.tensor(reading.token_ids, device=device),
                    [torch.tensor(tokenize_action(tokenizer, a)) for a in actions],
                    [torch.tensor(o) for o in obs],
                    list(lengths),
                )
                (loss / tokens_per_batch).backward()
                for k, x in (("loss", float(loss)), ("tokens", n), ("right", right), ("observations", len(obs))):
                    sums[k] += x
            sums["norm"] = max(sums["norm"], *optimizer.step(max_grad_norm=config.max_grad_norm))
            step += 1
            sums["steps"] += 1
            if sums["steps"] == (config.ckpt_every_steps or 100) or step == total:
                curve.append({
                    "step": step,
                    "loss_per_token": sums["loss"] / max(1, sums["tokens"]),
                    "all_right": sums["right"] / max(1, sums["observations"]),
                })
                logger.info(
                    f"next observation: step {step}/{total} loss per token={curve[-1]['loss_per_token']:.4f} "
                    f"observations without an error={curve[-1]['all_right']:.3f} of {sums['observations']} "
                    f"| max grad norm={sums['norm']:.3g} coherence={optimizer.coherence()[0]:.3f} lr={rate:.2e}"
                )
                sums = dict.fromkeys(sums, 0)
    backbone.zero_grad(set_to_none=True)
    keeper.save(step=0, backbone=backbone, optimizer=optimizer)
    _write_json(folder / "curve.json", {"curve": curve})
    (folder / "done").write_text("ok\n")
    logger.success(f"Next observation: {step} steps done, weights kept under {folder}")


def constant_baselines(dataset) -> dict:
    """What a network that has learned nothing scores: the loss of the best
    constant prediction for each leg, in the trainer's own weighting (mean over
    samples of the per-sample mean squared error over its decision points, a
    masked leg counting as zero). Every logged loss should be read against it:
    job 756302 sat at this level for 2,600 steps before anyone compared.
    Returns {"l_v": {"constant", "loss", "weight"}, "l_q": {...}}; weight is the
    mean unmasked weight per sample (below 1 for V: forced roots carry no V target)."""
    n = len(dataset)
    out: dict = {}
    for leg, target, weight in (("l_v", "v_target", "v_weight"), ("l_q", "q_plus_target", "q_weight")):
        rows: list[tuple[float, float]] = []
        for i in range(n):
            targets = dataset[i].decision_point_targets
            for t in targets:
                rows.append((float(getattr(t, weight)) / len(targets), float(getattr(t, target))))
        sw = sum(w for w, _ in rows)
        const = sum(w * g for w, g in rows) / sw if sw else 0.0
        loss = sum(w * (g - const) ** 2 for w, g in rows) / n if n else 0.0
        out[leg] = {"constant": const, "loss": loss, "weight": sw / n if n else 0.0}
    return out


def train(
    config: WarmStartTrainConfig,
    *,
    backbone: ValueNetworkBackbone | None = None,
    tokenizer=None,
) -> dict:
    """Run the warm-start regression. `backbone` / `tokenizer` may be injected
    (tests: the tiny CPU backbone); otherwise they are built from config.model.
    Returns the final summary dict (also written to output_dir/summary.json)."""
    logger = setup_logger(config.log.level)
    if config.model.split_adapters and not config.data.read_once:
        raise ValueError("model.split_adapters needs data.read_once")
    if config.next_observation_passes and not config.data.read_once:
        raise ValueError("next_observation_passes needs data.read_once = true")
    if config.next_observation_context and not (config.next_observation_passes and config.model.split_adapters):
        raise ValueError("next_observation_context needs next_observation_passes and model.split_adapters")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.bfloat16
    else:
        device = torch.device("cpu")
        dtype = torch.float32

    # The adapters start from random numbers: without this, two runs with one seed differ.
    torch.manual_seed(config.seed)
    if backbone is None:
        logger.info(
            f"Loading value backbone from {config.model.base_model_name} "
            f"(device={device}, dtype={dtype})"
        )
        base = AutoModel.from_pretrained(config.model.base_model_name, dtype=dtype)
        backbone = ValueNetworkBackbone(
            base,
            lora_config=config.model.lora,
            polyak_tau=config.model.polyak_tau,
            split_adapters=config.model.split_adapters,
        ).to(device=device, dtype=dtype)
    else:
        device = next(backbone.parameters()).device
    if backbone.split_adapters != config.model.split_adapters:
        raise ValueError("the injected backbone and the config disagree about model.split_adapters")
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(config.model.base_model_name)
    # float32 master weights + float32 AdamW state: with bfloat16 parameters the
    # second-moment decay rounds away and spikes lower the learning rate for good.
    # head_learning_rate set: the two value heads get their own groups (3 and 4).
    optimizer = setup_value_optimizer(
        backbone,
        config.v_learning_rate,
        config.q_plus_learning_rate,
        fp32_master=True,
        head_lr=config.head_learning_rate,
    )

    dataset, provenance, holdout_ids = _load_dataset(config)
    logger.info(
        f"Loaded {len(dataset)} {config.data.kind} samples from {config.data.path} "
        f"(trunk={provenance.count('trunk')} branch={provenance.count('branch')} "
        f"holdout_games={len(holdout_ids)})"
    )
    if len(dataset) == 0:
        raise ValueError(f"Warm-start dataset at {config.data.path} is empty.")
    _write_json(Path(config.output_dir) / "holdout.json", {"game_ids": holdout_ids})
    baselines = constant_baselines(dataset)
    logger.info(
        "Free baseline (best constant prediction = a network that has learned nothing): "
        f"l_v={baselines['l_v']['loss']:.4f} l_q={baselines['l_q']['loss']:.4f}"
    )
    # Read each context once: the loop below then walks over readings. `rows` stays
    # the sample-level dataset, which the summary describes.
    rows = dataset
    read_once = config.data.read_once
    if read_once:
        thin = [config.data.thin_later_turns, *(e.thin_later_turns for e in config.data.extra)]
        dataset = ReadOnceDataset(rows, thin, config.seed)
        logger.info(
            f"Read once: {len(rows)} samples -> {len(dataset)} readings a pass {dataset.counts()} "
            f"(later turns thinned by {thin})"
        )

    def _batches(epoch: int) -> Iterator[list[int]]:
        if read_once:
            dataset.set_epoch(epoch)
            return _even_batches(dataset.strata, config.data.batch_size, config.seed + epoch)
        return _shuffled_batches(len(dataset), config.data.batch_size, config.seed + epoch)

    # Checkpointing. Two artifacts, both written at every checkpoint (every
    # config.ckpt_every_steps optimizer steps and at each epoch end):
    #   - checkpoints/step_0/trainer/value_state.pt: weights only, V_target = V. This
    #     is what the RL run, the gate and contrast_eval read. Overwritten each time.
    #   - resume/checkpoints/step_<global step>/: weights + optimizer, latest only, and
    #     resume/progress.json with the running epoch's loss sums.
    # A walltime-killed job resubmitted with the same command continues at the exact
    # batch: the per-epoch shuffle depends only on (seed, epoch), so skipping the
    # first k batches of the interrupted epoch reproduces the rest of its order.
    ckpt_manager = AdvantageCheckpointManager(config.output_dir, CheckpointConfig(skip_optimizer=True))
    resume_dir = Path(config.output_dir) / "resume"
    resume_manager = AdvantageCheckpointManager(
        resume_dir, CheckpointConfig(skip_optimizer=False, keep_last=config.resume_keep_last)
    )
    progress_path = resume_dir / "progress.json"
    n_batches_per_epoch = -(-len(dataset) // config.data.batch_size)
    total_steps = config.max_epochs * n_batches_per_epoch
    # Read once: every sample counts the same over the epoch, whatever batch it is in.
    samples_per_batch = len(rows) / n_batches_per_epoch
    shape = {"n_samples": len(dataset), "batch_size": config.data.batch_size, "seed": config.seed}

    global_step = 0
    progress: dict = {}
    if config.resume and resume_manager.ckpt_steps:
        last = resume_manager.ckpt_steps[-1]
        if progress_path.exists():
            with open(progress_path) as f:
                progress = json.load(f)
        if progress and {k: progress.get(k) for k in shape} != shape:
            raise ValueError(
                f"Cannot resume from {resume_dir}: it was written for "
                f"{ {k: progress.get(k) for k in shape} }, this run has {shape}. Use the same dataset, "
                "filters, batch size and seed, or pass resume=False (or another output_dir)."
            )
        global_step = resume_manager.load(last, backbone, optimizer)
        optimizer.sync_from_params()  # masters follow the weights just loaded
        if progress.get("global_step") != global_step:
            progress = {}  # killed between the checkpoint and its sidecar: the epoch's sums restart
        logger.info(
            f"Resuming at optimizer step {global_step}/{total_steps} "
            f"(epoch {global_step // n_batches_per_epoch}, batch {global_step % n_batches_per_epoch}"
            f"/{n_batches_per_epoch}) from {resume_manager.get_ckpt_path(last)}"
        )
    if config.next_observation_passes and global_step == 0:
        logger.info(
            f"Next observation first: {config.next_observation_passes} passes"
            + (", the context adapter is trained too" if config.next_observation_context else "")
            + f"; {rows.n_without_next_obs} targets are followed by none"
        )
        pretrain_next_observation(config, backbone, tokenizer, dataset, device)
        optimizer.sync_from_params()  # the masters follow the weights just trained
    start_epoch, start_batch = divmod(global_step, n_batches_per_epoch)
    backbone.train()
    summary: dict = {
        "dataset_kind": config.data.kind,
        "dataset_path": str(config.data.path),
        "n_samples": len(rows),
        "read_once": read_once,
        "n_readings": len(dataset) if read_once else None,
        "readings": dataset.counts() if read_once else None,
        "n_games": len(rows.game_ids) if config.data.kind == "branched" else None,
        "n_samples_by_provenance": {p: provenance.count(p) for p in PROVENANCES},
        "holdout_game_ids": holdout_ids,
        "constant_baseline": baselines,
        "epochs": [],
    }
    if config.data.kind == "branched":
        summary["n_root_targets"] = rows.n_root_targets
        summary["n_dropped_empty_samples"] = rows.n_dropped_empty
        summary["dataset_sources"] = rows.sources
        for src in rows.sources:
            logger.info(
                f"  {src['path']}: {src['records']} records -> {src['samples']} samples, "
                f"{src['root_targets']} forced steps" + (" (forced step only)" if src["forced_step_only"] else "")
            )
    summary_path = Path(config.output_dir) / "summary.json"
    if start_epoch > 0 and summary_path.exists():
        # keep the completed epochs' records so summary.json stays cumulative
        with open(summary_path) as f:
            previous = json.load(f)
        summary["epochs"] = list(previous.get("epochs", []))[:start_epoch]
        if summary["epochs"]:
            summary["final"] = summary["epochs"][-1]
    if global_step >= total_steps:
        logger.info(f"Nothing to do: {global_step} optimizer steps completed, total {total_steps}")
        _write_json(summary_path, summary)
        return summary

    def _zero_prov() -> dict:
        return {p: {"l_v": 0.0, "l_q": 0.0, "n_samples": 0} for p in PROVENANCES}

    # Optimization guards (job 753932: the Q+ loss blew up at steps 500-600 with
    # no clipping, no warmup and lr 1e-3, and stayed at twice its earlier level).
    # Group order is fixed by setup_value_optimizer: V, Q+, V_target (lr 0).
    # With head_learning_rate: + the V head and the Q+ head (groups 3 and 4).
    base_lrs = [config.v_learning_rate, config.q_plus_learning_rate, 0.0]
    has_head_groups = config.head_learning_rate is not None
    if has_head_groups:
        base_lrs += [config.head_learning_rate, config.head_learning_rate]
    if len(base_lrs) != len(optimizer.param_groups):
        raise ValueError(
            f"optimizer has {len(optimizer.param_groups)} groups, the config implies {len(base_lrs)}"
        )
    clip = float(config.max_grad_norm) if config.max_grad_norm else float("inf")

    def _set_lrs(step_now: int) -> None:
        # Re-applied every step from the config: warmup and decay, and a learning rate
        # changed between jobs takes effect on resume (the checkpoint would restore the old one).
        scale = lr_scale(step_now, config.warmup_steps, total_steps, config.lr_decay, config.lr_final_scale)
        for group, base in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base * scale

    def _zero_window() -> dict:
        return {
            "max_l_v": 0.0, "max_l_q": 0.0, "sum_l_v": 0.0, "sum_l_q": 0.0, "n": 0,
            "max_gn_v": 0.0, "max_gn_q": 0.0, "max_gn_hv": 0.0, "max_gn_hq": 0.0, "clipped": 0,
        }

    window = _zero_window()

    def _save(step_now: int, epoch_now: int, batch_in_epoch: int, sums: dict) -> None:
        # Seed V_target = V exactly so the weights-only file is usable at any checkpoint.
        backbone.polyak_update_v_target(tau=1.0)
        ckpt_manager.save(step=0, backbone=backbone, optimizer=optimizer)
        resume_manager.save(step=step_now, backbone=backbone, optimizer=optimizer)
        resume_manager.maybe_clean()
        _write_json(
            progress_path,
            {**shape, "global_step": step_now, "epoch": epoch_now, "batch_in_epoch": batch_in_epoch, **sums},
        )

    # Milestones: permanent weights-only copies, and the held-out contrast pairs
    # scored by the current Q+ (the gate metric as a curve over training).
    milestone_every = int(config.milestone_every_steps)
    milestone_dir = Path(config.output_dir) / "milestones"
    gate_dir = Path(config.output_dir) / "gate"
    milestone_manager = None
    milestone_pairs: list = []
    if milestone_every or config.milestone_each_pass:
        milestone_manager = AdvantageCheckpointManager(milestone_dir, CheckpointConfig(skip_optimizer=True))
        if config.milestone_contrast and config.data.kind == "branched":
            ids = _load_holdout_ids(config.data.holdout_ids_path)
            milestone_pairs = contrast_pairs(
                holdout_records(config.data.path, ids),
                holdout_only=True,
                holdout_ids=ids,
                min_p_accept=config.data.min_p_accept,
            )
            if not milestone_pairs:
                logger.warning("milestone_contrast: no held-out contrast pairs; milestones keep weights only")
        logger.info(
            "Milestones "
            + " and ".join(
                ([f"every {milestone_every} optimizer steps"] if milestone_every else [])
                + (["after each pass"] if config.milestone_each_pass else [])
            )
            + f": weights kept under {milestone_dir}"
            + (f", {len(milestone_pairs)} held-out contrast pairs scored" if milestone_pairs else "")
        )
    last_ckpt_step = global_step

    def _milestone(step_now: int, epoch_now: int, run_l_v: float, run_l_q: float) -> None:
        milestone_manager.save(step=step_now, backbone=backbone, optimizer=optimizer)
        row: dict = {"step": step_now, "epoch": epoch_now, "running_l_v": run_l_v, "running_l_q": run_l_q}
        msg = f"milestone: step {step_now}/{total_steps} weights kept"
        if milestone_pairs:
            payload = score_pairs(milestone_pairs, build_q_fn(backbone, tokenizer, device))
            backbone.train()  # build_q_fn switched the backbone to eval mode
            payload["step"] = step_now
            payload["value_state"] = str(milestone_manager.get_ckpt_path(step_now))
            payload["dataset"] = str(config.data.path)
            _write_json(gate_dir / f"contrast_step{step_now}.json", payload)
            for k in (
                "accuracy", "accuracy_no_ties", "n_ties", "mean_margin", "n_pairs", "n_roots", "by_pair_kind"
            ):
                row[k] = payload[k]
            msg += (
                f" | contrast accuracy={payload['accuracy']:.3f} "
                f"(without ties {payload['accuracy_no_ties'] or 0.0:.3f}, ties {payload['n_ties']}) "
                f"mean margin={payload['mean_margin']:+.4f} over {payload['n_pairs']} pairs"
            )
        milestone_dir.mkdir(parents=True, exist_ok=True)
        with open(milestone_dir / "curve.jsonl", "a") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        logger.success(msg)

    def _maybe_milestone(
        step_now: int, epoch_now: int, run_l_v: float, run_l_q: float, end_of_pass: bool = False
    ) -> None:
        # Called after every checkpoint: due at the first checkpoint at or after each
        # multiple of milestone_every, and at the final step.
        nonlocal last_ckpt_step
        due = bool(milestone_every) and (
            step_now // milestone_every > last_ckpt_step // milestone_every or step_now >= total_steps
        )
        last_ckpt_step = step_now
        if due or (end_of_pass and config.milestone_each_pass):
            _milestone(step_now, epoch_now, run_l_v, run_l_q)

    for epoch in range(start_epoch, config.max_epochs):
        skip = start_batch if epoch == start_epoch else 0
        if skip and progress:
            epoch_l_v = float(progress.get("epoch_l_v", 0.0))
            epoch_l_q = float(progress.get("epoch_l_q", 0.0))
            by_prov = _zero_prov()
            for p, d in (progress.get("by_prov") or {}).items():
                if p in by_prov:
                    by_prov[p].update(d)
            n_batches = int(progress.get("n_batches", 0))
        else:
            epoch_l_v = epoch_l_q = 0.0
            by_prov = _zero_prov()
            n_batches = 0
        for b, batch_idx in enumerate(_batches(epoch)):
            if b < skip:
                continue
            set_request_id(str(global_step))
            _set_lrs(global_step)
            optimizer.zero_grad()
            b_l_v = b_l_q = 0.0
            for i in batch_idx if read_once else ():
                reading = dataset[i]
                l_v, l_q = value_regression_backward_read_once(
                    backbone, reading, tokenizer, 1.0 / samples_per_batch, device
                )
                b_l_v += l_v
                b_l_q += l_q
                by_prov[reading.provenance]["l_v"] += l_v
                by_prov[reading.provenance]["l_q"] += l_q
                by_prov[reading.provenance]["n_samples"] += reading.weight
            for chunk_start in () if read_once else range(0, len(batch_idx), config.data.inner_batch_size):
                chunk_idx = batch_idx[chunk_start : chunk_start + config.data.inner_batch_size]
                # One legs call per provenance group inside the chunk: the summed
                # loss is the same as one call on the whole chunk (per-sample-equal
                # weights x chunk_scale), and the split is observable.
                for prov, idx in _group_by_provenance(chunk_idx, provenance).items():
                    group = [dataset[i] for i in idx]
                    chunk_scale = float(len(group)) / float(len(batch_idx))
                    l_v, l_q = value_regression_backward(
                        backbone, group, tokenizer, chunk_scale, device
                    )
                    b_l_v += l_v
                    b_l_q += l_q
                    by_prov[prov]["l_v"] += l_v
                    by_prov[prov]["l_q"] += l_q
                    by_prov[prov]["n_samples"] += len(group)
            # Per-slot clipping in float32 (None = measure only): one slot's bad
            # batch must not shrink the other slot's update.
            norms = optimizer.step(max_grad_norm=config.max_grad_norm)
            gn_v, gn_q = norms[0], norms[1]
            window["max_l_v"] = max(window["max_l_v"], b_l_v)
            window["max_l_q"] = max(window["max_l_q"], b_l_q)
            window["sum_l_v"] += b_l_v
            window["sum_l_q"] += b_l_q
            window["n"] += 1
            window["max_gn_v"] = max(window["max_gn_v"], gn_v)
            window["max_gn_q"] = max(window["max_gn_q"], gn_q)
            window["clipped"] += int(gn_v > clip) + int(gn_q > clip)
            if has_head_groups:
                window["max_gn_hv"] = max(window["max_gn_hv"], norms[3])
                window["max_gn_hq"] = max(window["max_gn_hq"], norms[4])
                window["clipped"] += int(norms[3] > clip) + int(norms[4] > clip)
            epoch_l_v += b_l_v
            epoch_l_q += b_l_q
            n_batches += 1
            global_step += 1
            if (
                config.ckpt_every_steps
                and (b + 1) % config.ckpt_every_steps == 0
                and (b + 1) < n_batches_per_epoch
            ):
                _save(
                    global_step, epoch, b + 1,
                    {"epoch_l_v": epoch_l_v, "epoch_l_q": epoch_l_q, "by_prov": by_prov, "n_batches": n_batches},
                )
                wn = max(window["n"], 1)
                coh = optimizer.coherence() if hasattr(optimizer, "coherence") else []
                heads_gn = heads_coh = heads_lr = ""
                if has_head_groups:
                    heads_gn = f" head V={window['max_gn_hv']:.3g} head Q+={window['max_gn_hq']:.3g}"
                    heads_lr = f" head={optimizer.param_groups[3]['lr']:.2e}"
                    if len(coh) > 4:
                        heads_coh = f" head V={coh[3]:.3f} head Q+={coh[4]:.3f}"
                coh_txt = f" | coherence V={coh[0]:.3f} Q+={coh[1]:.3f}{heads_coh}" if len(coh) > 1 else ""
                logger.info(
                    f"checkpoint: epoch {epoch} batch {b + 1}/{n_batches_per_epoch} "
                    f"(step {global_step}/{total_steps}) running l_v={epoch_l_v / n_batches:.5f} "
                    f"l_q={epoch_l_q / n_batches:.5f} | window mean l_v={window['sum_l_v'] / wn:.5f} "
                    f"l_q={window['sum_l_q'] / wn:.5f} max batch l_v={window['max_l_v']:.4f} "
                    f"l_q={window['max_l_q']:.4f} | max grad norm V={window['max_gn_v']:.3g} "
                    f"Q+={window['max_gn_q']:.3g}{heads_gn} clipped={window['clipped']}{coh_txt} | "
                    f"lr V={optimizer.param_groups[0]['lr']:.2e} Q+={optimizer.param_groups[1]['lr']:.2e}{heads_lr}"
                )
                window = _zero_window()
                _maybe_milestone(global_step, epoch, epoch_l_v / n_batches, epoch_l_q / n_batches)
        # Epoch end: the next resume point is the start of the following epoch.
        _save(
            global_step, epoch + 1, 0,
            {"epoch_l_v": 0.0, "epoch_l_q": 0.0, "by_prov": _zero_prov(), "n_batches": 0},
        )
        _maybe_milestone(global_step, epoch, epoch_l_v / max(n_batches, 1), epoch_l_q / max(n_batches, 1), end_of_pass=True)
        epoch_summary = {
            "epoch": epoch,
            "steps": n_batches,
            "l_v": epoch_l_v / n_batches,
            "l_q": epoch_l_q / n_batches,
            # Per-provenance contributions to the batch-mean loss (they sum to l_v / l_q).
            "by_provenance": {
                p: {
                    "l_v": by_prov[p]["l_v"] / n_batches,
                    "l_q": by_prov[p]["l_q"] / n_batches,
                    "n_samples": by_prov[p]["n_samples"],
                }
                for p in PROVENANCES
            },
        }
        summary["epochs"].append(epoch_summary)
        summary["final"] = epoch_summary
        _write_json(summary_path, summary)
        split = " ".join(
            f"warmstart/l_v/{p}={epoch_summary['by_provenance'][p]['l_v']:.5f} "
            f"warmstart/l_q/{p}={epoch_summary['by_provenance'][p]['l_q']:.5f} "
            f"n/{p}={epoch_summary['by_provenance'][p]['n_samples']}"
            for p in PROVENANCES
            if epoch_summary["by_provenance"][p]["n_samples"] > 0
        )
        logger.success(
            f"epoch={epoch} l_v={epoch_summary['l_v']:.5f} "
            f"l_q={epoch_summary['l_q']:.5f} steps={n_batches} | {split} "
            f"-> saved value_state.pt (+ resume step {global_step}/{total_steps})"
        )
    return summary

def main() -> None:
    """Entry point: `uv run warmstart-train @ warmstart-train.toml`."""
    train(cli(WarmStartTrainConfig))


if __name__ == "__main__":
    main()
