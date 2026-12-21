"""Configs for the value-network warm-start: `warmstart-collect` (data
generation) and `warmstart-train` (offline value regression)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from prime_rl.configs.orchestrator import EnvConfig, EvalSamplingConfig
from prime_rl.configs.shared import ClientConfig, LogConfig
from prime_rl.orchestrator.value_networks import ValueNetworkConfig
from prime_rl.utils.config import BaseConfig


class CollectConfig(BaseConfig):
    """Generate warm-start data: run the fixed SFT policy over the ALFWorld train
    games and dump rollouts. See phase-02-data-generation.md."""

    model_name: Annotated[
        str,
        Field(description="SFT checkpoint path (served on vLLM; also the env tokenizer)."),
    ]
    env: Annotated[
        EnvConfig,
        Field(
            description=(
                "ALFWorld env. Set args.split='train', args.max_context_tokens=2048, "
                "args.num_reasoning_blocks=1 (m-blocks/pi_hat off). Reuse the RL run's "
                "train [env] args."
            ),
        ),
    ]
    client: Annotated[
        ClientConfig,
        Field(description="Client to the already-running vLLM inference server (same type as the RL rollout client)."),
    ]
    sampling: Annotated[
        EvalSamplingConfig,
        Field(description="Rollout sampling args (match the RL rollout temperature)."),
    ] = EvalSamplingConfig()
    rollouts_per_example: Annotated[
        int,
        Field(ge=1, description="Rollouts generated per game."),
    ] = 16
    num_examples: Annotated[
        int | None,
        Field(default=None, description="Number of games. None => the full env dataset."),
    ] = None
    num_workers: Annotated[
        int,
        Field(ge=1, description="Env-server workers."),
    ] = 8
    max_concurrent: Annotated[
        int,
        Field(
            ge=1,
            description=(
                "Max rollouts in flight at once (mirrors the RL orchestrator's "
                "max_inflight_rollouts). The old evaluate()/gather path fanned out ALL "
                "rollouts uncapped, swamping the env's single _TW_PARSE_LOCK and making "
                "the per-rollout timeout meaningless (it timed dispatch-queue wait, not "
                "work). Bounding concurrency keeps the lock uncontended and the timeout real."
            ),
        ),
    ] = 16
    rollout_timeout_s: Annotated[
        float,
        Field(
            gt=0.0,
            description=(
                "Per-rollout wall-clock timeout, measured from when the rollout ACQUIRES a "
                "concurrency slot (real work time, since concurrency is capped). A rollout "
                "that exceeds it -- e.g. wedged behind a held _TW_PARSE_LOCK -- is dropped "
                "and its slot reclaimed, so the collect proceeds instead of hanging. Set "
                "well above a healthy multi-turn episode."
            ),
        ),
    ] = 600.0
    max_retries: Annotated[
        int,
        Field(ge=0, description="Per-rollout retries."),
    ] = 3
    output_path: Annotated[
        Path,
        Field(description="Destination framed-msgpack dataset file."),
    ]
    seed: Annotated[
        int,
        Field(description="Dataset seed."),
    ] = 0
    log: Annotated[
        LogConfig,
        Field(description="Logging configuration."),
    ] = LogConfig()


class ExtraDataConfig(BaseConfig):
    """One more branch-collect records file for the warm-start loop."""

    path: Annotated[Path, Field(description="records.msgpack of a branch collect (or its packed copy).")]
    forced_step_only: Annotated[
        bool,
        Field(description="From each forced episode of this file keep only the forced step's target."),
    ] = False
    thin_later_turns: Annotated[
        int,
        Field(
            ge=1,
            description=(
                "With read_once: deal the turns after the forced steps of this file into N parts, use one part "
                "per pass and weight it N times. Same expected gradient at a fraction of the cost."
            ),
        ),
    ] = 1


class WarmStartDataConfig(BaseConfig):
    """Where the Phase-2 dataset lives + batch shape for the warm-start loop."""

    path: Annotated[
        Path,
        Field(description="Framed-msgpack dataset produced by warmstart-collect."),
    ]
    batch_size: Annotated[
        int,
        Field(ge=1, description="AdvantageTrainingSamples per optimizer step."),
    ] = 32
    inner_batch_size: Annotated[
        int,
        Field(ge=1, description="Activation-memory chunk size inside one batch (grad accumulates)."),
    ] = 8
    kind: Annotated[
        Literal["warmstart", "branched"],
        Field(
            description=(
                "Dataset kind: 'warmstart' = single-action WarmStartRecords (warmstart-collect); "
                "'branched' = BranchRecords (branch-collect; plan branched-dataset Phase 3)."
            )
        ),
    ] = "warmstart"
    holdout_ids_path: Annotated[
        Path | None,
        Field(
            description=(
                "JSON list of game ids to hold out (branched only), in addition to records "
                "flagged holdout by the collect. Excluded ids are written to output_dir/holdout.json."
            )
        ),
    ] = None
    include_holdout: Annotated[
        bool,
        Field(description="Train on held-out records too (debug only; defeats the gate's G-A)."),
    ] = False
    min_p_accept: Annotated[
        float | None,
        Field(
            ge=0.0,
            le=1.0,
            description=(
                "Branched only: drop branch records whose forced root was accepted with "
                "p(action | o, reasoning) below this (BranchRecord.p_accept; D-17). None keeps all."
            ),
        ),
    ] = None
    forced_step_only: Annotated[
        bool,
        Field(
            description=(
                "Branched only: from each forced episode of `path` keep only the forced step's target "
                "(Q+ of the forced action); the turns of ordinary play after it get none. Trunks keep every turn."
            )
        ),
    ] = False
    extra: Annotated[
        list[ExtraDataConfig],
        Field(
            description=(
                "Branched only: further record files, read after `path`, each with its own forced_step_only "
                "(plan bulletproof-warm-start: a round trains on everything collected so far). The held-out "
                "contrast pairs of the milestones still come from `path` alone."
            )
        ),
    ] = []

    thin_later_turns: Annotated[
        int,
        Field(
            ge=1,
            description=(
                "With read_once: deal the turns after the forced steps of this file into N parts, use one part "
                "per pass and weight it N times. Same expected gradient at a fraction of the cost."
            ),
        ),
    ] = 1
    games_path: Annotated[
        Path | None,
        Field(
            description=(
                "JSON list of game ids (branched only): train on these games and no others. Every listed "
                "game must be in the data."
            )
        ),
    ] = None
    read_once: Annotated[
        bool,
        Field(
            description=(
                "Branched only: read each context once. All forced actions of one state share one Q+ pass, a "
                "trajectory takes one V pass and one Q+ pass. Same targets and weights as without it; "
                "batch_size then counts readings, not samples, and inner_batch_size is not used."
            )
        ),
    ] = False

    @model_validator(mode="after")
    def _branched_options(self) -> "WarmStartDataConfig":
        if self.kind != "branched" and (self.extra or self.forced_step_only or self.games_path or self.read_once):
            raise ValueError("extra, forced_step_only, games_path and read_once need kind = 'branched'")
        if not self.read_once and (self.thin_later_turns > 1 or any(e.thin_later_turns > 1 for e in self.extra)):
            raise ValueError("thin_later_turns needs read_once = true")
        return self


class WarmStartTrainConfig(BaseConfig):
    """Offline value regression: pretrain V and Q+ on MC returns, emit value_state.pt.
    See phase-03-training-pipeline.md."""

    model: Annotated[
        ValueNetworkConfig,
        Field(description="Value network backbone (frozen SFT base + 3 LoRA slots + 3 heads)."),
    ]
    data: Annotated[
        WarmStartDataConfig,
        Field(description="Dataset location + batch shape."),
    ]
    v_learning_rate: Annotated[
        float,
        Field(gt=0.0, description="Learning rate for V's LoRA slot + v_head."),
    ] = 1e-3
    q_plus_learning_rate: Annotated[
        float,
        Field(gt=0.0, description="Learning rate for Q+'s LoRA slot + q_plus_head."),
    ] = 1e-3
    max_epochs: Annotated[
        int,
        Field(
            ge=1,
            description=(
                "Total epochs over the fixed dataset (watch the loss plateau). With resume, a "
                "run that finds completed epochs under output_dir/resume trains only the rest."
            ),
        ),
    ]
    resume: Annotated[
        bool,
        Field(
            description=(
                "Continue from output_dir/resume (the last completed epoch's trainable weights and "
                "optimizer state) when present, so a walltime-killed run is resubmitted with the "
                "same command. False starts from the SFT base and overwrites."
            )
        ),
    ] = True
    ckpt_every_steps: Annotated[
        int,
        Field(
            ge=0,
            description=(
                "Checkpoint (weights-only value_state.pt + the resume state) every this many optimizer "
                "steps inside an epoch, in addition to every epoch end. An epoch over the full branched "
                "dataset outlasts a 24 h job, so the resume point must be finer than an epoch. 0 = epoch "
                "ends only."
            ),
        ),
    ] = 100
    max_grad_norm: Annotated[
        float | None,
        Field(
            gt=0.0,
            description=(
                "Clip the gradient norm of the V slot and of the Q+ slot separately to this value before "
                "each optimizer step. None = no clipping (norms are still measured and reported)."
            ),
        ),
    ] = None
    warmup_steps: Annotated[
        int,
        Field(
            ge=0,
            description=(
                "Linear learning-rate warmup over the first N optimizer steps. The learning rates are "
                "re-applied from this config at every step, so changing them takes effect on resume."
            ),
        ),
    ] = 0
    lr_decay: Annotated[
        Literal["none", "cosine", "linear"],
        Field(
            description=(
                "Learning-rate decay after the warmup, down to lr_final_scale x the base rate at the "
                "last optimizer step of max_epochs. The schedule spans max_epochs, so keep max_epochs "
                "fixed across the resubmits of one run."
            )
        ),
    ] = "none"
    lr_final_scale: Annotated[
        float,
        Field(ge=0.0, le=1.0, description="End point of lr_decay as a fraction of the base learning rate."),
    ] = 0.1
    head_learning_rate: Annotated[
        float | None,
        Field(
            gt=0.0,
            description=(
                "Learning rate of the two linear value heads (v_head, q_plus_head), which then get their "
                "own optimizer groups and their own gradient clip. The heads read a hidden state of L1 "
                "norm ~4,000, so one Adam step at rate r moves a prediction by up to ~4,000 r: at 3e-4 "
                "that exceeds the 0/1 target range and the head gradient flips sign every step (job "
                "756302). None = the heads train in their slot's group at the slot's rate."
            ),
        ),
    ] = None
    milestone_every_steps: Annotated[
        int,
        Field(
            ge=0,
            description=(
                "Keep a permanent weights-only copy (output_dir/milestones/checkpoints/step_<N>) at the "
                "first checkpoint at or after every multiple of this many optimizer steps, and at the "
                "final step. The rolling resume checkpoints are deleted (resume_keep_last), so without "
                "milestones a good state is lost when training later degrades. 0 = off."
            ),
        ),
    ] = 0
    milestone_each_pass: Annotated[
        bool, Field(description="Also keep a permanent weights-only copy at the end of every pass over the data.")
    ] = False
    milestone_contrast: Annotated[
        bool,
        Field(
            description=(
                "At each milestone score the held-out contrast pairs with the current Q+ (branched kind "
                "only): gate/contrast_step<N>.json plus one line in milestones/curve.jsonl, i.e. the "
                "gate metric as a curve over training."
            )
        ),
    ] = True
    resume_keep_last: Annotated[
        int,
        Field(
            ge=1,
            description=(
                "Resume checkpoints to keep. More than one lets a run be rolled back past a loss spike: "
                "delete the newer resume/checkpoints/step_* directories and resubmit."
            ),
        ),
    ] = 3
    n_step: Annotated[
        int | None,
        Field(
            ge=1,
            description=(
                "n-step targets (branched data with read_once): from pass bootstrap_from_epoch on, the "
                "target of a decision point is V-hat of the state n_step turns later in the same recorded "
                "game, or the game's real result where it ends within n_step turns (the n-step return of "
                "RL training). V-hat is this run's own V at the end of the pass before, kept under "
                "output_dir/bootstrap. None = the final result everywhere, in every pass."
            ),
        ),
    ] = None
    bootstrap_from_epoch: Annotated[
        int,
        Field(
            ge=0,
            description=(
                "With n_step: the first pass (counted from 0) that uses n-step targets. Passes before it "
                "use final results, so that V-hat comes from a V that has learned something."
            ),
        ),
    ] = 1
    bootstrap_clamp: Annotated[
        bool,
        Field(description="With n_step: clamp V-hat into [0, 1], the range of a game's result."),
    ] = True
    output_dir: Annotated[
        Path,
        Field(description="Output dir; value_state.pt is written under checkpoints/step_0/trainer/."),
    ] = Path("outputs/value_warmstart")
    seed: Annotated[
        int,
        Field(description="Shuffle seed (offset per epoch)."),
    ] = 0
    log: Annotated[
        LogConfig,
        Field(description="Logging configuration."),
    ] = LogConfig()

    @model_validator(mode="after")
    def _n_step_options(self) -> "WarmStartTrainConfig":
        if self.n_step is not None and not (self.data.kind == "branched" and self.data.read_once):
            raise ValueError("n_step needs data.kind = 'branched' and data.read_once = true")
        return self


ELICIT_DEFAULT = (
    "Your next action has been decided: {action}. Write your reasoning for this "
    "step in your usual format and end with exactly that action."
)

LEAK_DEFAULT = [
    r"\bdecided\b",
    r"\btold\b",
    r"\binstruct",
    r"\bgiven action\b",
    r"\basked to\b",
    r"\bchosen for me\b",
    r"\bmust take\b",
    r"\bhas been decided\b",
]


class BranchCollectConfig(CollectConfig):
    """Generate the branched (Job-B) warm-start dataset: trunks from the frozen SFT
    policy, branches at selected roots with a forced, congruent action, labels for
    every (o, a) leg. See plan/branched-dataset (master doc §2, D-4, D-8, D-9)."""

    # --- roots (D-9) ---
    roots_per_trunk: Annotated[
        int,
        Field(ge=1, description="B: roots per trunk under the stratified allocation."),
    ] = 6
    allocation: Annotated[
        Literal["stratified", "two_stage", "even"],
        Field(
            description=(
                "Root allocation: stratified with early tilt, two-stage hindsight, or even "
                "(roots_per_trunk states at the centres of equal slices of the trunk)."
            )
        ),
    ] = "stratified"
    early_tilt: Annotated[
        float,
        Field(ge=0.0, le=1.0, description="Share of roots placed in the first third of the trunk."),
    ] = 0.5
    stage1_roots: Annotated[
        int,
        Field(ge=1, description="B1: candidate roots probed with one branch (two_stage)."),
    ] = 10
    stage2_roots: Annotated[
        int,
        Field(ge=0, description="B2: pivotal roots that receive the full fan (two_stage)."),
    ] = 4
    # --- actions at a root (D-7, D-8) ---
    branches_per_root: Annotated[
        int,
        Field(ge=1, description="K: actions branched per root."),
    ] = 4
    n_uniform: Annotated[
        int,
        Field(ge=0, description="n_unif: uniform draws over the admissible tail per root."),
    ] = 2
    node_blocks: Annotated[
        int,
        Field(ge=2, description="m: sampled reasoning blocks at a root (plus one greedy)."),
    ] = 8
    all_actions: Annotated[
        bool,
        Field(
            description=(
                "Branch EVERY admissible action at a root, the played one included (source 'taken'). "
                "For the gold test set and the full-action rounds of plan/bulletproof-warm-start: the "
                "advantage rule reads all actions, so all of them get an outcome. branches_per_root "
                "and n_uniform are then ignored. Not with the two-stage allocation."
            )
        ),
    ] = False
    replays: Annotated[
        int,
        Field(
            ge=1,
            description=(
                "Episodes per (root, action). Each replay runs the same forced step and a fresh "
                "on-policy continuation; contrast_eval and the push scorer average them."
            ),
        ),
    ] = 1
    replays_extra: Annotated[
        int,
        Field(
            ge=0,
            description=(
                "Second pass (all_actions only): when some action's mean return over the first pass "
                "leads the played action's by extra_lead or more, the played action and every such "
                "action get this many more episodes. Spends replays where the verdict "
                "'is the played action beaten?' depends on them. 0 = no second pass."
            ),
        ),
    ] = 0
    extra_lead: Annotated[
        float,
        Field(
            ge=0.0,
            le=1.0,
            description=(
                "First-pass lead over the played action that sends an action to the second pass. "
                "0 = any action that did strictly better."
            ),
        ),
    ] = 0.0
    # --- synthesis (D-4) ---
    tau: Annotated[
        float,
        Field(gt=0.0, lt=1.0, description="Acceptance threshold on the normalized row value at the action."),
    ] = 0.5
    theta: Annotated[
        float | None,
        Field(
            ge=0.0,
            lt=1.0,
            description=(
                "Weak acceptance (D-17): when no candidate reaches tau, the best of the sampled blocks "
                "and the elicited attempts is taken if its row value at the action is >= theta. "
                "None = tau (strong acceptance only). The value lands in BranchRecord.p_accept, so "
                "data.min_p_accept can tighten it at train time without recollecting."
            ),
        ),
    ] = None
    n_elicit: Annotated[
        int,
        Field(ge=0, description="Elicitation attempts per action without a congruent sampled block."),
    ] = 3
    elicit_prompt: Annotated[
        str,
        Field(description="Instruction appended as a user message; {action} is substituted. Never stored."),
    ] = ELICIT_DEFAULT
    elicit_variants: Annotated[
        list[str],
        Field(
            description=(
                "Extra elicitation templates cycled after elicit_prompt: attempt k uses template "
                "k mod (1 + len(elicit_variants)). The attempt log records the template index."
            )
        ),
    ] = []
    elicit_exhaustive: Annotated[
        bool,
        Field(
            description=(
                "Run all n_elicit attempts even after a strong one (the best strong attempt is used), "
                "so elicitation templates can be compared on the same (o, action). Pilot use."
            )
        ),
    ] = False
    leak_patterns: Annotated[
        list[str],
        Field(description="Case-insensitive regexes; a block matching any is rejected as a leak."),
    ] = LEAK_DEFAULT
    # --- budget guards / IO ---
    max_branches_per_game: Annotated[
        int,
        Field(ge=1, description="Hard cap on branch episodes per game."),
    ] = 32
    games: Annotated[
        int | None,
        Field(description="Number of train games to process (None = env dataset size)."),
    ] = None
    holdout_games: Annotated[
        int,
        Field(ge=0, description="Last N games are tagged held-out (for the gate's G-A)."),
    ] = 50
    game_start: Annotated[
        int,
        Field(
            ge=0,
            description=(
                "Skip the first N games of the dataset order. With games=790 and holdout_games=50, "
                "game_start=740 collects only the 50 held-out train games."
            ),
        ),
    ] = 0
    game_end: Annotated[
        int | None,
        Field(
            ge=1,
            description=(
                "Stop before this index of the dataset order (None = to the last game). With games=790, "
                "game_start=740 and game_end=765 one job plays games 740..764; a second job with "
                "game_start=765 plays the rest into its own output_dir, and merge_collects joins the two."
            ),
        ),
    ] = None
    game_stride: Annotated[
        int,
        Field(
            ge=1,
            description=(
                "Play every Nth game of the slice (1 = every game). With game_stride=4, four collects with "
                "game_offset 0..3 split the slice into four parts that each span the whole dataset order."
            ),
        ),
    ] = 1
    game_offset: Annotated[
        int,
        Field(
            ge=0, description="Which of the game_stride interleaved parts this collect plays (0 .. game_stride - 1)."
        ),
    ] = 0
    roots_before_drop: Annotated[
        bool,
        Field(
            description=(
                "Place roots only on turns before the trunk's first context-window drop, where the task "
                "statement is still in the context (plan bulletproof-warm-start, Round 1). A trunk whose "
                "window never drops is not affected."
            )
        ),
    ] = False
    allowed_ids_path: Annotated[
        Path | None,
        Field(
            description=(
                "JSON list of game ids (or {'game_ids': [...]}) this collect may play. A game of its "
                "slice outside the list aborts the run before the first rollout. For a gold test set on "
                "the train split: the value networks' holdout.json, so no training game can slip in."
            )
        ),
    ] = None
    denied_ids_path: Annotated[
        Path | None,
        Field(
            description=(
                "JSON list of game ids (or {'game_ids': [...]}) this collect must not play. A game of its "
                "slice inside the list aborts the run before the first rollout. For a training collect: "
                "the held-out games of the gold test set, so no test game can slip into the training data."
            )
        ),
    ] = None
    output_dir: Annotated[
        Path,
        Field(description="Run directory: records.msgpack, nodes/, done/, collect_stats.json."),
    ] = Path("outputs/branch_collect")
    resume: Annotated[
        bool,
        Field(description="Skip games with a done marker in output_dir/done/."),
    ] = True

    @model_validator(mode="after")
    def _validate_branching(self) -> "BranchCollectConfig":
        if self.n_uniform > self.branches_per_root:
            raise ValueError("n_uniform must be <= branches_per_root")
        if self.stage2_roots > self.stage1_roots:
            raise ValueError("stage2_roots must be <= stage1_roots")
        if self.theta is not None and self.theta > self.tau:
            raise ValueError("theta must be <= tau")
        if self.all_actions and self.allocation == "two_stage":
            raise ValueError("all_actions needs allocation = 'stratified' or 'even'")
        if self.game_end is not None and self.game_end <= self.game_start:
            raise ValueError("game_end must be > game_start")
        if self.game_offset >= self.game_stride:
            raise ValueError("game_offset must be < game_stride")
        if self.replays_extra > 0 and not self.all_actions:
            raise ValueError("replays_extra needs all_actions (the played action must be among the forced ones)")
        if self.replays > self.max_branches_per_game:
            raise ValueError("replays must be <= max_branches_per_game (the cap counts episodes)")
        return self
