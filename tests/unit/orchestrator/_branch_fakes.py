"""Fakes for the online-branching tests (plan/arm-redesign Phase 4).

A small deterministic text game with a character tokenizer: a state is the game
plus the actions so far, the observation is a string of both, and every prompt
is the previous prompt plus the previous completion plus the new observation.
So the token ids of a trunk and of a branch replayed from its record line up
exactly as they do in the real env, and interleave_rollout merges them the same
way. No vLLM, no TextWorld, no env server.
"""

from __future__ import annotations

import asyncio
import random
from types import SimpleNamespace

from prime_rl.configs.orchestrator import BranchingConfig, SamplingConfig
from prime_rl.orchestrator.scheduler import Scheduler

ADM = ["a", "b", "c"]
MAX_TURNS = 6
TASK = "fake-env"
FORCED_MARK = {"forced": True, "online": True, "prefilled": True, "p_accept": 0.9, "block_source": "elicited"}


def tok(text: str) -> list[int]:
    return [ord(c) % 256 for c in text]


class CharTok:
    def encode(self, text, add_special_tokens=False):
        return tok(text)


def obs_text(game: str, actions: list[str]) -> str:
    return f"[{game}|{''.join(actions)}]"


def game_example(i: int) -> dict:
    game = f"g{i}"
    return {
        "example_id": i,
        "task": TASK,
        "prompt": [{"role": "user", "content": obs_text(game, [])}],
        "info": {"game_file": game},
        "answer": "",
    }


def reward_of(actions: list[str]) -> float:
    """The game's outcome: a deterministic function of the actions played."""
    return 1.0 if actions.count("a") * 2 >= len(actions) else 0.0


def _step(prompt: list[dict], text: str, executed: str, pi_hat: float, branch: dict | None = None) -> dict:
    prompt_ids = tok("".join(m["content"] for m in prompt))
    completion_ids = tok(text)
    extras = {"admissible_actions": list(ADM), "executed_action": executed, "pi_hat": pi_hat}
    if branch is not None:
        extras["branch"] = dict(branch)
    return {
        "prompt": [dict(m) for m in prompt],
        "completion": [{"role": "assistant", "content": text}],
        "response": None,
        "tokens": {
            "prompt_ids": prompt_ids,
            "prompt_mask": [0] * len(prompt_ids),
            "completion_ids": completion_ids,
            "completion_mask": [1] * len(completion_ids),
            "completion_logprobs": [-0.5] * len(completion_ids),
            "overlong_prompt": False,
            "is_truncated": False,
            "routed_experts": None,
            "completion_top_k_token_ids": None,
        },
        "reward": None,
        "advantage": None,
        "is_truncated": False,
        "trajectory_id": "t",
        "extras": extras,
    }


def _output(example: dict, steps: list[dict], reward: float, error: str | None = None) -> dict:
    return {
        "example_id": example["example_id"],
        "task": example["task"],
        "info": dict(example.get("info") or {}),
        "prompt": example["prompt"],
        "answer": "",
        "reward": reward,
        "error": (
            None
            if error is None
            else {"error": "Error", "error_chain_repr": f"Error({error!r})", "error_chain_str": error}
        ),
        "trajectory": steps,
        "is_truncated": False,
        "is_completed": True,
        "stop_condition": None,
        "metrics": {},
        "timing": {"generation_ms": 1.0, "scoring_ms": 1.0},
        "sampling_args": {"temperature": 0.8},
    }


def play(example: dict, rng: random.Random, max_turns: int = MAX_TURNS) -> dict:
    """One episode. With ``info["branch_seed"]`` the game is replayed to the
    root, the forced step is built there and the policy plays on, as the env's
    online seeded entry does; the trajectory then starts at the forced step."""
    info = example.get("info") or {}
    game = info["game_file"]
    seed = info.get("branch_seed")
    prompt = [dict(m) for m in example["prompt"]]
    actions: list[str] = list(seed["actions_prefix"]) if seed else []
    steps: list[dict] = []
    if seed:
        if seed["expected_obs"] != obs_text(game, actions):
            return _output(example, [], 0.0, "replay invariant failed: the observation at the root differs")
        if seed["forced_action"] not in ADM:
            return _output(example, [], 0.0, "replay invariant failed: the forced action is not admissible")
        a = seed["forced_action"]
        text = f"<think>I will now {a}</think><{a}>"
        steps.append(_step(prompt, text, a, 0.05, FORCED_MARK))
        actions.append(a)
        prompt += [{"role": "assistant", "content": text}, {"role": "user", "content": obs_text(game, actions)}]
    while len(actions) < max_turns:
        a = rng.choice(ADM)
        text = f"<{a}>"
        steps.append(_step(prompt, text, a, 0.4))
        actions.append(a)
        prompt += [{"role": "assistant", "content": text}, {"role": "user", "content": obs_text(game, actions)}]
    return _output(example, steps, reward_of(actions))


def actions_of(rollout: dict) -> list[str]:
    return [s["extras"]["executed_action"] for s in rollout["trajectory"]]


class FakeRunner:
    """Stands in for vf_utils.run_rollout. Every episode's random stream is
    seeded by the game and how often it was played, so two runs that play the
    same games in the same order give the same episodes whatever the timing."""

    def __init__(self, trunk_delay=0.002, branch_delay=0.001, fail=None, branch_delays=None):
        self.trunk_delay = trunk_delay
        self.branch_delay = branch_delay
        self.fail = fail  # seed -> error text or None
        self.branch_delays = branch_delays or {}
        self.plays: dict[str, int] = {}
        self.inflight = 0
        self.max_inflight = 0
        self.max_trunk_inflight = 0
        self.trunk_inflight = 0
        self.branch_calls: list[dict] = []
        self.trunk_calls = 0

    async def __call__(self, env, client, model_name, example, sampling_args, max_retries=0, **kwargs):
        info = example.get("info") or {}
        seed = info.get("branch_seed")
        game = info["game_file"]
        n = self.plays.get(game, 0)
        self.plays[game] = n + 1
        rng = random.Random(f"{game}:{n}")
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        if seed is None:
            self.trunk_calls += 1
            self.trunk_inflight += 1
            self.max_trunk_inflight = max(self.max_trunk_inflight, self.trunk_inflight)
        else:
            self.branch_calls.append(dict(seed))
        try:
            if seed is None:
                await asyncio.sleep(self.trunk_delay)
            else:
                await asyncio.sleep(self.branch_delays.get(seed.get("job_id"), self.branch_delay))
                error = self.fail(seed) if self.fail is not None else None
                if error:
                    return _output(example, [], 0.0, error)
            return play(example, rng)
        finally:
            self.inflight -= 1
            if seed is None:
                self.trunk_inflight -= 1


class FakeBuffer:
    """Hands the games out in order and records what the scheduler feeds it."""

    def __init__(self):
        self.next_game = 0
        self.updated: list[list[dict]] = []
        self.rollout_buffer: list[dict] = []

    def sample_examples(self, n: int) -> list[dict]:
        out = [game_example(self.next_game + k) for k in range(n)]
        self.next_game += n
        return out

    def update(self, rollouts: list[dict]) -> None:
        self.updated.append(list(rollouts))
        self.rollout_buffer.extend(rollouts)

    def sample_rollouts(self, n: int) -> list[dict]:
        n = min(n, len(self.rollout_buffer))
        out = self.rollout_buffer[-n:]
        self.rollout_buffer = self.rollout_buffer[:-n]
        return out


def make_scheduler(
    tmp_path,
    *,
    branching: bool,
    share: float = 0.5,
    batch_size: int = 16,
    max_inflight: int = 16,
    rollouts_per_example: int = 2,
) -> Scheduler:
    config = SimpleNamespace(
        batch_size=batch_size,
        token_batch_size=None,
        rollouts_per_example=rollouts_per_example,
        max_steps=10,
        sampling=SamplingConfig(temperature=0.8),
        model=SimpleNamespace(name="m"),
        log=SimpleNamespace(json_logging=True),
        teacher_rollout_model=None,
        env=[SimpleNamespace(resolved_name=TASK, max_retries=0)],
        branching=BranchingConfig(enabled=branching, share=share),
        output_dir=tmp_path,
        verification=SimpleNamespace(enabled=False),
    )
    client = SimpleNamespace(api_base_url="http://fake", extra_headers={})
    return Scheduler(
        env=object(),
        inference_pool=SimpleNamespace(clients=[client], get_metrics=lambda: {}),
        buffer=FakeBuffer(),
        config=config,
        max_inflight_rollouts=max_inflight,
        max_async_level=1,
        max_off_policy_steps=8,
        strict_async_level=False,
        tasks_per_minute=None,
        enable_policy_updates=False,
    )


def is_branch(rollout: dict) -> bool:
    return isinstance((rollout.get("info") or {}).get("branch_seed"), dict)
