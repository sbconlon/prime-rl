"""Adapters split by position (testbed architecture 3) in the online Advantage Trainer.

The cycle has to train the reading the warm start trained: the context through V's
adapter, Q+'s adapter on the action's tokens. So the Q+ loss reaches V's adapter too,
V_target still moves by Polyak alone, and a checkpoint says which layout its weights
belong to. A server, a trainer or a file of the other layout must stop the run: the
weights have the same names and shapes, so nothing else would.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
import torch
from fastapi.testclient import TestClient
from torch import optim

import prime_rl.advantage_trainer.train as tr
from prime_rl.advantage_server.action_advantage import tokenize_action
from prime_rl.advantage_server.compute import _build_per_decision_point_value_tensors
from prime_rl.advantage_trainer.ckpt import AdvantageCheckpointManager, check_split_adapters, load_warm_start
from prime_rl.advantage_trainer.shared import setup_value_optimizer
from prime_rl.advantage_trainer.train import SplitAdaptersMismatch, _train_step, _train_step_action
from prime_rl.configs.advantage_trainer import AdvantageTrainerConfig
from prime_rl.configs.trainer import CheckpointConfig
from prime_rl.orchestrator.value_networks import ValueNetworkConfig
from prime_rl.transport.advantage_batch import FileSystemAdvantageTrainingBatchSender
from prime_rl.transport.types import AdvantageTrainingBatch, DecisionPointTarget
from prime_rl.utils.logger import get_logger, reset_logger
from prime_rl.value_warmstart.average_states import average_trainable
from tests.unit.advantage_server.test_compute_action_split import LORA, _app, _bb, _CharTok, _tiny, _warm
from tests.unit.advantage_server.test_compute_action_split import _sample as _rollout
from tests.unit.advantage_trainer.test_resume import URL, _http
from tests.unit.advantage_trainer.test_train_step_action import _sample


def _batch(v_weight: float = 1.0, q_weight: float = 1.0) -> AdvantageTrainingBatch:
    s0 = _sample(
        [1, 2, 3, 4], [10, 11, 12, 13, 14, 15],
        [
            DecisionPointTarget(0, "go", 1.0, 0.8, v_weight, q_weight),
            DecisionPointTarget(3, "take mug", 0.0, 0.3, v_weight, q_weight),
        ],
    )
    s1 = _sample([5, 6, 7], [20, 21, 22], [DecisionPointTarget(1, "look", 1.0, 1.2, v_weight, q_weight)])
    return AdvantageTrainingBatch(examples=[s0, s1], step=0)


def _sgd(bb, lr: float):
    return optim.SGD([p for p in bb.parameters() if p.requires_grad], lr=lr)


def _slot(bb, k: int) -> torch.Tensor:
    """Every LoRA weight of adapter slot k, as one vector."""
    return torch.cat(
        [p.detach().flatten() for n, p in bb.named_parameters() if n.endswith((f".lora_A.{k}", f".lora_B.{k}"))]
    ).clone()


def _trainable(bb) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in bb.named_parameters() if p.requires_grad}


def _reading(bb) -> list:
    """What the Advantage Server would serve from these weights."""
    records = _build_per_decision_point_value_tensors([_rollout()], bb, _CharTok())
    return [(r["v"], r["v_target"], r["q_plus"]) for r in records]


# ---------------------------------------------------------------- the cycle


def test_losses_equal_a_hand_computation():
    bb, batch, tok = _bb(), _batch(), _CharTok()
    metrics = _train_step_action(bb, _sgd(bb, 0.0), batch, tokenizer=tok, polyak_tau=0.0)
    l_v = l_q = 0.0
    with torch.no_grad():
        for s in batch.examples:
            share = 1.0 / (len(batch.examples) * len(s.decision_point_targets))
            for t in s.decision_point_targets:
                o = torch.tensor([s.prompt_ids + s.completion_ids[: t.response_start]])
                a = torch.tensor([tokenize_action(tok, t.executed_action)])
                l_v += share * (float(bb.forward_v(o)[0]) - t.v_target) ** 2
                l_q += share * (float(bb.forward_q_plus_action(o, a)[0]) - t.q_plus_target) ** 2
    assert metrics["l_v"] == pytest.approx(l_v, rel=1e-4)
    assert metrics["l_q"] == pytest.approx(l_q, rel=1e-4)
    # same weights without the switch: the V loss is the same, the Q+ loss is another reading
    plain = _bb(split=False)
    other = _train_step_action(plain, _sgd(plain, 0.0), batch, tokenizer=tok, polyak_tau=0.0)
    assert other["l_v"] == pytest.approx(metrics["l_v"], rel=1e-5)
    assert abs(other["l_q"] - metrics["l_q"]) > 1e-4


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("leg", ["v", "q"])
def test_which_weights_each_loss_moves(split, leg):
    """The V loss trains V's adapter. The Q+ loss trains Q+'s adapter and, with split
    adapters only, V's as well. V_target is never trained."""
    bb = _bb(split=split)
    slots = {k: _slot(bb, k) for k in (0, 1, 2)}
    heads = {n: p.detach().clone() for n, p in bb.named_parameters() if "head" in n}
    batch = _batch(v_weight=float(leg == "v"), q_weight=float(leg == "q"))
    _train_step_action(bb, _sgd(bb, 0.05), batch, tokenizer=_CharTok(), polyak_tau=0.0)
    moved = {k: not torch.equal(slots[k], _slot(bb, k)) for k in (0, 1, 2)}
    head_moved = {
        name: any(not torch.equal(heads[n], p) for n, p in bb.named_parameters() if n.startswith(name + "."))
        for name in ("v_head", "q_plus_head", "v_target_head")
    }
    if leg == "v":
        assert moved == {0: True, 1: False, 2: False}
        assert head_moved == {"v_head": True, "q_plus_head": False, "v_target_head": False}
    else:
        assert moved == {0: split, 1: True, 2: False}
        assert head_moved == {"v_head": False, "q_plus_head": True, "v_target_head": False}


def test_v_target_moves_by_polyak_alone():
    bb, tok = _bb(), _CharTok()
    opt = setup_value_optimizer(bb, 1e-2, 1e-2, fp32_master=True, head_lr=1e-3)
    try:
        target, head = _slot(bb, 2), _trainable(bb)["v_target_head.linear.weight"]
        v_before = _slot(bb, 0)
        _train_step_action(bb, opt, _batch(), tokenizer=tok, polyak_tau=0.0, max_grad_norm=1.0)
        assert not torch.equal(_slot(bb, 0), v_before)  # V trained
        assert torch.equal(_slot(bb, 2), target)  # V_target did not move at all
        assert torch.equal(bb.v_target_head.linear.weight, head)

        _train_step_action(bb, opt, _batch(), tokenizer=tok, polyak_tau=0.25, max_grad_norm=1.0)
        assert torch.allclose(_slot(bb, 2), 0.75 * target + 0.25 * _slot(bb, 0), atol=1e-6)
        assert torch.allclose(
            bb.v_target_head.linear.weight, 0.75 * head + 0.25 * bb.v_head.linear.weight, atol=1e-6
        )
    finally:
        reset_logger()


def test_the_v_group_carries_the_q_plus_gradient():
    """Optimizer groups and their clip are per adapter. With split adapters the Q+ loss
    lands in V's group too: its norm is not zero when the V loss is masked."""
    norms = {}
    try:
        for split in (True, False):
            bb = _bb(split=split)
            opt = setup_value_optimizer(bb, 1e-3, 1e-3, fp32_master=True, head_lr=1e-4)
            metrics = _train_step_action(
                bb, opt, _batch(v_weight=0.0), tokenizer=_CharTok(), polyak_tau=0.0, max_grad_norm=1.0
            )
            norms[split] = metrics["gnorm"]
    finally:
        reset_logger()
    # groups: V's adapter, Q+'s adapter, V_target, V's head, Q+'s head
    assert len(norms[True]) == len(norms[False]) == 5
    assert norms[True][0] > 0.0 and norms[False][0] == 0.0
    assert norms[True][1] > 0.0 and norms[False][1] > 0.0
    assert norms[True][2] == norms[False][2] == 0.0
    assert norms[True][3] == norms[False][3] == 0.0  # V's head: the V loss is masked
    assert norms[True][4] > 0.0 and norms[False][4] > 0.0


def test_the_token_level_cycle_refuses_split_adapters():
    empty = AdvantageTrainingBatch(examples=[], step=0)
    with pytest.raises(NotImplementedError, match="token-level ARM cycle"):
        _train_step(_bb(), _sgd(_bb(), 0.0), empty, algorithm="arm", polyak_tau=0.0)
    plain = _bb(split=False)
    assert _train_step(plain, _sgd(plain, 0.0), empty, algorithm="arm", polyak_tau=0.0)["n_samples"] == 0


# ---------------------------------------------------------------- checkpoints


def _mgr(path, **kw) -> AdvantageCheckpointManager:
    return AdvantageCheckpointManager(path, CheckpointConfig(**kw))


def _file(mgr: AdvantageCheckpointManager, step: int):
    return mgr.get_ckpt_path(step) / "value_state.pt"


def _payload(path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def test_a_checkpoint_records_the_layout_and_round_trips(tmp_path):
    bb = _bb()
    try:
        opt = setup_value_optimizer(bb, 1e-2, 1e-2)
        _train_step_action(bb, opt, _batch(), tokenizer=_CharTok(), polyak_tau=0.1)
        mgr = _mgr(tmp_path)
        mgr.save(3, bb, opt)
        payload = _payload(_file(mgr, 3))
        assert payload["split_adapters"] is True and payload["step"] == 3

        fresh = _bb()
        assert _reading(fresh) != _reading(bb)
        assert mgr.load(3, fresh, setup_value_optimizer(fresh, 1e-2, 1e-2)) == 3
        saved = _trainable(bb)
        assert all(torch.equal(saved[n], p) for n, p in _trainable(fresh).items())
        assert _reading(fresh) == _reading(bb)

        warm = _bb()
        load_warm_start(warm, _file(mgr, 3))
        assert _reading(warm) == _reading(bb)
    finally:
        reset_logger()


@pytest.mark.parametrize("written_split", [True, False])
def test_a_file_of_the_other_layout_is_refused(tmp_path, written_split):
    writer, reader = _bb(split=written_split), _bb(split=not written_split)
    mgr = _mgr(tmp_path)
    mgr.save(1, writer, _sgd(writer, 0.1))
    assert _payload(_file(mgr, 1))["split_adapters"] is written_split
    before = _trainable(reader)
    with pytest.raises(ValueError, match=f"written with split_adapters = {written_split}"):
        mgr.load(1, reader, _sgd(reader, 0.1))
    with pytest.raises(ValueError, match=f"written with split_adapters = {written_split}"):
        load_warm_start(reader, _file(mgr, 1))
    assert all(torch.equal(before[n], p) for n, p in _trainable(reader).items())  # nothing was loaded


def test_a_file_without_the_field_follows_the_config(tmp_path):
    """Files written before the field existed: the layout is what the config says,
    never a guess. A warning says so when the config asks for split adapters."""
    mgr = _mgr(tmp_path, skip_optimizer=True)
    mgr.save(0, _bb(), None)
    payload = _payload(_file(mgr, 0))
    del payload["split_adapters"]
    torch.save(payload, _file(mgr, 0))

    seen: list[str] = []
    logger = get_logger()
    sink = logger.add(lambda message: seen.append(str(message)), level="WARNING")
    try:
        plain = _bb(split=False)
        load_warm_start(plain, _file(mgr, 0))
        assert seen == []
        split = _bb()
        load_warm_start(split, _file(mgr, 0))
        assert len(seen) == 1 and "does not record split_adapters" in seen[0]
        assert mgr.load(0, _bb(), None) == 0
        assert len(seen) == 2
    finally:
        logger.remove(sink)
        reset_logger()
    saved = payload["trainable_state_dict"]
    for bb in (plain, split):
        assert all(torch.equal(saved[n], p) for n, p in _trainable(bb).items())


def test_a_module_without_the_switch_records_nothing(tmp_path):
    mgr = _mgr(tmp_path, skip_optimizer=True)
    plain_module = torch.nn.Linear(3, 2)
    mgr.save(0, plain_module, None)
    assert "split_adapters" not in _payload(_file(mgr, 0))
    check_split_adapters({}, plain_module, "test")  # nothing recorded, nothing asked: fine


def test_averaging_keeps_the_layout_and_refuses_a_mix():
    a = {"step": 1, "trainable_state_dict": {"w": torch.ones(2)}, "split_adapters": True}
    b = {"step": 2, "trainable_state_dict": {"w": torch.zeros(2)}, "split_adapters": True}
    out = average_trainable([a, b])
    assert out["split_adapters"] is True
    assert torch.equal(out["trainable_state_dict"]["w"], torch.full((2,), 0.5))
    old = [{k: v for k, v in p.items() if k != "split_adapters"} for p in (a, b)]
    assert "split_adapters" not in average_trainable(old)
    with pytest.raises(ValueError, match="only some of the inputs"):
        average_trainable([a, old[1]])
    with pytest.raises(ValueError, match="disagree about split_adapters"):
        average_trainable([a, {**b, "split_adapters": False}])


# ---------------------------------------------------------------- the process


def _config(out, transport=None, split: bool = True, **kw) -> AdvantageTrainerConfig:
    kw.setdefault("algorithm", "arm")
    return AdvantageTrainerConfig(
        model=ValueNetworkConfig(base_model_name="tiny", lora=LORA, polyak_tau=0.005, split_adapters=split),
        output_dir=out,
        transport_input_dir=transport,
        **kw,
    )


def _run(monkeypatch, out, cycles: int, **kw):
    """The real train() entrypoint on the tiny CPU backbone. Returns its backbone."""
    transport = out / "transport"
    sender = FileSystemAdvantageTrainingBatchSender(transport)
    for i in range(cycles):
        sender.send(AdvantageTrainingBatch(examples=_batch().examples, step=i))
    config = _config(out, transport, max_steps=cycles, **kw)
    seen = SimpleNamespace(backbone=None)
    real_setup = tr.setup_value_optimizer

    def setup_spy(backbone, *args, **kwargs):
        seen.backbone = backbone
        return real_setup(backbone, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(tr, "AutoModel", SimpleNamespace(from_pretrained=lambda *a, **k: _tiny()))
        mp.setattr(tr, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: _CharTok()))
        mp.setattr(torch.cuda, "is_available", lambda: False)  # a unit test never touches a GPU
        mp.setattr(tr, "setup_value_optimizer", setup_spy)
        try:
            tr.train(config)
        finally:
            reset_logger()
    return seen.backbone


def test_the_real_trainer_runs_with_split_adapters(tmp_path, monkeypatch):
    out = tmp_path / "run"
    bb = _run(
        monkeypatch, out, 2, warm_start_path=_warm(tmp_path, True), ckpt=CheckpointConfig(interval=1),
        milestone_every_steps=1, fp32_master=True, learning_rate=1e-3, head_learning_rate=1e-4,
        max_grad_norm=1.0,
    )
    assert bb.split_adapters is True
    assert _reading(bb) != _reading(_bb())  # it trained away from the warm weights
    final = out / "checkpoints" / "step_2" / "trainer" / "value_state.pt"
    milestone = out / "milestones" / "checkpoints" / "step_2" / "trainer" / "value_state.pt"
    for path in (final, milestone):
        assert _payload(path)["split_adapters"] is True
        again = _bb()
        load_warm_start(again, path)
        assert _reading(again) == _reading(bb)
        with pytest.raises(ValueError, match="split_adapters"):
            load_warm_start(_bb(split=False), path)


def test_the_trainer_refuses_what_it_cannot_do(tmp_path, monkeypatch):
    with pytest.raises(NotImplementedError, match="action-level algorithm only"):
        _run(monkeypatch, tmp_path / "ppo", 1, algorithm="ppo")
    for split in (True, False):
        with pytest.raises(ValueError, match="split_adapters"):
            _run(monkeypatch, tmp_path / f"run-{split}", 1, split=split, warm_start_path=_warm(tmp_path, not split))


def test_without_the_switch_the_trainer_is_as_it_was(tmp_path, monkeypatch):
    bb = _run(monkeypatch, tmp_path / "run", 1, split=False, ckpt=CheckpointConfig(interval=1))
    assert bb.split_adapters is False
    payload = _payload(tmp_path / "run" / "checkpoints" / "step_1" / "trainer" / "value_state.pt")
    assert payload["split_adapters"] is False


# ---------------------------------------------------------------- server and trainer


def _behind(monkeypatch, client: TestClient, log: list | None = None) -> None:
    """The trainer's HTTP client talks to the real server app."""

    def handler(request):
        if log is not None:
            log.append(dict(request.url.params))
        r = client.post(
            request.url.path,
            params=dict(request.url.params),
            content=request.content,
            headers={"Content-Type": "application/octet-stream"},
        )
        return httpx.Response(r.status_code, content=r.content)

    _http(monkeypatch, handler)


@pytest.mark.parametrize("trainer_split", [True, False])
def test_a_server_of_the_other_layout_stops_the_trainer(monkeypatch, trainer_split):
    monkeypatch.delenv("PRIME_RL_ADV_Q_PLUS_MODE", raising=False)
    bb = _bb(split=trainer_split)
    with TestClient(_app(monkeypatch, split_adapters=not trainer_split)) as client:
        _behind(monkeypatch, client)
        served = _trainable(client.app.state.backbone)
        with pytest.raises(SplitAdaptersMismatch, match="split_adapters mismatch"):
            tr._broadcast_weights(bb, URL)
        waits: list = []
        with pytest.raises(SplitAdaptersMismatch, match="split_adapters mismatch"):
            tr._push_resume_weights(bb, URL, 4, sleep=waits.append)
        assert waits == []  # not retried
        assert client.get("/weight_status").json() == {"weight_step": 0}
        assert all(torch.equal(served[n], p) for n, p in _trainable(client.app.state.backbone).items())


def test_matching_layouts_broadcast_and_hand_over(monkeypatch):
    monkeypatch.delenv("PRIME_RL_ADV_Q_PLUS_MODE", raising=False)
    bb, sent = _bb(), []
    with TestClient(_app(monkeypatch, split_adapters=True)) as client:
        _behind(monkeypatch, client, sent)
        assert tr._broadcast_weights(bb, URL) is True
        assert tr._push_resume_weights(bb, URL, 4) == 1
        assert sent == [{"split_adapters": "1"}, {"split_adapters": "1", "weight_step": "4"}]
        assert client.get("/weight_status").json() == {"weight_step": 4}
        assert _reading(client.app.state.backbone) == _reading(bb)


def test_without_the_switch_the_trainer_sends_what_it_always_sent(monkeypatch):
    sent = []

    def handler(request):
        sent.append(dict(request.url.params))
        return httpx.Response(200, json={"status": "ok"})

    _http(monkeypatch, handler)
    plain = _bb(split=False)
    assert tr._post_weights(plain, URL, timeout=5.0) is None
    assert tr._post_weights(plain, URL, timeout=5.0, weight_step=7) is None
    assert sent == [{}, {"weight_step": "7"}]
