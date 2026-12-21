"""split_adapters in the launcher's config (testbed architecture 3, online).

The Advantage Server and the Advantage Trainer each build their own value backbone
from their own part of the config. The weights have the same names and shapes with
and without split adapters, so a config where the two parts disagree would start and
run; the launcher's config class has to refuse it. Built on the run A config.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
import tomli_w

from prime_rl.configs.advantage_server import AdvantageServerConfig
from prime_rl.configs.advantage_trainer import AdvantageTrainerConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.utils.config import cli

RUN_A = Path(__file__).resolve().parents[2] / "configs" / "alfworld" / "arm_action_1.5b_ctx2048_pps_redesign_a.toml"


def _load(tmp_path: Path, server: bool | None, trainer: bool | None, algorithm: str | None = None) -> RLConfig:
    raw = tomllib.loads(RUN_A.read_text(encoding="utf-8"))
    if server is not None:
        raw["advantage_server"]["split_adapters"] = server
    if trainer is not None:
        raw["advantage_trainer"]["model"]["split_adapters"] = trainer
    if algorithm is not None:
        raw["orchestrator"]["algorithm"] = algorithm
        raw["advantage_trainer"]["algorithm"] = algorithm
    path = tmp_path / "config.toml"
    path.write_text(tomli_w.dumps(raw), encoding="utf-8")
    return cli(RLConfig, args=["@", path.as_posix()])


def test_the_switch_is_off_unless_asked_for(tmp_path):
    cfg = _load(tmp_path, None, None)
    assert cfg.advantage_server.split_adapters is False
    assert cfg.advantage_trainer.model.split_adapters is False


def test_both_processes_get_the_switch(tmp_path):
    cfg = _load(tmp_path, True, True)
    assert cfg.advantage_server.split_adapters is True
    assert cfg.advantage_trainer.model.split_adapters is True
    # what the launcher writes into advantage_server.toml / advantage_trainer.toml
    server = cfg.advantage_server.model_dump(exclude_none=True, mode="json")
    trainer = cfg.advantage_trainer.model_dump(exclude_none=True, mode="json")
    assert server["split_adapters"] is True and trainer["model"]["split_adapters"] is True
    # and what each process reads back from its file
    assert AdvantageServerConfig(**tomllib.loads(tomli_w.dumps(server))).split_adapters is True
    assert AdvantageTrainerConfig(**tomllib.loads(tomli_w.dumps(trainer))).model.split_adapters is True


@pytest.mark.parametrize(("server", "trainer"), [(True, False), (False, True), (True, None), (None, True)])
def test_a_config_where_the_two_disagree_is_refused(tmp_path, server, trainer):
    with pytest.raises(Exception, match="must be equal"):
        _load(tmp_path, server, trainer)


def test_split_adapters_need_action_level_arm(tmp_path):
    with pytest.raises(Exception, match="orchestrator.algorithm='arm' only"):
        _load(tmp_path, True, True, algorithm="ppo")
