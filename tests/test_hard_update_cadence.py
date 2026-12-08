"""The example HardUpdate interval is N+1 so copies land on the 0.13 steps.

TorchRL 0.15 copies when ``counter + 1 >= interval`` (every N calls). 0.13
copied when ``counter == interval`` after a counter that starts at 0, which is
every N+1 calls. DQN and both IQL builders pass the configured interval plus one.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from tensordict.nn import TensorDictModule
from torchrl.objectives import DQNLoss, HardUpdate

REPO = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _q_module() -> TensorDictModule:
    net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
    return TensorDictModule(net, in_keys=["observation"], out_keys=["action_value"])


def _dqn_loss() -> DQNLoss:
    return DQNLoss(
        _q_module(), action_space="categorical", delay_value=True, loss_function="l2"
    )


def _old_013_copy_steps(interval: int, n_steps: int) -> list[int]:
    """Steps (1-based) on which TorchRL 0.13 HardUpdate copied."""
    counter = 0
    copied = []
    for step in range(1, n_steps + 1):
        if counter == interval:
            copied.append(step)
            counter = 0
        else:
            counter += 1
    return copied


def _copy_steps(updater: HardUpdate, n_steps: int) -> list[int]:
    loss = updater.loss_module
    source = next(
        p
        for p in loss.value_network_params.values(True, True)
        if torch.is_tensor(p) and p.is_floating_point()
    )
    target = next(
        p
        for p in loss.target_value_network_params.values(True, True)
        if torch.is_tensor(p) and p.is_floating_point() and p.shape == source.shape
    )
    copied = []
    for step in range(1, n_steps + 1):
        before = target.detach().clone()
        with torch.no_grad():
            source.add_(1)
        updater.step()
        if not torch.equal(target, before):
            copied.append(step)
    return copied


@pytest.fixture
def _noop_value_estimator(monkeypatch):
    monkeypatch.setattr(DQNLoss, "make_value_estimator", lambda self, *a, **k: None)


def test_dqn_hard_update_matches_013(_noop_value_estimator):
    utils = _load(REPO / "examples/online_rl/dqn/utils.py", "dqn_utils_cadence")
    interval = 4
    _loss, updater = utils.make_loss_module(
        SimpleNamespace(loss=SimpleNamespace(gamma=0.9, hard_update_freq=interval)),
        _q_module(),
    )
    assert updater.value_network_update_interval == interval + 1
    assert _copy_steps(updater, 24) == _old_013_copy_steps(interval, 24)


@pytest.mark.parametrize(
    "relpath",
    ["examples/online_rl/iql/utils.py", "examples/offline_rl/iql/utils.py"],
)
def test_iql_hard_update_matches_013(relpath, _noop_value_estimator, monkeypatch):
    utils = _load(REPO / relpath, "iql_utils_cadence_" + Path(relpath).parts[-3])
    def _iql_loss(*_a, **k):
        assert k.get("use_prioritized_weights") is False
        return _dqn_loss()

    monkeypatch.setattr(utils, "DiscreteIQLLoss", _iql_loss)
    interval = 2
    _loss, updater = utils.make_discrete_loss(
        SimpleNamespace(
            loss_function="l2",
            temperature=1.0,
            expectile=0.5,
            gamma=0.9,
            hard_update_interval=interval,
        ),
        [None, None, None],
        "cpu",
    )
    assert updater.value_network_update_interval == interval + 1
    assert _copy_steps(updater, 18) == _old_013_copy_steps(interval, 18)
