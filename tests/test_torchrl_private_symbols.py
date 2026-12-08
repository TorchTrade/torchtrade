"""Import every private TorchRL symbol TorchTrade relies on.

Underscore modules and helpers are not a stable TorchRL API. A rename used to
show up as an unrelated failure deep in a training run. This module walks the
tree, collects those imports, and imports each one so the next bump fails here
with the symbol's name.

``torchrl.trainers.helpers.models.ACTIVATIONS`` is included even though the
name is not underscore-prefixed: that helpers module is the one the examples
import, and it is not part of the public surface.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCAN_ROOTS = (REPO / "torchtrade", REPO / "examples", REPO / "tests")

# Not underscore-prefixed, but not a public TorchRL symbol either.
EXPLICIT_PRIVATE = {
    "torchrl.trainers.helpers.models": frozenset({"ACTIVATIONS"}),
}

# Symbols this upgrade was written against. If the scanner stops seeing one,
# the tree changed or the scanner broke — either way this fails instead of
# going green on an empty import list.
REQUIRED = frozenset(
    {
        ("torchrl.objectives.utils", "_reduce"),
        ("torchrl.objectives.utils", "_maybe_add_or_extend_key"),
        ("torchrl.objectives.utils", "_maybe_get_or_select"),
        ("torchrl.objectives.utils", "_sum_td_features"),
        ("torchrl._utils", "logger"),
        ("torchrl._utils", "VERBOSE"),
        ("torchrl._utils", "timeit"),
        ("torchrl._utils", "compile_with_warmup"),
        ("torchrl.trainers.helpers.models", "ACTIVATIONS"),
    }
)


def _is_private(module: str, name: str) -> bool:
    if name in EXPLICIT_PRIVATE.get(module, ()):
        return True
    if name.startswith("_"):
        return True
    return any(part.startswith("_") for part in module.split("."))


def _private_imports() -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for root in SCAN_ROOTS:
        for path in root.rglob("*.py"):
            if path.name == Path(__file__).name:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not node.module:
                    continue
                module = node.module
                if module != "torchrl" and not module.startswith("torchrl."):
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    if _is_private(module, alias.name):
                        found.add((module, alias.name))
    return found


PRIVATE = _private_imports()


def test_private_symbol_scan_covers_the_known_set():
    missing = REQUIRED - PRIVATE
    assert not missing, (
        "scanner missed private TorchRL imports still required by this upgrade: "
        f"{sorted(missing)}"
    )
    assert PRIVATE, "no private TorchRL imports found; the scanner matched nothing"


@pytest.mark.parametrize(
    ("module", "name"),
    sorted(PRIVATE),
    ids=[f"{module}.{name}" for module, name in sorted(PRIVATE)],
)
def test_private_torchrl_symbol_imports(module, name):
    """The import itself is the assertion: ImportError names the symbol upstream removed."""
    imported = __import__(module, fromlist=[name])
    assert hasattr(imported, name), f"{module} no longer defines {name}"
    assert getattr(imported, name) is not None


def _source(obj) -> str:
    return textwrap.dedent(inspect.getsource(obj))


def _plain_functions(cls) -> dict[str, object]:
    """Functions on the MRO without invoking descriptors.

    ``inspect.getmembers`` evaluates properties, and ``vLLMWrapper`` has one
    that imports vllm.
    """
    found: dict[str, object] = {}
    for base in cls.__mro__:
        for name, member in base.__dict__.items():
            if name in found:
                continue
            func = member
            if isinstance(member, (staticmethod, classmethod)):
                func = member.__func__
            elif isinstance(member, property):
                continue
            if inspect.isfunction(func):
                found[name] = func
    return found


def _calls_attr(func, attr: str) -> bool:
    """True when ``func`` contains a call of ``.attr(...)``.

    Comments and strings are not calls, so a leftover mention does not count.
    """
    try:
        tree = ast.parse(_source(func))
    except (OSError, TypeError, SyntaxError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == attr:
                return True
    return False


def _loads_attr(func, attr: str) -> bool:
    try:
        tree = ast.parse(_source(func))
    except (OSError, TypeError, SyntaxError):
        return False
    return any(
        isinstance(node, ast.Attribute) and node.attr == attr for node in ast.walk(tree)
    )


def _assigns_self_attr(func, attr: str) -> bool:
    """True when ``func`` assigns ``self.<attr>``. A comment that names it does not."""
    try:
        tree = ast.parse(_source(func))
    except (OSError, TypeError, SyntaxError):
        return False
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else None
        if isinstance(node, ast.AnnAssign):
            targets = [node.target]
        if not targets:
            continue
        for target in targets:
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
                and target.attr == attr
            ):
                return True
    return False


def _other_methods_call(cls, hook: str) -> list[str]:
    """Names of methods on ``cls``, other than ``hook`` itself, that call it."""
    callers = []
    for name, member in _plain_functions(cls).items():
        if name == hook:
            continue
        if _calls_attr(member, hook):
            callers.append(name)
    return callers


def test_llm_private_hooks_are_still_called():
    """The wrappers override these hooks. Existence is not enough: if the caller
    stops invoking them, the override sits unused and the stock path runs."""
    llm = pytest.importorskip("torchrl.modules.llm")
    # These two are called by the wrapper itself. The dist hooks are the
    # implementations; GRPOLoss._get_cur_log_prob is what invokes them.
    wrapper = llm.vLLMWrapper
    for hook in ("_call_generate", "_get_wrapper_specific_kwargs"):
        assert hasattr(wrapper, hook), f"vLLMWrapper.{hook} was removed"
        assert _other_methods_call(wrapper, hook), f"vLLMWrapper no longer calls {hook}"
    transformers = llm.TransformersWrapper
    for hook in ("_get_rlhf_dist", "_get_generic_dist", "_get_sft_dist"):
        assert hasattr(transformers, hook), f"TransformersWrapper.{hook} was removed"

    grpo = pytest.importorskip("torchrl.objectives.llm.grpo")
    assert hasattr(grpo, "GRPOLossOutput")
    loss = grpo.GRPOLoss
    for hook in ("_compute_policy_objective", "_clip_bounds"):
        assert hasattr(loss, hook), f"GRPOLoss.{hook} was removed"
    assert _calls_attr(loss.forward, "_compute_policy_objective")
    assert _loads_attr(loss._compute_policy_objective, "_clip_bounds")
    for hook in ("_get_rlhf_dist", "_get_generic_dist", "_get_sft_dist"):
        assert _calls_attr(loss._get_cur_log_prob, hook), (
            f"GRPOLoss._get_cur_log_prob no longer calls {hook}"
        )


def test_coverage_tracker_can_still_unwrap_via_env():
    """``CoverageTracker._get_base_env`` walks ``env._env``. That attribute is
    not an import, so the import scan above does not see it.

    TorchRL writes it on ``_EnvWrapper`` (gym-style wrappers). ``TransformedEnv``
    uses ``base_env`` instead, which the same walker checks second.
    """
    from torchrl.envs.common import _EnvWrapper

    assert _assigns_self_attr(_EnvWrapper.__init__, "_env"), (
        "_EnvWrapper.__init__ no longer assigns self._env"
    )
    tracker = (REPO / "torchtrade" / "envs" / "transforms" / "coverage_tracker.py").read_text()
    tree = ast.parse(textwrap.dedent(tracker))
    assert any(
        isinstance(node, ast.Attribute) and node.attr == "_env" for node in ast.walk(tree)
    ), "CoverageTracker no longer reads ._env"
