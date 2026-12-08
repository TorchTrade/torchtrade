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


def test_llm_private_hooks_the_wrappers_override_still_exist():
    """ChunkedTransformersWrapper and the vLLM subclass override these. A rename
    leaves the override in place and silently runs the stock path."""
    llm = pytest.importorskip("torchrl.modules.llm")
    expected = {
        "vLLMWrapper": ("_call_generate", "_get_wrapper_specific_kwargs"),
        "TransformersWrapper": (
            "_get_rlhf_dist",
            "_get_generic_dist",
            "_get_sft_dist",
        ),
    }
    for cls_name, hooks in expected.items():
        cls = getattr(llm, cls_name)
        missing = [hook for hook in hooks if not hasattr(cls, hook)]
        assert not missing, f"{cls_name} no longer has {missing}"

    grpo = pytest.importorskip("torchrl.objectives.llm.grpo")
    for hook in ("_compute_policy_objective", "_clip_bounds"):
        assert hasattr(grpo.GRPOLoss, hook), f"GRPOLoss.{hook} was removed"
        assert hasattr(grpo, "GRPOLossOutput")
