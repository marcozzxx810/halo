"""Execute AdamWBF16's host and eager code with real CPU tensors, without importing the CUDA-only Triton package."""

import ast
import functools
import hashlib
import logging
import math
from collections import defaultdict
from contextlib import contextmanager
from types import SimpleNamespace
from typing import NamedTuple

import torch

from tests.common.repo import REPO_ROOT


class _Constexpr(int):
    @property
    def value(self):
        return int(self)


def load_definitions(path, scope, names=None, excluded=()):
    source = REPO_ROOT / path
    tree = ast.parse(source.read_text())
    module = ast.parse("from __future__ import annotations")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            if node.name not in excluded and (names is None or node.name in names):
                module.body.append(node)
        elif names is None and isinstance(node, ast.Assign | ast.AnnAssign):
            module.body.append(node)
    exec(compile(module, str(source), "exec"), scope)
    return scope


def load_optimizer():
    scope = {
        "__name__": __name__,
        "torch": torch,
        "Tensor": torch.Tensor,
        "functools": functools,
        "hashlib": hashlib,
        "logging": logging,
        "math": math,
        "defaultdict": defaultdict,
        "contextmanager": contextmanager,
        "NamedTuple": NamedTuple,
        "tl": SimpleNamespace(constexpr=_Constexpr),
        "to_local": lambda tensor: tensor,
    }
    # Flags are controlled directly per isolated scope; no global module/torch monkeypatch survives a test.
    scope["env_flag"] = lambda name, default: scope.get("flags", {}).get(name, default)
    scope["env_int"] = lambda name, default: scope.get("flags", {}).get(name, default)
    load_definitions("halo/optimizers/step_skip.py", scope)
    load_definitions("halo/optimizers/stochastic_rounding.py", scope, excluded={"sr_round_to_bf16"})
    return load_definitions(
        "halo/optimizers/adamw_bf16.py", scope, excluded={"_program_blocks", "_adam_bf16_sr_kernel", "_halvings"}
    )
