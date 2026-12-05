"""Deferred membership lifecycle and live-gradient semantics, runnable with stdlib unittest."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import pytest

try:
    import torch
except ImportError:
    torch = None


class _DTensor:
    def __init__(self, size=2):
        self.device_mesh = SimpleNamespace(ndim=1, size=lambda: size, shape=(size,))


class _Param:
    def __init__(self, *, expert=False, data=None, trainable=True):
        self.expert, self._data, self.requires_grad = expert, data, trainable
        self.reads = 0
        self.grad = None

    @property
    def data(self):
        self.reads += 1
        return self._data


class _Model:
    def __init__(self):
        self.params = [_Param(expert=True), _Param(), _Param(data=_DTensor()), _Param(expert=True, trainable=False)]
        self.walks = 0

    def named_parameters(self):
        self.walks += 1
        return [(str(i), p) for i, p in enumerate(self.params)]


class GradientMembershipTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3]
        self.enabled = True
        scope = {
            "DTensor": _DTensor,
            "env_flag": lambda name, default: self.enabled,
            "require_ep_config": lambda cfg: cfg,
        }
        module = ast.parse("from __future__ import annotations")
        selected = {
            "ep_layers.py": {"invalidate_param_caches", "_memoized_param_ids"},
            "grad_sync.py": {"_classify_deferred_params", "_run_deferred_grad_sweep"},
        }
        for filename, methods in selected.items():
            source = root / "halo/trainers/parallelism" / filename
            for node in ast.parse(source.read_text()).body:
                if isinstance(node, ast.ClassDef) and node.name in {"EPLayersMixin", "GradientSyncMixin"}:
                    node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
                    module.body.append(node)
                elif isinstance(node, ast.FunctionDef) and node.name in {
                    "same_optimizer_step",
                    "claim_optimizer_step",
                }:
                    module.body.append(node)
        exec(compile(module, str(root), "exec"), scope)

        class Trainer(scope["EPLayersMixin"], scope["GradientSyncMixin"]):
            def __init__(self):
                self.model = _Model()
                self._param_id_caches = {}
                self._fsdp_wrapped = False
                self.state = SimpleNamespace(global_step=0)
                self._ep_config = SimpleNamespace(
                    sweep_reduces_across_replicas=False,
                    is_deferred_dp=True,
                    ep_group_size=2,
                    runs_post_backward_sweep=True,
                    expert_replica_group=None,
                    stage_world_size=2,
                    expert_tp_size=1,
                    fp32_grad_reduce=False,
                )

            def _top_level_model(self):
                return self.model

            def _get_sharded_expert_param_ids(self):
                return self._memoized_param_ids("experts", lambda: {id(p) for p in self.model.params if p.expert})

            def _get_ep_param_ids(self):
                return self._memoized_param_ids("ep", lambda: {id(p) for p in self.model.params if p.expert})

        self.trainer = Trainer()

    def classify(self):
        return self.trainer._classify_deferred_params(self.trainer._ep_config)

    def test_single_group_cache_hit_never_reads_nonexpert_data(self):
        first = self.classify()
        self.assertIs(first, self.classify())
        self.assertEqual(first, ([self.trainer.model.params[0]], [], []))
        self.assertEqual(self.trainer.model.walks, 1)
        self.assertEqual(sum(p.reads for p in self.trainer.model.params), 0)

    def test_trainability_unfreeze_and_freeze_invalidate(self):
        first = self.classify()
        params = self.trainer.model.params
        params[0].requires_grad, params[3].requires_grad = False, True
        second = self.classify()
        self.assertIsNot(first, second)
        self.assertEqual(second[0], [params[3]])
        self.assertEqual(self.trainer.model.walks, 1)

    def test_model_and_wrap_changes_drop_stale_ids(self):
        for mode in ("model", "wrap", "hook", "dict_clear"):
            with self.subTest(mode=mode):
                before = self.classify()
                if mode == "model":
                    self.trainer.model = _Model()
                else:
                    self.trainer.model.params = _Model().params
                    if mode == "wrap":
                        self.trainer._fsdp_wrapped = not self.trainer._fsdp_wrapped
                    elif mode == "hook":
                        self.trainer.invalidate_param_caches()
                    else:
                        self.trainer._param_id_caches.clear()
                after = self.classify()
                self.assertIsNot(before, after)
                self.assertIs(after[0][0], self.trainer.model.params[0])

    def test_general_membership_cached_and_matches_uncached(self):
        self.trainer._ep_config.sweep_reduces_across_replicas = True
        cached = self.classify()
        reads = sum(p.reads for p in self.trainer.model.params)
        self.assertIs(cached, self.classify())
        self.assertEqual(reads, sum(p.reads for p in self.trainer.model.params))
        self.enabled = False
        self.assertEqual(cached, self.classify())
        self.assertGreater(sum(p.reads for p in self.trainer.model.params), reads)
        self.assertEqual([len(x) for x in cached], [1, 1, 1])

    def test_topology_change_revalidates_mesh(self):
        self.trainer._ep_config.sweep_reduces_across_replicas = True
        self.classify()
        self.trainer._ep_config.ep_group_size = 4
        with self.assertRaisesRegex(RuntimeError, "expects FSDP sharding"):
            self.classify()

    def test_live_grad_reads_and_exactly_once_without_torch(self):
        calls = []
        trainer = self.trainer
        p = trainer.model.params[0]
        for step in range(3):
            trainer.state.global_step = step
            p.grad = None if step == 1 else SimpleNamespace(div_=lambda divisor: calls.append(divisor))
            trainer._run_deferred_grad_sweep()
            with self.assertRaisesRegex(RuntimeError, "ran twice"):
                trainer._run_deferred_grad_sweep()
        self.assertEqual(calls, [2, 2])
        trainer.state = SimpleNamespace(global_step=0)
        trainer._run_deferred_grad_sweep()
        self.assertEqual(calls, [2, 2, 2])

    @unittest.skipIf(torch is None, "torch unavailable; run in the Halo image for exact bf16 division")
    def test_live_grads_and_exactly_once_match_uncached_bits(self):
        trainer = self.trainer
        for step in range(4):
            trainer.state.global_step = step
            p = trainer.model.params[0]
            raw = torch.tensor([0.0, -0.0, 1e-38, 0.333, -15.875], dtype=torch.bfloat16)
            p.grad = None if step == 1 else raw.clone()
            trainer._run_deferred_grad_sweep()
            if p.grad is not None:
                cached = p.grad.clone()
                self.assertTrue(torch.equal(cached, raw.clone().div_(2)))
                self.enabled = False
                trainer.state = SimpleNamespace(global_step=step)
                p.grad = raw.clone()
                trainer._run_deferred_grad_sweep()
                self.assertTrue(torch.equal(p.grad, cached))
                self.enabled = True
            with self.assertRaisesRegex(RuntimeError, "ran twice"):
                trainer._run_deferred_grad_sweep()
        trainer.state = SimpleNamespace(global_step=0)
        p.grad = torch.ones(5, dtype=torch.bfloat16)
        trainer._run_deferred_grad_sweep()
        self.assertTrue(torch.equal(p.grad, torch.full((5,), 0.5, dtype=torch.bfloat16)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
