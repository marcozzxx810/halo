"""CPU unit tests for V6 optimizations: world-safe CPU control collectives, device-resident softcap denominator
precision, and batched FlexAttention window-length gating."""

from __future__ import annotations

import ast
import struct
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tests.common.adamw_bf16_cpu import load_definitions

REPO_ROOT = Path(__file__).resolve().parents[3]


class CpuControlGroupTests(unittest.TestCase):
    def setUp(self):
        self.dist = SimpleNamespace(
            Backend=SimpleNamespace(GLOO="gloo", NCCL="nccl"),
            get_world_size=lambda g=None: 2,
            get_backend=lambda g=None: "nccl",
            new_group=mock.MagicMock(),
            distributed_c10d=SimpleNamespace(_get_default_group=lambda: None),
        )
        self.flags: dict[str, bool] = {}
        self.multi_rank = True
        namespace = {
            "dist": self.dist,
            "env_flag": lambda name, default=False: self.flags.get(name, default),
            "is_multi_rank_run": lambda: self.multi_rank,
            "_world_cpu_group_cache": {},
        }
        self.scope = load_definitions("halo/runtime/collectives.py", namespace, {"cpu_control_group"})
        self.cpu_control_group = self.scope["cpu_control_group"]

    def test_disabled_by_env_returns_none(self):
        self.flags["HALO_CPU_CONTROL_COLLECTIVES"] = False
        self.assertIsNone(self.cpu_control_group(None))

    def test_sub_world_group_returns_none_without_creating_gloo_group(self):
        fake_world = object()
        fake_sub = object()
        self.dist.get_world_size = lambda g=None: 4 if g is None else 2
        self.dist.distributed_c10d._get_default_group = lambda: fake_world
        self.assertIsNone(self.cpu_control_group(fake_sub))
        self.dist.new_group.assert_not_called()

    def test_world_group_caches_gloo_and_rebuilds_when_default_pg_changes(self):
        pg1, pg2 = object(), object()
        gloo1, gloo2 = object(), object()
        self.dist.new_group = mock.MagicMock(side_effect=[gloo1, gloo2])
        self.dist.distributed_c10d._get_default_group = lambda: pg1
        self.assertIs(self.cpu_control_group(None), gloo1)
        self.assertIs(self.cpu_control_group(None), gloo1)
        self.assertEqual(self.dist.new_group.call_count, 1)
        self.dist.distributed_c10d._get_default_group = lambda: pg2
        self.assertIs(self.cpu_control_group(None), gloo2)
        self.assertEqual(self.dist.new_group.call_count, 2)

    def test_already_gloo_default_group_reused_directly(self):
        pg = object()
        self.dist.get_backend = lambda g=None: "gloo"
        self.dist.distributed_c10d._get_default_group = lambda: pg
        self.assertIs(self.cpu_control_group(None), pg)
        self.dist.new_group.assert_not_called()

    def test_gloo_init_error_falls_back_cleanly(self):
        pg = object()
        self.dist.new_group = mock.MagicMock(side_effect=RuntimeError("gloo unavailable"))
        self.dist.distributed_c10d._get_default_group = lambda: pg
        self.assertIsNone(self.cpu_control_group(None))
        self.assertIsNone(self.cpu_control_group(None))
        self.assertEqual(self.dist.new_group.call_count, 1)


class SoftcapDeviceDenomTests(unittest.TestCase):
    def setUp(self):
        source = REPO_ROOT / "halo/kernels/fused_softcap_ce.py"
        module = ast.parse("from __future__ import annotations")
        module.body.extend(
            n
            for n in ast.parse(source.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "resolve_softcap_device_inv_denom"
        )
        scope = {"torch": torch, "env_flag": lambda _name, default=False: default}
        exec(compile(module, str(source), "exec"), scope)
        self.resolve_dev = scope["resolve_softcap_device_inv_denom"]

    def test_cpu_scalar_returns_none_and_fp64_reciprocal_matches_python_float32_cast(self):
        self.assertIsNone(self.resolve_dev(None, None, 1024))
        self.assertIsNone(self.resolve_dev(None, None, torch.tensor(1024)))
        d = torch.tensor(16777217, dtype=torch.int64).to(dtype=torch.float64)
        got = float((1.0 / d).to(dtype=torch.float32).item())
        expected = struct.unpack("f", struct.pack("f", 1.0 / 16777217.0))[0]
        self.assertEqual(got, expected)


class BatchedFlexWindowGateTests(unittest.TestCase):
    def test_batch_gt1_allows_seq_eq_window_while_batch_1_keeps_strict_gt(self):
        source = REPO_ROOT / "halo/models/attention/sdpa_flex_sliding.py"
        text = source.read_text()
        self.assertIn("batched_window = query.shape[0] > 1", text)
        self.assertIn("query.shape[-2] >= min_q and query.shape[-2] > _TILE", text)
        for batch, seq, window, batched_flag, expected in [
            (6, 1024, 1024, True, True),
            (2, 1024, 1024, True, True),
            (1, 1024, 1024, True, False),
            (6, 1024, 1024, False, False),
            (6, 128, 128, True, False),
            (1, 2048, 1024, True, True),
            (2, 2048, 1024, True, True),
        ]:
            min_q = max(window or 0, 128)
            batched_window = batch > 1 and batched_flag
            long_enough = (seq >= min_q and seq > 128) if batched_window else (seq > min_q)
            self.assertEqual(long_enough, expected, f"Failed for {(batch, seq, window, batched_flag)}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
