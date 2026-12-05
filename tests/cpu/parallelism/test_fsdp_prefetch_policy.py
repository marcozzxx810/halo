"""FSDP unit selection and representative ordering, executable without torch."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import pytest


class PrefetchPolicyTests(unittest.TestCase):
    def setUp(self):
        self.raw = None
        source = Path(__file__).resolve().parents[3] / "halo/distributed/fsdp.py"
        module = ast.parse("from __future__ import annotations")
        module.body.extend(
            n
            for n in ast.parse(source.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name in {"layers_per_shard_group", "_install_forward_prefetch"}
        )
        self.scope = {"LAYERS_PER_UNIT": 2, "env_str": lambda name: self.raw}
        exec(compile(module, str(source), "exec"), self.scope)

    def test_default_and_246_keep_zero3_single_layer(self):
        for raw, expected in ((None, 2), ("", 2), ("2", 2), ("4", 4), ("6", 6)):
            self.raw = raw
            self.assertEqual(self.scope["layers_per_shard_group"](False), expected)
            self.assertEqual(self.scope["layers_per_shard_group"](True), 1)

    def test_invalid_sizes_raise(self):
        for value in ("0", "-2", "3", "5", "2.0", "bad"):
            self.raw = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "must be 2, 4, or 6"):
                self.scope["layers_per_shard_group"](False)

    def test_one_representative_per_group_in_forward_order(self):
        calls = []

        def module(name, group):
            return SimpleNamespace(
                name=name,
                _get_fsdp_state=lambda: SimpleNamespace(_fsdp_param_group=group),
                set_modules_to_forward_prefetch=lambda targets: calls.append(
                    (name, [target.name for target in targets])
                ),
            )

        root, embed, a, b = (object() for _ in range(4))
        modules = [
            module("root_tied_weight", root),
            module("embedding", embed),
            module("unit0_first", a),
            module("unit0_second", a),
            module("no_params", None),
            module("unit1_first", b),
        ]
        self.scope["_install_forward_prefetch"](modules)
        self.assertEqual(
            calls,
            [
                ("root_tied_weight", ["embedding"]),
                ("embedding", ["unit0_first"]),
                ("unit0_first", ["unit1_first"]),
                ("unit1_first", []),
            ],
        )

    def test_no_groups_needs_no_prefetch_api(self):
        empty = SimpleNamespace(_get_fsdp_state=lambda: SimpleNamespace(_fsdp_param_group=None))
        self.scope["_install_forward_prefetch"]([empty])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
