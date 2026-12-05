"""Host scalar conversion preserves the Python-double reciprocal, including fp32-rounding adversaries."""

import ast
import struct
import unittest
from pathlib import Path
from types import SimpleNamespace

import pytest


class _Scalar:
    def __init__(self, value):
        self.value = value
        self.reads = 0

    def item(self):
        self.reads += 1
        return self.value


class SoftcapScalarTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[3] / "halo/kernels/fused_softcap_ce.py"
        module = ast.parse("from __future__ import annotations")
        module.body.extend(
            n
            for n in ast.parse(source.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "resolve_softcap_denominator"
        )
        scope = {"torch": SimpleNamespace(Tensor=_Scalar)}
        exec(compile(module, str(source), "exec"), scope)
        self.resolve = scope["resolve_softcap_denominator"]

    def test_int_float_and_tensor_take_identical_python_values(self):
        for value in (0, -1, 1, 3, 7, 16777217, 3.25):
            scalar = _Scalar(value)
            actual = self.resolve(None, None, scalar)
            self.assertEqual(actual.hex(), float(value).hex())
            self.assertEqual(actual, self.resolve(None, None, value))
            self.assertEqual(scalar.reads, 1)

    def test_python_reciprocal_is_not_replaced_by_fp32_division(self):
        def fp32(value):
            return struct.unpack("f", struct.pack("f", value))[0]

        denominator = self.resolve(None, None, _Scalar(16777217))
        self.assertEqual((1.0 / denominator).hex(), (1.0 / 16777217).hex())
        self.assertNotEqual(fp32(1.0 / denominator), fp32(1.0 / fp32(denominator)))

    def test_non_positive_denominators_keep_the_empty_loss_branch(self):
        for value in (0, -0.0, -1):
            self.assertLessEqual(self.resolve(None, None, _Scalar(value)), 0.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
