"""Host-only execution of the staging pool with deliberately delayed DMA reads (stdlib unittest)."""

import ast
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest


class _Buffer:
    def __init__(self, values, stream, offset=0, length=None):
        self.values, self.stream, self.offset = values, stream, offset
        self.length = len(values) if length is None else length
        self.shape = (self.length,)

    def __getitem__(self, item):
        return _Buffer(self.values, self.stream, self.offset + item.start, item.stop - item.start)

    def view(self, rows, cols):
        self.shape = (rows, cols)
        return self

    def copy_(self, source):
        self.values[self.offset : self.offset + self.length] = source.read()

    def read(self):
        return self.values[self.offset : self.offset + self.length]

    def to(self, device, non_blocking):
        assert non_blocking
        copy = _Copy(self)
        self.stream().copies.append(copy)
        return copy


class _Copy:
    def __init__(self, source):
        self.source, self.values = source, None

    def finish(self):
        if self.values is None:
            self.values = self.source.read()[:]


class _Event:
    def __init__(self):
        self.copies = []
        self.waits = 0
        self.records = 0

    def record(self, stream):
        self.copies = stream.copies[:]
        self.records += 1

    def query(self):
        return all(copy.values is not None for copy in self.copies)

    def synchronize(self):
        self.waits += 1
        for copy in self.copies:
            copy.finish()


class StagingOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.stream = SimpleNamespace(cuda_stream=1, copies=[])
        self.allocations = []

        def empty(size, *, dtype, device, pin_memory):
            self.assertEqual(device, "cpu")
            self.assertTrue(pin_memory)
            buffer = _Buffer([None] * size, lambda: self.stream)
            self.allocations.append(buffer)
            return buffer

        torch = SimpleNamespace(
            empty=empty,
            int64="i64",
            float32="f32",
            cuda=SimpleNamespace(
                Event=_Event,
                current_stream=lambda device: self.stream,
            ),
        )
        source = Path(__file__).resolve().parents[3] / "halo/optimizers/adamw_bf16.py"
        tree = ast.parse(source.read_text())
        nodes = [
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in {"_PinnedTableSlab", "_PinnedTablePool"}
        ]
        module = ast.parse("from __future__ import annotations")
        module.body.extend(nodes)
        scope = {"torch": torch, "contextmanager": contextmanager, "_INDEX_ROWS": 7}
        exec(compile(module, str(source), "exec"), scope)
        self.pool = scope["_PinnedTablePool"]()

    def tables(self, value, n):
        return (
            _Buffer([value] * (7 * n), lambda: self.stream).view(7, n),
            _Buffer([value + 0.5] * (8 * n), lambda: self.stream).view(8, n),
        )

    def test_slices_and_reuse_never_overwrite_pending_dma(self):
        copies = []
        for step in range(7):
            with self.pool.step(5):
                for launch, n in enumerate((2, 3)):
                    value = step * 10 + launch
                    index, hparams = self.pool.stage(*self.tables(value, n), "cuda:0")
                    copies.append((index, hparams, value, n))
        for ring in self.pool._rings.values():
            for slab in ring:
                slab.done.synchronize()
        self.assertEqual(len(self.allocations), 4, "two pinned tensors per slab, never per launch")
        for index, hparams, value, n in copies:
            self.assertEqual(index.values, [value] * (7 * n))
            self.assertEqual(hparams.values, [value + 0.5] * (8 * n))

    def test_exception_records_event_before_reuse(self):
        with self.assertRaisesRegex(ValueError, "later launch"):
            with self.pool.step(1):
                first, _ = self.pool.stage(*self.tables(11, 1), "cuda:0")
                raise ValueError("later launch")
        for value in (22, 33):
            with self.pool.step(1):
                self.pool.stage(*self.tables(value, 1), "cuda:0")
        self.assertEqual(first.values, [11] * 7)
        self.assertIsNone(self.pool._active)

    def test_growth_waits_before_replacing_slab(self):
        copies = []
        for size in (1, 1, 4):
            with self.pool.step(size):
                copies.append(self.pool.stage(*self.tables(size, size), "cuda:0")[0])
        self.assertEqual(copies[0].values, [1] * 7)
        self.assertEqual(len(self.allocations), 6)

    def test_streams_have_distinct_ownership(self):
        other = SimpleNamespace(cuda_stream=2, copies=[])
        first_stream = self.stream
        with self.pool.step(1):
            first, _ = self.pool.stage(*self.tables(11, 1), "cuda:0")
            self.stream = other
            second, _ = self.pool.stage(*self.tables(22, 1), "cuda:0")
        self.assertEqual(len(self.pool._rings), 2)
        for stream in (first_stream, other):
            for copy in stream.copies:
                copy.finish()
        self.assertEqual(first.values, [11] * 7)
        self.assertEqual(second.values, [22] * 7)

    def test_overlapping_steps_are_rejected(self):
        with self.pool.step(1), self.assertRaisesRegex(RuntimeError, "overlapping"):
            with self.pool.step(1):
                pass


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
