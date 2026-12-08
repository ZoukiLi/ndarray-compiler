"""覆盖新循环调度可能出错的形状、共享结果与特殊值。由 WSL NumPy 执行。"""

import unittest

import numpy as np

import factor_compiler as fc
from sensor_example import sensor_report, numpy_report


class ArrayCompilerTests(unittest.TestCase):
    compile = staticmethod(fc.compile)

    def test_sensor_and_dynamic_rows(self):
        kernel = self.compile(sensor_report)
        rng = np.random.default_rng(42)
        for rows in (0, 2, 31, 32, 33, 103, 4097):
            data = rng.normal(size=(rows, 8))
            baseline = np.zeros(8)
            actual = kernel(data, baseline)
            for name, expected in numpy_report(data, baseline).items():
                np.testing.assert_allclose(actual[name], expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(len(kernel.specializations), 1)
        self.assertNotIn("std::vector<", kernel.last_source)
        self.assertIn("finite_sum", kernel.last_source)

    def test_broadcast_axes_empty_columns_and_masks(self):
        def formula(a, b):
            z = a + b
            return {"z": z, "row": fc.sum(z, axis=-1),
                    "column": fc.sum(z, axis=0), "total": fc.sum(z),
                    "mask": z >= 2.0}
        kernel = self.compile(formula)
        for rows, columns in ((3, 4), (0, 4), (3, 0), (1, 4), (7, 4)):
            a = np.arange(rows * columns, dtype=float).reshape(rows, columns)
            b = np.arange(columns, dtype=float)
            z = a + b
            out = kernel(a, b)
            for name, expected in {"z": z, "row": z.sum(-1), "column": z.sum(0),
                                   "total": z.sum(), "mask": z >= 2.0}.items():
                np.testing.assert_array_equal(out[name], expected)
            self.assertEqual(out["mask"].dtype, np.bool_)

    def test_cross_outputs_and_reduction_chains(self):
        def formula(x):
            average = fc.sum(x) / 4.0
            result = x - average
            return {"centered": result, "again": result,
                    "total": fc.sum(result), "first": fc.rolling_mean(result, 1)}
        kernel = self.compile(formula)
        x = np.arange(4, dtype=float)
        out = kernel(x)
        for name in ("centered", "again", "first"):
            np.testing.assert_array_equal(out[name], x - x.mean())
        self.assertEqual(out["total"], 0)
        self.assertFalse(np.shares_memory(out["centered"], out["again"]))

    def test_rolling_recovers_from_nan_and_infinity(self):
        kernel = self.compile(lambda x: fc.rolling_mean(x, 3))
        data = np.array([np.nan, 1, 2, 3, np.inf, 5, -np.inf, 7, 8, 9, 10.])
        with np.errstate(all="ignore"):
            expected = np.lib.stride_tricks.sliding_window_view(data, 3).mean(-1)
        np.testing.assert_allclose(kernel(data), expected, equal_nan=True)
        self.assertEqual(kernel(np.array([1., 2.])).size, 0)
        huge = np.full(8, np.finfo(float).max)
        np.testing.assert_allclose(kernel(huge), huge[:6])
        # 极大项离开窗口之后，前面一起进入的小项仍然需要保留。
        mixed = np.array([1e100, 1., 1., 1., 1.])
        np.testing.assert_allclose(kernel(mixed)[1:], [1., 1.])

    def test_pointwise_outputs_share_loop_and_boolean_selection(self):
        def formula(x):
            return {"a": (x - 1.) * 2., "b": (x - 1.) / 2.,
                    "mask": fc.where(x == 0., True, False)}
        kernel = self.compile(formula)
        x = np.array([-0., np.nan, 3., np.inf])
        result = kernel(x)
        np.testing.assert_array_equal(result["a"], (x - 1.) * 2.)
        np.testing.assert_array_equal(result["b"], (x - 1.) / 2.)
        np.testing.assert_array_equal(result["mask"], x == 0.)
        self.assertEqual(kernel.last_source.count("for (std::size_t"), 1)

    def test_constant_folding_preserves_ieee_bits(self):
        nodes = [("constant", (), "8000000000000000"),
                 ("constant", (), "4000000000000000"), ("mul", (0, 1), None)]
        optimized, outputs = fc._optimize(nodes, (2,))
        self.assertEqual(len(optimized), 1)
        self.assertEqual(optimized[outputs[0]], ("constant", (), "8000000000000000"))

    def test_ieee_comparisons_unaligned_readonly_and_scalar(self):
        kernel = self.compile(lambda x: {"copy": x, "neg": -x, "equal": x == x,
                                       "selected": fc.where(x > 0, x, 0.0)})
        x = np.array([np.nan, np.inf, -np.inf, -0., 0., 2.])
        raw = np.empty(x.nbytes + 1, dtype=np.uint8)
        view = np.ndarray(x.shape, dtype=float, buffer=raw, offset=1)
        view[:] = x
        view.flags.writeable = False
        out = kernel(view)
        np.testing.assert_array_equal(out["copy"], x)
        np.testing.assert_array_equal(out["equal"], x == x)
        np.testing.assert_array_equal(out["selected"], np.where(x > 0, x, 0.))
        self.assertFalse(np.signbit(out["neg"][3]))
        scalar = self.compile(lambda x: fc.sum(x))(np.array(7.))
        self.assertEqual(scalar, 7.)

    def test_constant_outputs_and_optimizer(self):
        def formula(x):
            dead = x + 99.0
            return {"constant": 2.0, "z": (x - 1) * (x - 1), "fold": x * (fc.sum(x) * 0 + 2)}
        optimized = self.compile(formula)
        original = self.compile(formula, optimize=False)
        data = np.arange(8, dtype=float)
        for name, value in original(data).items():
            np.testing.assert_array_equal(optimized(data)[name], value)
        self.assertLess(optimized.ir_after.count(" = sub "), optimized.ir_before.count(" = sub "))
        self.assertNotIn("4058c00000000000", optimized.ir_after)
        np.testing.assert_array_equal(optimized(data)["constant"], np.full(8, 2.))
        constant = self.compile(lambda x: (fc.sum(x) * 0) + 2)(data)
        self.assertEqual(constant, 2)

    def test_invalid_inputs_and_window(self):
        kernel = self.compile(lambda a, b: a + b)
        with self.assertRaises(ValueError):
            kernel(np.ones((3, 4)), np.ones(5))
        with self.assertRaises(ValueError):
            kernel(np.arange(8.)[::2], np.ones(4))
        with self.assertRaises(TypeError):
            kernel(np.ones(3, dtype=np.float32), np.ones(3))
        with self.assertRaises(ValueError):
            self.compile(lambda x: fc.sum(x, axis=2))(np.ones((2, 3)))
        with self.assertRaises(ValueError):
            self.compile(lambda x: fc.rolling_mean(x, 0))
        with self.assertRaises(TypeError):
            self.compile(lambda x: fc.where(x, x, 0.))(np.ones(3))

    def test_reassociate_mode(self):
        kernel = self.compile(sensor_report, math_mode="reassociate")
        data = np.random.default_rng(7).normal(size=(65, 8))
        for name, expected in numpy_report(data, np.zeros(8)).items():
            np.testing.assert_allclose(kernel(data, np.zeros(8))[name], expected,
                                       rtol=1e-12, atol=1e-12)
        window = self.compile(lambda x: fc.rolling_mean(x, 3), math_mode="reassociate")
        mixed = np.array([1e100, 1., 1., 1., 1.])
        np.testing.assert_array_equal(window(mixed)[1:], [1., 1.])


if __name__ == "__main__":
    unittest.main()
