"""验证两条路线共用同一份原始 IR，并检查自写 pass 的改写边界。"""

from functools import partial
import unittest

import numpy as np

import factor_compiler as fc
import test_arrays
from array_compiler.backend import BUILD, CUSTOM_PASSES, optimize_custom
from compare_backends import square


has_plugin = (BUILD / "square-pass" / "square_vectorize.so").is_file()


@unittest.skipUnless(has_plugin, "build factor_passes to test the custom pipeline")
class CustomArrayTests(test_arrays.ArrayCompilerTests):
    compile = staticmethod(partial(fc.compile, backend="custom"))


@unittest.skipUnless(has_plugin, "build factor_passes to test the custom pipeline")
class PipelineTests(unittest.TestCase):
    def test_same_source_and_custom_vectorization(self):
        # 首地址故意错开一个字节，且包含三个尾元素。
        data = np.ndarray(7, dtype=float, buffer=bytearray(57), offset=1)
        data[:] = [3., np.nan, np.inf, -np.inf, -0., 1e-160, 2.]
        default = fc.compile(square)
        custom = fc.compile(square, backend="custom")
        for kernel in (default, custom):
            self.assertEqual(kernel.emit_llvm(data), kernel.last_llvm)
            self.assertEqual(kernel.last_assembly, "")
            for n in (7, 0, 2, 4, 1):
                np.testing.assert_array_equal(kernel(data[:n]), np.square(data[:n]))
            kernel.emit_llvm(data)
        self.assertEqual(default.last_source, custom.last_source)
        self.assertEqual(default.llvm_stages["raw"], custom.llvm_stages["raw"])
        self.assertEqual(list(custom.llvm_stages), ["raw", "prepare-ssa", *CUSTOM_PASSES])
        self.assertNotIn("fmul <4 x double>", custom.llvm_stages["lab-dce"])
        self.assertIn("fmul <4 x double>", custom.last_llvm)
        with self.assertRaises(ValueError):
            fc.compile(square, backend="typo")

    def test_scalar_passes_in_isolation(self):
        # 重复表达式、无用乘法和有符号溢出标志各有一个清晰的断言。
        source = """define i32 @scalar(i32 %x, i32 %y, ptr %out) {
          %constant = mul i32 2, 3
          %identity = add i32 %x, 0
          %a = add i32 %identity, %y
          %b = add i32 %x, %y
          %poison_if_overflow = add nsw i32 %x, %y
          store i32 %poison_if_overflow, ptr %out
          %dead = mul i32 %x, %a
          %both = xor i32 %a, %b
          %result = add i32 %both, %constant
          ret i32 %result
        }"""
        stages = {}
        optimize_custom(source, stages)
        self.assertIn("%result = add i32 %both, 6", stages["lab-fold"])
        self.assertIn("%a = add i32 %x, %y", stages["lab-fold"])
        self.assertIn("xor i32 %a, %a", stages["lab-cse"])
        self.assertIn("add nsw", stages["lab-cse"])
        self.assertIn("%dead =", stages["lab-cse"])
        self.assertNotIn("%dead =", stages["lab-dce"])
        self.assertNotIn("%constant =", stages["lab-dce"])
        self.assertNotIn("%identity =", stages["lab-dce"])
        self.assertNotIn("%b =", stages["lab-dce"])
        self.assertIn("store i32", stages["lab-dce"])
