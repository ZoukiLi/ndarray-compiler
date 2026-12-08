"""数组编译器的公开入口，供 import factor_compiler as fc 使用。"""

from array_compiler import Kernel, compile, rolling_mean, sum, where
from array_compiler.graph import _optimize

__all__ = ["Kernel", "compile", "rolling_mean", "sum", "where"]
