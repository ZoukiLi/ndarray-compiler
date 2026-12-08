"""从 Python 数组函数构图，选择本地代码的优化管线。"""

from .frontend import trace_function, rolling_mean, sum, where
from .graph import _dump, _optimize
from .runtime import Kernel


def compile(function, *, backend="llvm", math_mode="strict", optimize=True):
    if backend not in ("llvm", "custom"):
        raise ValueError("backend must be llvm or custom")
    if math_mode not in ("strict", "reassociate"):
        raise ValueError("math_mode must be strict or reassociate")
    signature, nodes, outputs, names, named = trace_function(function)
    before = _dump(nodes, outputs)
    if optimize:
        nodes, outputs = _optimize(nodes, outputs)
    return Kernel(signature, nodes, outputs, names, named, math_mode, before, backend)
