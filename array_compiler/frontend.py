"""用符号数组执行 Python 函数，记录各运算的输入节点。"""

import inspect
import struct

import numpy as np


class _Trace:
    def __init__(self):
        self.nodes = []

    def append(self, op, args=(), attr=None):
        index = len(self.nodes)
        self.nodes.append((op, tuple(args), attr))
        return _Column(self, index)

    def value(self, value):
        if isinstance(value, _Column) and value.trace is self:
            return value
        if type(value) in (int, float, bool):
            bits = struct.pack(">d", float(value)).hex()
            return self.append("bool" if type(value) is bool else "constant", attr=bits)
        raise TypeError("expected a value from this formula or a Python int/float/bool")


class _Column:
    """符号数组只记录操作，实际形状由首次调用的 ndarray 确定。"""

    def __init__(self, trace, index):
        self.trace, self.index = trace, index

    def binary(self, op, other, reverse=False):
        left, right = self.index, self.trace.value(other).index
        return self.trace.append(op, (right, left) if reverse else (left, right))

    def __add__(self, x): return self.binary("add", x)
    def __radd__(self, x): return self.binary("add", x, True)
    def __sub__(self, x): return self.binary("sub", x)
    def __rsub__(self, x): return self.binary("sub", x, True)
    def __mul__(self, x): return self.binary("mul", x)
    def __rmul__(self, x): return self.binary("mul", x, True)
    def __truediv__(self, x): return self.binary("div", x)
    def __rtruediv__(self, x): return self.binary("div", x, True)
    def __neg__(self): return self.binary("mul", -1.0)
    def __lt__(self, x): return self.binary("lt", x)
    def __le__(self, x): return self.binary("le", x)
    def __gt__(self, x): return self.binary("gt", x)
    def __ge__(self, x): return self.binary("ge", x)
    def __eq__(self, x): return self.binary("eq", x)
    def __ne__(self, x): return self.binary("ne", x)

    def __bool__(self):
        raise TypeError("use fc.where for elementwise conditions")

    def __array__(self, *args, **kwargs):
        raise TypeError("use factor_compiler operations while tracing")

    __array_ufunc__ = None


def where(condition, yes, no):
    if not isinstance(condition, _Column):
        raise TypeError("where expects a symbolic boolean condition")
    trace = condition.trace
    return trace.append("where", (condition.index, trace.value(yes).index, trace.value(no).index))


def sum(value, axis=None):
    if not isinstance(value, _Column):
        raise TypeError("sum expects a symbolic array")
    if axis is not None and type(axis) is not int:
        raise TypeError("axis must be None or an integer")
    return value.trace.append("sum", (value.index,), axis)


def rolling_mean(value, window):
    if not isinstance(value, _Column):
        raise TypeError("rolling_mean expects a symbolic array")
    if type(window) is not int or not 0 < window <= np.iinfo(np.intp).max:
        raise ValueError("window must be a positive integer fitting a native index")
    return value.trace.append("rolling", (value.index,), window)


def trace_function(function):
    signature = inspect.signature(function)
    parameters = list(signature.parameters.values())
    if not parameters or any(p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                             or p.default is not p.empty for p in parameters):
        raise TypeError("expected positional array parameters without defaults")
    trace = _Trace()
    result = function(*(trace.append("input", attr=i) for i in range(len(parameters))))
    named = isinstance(result, dict)
    outputs = result if named else {"result": result}
    if not outputs or any(not isinstance(name, str) or not name for name in outputs):
        raise TypeError("expected a value or a nonempty dictionary with named outputs")
    output_ids = []
    for value in outputs.values():
        column = trace.value(value)
        # 直接返回常量仍按输入广播为数组，保持第一版的调用方式。
        if trace.nodes[column.index][0] in ("constant", "bool"):
            column = trace.append("broadcast", (column.index,))
        output_ids.append(column.index)
    return signature, trace.nodes, tuple(output_ids), tuple(outputs), named
