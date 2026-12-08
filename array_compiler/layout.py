"""从 ndarray 推导节点形状、元素类型和编译缓存键。"""

import numpy as np

from .graph import _COMPARISONS


def _layouts(nodes, arrays):
    """逐节点推导形状和类型；这里用真实尺寸验证广播及归约轴。"""
    shapes, types = [], []
    for op, args, attr in nodes:
        if op == "input":
            shape, dtype = arrays[attr].shape, "double"
        elif op in ("constant", "bool"):
            shape, dtype = (), "bool" if op == "bool" else "double"
        elif op == "broadcast":
            shape, dtype = np.broadcast_shapes(*(a.shape for a in arrays)), types[args[0]]
        elif op == "sum":
            source = shapes[args[0]]
            axis = attr
            if axis is not None:
                axis = axis + len(source) if axis < 0 else axis
                if not 0 <= axis < len(source):
                    raise ValueError("sum axis is outside the input rank")
            shape = () if axis is None else source[:axis] + source[axis + 1:]
            dtype = "double"
        elif op == "rolling":
            source = shapes[args[0]]
            if len(source) != 1:
                raise ValueError("rolling_mean requires a one-dimensional array")
            shape, dtype = (max(source[0] - attr + 1, 0),), "double"
        else:
            shape = np.broadcast_shapes(*(shapes[arg] for arg in args))
            if op == "where":
                if types[args[0]] != "bool" or types[args[1]] != types[args[2]]:
                    raise TypeError("where needs a bool condition and matching branch types")
                dtype = types[args[1]]
            else:
                if op not in _COMPARISONS and any(types[arg] != "double" for arg in args):
                    raise TypeError("arithmetic requires numeric values")
                dtype = "bool" if op in _COMPARISONS else "double"
        shapes.append(tuple(shape))
        types.append(dtype)
    return shapes, types


def _symbolic_layouts(arrays):
    """行数保持为运行参数 R，列数与广播为 1 的轴进入缓存键。"""
    max_rank = max(array.ndim for array in arrays)
    layouts = []
    rows = 1
    varying_rows = {array.shape[0] for array in arrays
                    if array.ndim == max_rank and max_rank > 0 and array.shape[0] != 1}
    if len(varying_rows) > 1:
        raise ValueError("non-broadcast row axes must have the same length")
    for array in arrays:
        dimensions = list(array.shape)
        row_axis = array.ndim == max_rank and max_rank > 0
        if row_axis and dimensions[0] != 1:
            rows = dimensions[0]
            dimensions[0] = "R"
        layouts.append(tuple(dimensions))
    return tuple(layouts), rows
