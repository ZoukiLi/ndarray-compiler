"""数组 IR 的优化、文本显示和 C++ 生成器使用的交换格式。"""

import struct

import numpy as np


_BINARY = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide,
    "lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal,
    "eq": np.equal, "ne": np.not_equal,
}
_COMPARISONS = {"lt", "le", "gt", "ge", "eq", "ne"}


def _optimize(nodes, outputs):
    """从输出反向保留活节点，然后折叠纯常量并合并完全相同的表达式。"""
    result, remap, common = [], {}, {}

    def visit(index):
        if index in remap:
            return remap[index]
        op, args, attr = nodes[index]
        args = tuple(visit(arg) for arg in args)
        if op in _BINARY and all(result[arg][0] in ("constant", "bool") for arg in args):
            values = [struct.unpack(">d", bytes.fromhex(result[arg][2]))[0] for arg in args]
            # NumPy 标量运算保留除零、溢出、NaN 等 IEEE 结果。
            with np.errstate(all="ignore"):
                value = _BINARY[op](*values)
            op, args = ("bool" if op in _COMPARISONS else "constant"), ()
            attr = struct.pack(">d", float(value)).hex()
        key = (op, args, attr)
        if key not in common:
            common[key] = len(result)
            result.append(key)
        remap[index] = common[key]
        return remap[index]

    ids = tuple(visit(index) for index in outputs)
    # 常量折叠可能使其操作数也变成死节点，再从结果扫描一次清理它们。
    live = set()
    def retain(index):
        if index not in live:
            live.add(index)
            for arg in result[index][1]:
                retain(arg)
    for index in ids:
        retain(index)
    positions = {old: new for new, old in enumerate(sorted(live))}
    pruned = [(op, tuple(positions[arg] for arg in args), attr)
              for index, (op, args, attr) in enumerate(result) if index in live]
    return pruned, tuple(positions[index] for index in ids)


def _dump(nodes, outputs):
    lines = []
    for index, (op, args, attr) in enumerate(nodes):
        operands = " ".join(f"%{arg}" for arg in args)
        extra = "" if attr is None else f" {attr}"
        lines.append(f"%{index} = {op} {operands}{extra}".rstrip())
    return "\n".join(lines + [f"output %{index}" for index in outputs])


def serialize(nodes, outputs, input_layouts):
    records = [f"layout {slot} {len(layout)} " + " ".join(map(str, layout))
               for slot, layout in enumerate(input_layouts)]
    for op, args, attr in nodes:
        if op == "input":
            text = f"input {attr}"
        elif op in ("constant", "bool"):
            text = f"{op} {attr}"
        else:
            text = op + " " + " ".join(map(str, args))
            if op == "sum":
                text += " " + ("all" if attr is None else str(attr))
            elif op == "rolling":
                text += f" {attr}"
        records.append(text.rstrip())
    records.extend(f"output {index}" for index in outputs)
    return "\n".join(records)
