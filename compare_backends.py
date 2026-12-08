"""同一个 Python 函数分别走两条路线，将各个 pass 的 IR 保存成可 diff 的文件。"""

import argparse
from pathlib import Path

import numpy as np

import factor_compiler as fc


def square(delta):
    return delta * delta


def repeated(delta):
    return delta * delta + delta * delta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formula", choices=("square", "repeated"), default="square")
    formula = parser.parse_args().formula
    function = square if formula == "square" else repeated
    data = np.arange(7, dtype=np.float64)
    root = Path(__file__).resolve().parent / "build" / "compare-backends"
    if formula == "repeated":
        root /= "repeated"
    for backend in ("llvm", "custom"):
        # 重复表达式例子关闭上游图优化，让后端 CSE 有机会处理两个乘法。
        kernel = fc.compile(function, backend=backend, optimize=formula != "repeated")
        directory = root / backend
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "final.ll").write_text(kernel.emit_llvm(data))
        (directory / "graph.ir").write_text(kernel.ir_after)
        (directory / "kernel.cpp").write_text(kernel.last_source)
        for index, (name, ir) in enumerate(kernel.llvm_stages.items()):
            (directory / f"{index:02}-{name}.ll").write_text(ir)
        result = kernel(data)
        np.testing.assert_array_equal(result, function(data))
        print(backend, result.tolist(), directory)
