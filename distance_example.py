"""从同一个 Python 函数导出计算图、C++ 和优化后的 LLVM IR。"""

from pathlib import Path

import numpy as np

import factor_compiler as fc


def distance2(samples, baseline):
    delta = samples - baseline
    return fc.sum(delta * delta, axis=1)


if __name__ == "__main__":
    # 每行是一次测量，两列分别与基准行的对应列比较。
    samples = np.array([[13., 24.], [10., 20.], [7., 22.], [12., 20.]])
    baseline = np.array([10., 20.])
    run = fc.compile(distance2)
    result = run(samples, baseline)
    np.testing.assert_array_equal(result, [25., 0., 13., 4.])
    print(result.tolist())

    # 首次调用选定列数并完成编译，此时能查看该布局对应的实际产物。
    directory = Path(__file__).resolve().parent / "build" / "distance-example"
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in (("graph.ir", run.ir_after), ("kernel.cpp", run.last_source),
                          ("kernel.ll", run.last_llvm), ("vectorization.txt", run.vectorization_report)):
        (directory / name).write_text(content)
    print(directory)
