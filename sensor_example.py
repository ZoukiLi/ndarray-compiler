"""完整的数组语言示例，以及排除编译时间后的 NumPy 性能对照。"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

import factor_compiler as fc


def sensor_report(samples, baseline):
    # 广播正常值，逐行归约得到偏差平方和。
    delta = samples - baseline
    distance2 = fc.sum(delta * delta, axis=1)
    alarm = fc.where(distance2 > 9.0, 1.0, 0.0)
    return {
        "distance2": distance2,
        "alarm": alarm,
        "alarm_count": fc.sum(alarm),
        "recent_distance2": fc.rolling_mean(distance2, window=32),
    }


def numpy_report(samples, baseline, *, prefix=False):
    delta = samples - baseline
    distance2 = np.sum(delta * delta, axis=1)
    alarm = np.where(distance2 > 9.0, 1.0, 0.0)
    recent = np.empty(0)
    if len(distance2) >= 32:
        if prefix:
            # 对当前的有限输入，这也是 O(N) 算法；与逐窗 NumPy 基线一并报告。
            cumulative = np.empty(len(distance2) + 1)
            cumulative[0] = 0
            np.cumsum(distance2, out=cumulative[1:])
            recent = (cumulative[32:] - cumulative[:-32]) / 32
        else:
            recent = np.lib.stride_tricks.sliding_window_view(distance2, 32).mean(axis=1)
    return {
        "distance2": distance2,
        "alarm": alarm,
        "alarm_count": np.sum(alarm),
        "recent_distance2": recent,
    }


def median_seconds(function, repeats=9):
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        times.append(time.perf_counter() - started)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--math", choices=("strict", "reassociate"), default="strict")
    options = parser.parse_args()
    rng = np.random.default_rng(0)
    samples = rng.normal(size=(options.rows, 8))
    baseline = np.zeros(8)
    kernel = fc.compile(sensor_report, math_mode=options.math)
    result = kernel(samples, baseline)
    expected = numpy_report(samples, baseline)
    for name in result:
        if name in ("alarm", "alarm_count"):
            np.testing.assert_array_equal(result[name], expected[name])
        else:
            np.testing.assert_allclose(result[name], expected[name], rtol=1e-12, atol=1e-12)
    print(f"verified {options.rows} rows, math={options.math}")
    print(f"alarm_count = {result['alarm_count']}")
    print(f"recent_distance2.shape = {result['recent_distance2'].shape}")

    # 将真实生成结果留下，阅读时可以对照 Python 公式、循环、LLVM 和机器码。
    directory = Path(__file__).resolve().parent / "build" / "sensor" / options.math
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in {
        "before.ir": kernel.ir_before, "after.ir": kernel.ir_after,
        "kernel.cpp": kernel.last_source, "kernel.ll": kernel.last_llvm,
        "kernel.s": kernel.last_assembly, "vectorization.txt": kernel.vectorization_report,
    }.items():
        (directory / name).write_text(text)
    print(f"compile = {kernel.compile_seconds * 1000:.1f} ms")
    native = median_seconds(lambda: kernel(samples, baseline))
    numpy = median_seconds(lambda: numpy_report(samples, baseline))
    prefix = median_seconds(lambda: numpy_report(samples, baseline, prefix=True))
    np.testing.assert_allclose(result["recent_distance2"],
                               numpy_report(samples, baseline, prefix=True)["recent_distance2"],
                               rtol=1e-10, atol=1e-10)
    print(f"native median = {native * 1000:.3f} ms")
    print(f"NumPy windows median = {numpy * 1000:.3f} ms")
    print(f"NumPy prefix median = {prefix * 1000:.3f} ms")
    print(f"NumPy/native = {numpy / native:.2f}x")
    (directory / "benchmark.json").write_text(json.dumps({
        "rows": options.rows, "columns": 8, "window": 32,
        "math": options.math, "numpy_version": np.__version__,
        "compile_ms": kernel.compile_seconds * 1000, "native_ms": native * 1000,
        "numpy_windows_ms": numpy * 1000, "numpy_prefix_ms": prefix * 1000,
        "repeats": 9,
    }, indent=2))
    print(f"artifacts = {directory}")


if __name__ == "__main__":
    main()
