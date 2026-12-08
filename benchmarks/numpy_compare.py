"""公开表达式子集和自定义用例对照 NumPy；不修改编译器，来源见 README。"""
import argparse
import inspect
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import factor_compiler as fc


def linear(a, b):
    return 2 * a + 3 * b


def multiply_add(a, b, c):
    return a + b * c


def reused_expression(a, b):
    return (a + 1) * (a + 1) + (a + 1) * b


def select_native(a, b):
    return fc.where(a > b, a, b)


def select_numpy(a, b):
    return np.where(a > b, a, b)


def dot_native(a, b):
    return fc.sum(a * b)


def dot_numpy(a, b):
    return np.sum(a * b)


CASES = (
    ("linear", linear, linear, "NumExpr docs: 2*a + 3*b"),
    ("multiply_add", multiply_add, multiply_add,
     "NumExpr bench/large_array_vs_numpy.py: a + b*c"),
    ("reused_expression", reused_expression, reused_expression, "custom: repeated expression"),
    ("select", select_native, select_numpy, "custom: conditional selection"),
    ("dot", dot_native, dot_numpy, "custom: multiply-reduce"),
)


def timed_call(function, loops):
    started = time.perf_counter_ns()
    for _ in range(loops):
        function()
    return (time.perf_counter_ns() - started) / loops / 1e6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024, 100000, 1000000])
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "build/benchmarks/numpy_compare.json")
    options = parser.parse_args()
    if options.repeats < 3 or any(n < 1 for n in options.sizes):
        parser.error("sizes must be positive and repeats >= 3")
    cpu = next((line.split(":", 1)[1].strip() for line in
                Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown")
    result = {
        "executor": "GPT", "numpy": np.__version__, "python": platform.python_version(),
        "platform": platform.platform(), "cpu": cpu,
        "affinity": sorted(os.sched_getaffinity(0)),
        "clang": subprocess.check_output(["clang-20", "--version"], text=True).splitlines()[0],
        "math_mode": "strict", "repeats": options.repeats,
        "boundary": "warm Python call, validation, output allocation and release; compile excluded",
        "cases": [],
    }
    for index, (name, native, reference, source) in enumerate(CASES):
        kernel = fc.compile(native, math_mode="strict")
        for n in options.sizes:
            rng = np.random.default_rng(42)
            input_count = len(inspect.signature(native).parameters)
            data = tuple(rng.uniform(0.1, 1.0, n) for _ in range(input_count))
            actual = kernel(*data)
            np.testing.assert_allclose(actual, reference(*data), rtol=1e-11, atol=1e-10)
            functions = (lambda: kernel(*data), lambda: reference(*data))
            for function in functions:
                for _ in range(3):
                    function()
            calibration = max(timed_call(functions[0], 3), timed_call(functions[1], 3))
            loops = max(1, min(1000, int(10 / max(calibration, 1e-6))))
            samples = ([], [])
            for round_index in range(options.repeats):
                for side in ((0, 1) if (round_index + index) % 2 == 0 else (1, 0)):
                    samples[side].append(timed_call(functions[side], loops))
            native_ms, numpy_ms = (statistics.median(values) for values in samples)
            item = {
                "case": name, "source": source, "rows": n, "inputs": input_count,
                "loops_per_sample": loops,
                "native_ms": native_ms, "numpy_ms": numpy_ms,
                "speedup": numpy_ms / native_ms, "compile_ms": kernel.compile_seconds * 1000,
                "native_samples_ms": samples[0], "numpy_samples_ms": samples[1],
                "correctness": "allclose rtol=1e-11 atol=1e-10",
                "vectorization_report": kernel.vectorization_report,
            }
            result["cases"].append(item)
            print(f"{name:20} N={n:7} native={native_ms:.4f}ms "
                  f"numpy={numpy_ms:.4f}ms ratio={item['speedup']:.2f}x", flush=True)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"saved {options.output}")


if __name__ == "__main__":
    main()
