"""直接生成并比较两种 LLVM IR，只编译 out[i] = delta[i] * delta[i]。"""

import ctypes
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np


BUILD = Path(__file__).resolve().parents[1] / "build" / "square-ir"
FLAGS = ["-O3", "-march=native", "-fPIC"]


def square_step(index, value_type, name):
    # 地址始终按 double 编号。load 的类型决定一次读一个数还是四个数。
    return f"""  %{name}.src = getelementptr double, ptr %delta, i64 %{index}
  %{name}.dst = getelementptr double, ptr %out, i64 %{index}
  %{name}.x = load {value_type}, ptr %{name}.src, align 1
  %{name}.sq = fmul {value_type} %{name}.x, %{name}.x
  store {value_type} %{name}.sq, ptr %{name}.dst, align 1"""


def emit_square(explicit_vector):
    # 调用端分别分配输入和输出，所以两个版本都能提供相同的 noalias 保证。
    entry = """define void @square(i64 %n, ptr noalias readonly %delta, ptr noalias writeonly %out) {
entry:
"""
    if explicit_vector:
        # end 向下取到 4 的倍数。主循环只加载完整的四元组，尾部复用标量循环。
        entry += f"""  %end = and i64 %n, -4
  %has.vector = icmp ne i64 %end, 0
  br i1 %has.vector, label %vector, label %tail.check
vector:
  %j = phi i64 [ 0, %entry ], [ %j.next, %vector ]
{square_step("j", "<4 x double>", "v")}
  %j.next = add nuw i64 %j, 4
  %vector.done = icmp eq i64 %j.next, %end
  br i1 %vector.done, label %tail.check, label %vector
tail.check:
"""
        start, predecessor = "%end", "%tail.check"
    else:
        start, predecessor = "0", "%entry"
    # 标量版从 0 开始；向量版从 end 开始。两者都在访问内存之前处理空区间。
    return entry + f"""  %empty = icmp eq i64 {start}, %n
  br i1 %empty, label %done, label %scalar
scalar:
  %i = phi i64 [ {start}, {predecessor} ], [ %i.next, %scalar ]
{square_step("i", "double", "s")}
  %i.next = add nuw i64 %i, 1
  %scalar.done = icmp eq i64 %i.next, %n
  br i1 %scalar.done, label %done, label %scalar
done:
  ret void
}}
"""


def compile_kernel(name, ir):
    # 从同一份输入分别导出优化 IR 与汇编，再把这份汇编组装为实际计时的共享库。
    directory = BUILD / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "input.ll").write_text(ir)
    command = ["clang-20", *FLAGS, "-x", "ir", "input.ll"]
    subprocess.run([*command, "-S", "-emit-llvm", "-o", "optimized.ll"],
                   cwd=directory, check=True)
    with (directory / "vectorization.txt").open("w") as log:
        subprocess.run([*command, "-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize",
                        "-S", "-o", "square.s"], cwd=directory, stderr=log, check=True)
    subprocess.run(["clang-20", "-shared", "square.s", "-o", "square.so"],
                   cwd=directory, check=True)
    kernel = ctypes.CDLL(str(directory / "square.so")).square
    kernel.argtypes = (ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)
    kernel.restype = None
    return kernel


def verify(kernels):
    # 长度扫过向量宽度、常见展开边界和三种尾长。切片使地址偏移，哨兵检查越界写。
    values = [-0.0, 0.0, -1.5, np.inf, -np.inf, np.nan, 1e-160, 1e155, 3.25]
    for n in [*range(66), 1027]:
        src = np.resize(values, n + 2)[1:-1]
        with np.errstate(over="ignore", under="ignore"):
            expected = np.square(src)
        for kernel in kernels:
            dst = np.full(n + 2, -99.0)
            kernel(n, src.ctypes.data, dst[1:-1].ctypes.data)
            np.testing.assert_array_equal(dst[[0, -1]], [-99.0, -99.0])
            actual = dst[1:-1]
            np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
            valid = ~np.isnan(expected)
            np.testing.assert_array_equal(actual[valid].view(np.uint64),
                                          expected[valid].view(np.uint64))


def benchmark(kernels, n, batch):
    # 共享同一组输入输出。预热后交替先后顺序，减少缓存、频率变化带来的偏差。
    data = np.random.default_rng(0).standard_normal(n)
    out = np.empty_like(data)
    args = (n, data.ctypes.data, out.ctypes.data)
    for kernel in kernels.values():
        kernel(*args)
    timings = {name: [] for name in kernels}
    names = list(kernels)
    for sample in range(16):
        for name in (names if sample % 2 == 0 else names[::-1]):
            kernel = kernels[name]
            start = time.perf_counter_ns()
            for _ in range(batch):
                kernel(*args)
            timings[name].append((time.perf_counter_ns() - start) / batch / 1e6)
    np.testing.assert_array_equal(out, np.square(data))
    medians = {name: statistics.median(times) for name, times in timings.items()}
    print(f"{n:>10,d} doubles | scalar IR {medians['auto']:.4f} ms | "
          f"vector IR {medians['explicit']:.4f} ms | auto/explicit "
          f"{medians['auto'] / medians['explicit']:.3f}x")
    return {"n": n, "calls_per_sample": batch, "median_ms": medians, "samples_ms": timings}


def main():
    kernels = {name: compile_kernel(name, vector_ir) for name, vector_ir in (
        ("auto", emit_square(False)), ("explicit", emit_square(True)))}
    verify(kernels.values())
    # 只给本进程绑核。分开测可放进缓存的数据与超过末级缓存的数据。
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    compiler = subprocess.check_output(["clang-20", "--version"], text=True).splitlines()[0]
    model = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text()
                 .splitlines() if line.startswith("model name"))
    print(f"Verified both kernels | CPU {cpu}, {model} | {compiler}", flush=True)
    runs = [benchmark(kernels, 65_539, 128), benchmark(kernels, 8_388_611, 3)]
    report = {"cpu": model, "logical_cpu": cpu, "compiler": compiler, "flags": FLAGS,
              "numpy": np.__version__, "runs": runs}
    (BUILD / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(f"IR, assembly, vectorization reports and timings: {BUILD}")


if __name__ == "__main__":
    main()
