"""两个后端共用 C++ 和原始 LLVM IR；最后从选定的 IR 生成共享库。"""

import ctypes
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile

from .graph import serialize


BUILD = Path(__file__).resolve().parents[1] / "build"
CUSTOM_PASSES = ("lab-fold", "lab-cse", "lab-dce", "square-vectorize")


@dataclass
class IRArtifact:
    clang: str
    cpp: str
    stages: dict
    llvm: str
    remarks: str


def invoke(command, source=None):
    result = subprocess.run(command, input=source, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed:\n{result.stderr.strip()}")
    return result


def optimize_custom(raw, stages):
    plugin = BUILD / "square-pass" / "square_vectorize.so"
    if not plugin.is_file() or not shutil.which("opt-20"):
        raise RuntimeError("custom backend needs opt-20 and the factor_passes CMake target")
    command = ["opt-20", f"-load-pass-plugin={plugin}", "-verify-each", "-S", "-o", "-", "-"]
    # 显式指定准备步骤，将 Clang 的栈上局部变量转为 SSA、整理循环控制流。
    # 后面的四个名字由项目插件注册。逐个运行便于对照每一步的输入和输出。
    preparation = "always-inline,function(sroa,mem2reg,simplifycfg,loop(loop-rotate),simplifycfg)"
    ir = invoke([*command, f"-passes={preparation}"], raw).stdout
    stages["prepare-ssa"] = ir
    for name in CUSTOM_PASSES:
        ir = invoke([*command, f"-passes={name}"], ir).stdout
        stages[name] = ir
    return ir


def compile_ir(nodes, outputs, layouts, math_mode, backend):
    codegen = BUILD / "factor_codegen"
    if not codegen.is_file():
        raise RuntimeError("build factor_codegen first: cmake -S . -B build && cmake --build build")
    clang = shutil.which("clang++-20")
    if not clang and backend == "llvm":
        clang = shutil.which("clang++")
    if not clang:
        raise RuntimeError("install clang++-20 for the LLVM toolchain")
    cpp = invoke([codegen, "--array"], serialize(nodes, outputs, layouts)).stdout
    target = ["-march=native", "-fPIC"]
    math = ["-ffp-contract=off"]
    if math_mode == "reassociate":
        math += ["-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math"]
    # 两条路线都从同一份 Clang 前端输出开始。-O3 提供相同的前端属性，
    # -disable-llvm-passes 禁止在此处提前运行 LLVM 的中端优化。
    raw = invoke([clang, *target, *math, "-std=c++20", "-O3", "-Xclang",
                  "-disable-llvm-passes", "-x", "c++", "-S", "-emit-llvm", "-", "-o", "-"], cpp).stdout
    stages = {"raw": raw}
    remarks = ""
    if backend == "llvm":
        result = invoke([clang, *target, *math, "-O3", "-x", "ir", "-S", "-emit-llvm",
                         "-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize", "-", "-o", "-"], raw)
        ir, remarks = result.stdout, result.stderr
        stages["llvm-O3"] = ir
    else:
        ir = optimize_custom(raw, stages)
    return IRArtifact(clang, cpp, stages, ir, remarks)


def link_native(artifact, backend):
    clang = artifact.clang
    with tempfile.TemporaryDirectory(prefix="factor-") as directory:
        assembly = Path(directory) / "kernel.s"
        library = Path(directory) / "kernel.so"
        # IR 是可独立交付的产物。这里额外执行目标指令选择和汇编链接，
        # 显式关闭中端管线，保证运行的内核来自上面选中的最后一份 IR。
        level = "-O3" if backend == "llvm" else "-O0"
        invoke([clang, "-march=native", "-fPIC", level, "-Xclang", "-disable-llvm-passes",
                "-x", "ir", "-S", "-", "-o", assembly], artifact.llvm)
        invoke([clang, "-shared", assembly, "-o", library])
        return ctypes.CDLL(str(library)), assembly.read_text()
