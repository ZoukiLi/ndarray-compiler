"""运行自写 LLVM pass，保存改写前后 IR，并检查哪些循环应该保持原样。"""

import ctypes
from pathlib import Path
import subprocess

from square_ir import emit_square, verify


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "square-pass"
PLUGIN = BUILD / "square_vectorize.so"


def run_opt(source, passes):
    # 只执行指定的 pass，每步后让 LLVM 检查 SSA、CFG 和类型是否合法。
    command = ["opt-20", f"-load-pass-plugin={PLUGIN}", f"-passes={passes}",
               "-verify-each", "-S", "-o", "-", "-"]
    return subprocess.run(command, input=source, text=True, check=True,
                          stdout=subprocess.PIPE).stdout


def native(name, ir):
    source = BUILD / f"{name}.ll"
    library = BUILD / f"{name}.so"
    source.write_text(ir)
    # 同时关闭 LLVM 自带的两种自动向量化，以隔离本实验的改写。
    subprocess.run(["clang-20", "-O1", "-march=native", "-fno-vectorize",
                    "-fno-slp-vectorize", "-Wno-override-module", "-shared", "-fPIC",
                    str(source), "-o", str(library)], check=True)
    kernel = ctypes.CDLL(str(library)).square
    kernel.argtypes = (ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)
    kernel.restype = None
    return kernel


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmake", "-S", str(ROOT), "-B", str(ROOT / "build")], check=True)
    subprocess.run(["cmake", "--build", str(ROOT / "build"), "--target", "factor_passes"], check=True)

    # 输入完全复用上次实验的标量生成器。这次只有 pass 可以创建向量指令。
    scalar = emit_square(False)
    before = run_opt(scalar, "verify")
    after = run_opt(scalar, "square-vectorize")
    assert "<4 x double>" not in before and "fmul <4 x double>" in after
    assert "fmul double" in after  # 保留标量尾循环
    assert run_opt(scalar, "square-vectorize,square-vectorize") == after
    verify([native("before", before), native("after", after)])
    print("Vectorized and verified both kernels for lengths 0..65 and 1027.")

    # 改名仍应匹配；失去独立性保证、出现可观察副作用或改变访问模式则保持原样。
    renamed = scalar.replace("@square", "@other").replace("%s.", "%tmp.").replace("%delta", "%a")
    assert "fmul <4 x double>" in run_opt(renamed, "square-vectorize")
    rejected = {
        "alias possible": scalar.replace("noalias ", ""),
        "volatile load": scalar.replace("load double", "load volatile double"),
        "atomic store": scalar.replace("store double %s.sq, ptr %s.dst, align 1",
                                       "store atomic double %s.sq, ptr %s.dst monotonic, align 8"),
        "extra store": scalar.replace("  %i.next =", "  store double 0.0, ptr %out\n  %i.next ="),
        "repeated output slot": scalar.replace("ptr %out, i64 %i", "ptr %out, i64 0"),
        "stride two": scalar.replace("add nuw i64 %i, 1", "add nuw i64 %i, 2"),
        "different operation": scalar.replace("fmul double", "fadd double"),
    }
    for name, source in rejected.items():
        assert source != scalar and run_opt(source, "square-vectorize") == run_opt(source, "verify"), name
    print(f"Verified renamed IR, idempotence and {len(rejected)} unchanged cases.")

    # 让 out 指向输入的下一个元素。下一轮能读到刚写入的平方，四项不能并算。
    alias_kernel = native("overlap", run_opt(rejected["alias possible"], "square-vectorize"))
    data = (ctypes.c_double * 5)(2, 3, 4, 5, 6)
    address = ctypes.addressof(data)
    alias_kernel(4, address, address + ctypes.sizeof(ctypes.c_double))
    assert list(data) == [2, 4, 16, 256, 65536]
    print(f"Overlapping buffers, scalar dependency preserved: {list(data)}")
    print(BUILD)


if __name__ == "__main__":
    main()
