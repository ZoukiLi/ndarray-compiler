"""绑定 ndarray 缓冲区，按布局编译和复用本地函数。"""

import ctypes
from dataclasses import dataclass
import time

import numpy as np

from .backend import IRArtifact, compile_ir, link_native
from .graph import _dump
from .layout import _layouts, _symbolic_layouts


_PointerTable = ctypes.POINTER(ctypes.c_void_p)


def _addresses(arrays):
    return (ctypes.c_void_p * len(arrays))(*(array.ctypes.data for array in arrays))


@dataclass
class Specialization:
    ir: IRArtifact
    run: object = None
    assembly: str = ""


class Kernel:
    """一次构图，多种布局按需编译；相同布局的不同批次共用机器码。"""

    def __init__(self, signature, nodes, output_ids, names, named, math_mode, before, backend="llvm"):
        self.backend = backend
        self.signature, self.nodes, self.output_ids = signature, nodes, output_ids
        self.names, self.named, self.math_mode = names, named, math_mode
        self.ir_before, self.ir_after = before, _dump(nodes, output_ids)
        self.specializations = {}
        self.compile_seconds = 0.0
        self.last_source = self.last_llvm = self.last_assembly = ""
        self.llvm_stages = {}
        self.vectorization_report = ""

    def _prepare(self, args, kwargs):
        bound = self.signature.bind(*args, **kwargs)
        arrays = list(bound.arguments.values())
        for name, array in bound.arguments.items():
            if type(array) is not np.ndarray or array.dtype != np.float64:
                raise TypeError(f"{name}: expected a native float64 ndarray")
            if array.ndim > 2 or not array.flags.c_contiguous:
                raise ValueError(f"{name}: expected a contiguous array of rank 0, 1 or 2")
        shapes, types = _layouts(self.nodes, arrays)
        layouts, rows = _symbolic_layouts(arrays)
        if layouts not in self.specializations:
            started = time.perf_counter()
            ir = compile_ir(self.nodes, self.output_ids, layouts, self.math_mode, self.backend)
            self.specializations.setdefault(layouts, Specialization(ir))
            self.compile_seconds += time.perf_counter() - started
        spec = self.specializations[layouts]
        artifact = spec.ir
        self.last_source = artifact.cpp
        self.llvm_stages = artifact.stages
        self.last_llvm = artifact.llvm
        self.last_assembly = spec.assembly
        self.vectorization_report = artifact.remarks
        return spec, arrays, rows, shapes, types

    def emit_llvm(self, *args, **kwargs):
        """用样本的形状和类型选择布局，在 LLVM IR 处停止，可直接写入 .ll 文件。"""
        spec, *_ = self._prepare(args, kwargs)
        return spec.ir.llvm

    def __call__(self, *args, **kwargs):
        spec, arrays, rows, shapes, types = self._prepare(args, kwargs)
        if spec.run is None:
            started = time.perf_counter()
            library, spec.assembly = link_native(spec.ir, self.backend)
            run = library.factor_run
            run.argtypes = [ctypes.c_size_t, _PointerTable, _PointerTable]
            run.restype = None
            spec.run = run
            self.compile_seconds += time.perf_counter() - started
        self.last_assembly = spec.assembly
        outputs = [np.empty(shapes[index], dtype=np.bool_ if types[index] == "bool" else np.float64)
                   for index in self.output_ids]
        spec.run(rows, _addresses(arrays), _addresses(outputs))
        values = [array.item() if array.ndim == 0 else array for array in outputs]
        return dict(zip(self.names, values)) if self.named else values[0]
