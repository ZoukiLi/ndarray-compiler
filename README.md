# 表达式编译器

用 Python 写 ndarray 公式，导出可读的 LLVM IR，或在同一套接口下执行本地函数。两条路线共享 Python 计算图、生成的 C++ 和 Clang 输出的原始 LLVM IR。

```python
import numpy as np
import factor_compiler as fc

def square(delta):
    return delta * delta

x = np.arange(7, dtype=np.float64)
kernel = fc.compile(square, backend="custom")  # 或 backend="llvm"（默认）
ir = kernel.emit_llvm(x)                     # 按输入布局编译到 IR 即停止
out = kernel(x)                              # 复用同一份 IR 生成机器码并执行
```

## 怎样沿一次调用读代码

| 阶段 | 从哪里读 | 输入 → 输出 |
|---|---|---|
| 记录公式 | [frontend.py](array_compiler/frontend.py) | Python 函数 → 按依赖顺序排列的数组节点和输出编号 |
| 优化图、确定布局 | [graph.py](array_compiler/graph.py)、[layout.py](array_compiler/layout.py) | 节点和 ndarray 布局 → 精简的计算图、每个节点的形状和类型 |
| 生成循环 | [array_ir.hpp](array_ir.hpp)、[array_codegen.hpp](array_codegen.hpp) | 带布局的计算图 → 可读的 C++，含逐元素融合、归约与窗口 |
| 选择 IR 优化路线 | [backend.py](array_compiler/backend.py) 的 `compile_ir` | C++ → 原始 LLVM IR → 各阶段 IR 与最终 IR |
| 自写变换 | [scalar_passes.cpp](passes/scalar_passes.cpp)、[square_vectorize.cpp](passes/square_vectorize.cpp) | LLVM 函数 → 改写后的 LLVM 函数 |
| 导出或执行 | [runtime.py](array_compiler/runtime.py) 的 `Kernel` | `emit_llvm` 返回文本；调用 kernel 延迟链接，并按布局缓存 |

**llvm** 运行 LLVM 的常规 O3 中端管线。**custom** 显式用 LLVM 的 always-inline、SROA、mem2reg、simplifycfg 和 loop-rotate 整理 Clang 生成的辅助函数、栈变量与循环，再依序执行项目的四个 pass。后续若要求执行，两条路线都直接从各自选定的最终 IR 生成汇编，关闭重复的中端优化。

| 自写 pass | 在 IR 中找什么变化 |
|---|---|
| `lab-fold` | 折叠常量二元运算，化简整数地址计算中的加零、乘一等式；常量求值使用 LLVM 的语义工具 |
| `lab-cse` | 同一基本块中，操作数与语义标志相同的二元指令共用一个值 |
| `lab-dce` | 从无使用者且可安全删除的指令出发，递归清除失去用途的定义 |
| `square-vectorize` | 将符合条件的一维连续平方循环改为四路向量循环，并保留标量尾部 |

在 WSL 项目目录运行：

```bash
cmake -S . -B build && cmake --build build
build/venv/bin/python compare_backends.py
build/venv/bin/python compare_backends.py --formula repeated
build/venv/bin/python -m unittest -v test_arrays test_backends
```

在 `build/compare-backends/custom/` 对比 `04-lab-dce.ll` 和 `05-square-vectorize.ll`，找到新增的四路乘法。在 `build/compare-backends/repeated/custom/` 对比 `02-lab-fold.ll`、`03-lab-cse.ll`、`04-lab-dce.ll`，依次观察重复乘法、加法改用同一个乘积、第二条乘法消失。`repeated` 示例故意用 `optimize=False` 保留数组图中的重复节点；该开关只控制数组图优化，LLVM IR 的路线由 `backend` 独立选择。

## 自己写的第一个 LLVM pass

从 [square_vectorize.cpp](passes/square_vectorize.cpp) 的 `matchSquare` 和 `widenSquare` 开始。实验复用上次的一维平方标量 IR，向 LLVM 20 注册函数级 pass `square-vectorize`。它读取已有循环，根据 SSA 操作数和控制流决定是否改写。

1. **识别循环。** 通过 `LoopAnalysis` 找到单块循环，检查下标从 0 到 n、步长 1，且写入的值确实来自同一次读取的平方。
2. **判断能否合并迭代。** 输入输出必须是两个独立的 `noalias` 参数，读写都要使用当前下标。普通内存访问才可合并；volatile、atomic、有额外副作用等情况保留原循环。
3. **改写并验证。** 新增每轮处理四个 double 的循环，原循环从不超过 n 的最大四的倍数 `n & ~3` 开始收尾。运行时若 n=7，向量循环处理 0–3，标量循环处理 4–6。改写后原先的循环分析失效，由 LLVM 的 pass manager 按需重新计算。

在 WSL 的项目目录运行下面的命令。驱动用 `llvm-config-20` 构建插件，让 `opt-20` 单独执行这个 pass，再编译前后两版并与 NumPy 对照。工具依赖为 `clang-20` 和 `llvm-20-dev`。

```bash
build/venv/bin/python benchmarks/run_square_pass.py
diff -u build/square-pass/{before,after}.ll
```

要在 opt 中单步观察，可以复用刚生成的插件与标量输入：

```bash
opt-20 -load-pass-plugin=build/square-pass/square_vectorize.so \
  -passes=square-vectorize -debug-pass-manager -verify-each -S build/square-pass/before.ll
```

2026-11-22 新增[NumPy 对照基准](benchmarks/README.md)：两个 NumExpr 公开表达式和三个自定义用例，覆盖三档长度；运行入口为 `build/venv/bin/python benchmarks/numpy_compare.py`。原始采样与环境存于 `build/benchmarks/numpy_compare.json`，由 GPT 实测，简历数字暂留空。

项目目标是做一个能编译 Python 数值函数的数组计算库。沿用 NumPy 的 ndarray 表示输入和输出，先支持逐元素列公式，例如销售表中的 `(price - cost) * qty`。同一个公式可以作用在不同批次的数组上。CSV 在调用端解析，金融因子是其中一个应用。

公开入口 [factor_compiler.py](factor_compiler.py) 保留原来的导入方式。C++ 基线 [ir.hpp](ir.hpp) 保留逐节点解释器，示例见 [main.cpp](main.cpp)；[codegen.cpp](codegen.cpp) 的一维直接 LLVM 输出也保留。

支持四则运算、比较、`where`、`sum`、`rolling_mean` 和多个具名输出。数组输入为零至二维的原生连续 float64，结果可以混合数值数组、布尔数组和 Python 标量。

## 完整数组例子

在 WSL 的项目目录中构建后运行：

```bash
cmake --build build
build/venv/bin/python sensor_example.py
build/venv/bin/python -m unittest -v test_arrays
```

[sensor_example.py](sensor_example.py) 提供以下完整的用户函数及 NumPy 对照。

```python
def sensor_report(samples, baseline):
    delta = samples - baseline
    distance2 = fc.sum(delta * delta, axis=1)
    alarm = fc.where(distance2 > 9.0, 1.0, 0.0)
    return {
        "distance2": distance2,
        "alarm": alarm,
        "alarm_count": fc.sum(alarm),
        "recent_distance2": fc.rolling_mean(distance2, window=32),
    }

kernel = fc.compile(sensor_report)
out = kernel(samples, baseline)  # (N,8) 与 (8,)
```

这个例子的 C++ 重点是 `Generator::materialize` 生成归约与窗口，`value` 融合逐元素表达式，`emit_outputs` 让同形状的多个输出共享循环。运行后在 `build/sensor/strict/` 对照优化前后 IR、生成的 C++、LLVM、汇编和向量化报告。

第一次调用按列数、秩和广播方式编译，之后复用本地函数，批次行数可以变化。长度为 1 的广播轴属于独立布局。每个调用会检查形状并分配独立的最终输出；被多个结果共享的归约值只计算一次。需要为窗口保存非输出中间结果时才生成相应缓冲区。

普通逐元素链与归约融合，避免为减法、平方等操作创建整列临时数组。`rolling_mean` 只返回完整窗口，长度为 `max(N-window+1,0)`。它采用 O(N) 增量更新、长双精度补偿求和和独立的 NaN/正负 Inf 计数，特殊值离开窗口后可恢复正常结果。

## 先跑 Python 例子

从 WSL 进入此目录，运行 [example.py](example.py)。当前机器的 NumPy 安装在本项目的 `build/venv`。新环境需要 Linux、Python 3 和 NumPy、能读取 opaque pointer LLVM IR 的 Clang（本项目使用 20），以及支持 C++20 的 CMake 构建工具链。

```bash
# Run from the repository root
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=g++-14
cmake --build build
build/venv/bin/python example.py
```

若使用其他装有 NumPy 的 WSL Python，可以直接用它运行 example.py。脚本输出 `profit = [60.0, 10.0]` 和 `margin = [0.25, 0.125]`。项目中的 Python 模块可从这个目录导入。

```python
import factor_compiler as fc
import numpy as np

def sales(price, cost, qty):
    spread = price - cost
    return {"profit": spread * qty, "margin": spread / price}

kernel = fc.compile(sales)
out = kernel(np.array([80., 40.]), np.array([60., 35.]), np.array([3., 2.]))
```

编译时用符号数组执行一次用户函数，记录支持的运算、Python 常量和中间值。随后在首次调用时确定布局并生成共享库。数据相关的选择写成 `fc.where`，函数用到的 NumPy 运算需以相应的 `fc` 操作表达。返回一个表达式时 kernel 返回对应数组或标量，返回具名字典时保留相同的键。

运行时接收零至二维 C 连续原生 float64 ndarray，只读与非对齐连续输入均可。相应运算的形状遵循广播规则，同一调用的非广播行轴必须等长。带步长的切片可由调用端用 `np.ascontiguousarray` 整理。默认 `math_mode="strict"` 保持生成循环的 double 运算顺序，LLVM 自动进行合法的向量化和展开。`math_mode="reassociate"` 允许浮点重排与忽略有符号零，以便向量化更多归约。它可能改变舍入和阈值附近的判断。

两种模式的求和、窗口结果都按约定误差对照 NumPy，NumPy 的归约算法与本内核可能采用不同顺序，默认模式也不保证与 NumPy 逐位相同。NaN、Inf 在窗口中按传播规则处理。NumPy 的 `seterr` 只作用于 NumPy 自身的运算。机器码使用本机的 CPU 特性，生成物留在本地。

## 运行原有的 C++ 解释器

在 WSL 终端进入项目目录，编译一个源文件即可。

```bash
# Run from the repository root
g++-14 -std=c++20 -Wall -Wextra -Wpedantic -g main.cpp -o /tmp/factor-demo
/tmp/factor-demo
```

程序先打印 14 个 IR 节点和两个输出，再打印计算结果。

```text
f1 = 0.5 0.5 -0.25
f2 = 200 800 -50
example verified
```

## CMake 和编辑器

```bash
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
./build/factor_demo
```

在 VSCode 的 WSL 窗口中打开此目录。构建配置生成 build/compile_commands.json，clangd 可以读取其中的 C++20 编译参数。

## IR 和解释器的约定

- ValueId 是当前 Program 的节点下标，操作数使用当前程序已创建的节点。程序追加顺序就是拓扑顺序。
- 每个节点产生一列 double。常量在执行时广播到 row_count 行，零行和纯常量程序也使用这个显式行数。
- 输入按名字绑定，重复或空的输入、输出名称会报错，越界节点编号也会报错。
- interpret 借用输入 span，调用方保持数据到函数返回。返回的各列拥有自己的存储。
- 每个声明的输入长度必须等于 row_count。多余输入忽略。所有节点按顺序执行，每个节点保存一列中间值，最后复制需要的输出。
- 运算采用普通 double 四则运算。输入和输出顺序、常量与重复节点都可以从 dump 中观察。

## 阅读顺序

先看 main.cpp 的两条公式，再看 Node 和 ValueId，最后看 interpret 中的逐节点执行。dump 中的 %n 对应 values[n]，例如 %8 和 %12 会各算一次 close-open。

现有一维解释器可以继续用于核对四则运算。数组后端的多维、布尔、归约和窗口行为在 [test_arrays.py](test_arrays.py) 中以 NumPy 为参照核对。`kernel.ir_before` 和 `kernel.ir_after` 可观察常量折叠、死代码消除与公共子表达式合并，`optimize=False` 保留未优化图供对照。

## 重构前的验证与性能记录

2026-11-22，GPT 在 WSL 的 Intel Core Ultra 5 125H、Clang 20 环境运行 10 组数组测试，GCC 14 与 Clang 20 的 C++20 警告视为错误检查通过，原解释器 CTest 通过。覆盖二维广播、各归约轴、零行/零列、动态行数、混合输出、同形状多输出融合、只读及非对齐输入、NaN/Inf、负零、窗口特殊值恢复和大幅度数值变化。

同次传感器基准为 N=100000、D=8、window=32，随机种子 0、float64，9 次热调用取中位数，包含 Python 入口检查与最终输出分配，CSV 解析与编译单独计算。严格模式内核 1.236 ms，NumPy 逐窗版 7.540 ms，NumPy 前缀和版 5.667 ms，首次编译 657.5 ms。允许重排模式当次为 1.329/7.538/6.354 ms，编译 887.3 ms。两次测试各自独立计时，调度与频率有波动。前缀和基线仅用于此处的有限输入，其 NaN 恢复行为不同于逐窗均值。原始记录位于 `build/sensor/{strict,reassociate}/benchmark.json`。向量化报告显示允许重排模式的距离计算与报警统计采用宽度 4 的向量，窗口保持顺序执行，补偿公式单独关闭重排以保持其数值作用。

2026-11-22 由 GPT 在 WSL 的 Python 3.12、NumPy 2.5.5 和 Clang 20 环境验证 Python 入口。用同一个销售内核对照 NumPy，行数分别为 0、1、2、7、103 和 4097。另核对只读与非对齐连续输入、单个及具名输出、反向算术、NaN/Inf/带符号零、错误类型与形状。GCC 14 和 Clang 20 均可构建 C++ 代码生成器并通过原生函数调用检查，原有解释器 CTest 通过。

2026-11-21 由 GPT 在 WSL 验证。GCC 14.2、Clang 20 在开启警告并视为错误的设置下编译运行通过，CMake 的 interpreter_example 通过。

另外使用 ASan / UBSan 核对了输入缺失、长度不匹配、重复名字、越界编号、四则运算、纯常量、零行、输出独立寿命以及 NaN、Inf、负零。示例是参考实现，用户独立实现与学习进度另行记录。
