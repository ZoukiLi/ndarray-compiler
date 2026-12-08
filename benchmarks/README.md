# 与 NumPy 的数组函数基准

2026-11-22，为简历准备可复现的对照。本次只新增基准适配，不增加优化 pass。

采用 **NumExpr 公开表达式子集 + 三个自定义功能用例**，不是完整 NumExpr 基准成绩，也没有用 NumExpr 自身的速度代表本项目。

| 用例 | 公式 | 来源 |
|---|---|---|
| linear | `2*a + 3*b` | [NumExpr 用户指南](https://numexpr.readthedocs.io/en/latest/user_guide.html)中的公开表达式 |
| multiply_add | `a + b*c` | [NumExpr large_array_vs_numpy.py](https://github.com/pydata/numexpr/blob/master/bench/large_array_vs_numpy.py) 的第一个公式 |
| reused_expression | `(a+1)*(a+1)+(a+1)*b` | 本项目自定义，观察公共子表达式与融合 |
| select | `where(a>b,a,b)` | 本项目自定义，比较条件掩码与输出分配 |
| dot | `sum(a*b)` | 本项目自定义，比较融合归约；不是 BLAS dot 的性能排名 |

NumExpr 的 [bench 目录](https://github.com/pydata/numexpr/tree/master/bench)更完整，但有超出当前算子范围的数学函数、复数和布局。只选已支持的公式，并在结果里保存来源。不照抄上游脚本的线程数、超大内存配置和历史加速比。

从项目目录，在 WSL 执行：

```bash
build/venv/bin/python benchmarks/numpy_compare.py
```

默认三档长度 1024、100000、1000000，连续 float64，固定种子 42，严格浮点模式。11 轮采样，按校准耗时选择每轮循环数，两侧交替执行；报告每次热调用耗时的中位数与完整样本。包含 Python 入参校验、最终输出分配和释放；编译与数据生成不包含在执行时间内，编译耗时单列。这里的中位数是**多轮平均调用成本的中位数**，不是逐请求 p50/p99。

数值先用 `allclose(rtol=1e-11, atol=1e-10)` 对照，再计时。原始记录写入已忽略的 `build/benchmarks/numpy_compare.json`，记录 CPU、工具链、NumPy、CPU 亲和范围和 LLVM 向量化报告。不创建后台任务。

普通 NumPy 写法是使用者自然表达数组运算的基线，包含它产生的中间数组。若需要归因 SIMD，还应增加禁用向量化的同一融合循环；若需要对照 NumPy 的内存复用上限，应再补 `out=`/预分配基线。当前加速比体现的是**整个调用路径**，不能全部归因于 SIMD。

结果由 GPT 在本机运行时，应标注 GPT 实测；不计为用户已独立实施或掌握。简历中的数值暂留空，后续固定用例和规模后再选填。

## 直接生成 LLVM IR 的平方实验

在 WSL 的 `factor-compiler` 目录运行 `build/venv/bin/python benchmarks/square_ir.py`。这个独立实验只计算一维连续 float64 的 `out[i] = delta[i] * delta[i]`。标量版生成 `fmul double`，显式版生成 `fmul <4 x double>`，末尾最多三个元素用标量计算。两版用相同的非重叠输入输出约定和 Clang 参数，直接将 LLVM IR 编译成汇编，再用这份汇编生成计时用的共享库。

打开 `build/square-ir/{auto,explicit}/`，依次看 `input.ll`、`optimized.ll` 和 `square.s`。本机 WSL、Core Ultra 5 125H、Clang 20.1.2 的两份主循环都使用 YMM 寄存器和 `vmulpd`，每条乘法处理四个 double。自动版交错四组，每轮处理 16 个元素；显式版经 LLVM 展开八组，每轮处理 32 个元素。

| 元素数 | 输入和输出合计 | 标量 IR 自动向量化 | 显式四路 IR |
|---:|---:|---:|---:|
| 65,539 | 约 1 MiB | 13.33 µs | 12.64 µs |
| 8,388,611 | 约 128 MiB | 8.42 ms | 8.68 ms |

这些是一次本机运行的结果。两版共享输入和预分配的输出，在同一逻辑核上预热并交替计时。每版采 16 组，小数组每组 128 次调用，大数组每组 3 次。表中取各组单次平均耗时的中位数，包括 ctypes 调用。原始样本见 `build/square-ir/benchmark.json`。两档规模的快慢顺序相反，这次测量不足以说明显式向量版普遍更快。
