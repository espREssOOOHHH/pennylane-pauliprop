# M9 基准与测试证据

M9 最终功能源码 `979c3adb0a9f9ea4885330358e73ae37a3e08e87ffff399c2d3224bec40b2da5`
只在修正测试的提交里重排了原生测试。M9a 对照为 `49d55be` 上的未提交
BitFlip/PhaseFlip 切片的隔离 wheel，当时没有独立 Git 提交。

| 环境 | 原始数据 |
|---|---|
| macOS 27.2.1 arm64，LLVM 23.1.6，CPython 3.13.18 | [M9a](../../benchmarks/m9/macos-m9a.json) · [M9](../../benchmarks/m9/macos-m9.json) |
| WSL2 Ubuntu 24.04 x86_64，LLVM 18.1.3，CPython 3.12.3 | [M9a](../../benchmarks/m9/wsl-m9a.json) · [M9](../../benchmarks/m9/wsl-m9.json) |

两台机器分别在同机 Release 配置 wheel 上执行 Exact 联合 VJP，使用 PennyLane
0.45.1、8 wires、8 层旋转/CNOT/固定噪声以及 16 个 Pauli 期望测量。
固定外部 BLAS 线程，重复 2 次预热和 21 次采样。JSON 保留各耗时样本、中位数、
MAD 与原生 PMR 峰值。1 和 4 线程输出相等，耗时只在同机同用例内对照。
从仓库根目录在相应 wheel 的隔离环境执行以下命令。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -I benchmarks/m9/measure.py > m9.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -I benchmarks/m9/measure.py --m9a > m9a.json
```

`979c3ad` 的 WSL2 和 macOS 隔离 wheel 分别执行全部 758 项 pytest，
无跳过。WSL2 的 Debug、Release、ASan/UBSan 和 TSan 各通过 67 项 CTest，
可选框架版本为 JAX/JAXlib 0.7.1 和 PyTorch 2.15.0+cpu。
[对应 GitHub CI](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/48740557081) 通过。
