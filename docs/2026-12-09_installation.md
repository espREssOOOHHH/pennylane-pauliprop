# 安装 PennyLane PauliProp v0.0.4

简体中文 · [English](#english)

## 1. 选择 wheel

先运行以下命令，确认 Python 版本和解释器架构：

```sh
python3 -c 'import platform, sys; print(sys.implementation.name, platform.python_version(), platform.system(), platform.machine())'
```

在 [GitHub Release v0.0.4](https://github.com/espREssOOOHHH/pennylane-pauliprop/releases/tag/v0.0.4)
的 **Assets** 中按以下规则选一个 `.whl`：

| 你的环境 | 文件名的末尾标签 |
| --- | --- |
| Linux 或 WSL2 x86_64，glibc 2.28+ | `manylinux_2_28_x86_64` |
| macOS 15+，Apple Silicon（arm64 Python） | `macosx_15_0_arm64` |

Python 3.12 选 `cp312-cp312`，3.13 选 `cp313-cp313`，3.14 选
`cp314-cp314`。发行包使用标准 CPython。原生 Windows、Linux ARM64 和 Intel
Mac 可尝试下方的源码安装，正式 wheel 矩阵以表格为准。

## 2. 校验并安装

将 wheel 和 Release 中的 `SHA256SUMS` 下载到同一目录。以下用 macOS
arm64 的 Python 3.13 举例，请按需替换文件名和 Python 命令：

```sh
wheel=pennylane_pauliprop-0.0.4-cp313-cp313-macosx_15_0_arm64.whl
awk -v file="$wheel" '$2 == file { print; found = 1 } END { if (!found) exit 1 }' SHA256SUMS > wheel.sha256 &&
  shasum -a 256 -c wheel.sha256

python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install "./$wheel"
```

Linux 可用 `sha256sum -c wheel.sha256`。继续安装前应看到校验结果为
`OK`。pip 会安装 PennyLane 和 NumPy。若提示 wheel 与平台不兼容，检查
当前虚拟环境的 Python 版本和架构是否与文件标签一致。在 Apple Silicon
上请使用 arm64 Python。

## 3. 验证安装

```sh
python - <<'PY'
import pennylane as qml

dev = qml.device("pauliprop.cpu", wires=1)

@qml.qnode(dev, diff_method=None)
def circuit():
    qml.Hadamard(0)
    return qml.expval(qml.X(0))

print(circuit())  # 1.0
PY
```

## 4. 从源码安装

准备支持 C++20 的编译器和 CMake 3.25+，下载同一 Release 中的
`pennylane_pauliprop-0.0.4.tar.gz`。在虚拟环境内运行：

```sh
python -m pip install ./pennylane_pauliprop-0.0.4.tar.gz
```

也可以获取仓库的 `v0.0.4` 标签，在源码目录运行 `python -m pip install .`。
pip 的隔离构建环境会安装 Python 构建依赖。原生 Windows 使用可用 C++20
编译器的开发终端，例如 Visual Studio Developer PowerShell，并通过
`py -3.13 -m venv .venv` 与 `.\.venv\Scripts\Activate.ps1` 创建并激活环境。
源码安装后同样可以运行上面的 QNode。

## English

Open [GitHub Release v0.0.4](https://github.com/espREssOOOHHH/pennylane-pauliprop/releases/tag/v0.0.4)
and download the matching wheel and `SHA256SUMS` from **Assets**.

| Environment | Wheel platform tag |
| --- | --- |
| Linux or WSL2 x86_64 with glibc 2.28+ | `manylinux_2_28_x86_64` |
| macOS 15+ on Apple Silicon with arm64 Python | `macosx_15_0_arm64` |

Use `cp312-cp312`, `cp313-cp313`, or `cp314-cp314` for standard CPython
3.12, 3.13, or 3.14. Run the commands in [Verify and install](#2-校验并安装),
substituting your wheel filename and interpreter. After installation, run the
[example QNode](#3-验证安装) and check that it prints `1.0`.

For a source installation, prepare a C++20 compiler and CMake 3.25+. Create
and activate a virtual environment, then run
`python -m pip install ./pennylane_pauliprop-0.0.4.tar.gz` with the Release
source archive. Alternatively, check out tag `v0.0.4` and run
`python -m pip install .` from the checkout. See the [README](../README.md#english)
for device usage.
