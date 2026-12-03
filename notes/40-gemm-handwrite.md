# 40 · 从空文件手写 naive 和 tiled GEMM

2026-12-03。完成一轮同精度 cuBLAS 对照归档后，将练习重点转到独立推导和实现。本次用户亲手编写两份源码，遇到接口和索引问题时按需讨论，并根据编译和正确性结果修改。源码提交为 `f76f770`。

- [naive 版](../handwrite/gemm_handwrite_naive.cu)用一维线程编号分配输出并运行固定的手算示例。
- [tiled 版](../handwrite/gemm_handwrite_tile.cu)用二维 grid/block、`16×16` shared tile，并从命令行接收 `M N K`，生成可复现的随机输入后逐元素对照 CPU 结果。

## 从矩阵公式写出 naive 版

从 `C[i,j] = sum_k A[i,k] * B[k,j]` 出发。一个线程固定一个输出的 `row`、`col`，沿 `K` 累加。用户选用一维线程编号 `idx`，再用 `idx / N` 和 `idx % N` 得到输出行列。A 和 B 每行的宽度分别是 `K` 和 `N`，对应读取 `A[row * K + k]` 和 `B[k * N + col]`。

随后补齐 host 流程。`cudaMalloc(&dA, bytes)` 通过指针变量的地址写回设备地址，`cudaMemcpy(dst, src, bytes, kind)` 始终是目的地址在前。初稿编译成功，检查参数时发现三次拷贝的源和目的顺序颠倒。用户改好拷贝顺序后，固定示例输出 `4 5 10 11`，与手算结果一致。

## 从一个输出元素走到一个输出 tile

每个 block 固定负责 C 的 `16×16` 区域，每个线程仍然计算一个输出。`threadIdx.y/x` 给出 tile 内的行列，`blockIdx.y/x` 给出 tile 在输出上的位置。`k0` 在外层循环中按 16 前进，表示当前要读取的那一段 `K` 的起点。A 的来源随 `k0` 移动列，B 的来源随 `k0` 移动行。

每轮线程分别检查各自负责的 A、B 输入是否有效，并将对应 shared 格子填成原值或零。第一次同步保证输入齐备，第二次保证所有线程读完这一轮的数据，下一轮才可覆盖 shared。线程的 `sum` 跨轮保留，最终只向有效的 `C[row][col]` 写回。

尾块是本轮值得保留的练习。越界的输出线程仍可能负责装载一个有效的 A 或 B 元素，块内其他线程会用它。因此判断 A、B 的读取边界要分开，输出判断放到最后的写回，所有线程共同执行轮间同步。

## Host 验证流程的变化

- 运行时形状通过 `argc`、`argv` 和 `std::stoi` 读取，当前测试使用正整数尺寸。`std::vector<float>` 用 `size()` 表示元素数，用 `data()` 取得连续数据区的首地址。分配和拷贝的字节数用 `size() * sizeof(float)` 计算。
- `std::mt19937` 和均匀分布各创建一次，A、B 连续使用同一随机序列。曾将固定种子的生成器放在循环体内，导致每个元素重复得到序列的首值。把它移到循环外之后，输入有变化，同一尺寸仍可复现。
- 用户用 CPU 三重循环单独计算 `C_ref`，并汇报全部输出的最大绝对误差。当前比较用 FP32 累加，仍可进一步补 `std::isfinite`、容限判断和失败退出码，使其可以作为自动化正确性检查。

## 验证结果

用 RTX 5070、`nvcc -arch=sm_120 -O2` 复编译提交的源码。naive 版输出为 `4 5 10 11`，tiled 版得到下表。此前也用独立 CPU double 参考对这四组形状逐元素核对过手写 tiled kernel，均在容限内。

| M, N, K | 用例覆盖 | 内置 CPU 对照最大绝对误差 |
|---|---|---:|
| 2, 2, 3 | 小尺寸，三个维度均有尾块 | 5.96046e-8 |
| 16, 16, 16 | 整块，单轮 K | 4.76837e-7 |
| 16, 16, 32 | 整块，两轮 K | 8.04663e-7 |
| 35, 29, 41 | 非方阵，M、N、K 都有尾块 | 1.43051e-6 |

这些结果记录的是正确性。naive 版自带的启动配置针对固定小示例，tiled 版根据运行时输出尺寸计算 grid。

在仓库根目录运行以下命令。

```bash
mkdir -p build
/usr/local/cuda/bin/nvcc -arch=sm_120 -O2 handwrite/gemm_handwrite_naive.cu -o build/gemm_handwrite_naive
/usr/local/cuda/bin/nvcc -arch=sm_120 -O2 handwrite/gemm_handwrite_tile.cu -o build/gemm_handwrite_tile
./build/gemm_handwrite_naive
./build/gemm_handwrite_tile 2 2 3
./build/gemm_handwrite_tile 16 16 16
./build/gemm_handwrite_tile 16 16 32
./build/gemm_handwrite_tile 35 29 41
```
