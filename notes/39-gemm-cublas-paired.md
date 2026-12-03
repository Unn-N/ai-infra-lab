# 39 · 2048 与 4096 GEMM 的严格 FP32 cuBLAS 对照

实验于 2026-11-25 在本机 RTX 5070 上运行，2026-12-03 归档。目标是在常测方阵规模上，量化 [双层流水线版](35-gemm-register-pipeline.md) 和 [warp 重排候选](36-gemm-warp-layout.md) 与严格 FP32 cuBLAS 的差距。

## 结果

`C = A × B`，表中规模表示 `M = N = K`。每个批次取 CUDA event 耗时除以该批启动次数，表中耗时是 24 个批次平均值的中位数。吞吐用 `2 × M × N × K` 除以耗时换算。

| 规模 | 实现 | 耗时中位数（ms） | 吞吐（TFLOP/s） |
|---:|---|---:|---:|
| 2048 | 手写双层流水线 | 1.299 | 13.22 |
| 2048 | 手写 32×64 warp 重排 | 1.297 | 13.25 |
| 2048 | cuBLAS 严格 FP32 | 0.882 | 19.47 |
| 4096 | 手写双层流水线 | 9.249 | 14.86 |
| 4096 | 手写 32×64 warp 重排 | 9.218 | 14.91 |
| 4096 | cuBLAS 严格 FP32 | 7.088 | 19.39 |

双层流水线按同轮与 cuBLAS 配对，分别对耗时比、吞吐比例和耗时差取中位数。

| 规模 | 手写版耗时 / cuBLAS 耗时 | 手写版吞吐 / cuBLAS 吞吐 | 手写版多用的时间 | cuBLAS 领先轮数 |
|---:|---:|---:|---:|---:|
| 2048 | 1.49× | 67.0% | 0.427 ms | 24/24 |
| 4096 | 1.30× | 76.9% | 2.112 ms | 24/24 |

4096 这组测得的相对差距较小，但每次多用的绝对时间增加。两种规模分别运行，RTX 5070 同时承担桌面负载，规模变化与当时运行条件的影响尚未分离。具体性能差距来自哪些执行环节，本次计时没有定位。

warp 重排版分别在 13/24 和 14/24 轮快于双层流水线，配对耗时差异约 0.3% 和 0.7%。目前仍保留双层流水线作为大方阵的手写基线。

## 测量与正确性

- 两个手写版和 cuBLAS 共用输入、输出缓冲区与默认 stream。输入由固定种子生成，输出采用 FP32、行主序。cuBLAS 通过交换输入与维度来复用列主序接口，`alpha=1`、`beta=0`，采用 `CUBLAS_COMPUTE_32F_PEDANTIC` 与 `CUBLAS_PEDANTIC_MATH`。
- 每种规模运行两个进程，每个进程交错 12 轮，三个版本轮换全部六种顺序。每版预热 20 次，2048 每批 200 次，4096 每批 30 次。分配、主机与设备间拷贝、正确性抽查均在计时段之外。重复使用缓冲区，批次间不强制清空 L2。
- 每次测量前对三版各抽查 64 个输出，与 CPU `double` 点积比较，均通过。此处验证范围是抽样输出。测量日志中的 cuBLAS 版本值为 `130600`。
- 测量噪声和配对统计口径见 [桌面显卡测量约定](04-measurement-protocol.md)。

## 原始数据与复现

两种规模各有两份原始计时、编译输出、当次 benchmark 源码快照和源码哈希。[2048 数据](data/2026-11-25-gemm-cublas-paired/2048) · [4096 数据](data/2026-11-25-gemm-cublas-paired/4096) · [统计结果](data/2026-11-25-gemm-cublas-paired/summary.json)

在仓库根目录执行。`nvcc` 和 cuBLAS 需来自支持 `sm_120` 的工具链。

```bash
data=notes/data/2026-11-25-gemm-cublas-paired
mkdir -p build
sha256sum -c "$data/2048/sources.sha256"
sha256sum -c "$data/4096/sources.sha256"

nvcc -O3 -lineinfo -arch=sm_120 -Xptxas=-v -I gemm \
    "$data/2048/gemm_cublas_paired.cu" -lcublas -o build/cublas-paired-2048
nvcc -O3 -lineinfo -arch=sm_120 -Xptxas=-v -I gemm \
    -DGEMM_BENCH_SIZE=4096 -DGEMM_BENCH_LAUNCHES=30 \
    "$data/4096/gemm_cublas_paired.cu" -lcublas -o build/cublas-paired-4096

for repeat in 1 2; do
    ./build/cublas-paired-2048 > "build/cublas-paired-2048-$repeat.txt"
done
for repeat in 1 2; do
    ./build/cublas-paired-4096 > "build/cublas-paired-4096-$repeat.txt"
done
```
