// Compare the current FP32 GEMM baseline and warp-layout trial against cuBLAS.
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <array>
#include <random>
#include <vector>

#ifndef GEMM_BENCH_SIZE
#define GEMM_BENCH_SIZE 2048
#endif
#ifndef GEMM_BENCH_LAUNCHES
#define GEMM_BENCH_LAUNCHES 200
#endif

#define GEMM_SELF_SOURCE "gemm_self_float4_reg8_bpad_register_pipeline.cu"
#define GEMM_REFERENCE_NO_MAIN
namespace pipeline {
#include "gemm_reference_bench.cu"
constexpr size_t shared_bytes = GEMM_DYNAMIC_SHARED_BYTES;
}
#undef GEMM_DYNAMIC_SHARED_BYTES
#undef CUDA_CHECK

namespace warp_trial {
#include "gemm_self_float4_reg8_bpad_warp32x64.cu"
constexpr size_t shared_bytes = GEMM_DYNAMIC_SHARED_BYTES;
}

int main() {
    constexpr int M = GEMM_BENCH_SIZE, N = M, K = M;
    constexpr int warmups = 20, rounds = 12, launches = GEMM_BENCH_LAUNCHES;
    static_assert(M > 0 && launches > 0);
    constexpr size_t shared_bytes = pipeline::shared_bytes;
    static_assert(shared_bytes == warp_trial::shared_bytes);

    cudaDeviceProp gpu{};
    CUDA_CHECK(cudaGetDeviceProperties(&gpu, 0));
    cublasHandle_t handle{};
    pipeline::check_cublas(cublasCreate(&handle));
    pipeline::check_cublas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    int library_version = 0;
    pipeline::check_cublas(cublasGetVersion(handle, &library_version));
    CUDA_CHECK(cudaFuncSetAttribute(pipeline::gemm_tiled, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    int(shared_bytes)));
    CUDA_CHECK(cudaFuncSetAttribute(warp_trial::gemm_tiled,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared_bytes)));
    std::printf("GPU=%s cuBLAS=%d M=%d N=%d K=%d warmups=%d rounds=%d launches=%d\n",
                gpu.name, library_version, M, N, K, warmups, rounds, launches);

    // Preserve the original five-shape benchmark input sequence for 2048.
    std::mt19937 rng(20261107);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    for (size_t i = 0; i < 2 * (128 * 128 + 512 * 512); ++i) (void)value(rng);
    std::vector<float> a(size_t(M) * K), b(size_t(K) * N), c(size_t(M) * N);
    for (float& x : a) x = value(rng);
    for (float& x : b) x = value(rng);
    const size_t bytes_c = c.size() * sizeof(float);
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, a.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, b.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, bytes_c));
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice));

    constexpr int tile = pipeline::OUTPUT_TILE;
    constexpr int side = tile / pipeline::THREAD_TILE;
    static_assert(tile == warp_trial::OUTPUT_TILE && pipeline::THREAD_TILE == warp_trial::THREAD_TILE);
    const dim3 block(side, side);
    const dim3 grid((N + tile - 1) / tile, (M + tile - 1) / tile);
    const char* names[] = {"pipeline", "warp32x64", "cublas"};
    auto launch = [&](int variant) {
        if (variant == 0) {
            pipeline::gemm_tiled<<<grid, block, shared_bytes>>>(d_a, d_b, d_c, M, N, K);
        } else if (variant == 1) {
            warp_trial::gemm_tiled<<<grid, block, shared_bytes>>>(d_a, d_b, d_c, M, N, K);
        } else {
            pipeline::launch_reference(handle, d_a, d_b, d_c, M, N, K);
        }
    };

    for (int variant = 0; variant < 3; ++variant) {
        CUDA_CHECK(cudaMemset(d_c, 0xff, bytes_c));
        launch(variant);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes_c, cudaMemcpyDeviceToHost));
        double max_error = 0;
        if (!pipeline::check_samples(a, b, c, M, N, K, max_error)) return EXIT_FAILURE;
        std::printf("CHECK %s PASS samples=64 max_abs_error=%.9g\n", names[variant], max_error);
        for (int i = 0; i < warmups; ++i) launch(variant);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    // Use every ordering equally. Reuse exactly the same device buffers and stream.
    const int orders[][3] = {{0, 1, 2}, {2, 1, 0}, {1, 0, 2}, {2, 0, 1}, {0, 2, 1}, {1, 2, 0}};
    for (int round = 0; round < rounds; ++round) {
        for (int variant : orders[round % 6]) {
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < launches; ++i) launch(variant);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            if (!std::isfinite(ms) || ms <= 0) return EXIT_FAILURE;
            std::printf("TIME %d %s %.8f\n", round, names[variant], ms / launches);
        }
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    pipeline::check_cublas(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
}
