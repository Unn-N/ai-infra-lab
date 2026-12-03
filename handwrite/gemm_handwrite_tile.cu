#include <cuda_runtime.h>
#include <iostream>
#include <string>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>

__global__ void gemm_tiled(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ C, int M, int N, int K) {

    constexpr int TILE = 16;
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    // 线程负责的元素在tile里的位置.

    int row = blockIdx.y * blockDim.y + ty;
    int col = blockIdx.x * blockDim.x + tx;
    // 在整个输出矩阵里面的位置.

    float sum = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE) {
        // k0索引.就是这一轮tile在整个矩阵上的相对位置基准.

        if (row < M && (k0 + tx) < K)
            As[ty][tx] = A[row * K + (k0 + tx)];
        else
            As[ty][tx] = 0.0f;
        // 在越界的位置赋值0
        // 越界的线程不能直接return.不然就直接卡死了.赋值为0同样不影响结果数值.

        if ((k0 + ty) < K && col < N)
            Bs[ty][tx] = B[(k0 + ty) * N + col];
        else
            Bs[ty][tx] = 0.0f;

        __syncthreads();
        // 所有数据搬运齐全了才能进行下一步,计算

        for (int i = 0; i < TILE; i++) {
            sum += As[ty][i] * Bs[i][tx];
        }
        __syncthreads();
        // 所有数据计算完毕才能进入下一循环.搬运新的数据.
    }
    if (row < M && col < N) C[row * N + col] = sum;
    // 写回非越界位置的数据.
}

int main(int argc, char* argv[]) {
    // 准备数据，启动 kernel，取回结果。
    if (argc != 4) return 0;
    int M = std::stoi(argv[1]);
    int N = std::stoi(argv[2]);
    int K = std::stoi(argv[3]);
    // 接收参数.把string格式的输入转换成int.因为程序名也算一个参数,所以索引从1开始.

    std::vector<float> A(M * K);
    std::vector<float> B(K * N);
    std::vector<float> C(M * N);
    // 因为参数不确定,所以用动态数组vector.

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (float& x : A) {
        x = dist(rng);
    }
    for (float& x : B) {
        x = dist(rng);
    }

    std::vector<float> C_ref(M * N, 0.0f);
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < K; k++) {
                C_ref[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }

    float* dA = nullptr;
    float* dB = nullptr;
    float* dC = nullptr;
    // 先准备三个指针.在Device端做memcpy的入口.

    cudaMalloc(&dA, A.size() * sizeof(float));
    cudaMalloc(&dB, B.size() * sizeof(float));
    cudaMalloc(&dC, C.size() * sizeof(float));

    cudaMemcpy(dA, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((N - 1) / block.x + 1, (M - 1) / block.y + 1);
    gemm_tiled<<<grid, block>>>(dA, dB, dC, M, N, K);

    cudaMemcpy(C.data(), dC, C.size() * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);

    float max_err = 0.0f;
    for (int i = 0; i < M * N; i++) {
        max_err = std::max(max_err, std::fabs(C[i] - C_ref[i]));
    }
    std::cout << "max_err = " << max_err << std::endl;

    return 0;
}