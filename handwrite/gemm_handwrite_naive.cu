#include <cuda_runtime.h>
#include<iostream>

__global__ void gemm_naive(const float* __restrict__ A, const float* __restrict__ B,
                     float* __restrict__ C, int M, int N, int K) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= M * N) return;

    int row = idx / N;
    int col = idx % N;
    // 该线程负责的行号和列号.(在C中的位置.)
    float sum = 0.0f;

    for (int k = 0; k < K; k++) {
        sum += A[row * K + k] * B[k * N + col];
    } // 单一线程计算单一位置和的逻辑.

    C[row * N + col] = sum;
}

int main() {
    // 准备数据，启动 kernel，取回结果。
    constexpr int M = 2;
    constexpr int N = 2;
    int K = 3;

    float A[] = {1, 2, 3, 4, 5, 6};
    float B[] = {1, 0, 0, 1, 1, 1};
    float C[M*N]{};

    float* dA = nullptr;
    float* dB = nullptr;
    float* dC = nullptr;
    //先准备三个指针.在Device端做memcpy的入口.

    cudaMalloc(&dA, sizeof(A));
    cudaMalloc(&dB, sizeof(B));
    cudaMalloc(&dC, M * N * sizeof(float));

    cudaMemcpy(dA,A, sizeof(A), cudaMemcpyHostToDevice);
    cudaMemcpy(dB,B, sizeof(B), cudaMemcpyHostToDevice);

    dim3 block(4);
    dim3 grid(1);
    gemm_naive<<<grid, block>>>(dA, dB, dC, M, N, K);

    cudaMemcpy(C, dC, sizeof(C), cudaMemcpyDeviceToHost);

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);

    for(int i=0;i<M*N;i++){
        std::cout<<C[i]<<" ";
    }
    std::cout<<std::endl;

    return 0;
}