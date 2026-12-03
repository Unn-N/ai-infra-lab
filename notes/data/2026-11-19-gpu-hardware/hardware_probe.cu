// Codex: query device capabilities only; no kernel launches or performance load.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

void check(cudaError_t s) {
    if(s!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(s));std::exit(1);}
}
void attr(const char* key,cudaDeviceAttr a) {
    int v=0;auto s=cudaDeviceGetAttribute(&v,a,0);
    if(s==cudaSuccess)std::printf(",\n  \"%s\": %d",key,v);
    else std::printf(",\n  \"%s\": null",key);
}
int main(){
    cudaDeviceProp p{};check(cudaGetDeviceProperties(&p,0));
    int driver=0,runtime=0;check(cudaDriverGetVersion(&driver));check(cudaRuntimeGetVersion(&runtime));
    std::printf("{\n  \"name\": \"%s\",\n  \"compute_major\": %d,\n  \"compute_minor\": %d,\n  \"total_global_bytes\": %zu,\n  \"driver_api_version\": %d,\n  \"runtime_version\": %d",p.name,p.major,p.minor,p.totalGlobalMem,driver,runtime);
    attr("SM_count",cudaDevAttrMultiProcessorCount);
    attr("warp_threads",cudaDevAttrWarpSize);
    attr("max_threads_per_block",cudaDevAttrMaxThreadsPerBlock);
    attr("max_threads_per_SM",cudaDevAttrMaxThreadsPerMultiProcessor);
    attr("max_blocks_per_SM",cudaDevAttrMaxBlocksPerMultiprocessor);
    attr("registers_32bit_per_SM",cudaDevAttrMaxRegistersPerMultiprocessor);
    attr("registers_32bit_per_block",cudaDevAttrMaxRegistersPerBlock);
    attr("shared_bytes_per_SM",cudaDevAttrMaxSharedMemoryPerMultiprocessor);
    attr("shared_bytes_per_block_default",cudaDevAttrMaxSharedMemoryPerBlock);
    attr("shared_bytes_per_block_optin",cudaDevAttrMaxSharedMemoryPerBlockOptin);
    attr("driver_reserved_shared_bytes_per_block",cudaDevAttrReservedSharedMemoryPerBlock);
    attr("L2_bytes",cudaDevAttrL2CacheSize);
    attr("memory_bus_bits",cudaDevAttrGlobalMemoryBusWidth);
    attr("memory_clock_kHz_reported",cudaDevAttrMemoryClockRate);
    attr("max_block_x",cudaDevAttrMaxBlockDimX);
    attr("max_block_y",cudaDevAttrMaxBlockDimY);
    attr("max_block_z",cudaDevAttrMaxBlockDimZ);
    attr("max_grid_x",cudaDevAttrMaxGridDimX);
    attr("max_grid_y",cudaDevAttrMaxGridDimY);
    attr("max_grid_z",cudaDevAttrMaxGridDimZ);
    attr("cooperative_launch",cudaDevAttrCooperativeLaunch);
    attr("async_engine_count",cudaDevAttrAsyncEngineCount);
    attr("concurrent_kernels",cudaDevAttrConcurrentKernels);
    attr("cluster_launch",cudaDevAttrClusterLaunch);
    std::printf("\n}\n");
}
