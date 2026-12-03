from pathlib import Path
import json,shutil,hashlib,subprocess

repo=Path('/home/unn/ai-infra-lab')
build=repo/'build/hardware_2026-11-19'
data=repo/'notes/data/2026-11-19-gpu-hardware'
data.mkdir(exist_ok=False)
caps=json.loads((build/'capabilities.json').read_text())
resource=json.loads((build/'gemm_resource.json').read_text())
assert caps['SM_count']==48 and caps['shared_bytes_per_SM']==102400
assert resource['regs']==128 and resource['blocks_per_SM']==1
for name in ['capabilities.json','nvidia_smi_snapshot.csv','nvcc_version.txt','gemm_resource.json']:
    shutil.copyfile(build/name,data/name)
shutil.copyfile(Path(__file__).with_name('hardware_probe.cu'),data/'hardware_probe.cu')
shutil.copyfile(__file__,data/'record_hardware.py')
kernel=repo/'gemm/gemm_self_float4_reg8_bpad_register_pipeline.cu'
sha=hashlib.sha256(kernel.read_bytes()).hexdigest()
assert sha=='570d2bb49cd98d7ac61217dcf44792da29b85acf182d654b0f3cc02fbffe4898'
(data/'provenance.json').write_text(json.dumps({
    'date_local':'2026-11-19','timezone':'Asia/Hong_Kong',
    'method':'CUDA capability queries and nvidia-smi; no compute workload or benchmark',
    'gemm_source':str(kernel.relative_to(repo)),'gemm_source_sha256':sha,
    'gemm_resource_executable':'build/register_pipeline_2026-11-17/inner/resource',
    'kernel_instructions_not_remeasured':True,
    'capability_compile_command':['/usr/local/cuda/bin/nvcc','-O2','hardware_probe.cu','-o','hardware_probe'],
    'capability_run_command':['./hardware_probe'],
    'sources':[
        'https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/',
        'https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf',
        'https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html']
},indent=2))

note='''# 38 · 我的RTX5070：把硬件参数接回算子设计

2026-11-19，Asia/Hong_Kong。根据用户要求，读取本人电脑的真实GPU能力并核对NVIDIA资料。只查询，不发射计算kernel、不跑性能实验、不修改GPU设置。原始输出及可重复查询源码在[硬件数据目录](data/2026-11-19-gpu-hardware)。

## 三种口径

1. 本机CUDA查询：当前设备/驱动暴露的资源上限。
2. NVIDIA型号与架构规格：计算单元结构、标称显存带宽、参考频率等。
3. 查询当刻状态：频率、功耗、温度和PCIe链路，不能作为整个实验期间的稳定值。

容量不是吞吐率，驻留不是同时执行所有指令，名义峰值不是实测或严格性能上界。

## 全卡

| 参数 | 数值 | 对当前项目的含义 |
|---|---:|---|
| GPU | NVIDIA GeForce RTX5070 | 桌面独立显卡，架构Blackwell，芯片GB205 |
| Compute Capability | 12.0（sm_120） | 编译目标是sm_120；该数字不表示已安装的CUDA Toolkit版本 |
| SM数 | 48 | 独立block的执行资源分布在48个SM上 |
| CUDA Cores | 6144（每SM128） | 普通FP32等算术执行资源；不是硬件线程总数 |
| Tensor Cores | 192，第五代（每SM4） | 矩阵指令加速路径；不能把低精度AI TOPS直接当作当前FP32 GEMM的上限 |
| 显存 | 标称12GB GDDR7 | 存放完整矩阵等global数据的主要物理存储 |
| 显存接口/数据率 | 192bit / 28Gbps | 标称显存带宽=192×28/8=672GB/s，全卡共享 |
| L2 | 50,331,648B=48MiB | 全卡共享的片上缓存层；global访问命中它时不必再次读取DRAM |
| 参考Boost | 约2.51GHz | 参考设计名义值；本机实际频率会变化 |
| 非Tensor FP32名义峰值 | 官方约30.9TFLOP/s | 可由6144×约2.512GHz×2理解FMA计2FLOP；不是当前负载的实测吞吐 |

CUDA本次totalGlobalMem=12,792,365,056B，nvidia-smi memory.total=12,227MiB；属于驱动/接口报告口径，不据此把标称容量改称另一个型号，也不是当前空闲显存。KB/KiB与GB/GBps的二进制/十进制口径明确区分。

官方来源：[型号规格](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/)、[RTX Blackwell白皮书](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf)的SM结构与附录C。

## 一个SM内部

| 参数 | 本机查询值 | 理解方式 |
|---|---:|---|
| warp大小 | 32线程 | warp是线程的执行分组 |
| 最大驻留线程 | 1536=48warp | 资源允许时的上限；不是一个周期执行1536个线程 |
| 最大驻留block | 24 | 还会受线程、寄存器、shared等约束，不能独立看此数 |
| 32位寄存器 | 65536个=256KiB | 驻留线程分配同一SM的寄存器资源；各线程逻辑上私有 |
| shared容量上限 | 102400B=100KiB | 是这个SM的资源池；普通block各分自己的区域，不能任意跨block读取 |
| L1/shared统一物理区域 | 128KiB，官方架构资料 | 不等于能分配128KiB shared；分配给shared的部分占用这一统一区域 |

各SM的寄存器和shared是分布式资源，不能把48份容量相加后让一个block借用。CUDA Cores/Tensor Cores等也在SM内，承担不同的算术任务。当前手写FP32 GEMM走普通SIMT乘加路径。

128KiB统一区域与100KiB shared是不同口径。CUDA技术规格表对12.x给出128KiB统一数据缓存区域、shared配置最大100KiB，与本机API一致。Blackwell数据中心10.x与GeForce12.x也不能混用参数；调优指南页面个别表述与技术规格表不一致时，此档案优先保存具体API值及计算能力表，不将泛称Blackwell的数值直接套用。

## 一个block的限制

- 线程总数最多1024；x、y各自上限1024、z上限64，并且三者乘积仍须≤1024。
- 普通shared额度48KiB；显式opt-in后单block最大99KiB。超过48KiB需要动态shared与对应属性设置。
- 本机每block另有1KiB驱动shared保留，查询输出已单列。
- grid最大维度为(2^31-1,65535,65535)，这是逻辑任务规模，不是同时驻留规模。

依据：[CUDA计算能力技术规格](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)。

## 用当前GEMM把这些数连起来

选择notes/35双层流水线文件，输出128×128、K32、每线程8×8、每block256线程。源码SHA已与保存的资源查询程序对应快照核对；本次运行该资源查询程序，不启动kernel。

| 约束 | 简化容量计算 | 可支持block数上限 |
|---|---|---:|
| 线程 | 1536/256 | 6 |
| 寄存器 | 65536/(128×256) | 2 |
| shared | 102400/(82944+1024) | 1 |
| block槽位 | 设备上限 | 24 |

简化上限取最小值为1，CUDA occupancy API也报告1block/SM。实际资源分配还有粒度/分区等条件，任意新配置不能只用除法替代API查询。此例中shared是限制驻留数量的约束，尚不能据此断言shared访问带宽是唯一性能瓶颈。

一个block包含256/32=8warp，相对48warp容量，理论驻留率约16.7%。8warp仍可通过寄存器分块和流水线提供指令级并行，不把较低occupancy直接当作性能失败。

2048×2048输出共(2048/128)^2=256block。在仅考虑该kernel资源的模型下，全卡最多同时驻留48block，所以需要分批执行。真实桌面环境还可能有其他GPU负载竞争。

三个2048×2048 FP32矩阵各16MiB，合计48MiB，恰与标称L2容量相同。这只是工作集规模对照，不保证三者全部驻留或全部命中：缓存策略、其他数据、桌面负载与访问顺序都有关。没有测量就不能用48MiB容量直接判定真实DRAM流量。

## 数据流中的带宽

- Host→Device通过PCIe等主机链路；672GB/s不描述这一步。
- GPU显存↔片上缓存/计算侧，实际DRAM流量使用显存接口；global加载可能直接命中缓存。
- L2、L1/shared、寄存器各自还有内部访问吞吐与延迟；这些不是672GB/s的同一个指标。
- shared可供block内线程协作，global可存放跨block部分和；同步机制不自动改变存储作用域。

## 当前环境快照及能力标志

驱动621.01，nvcc Toolkit13.3.73，CUDA runtime13030；driver API报告13050表示驱动支持的API级别，不表示nvcc已变成13.5。

cooperative_launch=1、cluster_launch=1、concurrent_kernels=1、async_engine_count=1。这些是当前环境暴露的能力；不表示已验证协作kernel、任意grid可同步或计算/拷贝必然重叠。只为工具箱登记，未据此修改算子。

nvidia-smi两次查询均报告当前PCIe Gen5、宽度x8，设备最大宽度x16。本次没有追查主板插槽/通道分配等原因，没有进行传输性能测量，也不据此解释此前排除Host↔Device传输的kernel计时。

频率、温度、功耗仅为查询当刻快照，详见原始CSV。今后的计时继续遵守[桌面显卡测量约定](04-measurement-protocol.md)。本次不更新性能结论、不提交或推送。
'''
(repo/'notes/38-gpu-hardware.md').write_text(note)
readme=repo/'README.md';s=readme.read_text()
anchor='| [37 · 实验检查点]'
lines=s.splitlines();i=next(i for i,x in enumerate(lines) if x.startswith(anchor))
lines.insert(i+1,'| [38 · 我的RTX5070](notes/38-gpu-hardware.md) | 本机资源查询、官方架构规格，以及当前GEMM驻留计算 |')
readme.write_text('\n'.join(lines)+'\n')
handoff=repo/'HANDOFF.md';s=handoff.read_text()
s+='\n\n2026-11-19：按用户要求建立RTX5070硬件档案notes/38及data/2026-11-19-gpu-hardware。只查询CUDA能力与当前状态，未发射计算kernel。实测48SM、48warp/SM、65536个32位寄存器/SM、100KiB可用shared/SM、单block opt-in99KiB、L2 48MiB。核对官方型号与GB205架构，区分128KiB统一L1/shared物理区域和100KiB shared可配容量。当前notes/35 GEMM仍128regs/线程、81KiB shared、1block/SM，查询程序与源SHA匹配。保存PCIe当前Gen5x8/最大x16快照，未诊断原因；没有将其归因到kernel性能。未提交/推送。\n'
handoff.write_text(s)
print('Saved notes/38-gpu-hardware.md and raw query data. No compute benchmark or settings changes.')
