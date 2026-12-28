# FKL against itself. Each benchmark is one header that defines launch(); it is built for every back-end listed.
# CSV files: <function>_<ParArch>.csv (see fkl-self/oneExecutionBenchmark.h and twoExecutionsBenchmark.h).

fklb_add_benchmark(benchmark_horizontal_fusion
    BACKENDS cu hip cpp LIBS fkl
    LAUNCHER_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/fusion/benchmark_horizontal_fusion.h")

fklb_add_benchmark(benchmark_thread_fusion
    BACKENDS cu hip cpp LIBS fkl
    LAUNCHER_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/fusion/benchmark_thread_fusion.h")

fklb_add_benchmark(benchmark_latency_hiding
    BACKENDS cu hip cpp LIBS fkl
    LAUNCHER_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/latencyhiding/benchmark_latency_hiding.h")

fklb_add_benchmark(benchmark_numinstructions_x_operation
    BACKENDS cu hip cpp LIBS fkl
    LAUNCHER_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/numinstructions/benchmark_numinstructions_x_operation.h")

# E0 baseline fairness check of the CUDA-Graphs series of the HF experiment: the same kernels and parameters as plain launches, as the experiment's child-node graph, as chained child nodes, and as flat graphs
# (results/rtx4090/e0-graph-structure). CUDA only: the structures are CUDA graph API calls.
fklb_add_benchmark(hf_graph_structure_probe
    BACKENDS cu LIBS fkl
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/graphs/hf_graph_structure_probe.cu")

# E0: the time of the fused kernel of the HF experiment in each loop of the experiment and on its own (results/rtx4090/e0-graph-structure/fused-time). CUDA only.
fklb_add_benchmark(hf_fused_time_probe
    BACKENDS cu LIBS fkl
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/graphs/hf_fused_time_probe.cu")

# E16: forward attention with FKL (the tensor-core and the SIMT DPP; K and V read raw, or dequantised in the prologue from int8 / fp8 e4m3 with one scale per token; an epilogue chain
# in registers) against the same work as separate kernels (results/rtx4090/e16-attention, results/rtx5050/e16-attention). CUDA only. Baselines: pytorch-attention/e16_baselines.py.
fklb_add_benchmark(e16_attention
    BACKENDS cu LIBS fkl
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/attention/e16_attention.cu")

# E16 with FP8 inputs: FKL's attention with both products on FP8 tensor cores (e4m3), next to its plain bf16 row (results/rtx5050/). CUDA only; it needs sm_89 or newer. Baselines:
# attention-libraries/e16_fp8_cutlass.cu and pytorch-attention/e16_fp8_baselines.py.
if(FKLB_CUDA_ARCH GREATER_EQUAL 89)
    fklb_add_benchmark(e16_fp8
        BACKENDS cu LIBS fkl
        SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/attention/e16_fp8.cu")
    if(TARGET e16_fp8_cu)
        target_link_libraries(e16_fp8_cu PRIVATE CUDA::cuda_driver)   # captureFacts of attention-libraries/e16_library_common.h reads the kernel nodes through the driver API
    endif()
endif()

# E16 on tensor memory: the two rows of e16_fp8 with fk::FlashAttentionTmemDPP (tcgen05). Only for the GPUs that have tensor memory. E16_TMEM_STAND_IN builds the program for any GPU from sm_89 on
# with fk::FlashAttentionMmaDPP in its place, to test the programs themselves (see their header comments). CUDA only.
option(E16_TMEM_STAND_IN "e16_tmem and e16_tmem_affine with fk::FlashAttentionMmaDPP in the place of fk::FlashAttentionTmemDPP: a test of the program, not a result" OFF)
if(E16_TMEM_STAND_IN OR FKLB_CUDA_ARCH MATCHES "^(100|103|110)[af]$")
    fklb_add_benchmark(e16_tmem
        BACKENDS cu LIBS fkl
        SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/attention/e16_tmem.cu"
        DEFINITIONS $<$<BOOL:${E16_TMEM_STAND_IN}>:E16_TMEM_STAND_IN>)
    if(TARGET e16_tmem_cu)
        target_link_libraries(e16_tmem_cu PRIVATE CUDA::cuda_driver)   # captureFacts, as e16_fp8
    endif()
    # the bf16 row with E16's affine step, in the attention kernel and in a kernel of its own
    fklb_add_benchmark(e16_tmem_affine
        BACKENDS cu LIBS fkl
        SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/attention/e16_tmem_affine.cu"
        DEFINITIONS $<$<BOOL:${E16_TMEM_STAND_IN}>:E16_TMEM_STAND_IN>)
    if(TARGET e16_tmem_affine_cu)
        target_link_libraries(e16_tmem_affine_cu PRIVATE CUDA::cuda_driver)
    endif()
endif()

# E16 query-tile experiment (fused int8 attention against bf16 at several BLOCK_Q, plus a TIMING-ONLY no-dequantise variant). The patched copy of flash_attention_mma.h in attention/nodq comes FIRST in the
# include path (the library header has an include guard, so the unpatched one is not read); the library is not changed. See the header comment of the program.
fklb_add_benchmark(e16_query_tile
    BACKENDS cu LIBS fkl
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/attention/e16_query_tile.cu")
if(TARGET e16_query_tile_cu)
    target_include_directories(e16_query_tile_cu BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/attention/nodq")
endif()

# Link check (results/rtx4090/pcie-check): host to device and device to host copy bandwidth of pinned and pageable memory while the link state is sampled. CUDA only.
fklb_add_benchmark(pcie_bandwidth
    BACKENDS cu LIBS fkl
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/pcie/pcie_bandwidth.cu")

# Seed of the compile-time generator (E3): copied from FKL tests/buildAPI/. Host-side build() of one NV12 pipeline.
fklb_add_benchmark(batch_build_compilation_time
    BACKENDS cu hip cpp LIBS fkl
    LAUNCHER_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/compiletime/batch_build_compilation_time.h")

# E6 (reduced set): fused against kernel-per-op (P1 to P3); built under the presets rtx4090 and rtx4090-fmad-off. The host references need -ffp-contract=off
fklb_add_benchmark(e6_fused_vs_unfused
    BACKENDS cu LIBS fkl
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/numerics/e6_fused_vs_unfused.cu")
if(TARGET e6_fused_vs_unfused_cu)
    target_compile_options(e6_fused_vs_unfused_cu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
endif()

# benchmark_vfhf_max_speedup (fkl-self/vfhf/): the maximum vertical + horizontal fusion speedup, one generated translation unit per point
add_subdirectory(vfhf)

# vf_max_speedup (fkl-self/vfmax/): the maximum vertical fusion speedup, N one-operation kernels against one kernel with the N operations,
# one generated translation unit per point
add_subdirectory(vfmax)

# Part E (fkl-self/kernel-tus/): ten translation units, each with one FKL call of E19, E20 or E16, for its compile cost (outside `all`; target
# kernel_tus)
add_subdirectory(kernel-tus)
