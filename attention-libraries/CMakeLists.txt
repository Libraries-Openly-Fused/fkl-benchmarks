# E16 with other attention libraries (E16-COMPOSE): the work of E16's plain, epilogue and fp8 rows (fkl-self/attention/e16_attention.cu) composed from cuDNN calls
# (e16_cudnn) and from CUTLASS's fused attention kernel with vectorised hand CUDA kernels for the separate steps (e16_cutlass). CUDA only; no FKL object. They read E16's input files, which
# e16_attention_cu writes: run it first with the same E16_INPUT_DIR. Configure with -DFKLB_BUILD_ATTENTION_LIBRARIES=ON and the four paths of cmake/fklb_options.cmake.

foreach(VAR FKLB_CUDNN_ROOT FKLB_CUDNN_FRONTEND_DIR FKLB_NVRTC_LIB FKLB_CUTLASS_DIR)
    if("${${VAR}}" STREQUAL "")
        message(FATAL_ERROR "attention-libraries/: ${VAR} is empty (see cmake/fklb_options.cmake)")
    endif()
endforeach()
foreach(FILE "${FKLB_CUDNN_ROOT}/include/cudnn.h" "${FKLB_CUDNN_ROOT}/lib/libcudnn.so.9" "${FKLB_CUDNN_FRONTEND_DIR}/include/cudnn_frontend.h" "${FKLB_NVRTC_LIB}"
             "${FKLB_CUTLASS_DIR}/include/cutlass/cutlass.h" "${FKLB_CUTLASS_DIR}/examples/41_fused_multi_head_attention/kernel_forward.h")
    if(NOT EXISTS "${FILE}")
        message(FATAL_ERROR "attention-libraries/: ${FILE} does not exist")
    endif()
endforeach()

# cuDNN through cudnn-frontend's graph API. The libraries are linked by their full paths and found at run time through the build RPATH (the folders of
# libcudnn.so.9 and of the NVRTC): the NVRTC is the libnvrtc.so.13 of the folder that cuDNN's RUNPATH names. cuDNN itself compiles its run-time kernels
# with the NVRTC built into libcudnn_graph.so.9 and loads libnvrtc.so.13 only when CUDNN_NVRTC_RUNTIME_LINKING is set (E16-COMPOSE probe, 2026-12-21).
# The CUDA runtime of this target is the toolkit's STATIC one (nvcc's default; the same version as the shared one of the other targets): the shared one would put
# the toolkit's lib folder into the run path, and that folder holds an NVRTC of its own (and the NVRTC folder of the pip wheel holds a CUDA runtime of its own).
foreach(FKLB_CUDNN_PROGRAM e16_cudnn e16_fp8_cudnn e16_cudnn_fusion)   # E16-COMPOSE, the attention with FP8 inputs, and the question which steps cuDNN fuses with the attention
    fklb_add_benchmark(${FKLB_CUDNN_PROGRAM}
        BACKENDS cu
        SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/${FKLB_CUDNN_PROGRAM}.cu"
        INCLUDE_DIRS "${FKLB_CUDNN_ROOT}/include" "${FKLB_CUDNN_FRONTEND_DIR}/include")
    if(TARGET ${FKLB_CUDNN_PROGRAM}_cu)
        get_target_property(FKLB_E16_CUDNN_LIBS ${FKLB_CUDNN_PROGRAM}_cu LINK_LIBRARIES)
        list(REMOVE_ITEM FKLB_E16_CUDNN_LIBS CUDA::cudart)
        set_target_properties(${FKLB_CUDNN_PROGRAM}_cu PROPERTIES LINK_LIBRARIES "${FKLB_E16_CUDNN_LIBS}" CUDA_RUNTIME_LIBRARY Static)
        get_filename_component(FKLB_NVRTC_DIR "${FKLB_NVRTC_LIB}" DIRECTORY)
        target_link_libraries(${FKLB_CUDNN_PROGRAM}_cu PRIVATE CUDA::cudart_static "${FKLB_CUDNN_ROOT}/lib/libcudnn.so.9" "${FKLB_NVRTC_LIB}" CUDA::cuda_driver)
        set_target_properties(${FKLB_CUDNN_PROGRAM}_cu PROPERTIES BUILD_RPATH "${FKLB_CUDNN_ROOT}/lib;${FKLB_NVRTC_DIR}")
        # the program stops when the process loaded another cuDNN or NVRTC (an LD_LIBRARY_PATH is searched before the run path)
        target_compile_definitions(${FKLB_CUDNN_PROGRAM}_cu PRIVATE E16_CUDNN_LIBRARY="${FKLB_CUDNN_ROOT}/lib/libcudnn.so.9" E16_NVRTC_LIBRARY="${FKLB_NVRTC_LIB}")
    endif()
endforeach()

# CUTLASS's example 41 forward kernel (header-only), compiled with the flag CUTLASS's own builds use for it
fklb_add_benchmark(e16_cutlass
    BACKENDS cu
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/e16_cutlass.cu"
    INCLUDE_DIRS "${FKLB_CUTLASS_DIR}/include" "${FKLB_CUTLASS_DIR}/examples/41_fused_multi_head_attention")
if(TARGET e16_cutlass_cu)
    target_compile_options(e16_cutlass_cu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    target_link_libraries(e16_cutlass_cu PRIVATE CUDA::cuda_driver)
endif()

# E16 with FP8 inputs, CUTLASS's row: a conversion to bf16, then the same example 41 kernel
fklb_add_benchmark(e16_fp8_cutlass
    BACKENDS cu
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/e16_fp8_cutlass.cu"
    INCLUDE_DIRS "${FKLB_CUTLASS_DIR}/include" "${FKLB_CUTLASS_DIR}/examples/41_fused_multi_head_attention")
if(TARGET e16_fp8_cutlass_cu)
    target_compile_options(e16_fp8_cutlass_cu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    target_link_libraries(e16_fp8_cutlass_cu PRIVATE CUDA::cuda_driver)
endif()

# E16 with CUTLASS's example 77, the attention for GPUs with tensor memory: only for sm_100a and sm_103a. --use_fast_math is the example's own flag,
# for its kernels only: the fp32 reference is in a file of its own without it
if(FKLB_CUDA_ARCH MATCHES "^10[03]a$")
    fklb_add_benchmark(e16_cutlass77
        BACKENDS cu
        SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/e16_cutlass77.cu" "${CMAKE_CURRENT_SOURCE_DIR}/e16_cutlass77_reference.cu"
        INCLUDE_DIRS "${FKLB_CUTLASS_DIR}/include" "${FKLB_CUTLASS_DIR}/examples/77_blackwell_fmha")
    if(TARGET e16_cutlass77_cu)
        target_compile_options(e16_cutlass77_cu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
        set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/e16_cutlass77.cu" PROPERTIES COMPILE_OPTIONS "--use_fast_math")
        target_link_libraries(e16_cutlass77_cu PRIVATE CUDA::cuda_driver)
    endif()
endif()

# E16 with CUTLASS's example 88, the attention for Hopper: only for sm_90a. --use_fast_math and the fp32 reference as for example 77
if(FKLB_CUDA_ARCH MATCHES "^90a$")
    fklb_add_benchmark(e16_cutlass88
        BACKENDS cu
        SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/e16_cutlass88.cu" "${CMAKE_CURRENT_SOURCE_DIR}/e16_cutlass77_reference.cu"
        INCLUDE_DIRS "${FKLB_CUTLASS_DIR}/include" "${FKLB_CUTLASS_DIR}/examples/88_hopper_fmha")
    if(TARGET e16_cutlass88_cu)
        target_compile_options(e16_cutlass88_cu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
        set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/e16_cutlass88.cu" PROPERTIES COMPILE_OPTIONS "--use_fast_math")
        target_link_libraries(e16_cutlass88_cu PRIVATE CUDA::cuda_driver)
    endif()
endif()
