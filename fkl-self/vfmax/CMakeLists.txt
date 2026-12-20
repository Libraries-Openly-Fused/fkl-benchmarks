# vf_max_speedup: the maximum speedup of vertical fusion on one GPU, measured directly: N kernels of one operation each against one kernel with
# the N operations fused (see vf_max_speedup.h). One generated translation unit per number of operations instantiates the fused side
# (vfmax::fused<NUM_OPS>, vfmax_fused.h), as opencv-cuda/verticalfusion/ does with one kernelN.cu per experiment. Back-ends cu and hip.

set(FKLB_VFMAX_POINTS "2;102;502;1002;2002;3002;5002;7002;9002;12002;15002" CACHE STRING
    "vf_max_speedup: the numbers of operations, each 2 + 100 (k - 1), semicolon separated; one generated translation unit each")

set(VFMAX_GEN "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${VFMAX_GEN}")
set(VFMAX_POINTS_LIST "")
set(VFMAX_EXTERN_DECLARATIONS "")
set(VFMAX_SOURCES_cu "")
set(VFMAX_SOURCES_hip "")
foreach(NUM_OPS IN LISTS FKLB_VFMAX_POINTS)
    if(NOT NUM_OPS MATCHES "^[0-9]+$" OR NUM_OPS LESS 2)
        message(FATAL_ERROR "FKLB_VFMAX_POINTS: '${NUM_OPS}' is not a number of operations 2 + 100 (k - 1)")
    endif()
    math(EXPR VFMAX_K_MINUS_1 "(${NUM_OPS} - 2) / 100")
    math(EXPR VFMAX_EXPECTED "2 + 100 * ${VFMAX_K_MINUS_1}")
    if(NOT NUM_OPS EQUAL VFMAX_EXPECTED)
        message(FATAL_ERROR "FKLB_VFMAX_POINTS: ${NUM_OPS} is not 2 + 100 (k - 1)")
    endif()
    foreach(BACKEND cu hip)
        configure_file("${CMAKE_CURRENT_SOURCE_DIR}/templates/vfmax_point.in" "${VFMAX_GEN}/vfmax_point_${NUM_OPS}.${BACKEND}" @ONLY)
        list(APPEND VFMAX_SOURCES_${BACKEND} "${VFMAX_GEN}/vfmax_point_${NUM_OPS}.${BACKEND}")
    endforeach()
    if(VFMAX_POINTS_LIST STREQUAL "")
        set(VFMAX_POINTS_LIST "${NUM_OPS}")
    else()
        string(APPEND VFMAX_POINTS_LIST ", ${NUM_OPS}")
    endif()
    string(APPEND VFMAX_EXTERN_DECLARATIONS "extern template void vfmax::fused<${NUM_OPS}>(fk::Stream_<fk::defaultParArch>&, "
                                            "const fk::Tensor<float>&, const fk::Tensor<float>&, const float);\n")
endforeach()
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/templates/vfmax_points.h.in" "${VFMAX_GEN}/vfmax_points.h" @ONLY)

fklb_add_benchmark(vf_max_speedup
    BACKENDS cu hip LIBS fkl
    LAUNCHER_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/vf_max_speedup.h")
foreach(BACKEND cu hip)
    if(TARGET vf_max_speedup_${BACKEND})
        target_sources(vf_max_speedup_${BACKEND} PRIVATE ${VFMAX_SOURCES_${BACKEND}})
        target_include_directories(vf_max_speedup_${BACKEND} PRIVATE "${VFMAX_GEN}")
    endif()
endforeach()
# The OpenCV-CUDA unfused side (opencv_unfused in vf_max_speedup.h): the _cu build only, when OpenCV with CUDA is found (fklb_opencv,
# cmake/fklb_libs.cmake); VFMAX_OPENCV compiles it in. Without OpenCV the _cu build has the fused and unfused sides only.
if(TARGET vf_max_speedup_cu)
    if(TARGET fklb_opencv)
        target_link_libraries(vf_max_speedup_cu PRIVATE fklb_opencv)
        target_compile_definitions(vf_max_speedup_cu PRIVATE VFMAX_OPENCV)
    else()
        message(STATUS "fkl-benchmarks: vf_max_speedup_cu without its OpenCV side (OpenCV with CUDA not found)")
    endif()
endif()
# The host references of the checks round every multiplication and addition (no contraction into an FMA): -ffp-contract=off for the host
# code only, so that the device code (the fused kernel contracts each pair into one FMA) is compiled as everywhere else
if(TARGET vf_max_speedup_cu)
    target_compile_options(vf_max_speedup_cu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
endif()
if(TARGET vf_max_speedup_hip)
    target_compile_options(vf_max_speedup_hip PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-Xarch_host -ffp-contract=off>")
endif()
