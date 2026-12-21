# E21 cross-library pre-processing (NVIDIA): the C++ rows, fkl, fkl_half_pixel, hand_cuda, thrust_per_crop, thrust_batch, thrust_batch_table,
# opencv_percrop and npp. FKL (the submodule), a hand-written kernel, Thrust (header only: the CCCL of the toolkit, already on the include path),
# OpenCV-CUDA (the system build of fklb_libs.cmake, as E4) and NPP (the toolkit's, as E4; E21-OCV-NPP). Built only when the OpenCV-CUDA target
# exists (FKLB_BUILD_OPENCV_CUDA, as e4_preprocessing). The Python rows of E21 (e21_torch.py, e21_jax.py, e21_tvm.py) are not built: they run
# with their own virtual environments.
if(TARGET fklb_opencv AND TARGET fklb_npp)
    fklb_add_benchmark(e21_cross_library
        BACKENDS cu LIBS fkl opencv npp
        SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/e21_cross_library.cu")
else()
    message(STATUS "fkl-benchmarks: e21_cross_library skipped (it needs OpenCV-CUDA, FKLB_BUILD_OPENCV_CUDA, and NPP)")
endif()
# E21-DIAG: the host split of E21's fkl and hand_cuda calls, the launch control and hand_padded (a diagnostic; e21_cross_library.cu unchanged)
fklb_add_benchmark(e21_host_split
    BACKENDS cu LIBS fkl
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/e21_host_split.cu")
# E21's Halide row (E21-TRITON-HALIDE; Oscar 2026-12-06: Halide in C++): Halide's C++ API, its JIT and its CUDA back end, compiled by the host
# compiler (back end cpp: no nvcc, no FKL). Built only when FKLB_HALIDE_DIR names a Halide install whose CMake package is Halide 22.1.0 (the
# halide wheel of venv-xlib-halide holds the full C++ distribution: Halide.h, libHalide.so, lib64/cmake/Halide); otherwise nothing here
# changes. NVTX: the toolkit's header-only nvtx3 (CUDA::nvtx3). The Triton row (e21_triton.py) is not built: it runs with venv-torch.
set(FKLB_HALIDE_DIR "" CACHE PATH "E21's Halide row: the prefix of a Halide 22.1.0 install (its lib64/cmake/Halide); empty: e21_halide_cpp is not built")
if(FKLB_HALIDE_DIR)
    find_package(Halide 22.1.0 EXACT CONFIG REQUIRED PATHS "${FKLB_HALIDE_DIR}/lib64/cmake/Halide" NO_DEFAULT_PATH)   # the package folder: a search from the prefix does not reach it
    fklb_add_benchmark(e21_halide
        BACKENDS cpp
        SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/e21_halide.cpp")
    if(TARGET e21_halide_cpp)
        target_link_libraries(e21_halide_cpp PRIVATE Halide::Halide CUDA::nvtx3)
        target_compile_definitions(e21_halide_cpp PRIVATE E21_HALIDE_DIR="${FKLB_HALIDE_DIR}")
    endif()
endif()
