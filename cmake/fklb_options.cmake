# Options of the fkl-benchmarks build. The defaults reproduce the build configuration of the paper (the library CMake
# defaults: C++17, native CPU architecture, -lineinfo, template depth 1000, nvcc default -fmad=true).

set(FKLB_CUDA_ARCH "native" CACHE STRING
    "CUDA architectures, CMAKE_CUDA_ARCHITECTURES syntax (e.g. 89 for the RTX 4090, 120 for the RTX 5050, native)")
set(FKLB_CPU_ARCH "native" CACHE STRING "-march/-mtune of the CPU code (native, haswell... or disabled)")
set(FKLB_TEMPLATE_DEPTH "1000" CACHE STRING "-ftemplate-depth of every compiler (default as in the library builds)")
option(FKLB_FMAD_OFF "Compile the CUDA code with -fmad=false (experiment E6: no FMA contraction)" OFF)
option(FKLB_LINEINFO "Compile the CUDA code with -lineinfo (the library default; it does not change the SASS)" ON)
set(FKLB_REQUIRED_NVCC "13.4" CACHE STRING
    "Required nvcc major.minor. The configure fails with any other toolkit (empty disables the check)")

option(FKLB_ENABLE_CPU  "Build the cpp back-end targets" ON)
option(FKLB_ENABLE_CUDA "Build the cu back-end targets (needs nvcc)" ON)
option(FKLB_ENABLE_HIP  "Build the hip back-end targets (needs amdclang++)" ON)

option(FKLB_BUILD_FKL_SELF    "Build fkl-self/ (FKL against itself)" ON)
option(FKLB_BUILD_OPENCV_CUDA "Build opencv-cuda/ (needs OpenCV with CUDA, -DOPENCV_DIR=<install prefix>)" ON)
option(FKLB_BUILD_NPP         "Build npp/ (FastNPP against NPP)" ON)
option(FKLB_BUILD_RPP         "Build rpp/ (FKL against AMD RPP on the HIP back-end; needs the rpp package of ROCm and an AMD GPU)" OFF)
option(FKLB_BUILD_HANDWRITTEN "Build handwritten-cuda/ (E1: hand-written fused kernels against FKL; CUDA only)" ON)
option(FKLB_BUILD_OPENCV_CPU  "Build opencv-cpu/ (FKL CPU back-end against OpenCV on the CPU; any OpenCV 4.x with core, imgproc, imgcodecs)" OFF)
option(FKLB_BUILD_CROSS_LIBRARY "Build cross-library/ (E21: the C++ rows of the cross-library pre-processing; FKL, a hand-written kernel and Thrust; CUDA only)" ON)
option(FKLB_BUILD_ATTENTION_LIBRARIES "Build attention-libraries/ (E16 with cuDNN and CUTLASS: E16's rows composed from those libraries; CUDA only; needs the four paths below)" OFF)
set(FKLB_CUDNN_ROOT "" CACHE PATH "attention-libraries/: a cuDNN 9 tree with include/cudnn.h and lib/libcudnn.so.9 (e.g. the nvidia/cudnn folder of the pip wheel nvidia-cudnn-cu13)")
set(FKLB_CUDNN_FRONTEND_DIR "" CACHE PATH "attention-libraries/: the cudnn-frontend source tree (header-only; its include/ is used)")
set(FKLB_NVRTC_LIB "" CACHE FILEPATH "attention-libraries/: the libnvrtc.so.13 of the folder that the RUNPATH of the cuDNN of FKLB_CUDNN_ROOT names (cudnn-frontend calls NVRTC)")
set(FKLB_CUTLASS_DIR "" CACHE PATH "attention-libraries/: the CUTLASS source tree (include/ and examples/41_fused_multi_head_attention/ are used)")
option(FKLB_BUILD_ATTENTION_ROCM "Build attention-rocm/ (E16 on AMD GPUs: FKL, Composable Kernel, flash-attention 2, PyTorch, Triton and MIGraphX; HIP only; needs the five paths below)" OFF)
set(FKLB_CK_DIR "" CACHE PATH "attention-rocm/: the source tree of Composable Kernel (include/ and example/ck_tile/01_fmha/ are used)")
set(FKLB_CK_FMHA_LIB "" CACHE FILEPATH "attention-rocm/: the libck_fmha.a that attention-rocm/build_ck.sh makes from that source tree")
set(FKLB_AOTRITON_DIR "" CACHE PATH "attention-rocm/: the source tree of AOTriton at the commit of FKLB_AOTRITON_LIB (only include/ is used)")
set(FKLB_AOTRITON_LIB "" CACHE FILEPATH "attention-rocm/: the libaotriton_v2.so of the PyTorch package, torch/lib/ (next to it is aotriton.images with its kernels)")
set(FKLB_MIGRAPHX_ROOT "" CACHE PATH "attention-rocm/: the folder of MIGraphX with include/migraphx/migraphx.hpp and lib/libmigraphx_c.so")

set(OPENCV_DIR "" CACHE PATH "Install prefix of the system OpenCV build (4.14, with CUDA modules)")
