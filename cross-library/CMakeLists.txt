# E21 cross-library pre-processing (NVIDIA): the C++ rows, fkl, fkl_half_pixel, hand_cuda, thrust_per_crop, thrust_batch and thrust_batch_table. FKL (the
# submodule), a hand-written kernel and Thrust (header only: the CCCL of the toolkit, already on the include path). No OpenCV, no NPP.
# The Python rows of E21 (e21_torch.py, e21_jax.py, e21_tvm.py) are not built: they run with their own virtual environments.
fklb_add_benchmark(e21_cross_library
    BACKENDS cu LIBS fkl
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/e21_cross_library.cu")
# E21-DIAG: the host split of E21's fkl and hand_cuda calls, the launch control and hand_padded (a diagnostic; e21_cross_library.cu unchanged)
fklb_add_benchmark(e21_host_split
    BACKENDS cu LIBS fkl
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/e21_host_split.cu")
