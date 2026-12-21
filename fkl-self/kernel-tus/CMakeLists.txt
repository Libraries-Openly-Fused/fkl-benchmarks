# Part E (the compile cost of one kernel): twelve translation units, each with ONE kernel of the programs E19 (e19_crop_sweep_cu), E20
# (e20_reductions_cu) and E16 (e16_attention_cu), with the programs' code and flags (fklb_setup_cuda_target). Each is an OBJECT library
# (no main, nothing links or runs), kernel_tu_<file name>, outside `all`; the target kernel_tus builds the twelve. Part E's record
# (results/rtx4090/part-e-kernels/) times their compiles as E3 does, and checks that every kernel's SASS is the program's.
set(FKLB_KERNEL_TUS
    e19_fkl_batch_n10 e19_fkl_batch_n150
    e20_fkl_n10 e20_fkl_n150
    e16_mma_raw_d64_q128_kv64_w4 e16_mma_raw_d64_q64_kv64_w4 e16_mma_raw_d128_q64_kv64_w4
    e16_mma_epilogue_fused_d64_q128_kv64_w4 e16_mma_epilogue_fused_d64_q64_kv64_w4 e16_mma_epilogue_fused_d128_q64_kv64_w4
    e16_mma_fp8kv_fused_d64_q128_kv32_w4 e16_mma_fp8kv_fused_d128_q64_kv32_w4)
if(FKLB_HAVE_cu)
    add_custom_target(kernel_tus)
    foreach(TU IN LISTS FKLB_KERNEL_TUS)
        add_library(kernel_tu_${TU} OBJECT EXCLUDE_FROM_ALL "${CMAKE_CURRENT_SOURCE_DIR}/${TU}.cu")
        target_link_libraries(kernel_tu_${TU} PRIVATE fklb_common fklb_fkl)
        fklb_setup_cuda_target(kernel_tu_${TU})
        add_dependencies(kernel_tus kernel_tu_${TU})
    endforeach()
endif()
