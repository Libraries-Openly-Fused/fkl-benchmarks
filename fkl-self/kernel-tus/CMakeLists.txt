# Part E (the compile cost of the programs' FKL calls): ten translation units, each with ONE call of the programs E19 (e19_crop_sweep_cu), E20
# (e20_reductions_cu) and E16 (e16_attention_cu), with the programs' code and flags (fklb_setup_cuda_target). The E19 and E20 units compile one
# kernel each. The E16 units use the short fk::FlashAttentionMmaDPP, which chooses its tiles at run time, so each compiles the kernels of all the
# tiles of its head size: mma_raw and mma_epilogue_fused 3 at D = 64 and 2 at D = 128, mma_fp8kv_fused 1 and 2. Each unit is an OBJECT library (no main,
# nothing links or runs), kernel_tu_<file name>, outside `all`; the target kernel_tus builds the ten. Part E's record
# (results/rtx4090/part-e-kernels/) times their compiles as E3 does, and checks that every kernel's SASS is the program's.
set(FKLB_KERNEL_TUS
    e19_fkl_batch_n10 e19_fkl_batch_n150
    e20_fkl_n10 e20_fkl_n150
    e16_mma_raw_d64 e16_mma_raw_d128
    e16_mma_epilogue_fused_d64 e16_mma_epilogue_fused_d128
    e16_mma_fp8kv_fused_d64 e16_mma_fp8kv_fused_d128)
if(FKLB_HAVE_cu)
    add_custom_target(kernel_tus)
    foreach(TU IN LISTS FKLB_KERNEL_TUS)
        add_library(kernel_tu_${TU} OBJECT EXCLUDE_FROM_ALL "${CMAKE_CURRENT_SOURCE_DIR}/${TU}.cu")
        target_link_libraries(kernel_tu_${TU} PRIVATE fklb_common fklb_fkl)
        fklb_setup_cuda_target(kernel_tu_${TU})
        add_dependencies(kernel_tus kernel_tu_${TU})
    endforeach()
endif()
