# Variant B at the kernel-parameter limit: without -lineinfo (FKL ad1dbbb) against the earlier limit record (with -lineinfo, FKL 38c4f32)

written by limit_compare.py; param_space_bytes = scripts/e3_table.py:param_space('B', N); kernel names masked as <kernel, length>; times as data only.

| quantity | N = 3,847 new | N = 3,847 earlier | N = 3,848 new | N = 3,848 earlier |
|---|---|---|---|---|
| param_space_bytes | 32752 (0x7ff0) | same formula | 32768 (0x8000) | same formula |
| status | ok | ok | failed (exit 255) | failed (exit 255) |
| cuda_wall_s | 536.609 | 731.188 | 402.195 | 492.390 |
| cuda_peak_rss_mb | 12680 | 12820 | 12684 | 12833 |
| registers | 19 | 255 |  |  |
| spill_stores | 0 | 39900 |  |  |
| spill_loads | 0 | 52552 |  |  |
| stack_bytes | 0 | 112264 |  |  |
| cmem0_bytes | 39536 | 39536 |  |  |
| sass_instructions | 30880 | 75544 |  |  |
| text_bytes | 494080 |  |  |  |
| cubin_bytes | 868768 |  |  |  |

## The error of N = 3,848

- new, complete (2 lines of nvcc's stderr): `ptxas /home/oscar/tfkl-bench/scratch/e3-nolineinfo/limit/tmp/tmpxft_00030673_00000000-6_ad1dbbb_B_3848.ptx, line 22196; error   : Entry function '<kernel, 24596 characters>' uses too much parameter space (0x8000 bytes, 0x7ffc max). | ptxas fatal   : Ptx assembly aborted due to errors`
- earlier, as stored (300 characters, the sweep's first_error cuts at 300): `ptxas /tmp/tmpxft_0017a191_00000000-6_current_B_3848.ptx, line 86217; error   : Entry function '<kernel, 204 characters>`
