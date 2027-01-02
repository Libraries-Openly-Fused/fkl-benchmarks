# Which steps does cuDNN do in one graph with the attention?

`e16_cudnn_fusion.cu` asks cuDNN for two things, each as pointwise steps in ONE graph with the attention: `o * a + b` after it, and the conversion of K and V from FP8 (one scale per token) before it.
This page has the answers of cuDNN 9.29.0 through cudnn-frontend 1.35.1, in the 20 configurations of E16 (D 64 and 128, S 512 to 8192, with and without the causal mask). It has no times.

| GPU | how it was asked | attention alone | with the affine step | with a pointwise step that converts K and V from FP8 |
|---|---|---|---|---|
| RTX 4090, compute capability 8.9 | on the GPU, 2027-01-02 | builds, 20 of 20 | no, 0 of 20 | no, 0 of 20 |
| RTX 5050, compute capability 12.0 | on the GPU, 2027-01-02 | builds, 20 of 20 | no, 0 of 20 | no, 0 of 20 |
| compute capability 9.0 | without a GPU, from a description, 2027-01-02: **an indication, not a proof** | builds, 20 of 20 | no, 0 of 20 | no, 0 of 20 |

"No" holds for cuDNN's own choice of the implementation and for the composite one, and for an output of the attention in fp32 and in bf16 between the two steps.

- **The composite attention with the affine step** is accepted, but no plan builds: the compilation of cuDNN's own kernel fails (`CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED`).
- **All other graphs** are refused before that: by cudnn-frontend when the output between the steps is fp32 and cuDNN chooses the implementation, otherwise because cuDNN has no engine for the graph.

## K and V in FP8: there is another form, which this program does not ask for

The answers above are for a pointwise step in the same graph. In the other form there is no such step: the attention itself takes K and V in FP8, with their scales as two more inputs (`descale_k`, `descale_v`),
and its kernel converts them. The row `cudnn_fp8kv_bi_python` of `pytorch-attention/e16_baselines.py` has this form, and it is the one for the H200: cuDNN's Python engines (cudnn-frontend 1.35.1, cuDNN 9.24)
have a kernel for it on compute capability 9.0, built without a GPU in 20 of 20 configurations, but none on 8.9 (asked without a GPU, 0 of 20) and none on 12.0 (on the RTX 5050 itself, 2026-12-26, and again
without a GPU, 0 of 20).

- The graph has to ask for the numerical note `BATCH_INVARIANT`. Without it, as in the row `cudnn_fp8kv_python`, cuDNN has no kernel for this form on 9.0 either (0 of 20).
- The attention in bf16 was the control, and it was built in 20 of 20 configurations for each of the three.
- For 9.0 this also is an indication until the H200 has run it: the kernel was built and not run.

## If a graph with a step is built

The program runs it and compares its output with the attention alone, whose own output agrees with a calculation on the CPU (largest difference 0.0023 on both GPUs, the rounding of bf16). In every configuration it
also proves that the comparison works: an output without `a`, without `b`, or without the scales of K or of V differs by 0.24 or more, and the limit is 0.02. It takes 16 s on the RTX 4090 and 35 s on the RTX 5050.

## How 9.0 was asked without such a GPU

cuDNN builds graphs for a GPU that is not there, from a description of it in JSON (`docs/utilities/deviceless-ahead-of-time-compilation.md` of cudnn-frontend). The program writes the description of the GPU it
runs on, and takes another one with `E16_CUDNN_DEVICE`.

1. **Does it work without a GPU?** With the unchanged descriptions of the two GPUs, every line of cuDNN's refusals is the same as on the GPUs themselves.
2. **Two controls.** The RTX 4090's description with `deviceVer` 1200 gives every refusal line of the RTX 5050, and the RTX 5050's with 890 every line of the RTX 4090.
3. **9.0.** Three descriptions, all with the answer above: the two GPUs' with `deviceVer` 900, and one written by hand with the public data of an H200. Only the last one has the shared memory of a Hopper GPU
   (232,448 bytes per block instead of 101,376), and with it cuDNN takes other engines for the attention alone (9 and 2 instead of 8 and 1). So the other fields of a description matter too.

What this cannot show: no graph with a step was ever built, on no GPU, so the controls never had to reproduce a "yes". The H200 itself decides.

The description by hand:

```
{"maxGridSize":[2147483647,65535,65535],"maxBlockSize":[1024,1024,64],"regsPerBlock":65536,"multiProcessorCount":132,"smCountOrigin":0,"warpSize":32,"maxSharedMemoryPerBlock":49152,"maxSharedMemoryPerBlockOptin":232448,"oversizedSharedMemoryPerBlock":0,"reservedSharedMemoryPerBlock":1024,"maxRegistersPerSM":65536,"maxCtasPerSM":32,"maxThreadsPerBlock":1024,"maxThreadsPerSM":2048,"pciDeviceId":0,"isTccDriver":0,"supportCoopLaunch":1,"totalGlobalMem":150754820096,"smClockRateKHz":1980000,"memClockRateKHz":3201000,"memoryBusWidth":6144,"l2CacheSize":52428800,"cudaDeviceId":0,"deviceVer":900,"driverVer":13030,"deviceName":"NVIDIA H200"}
```
