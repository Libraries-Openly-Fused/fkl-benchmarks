# The versions behind this record

Frozen on 29 December 2026. `starts/window/files.sha256` has the SHA-256 of every file that the program loads and that is not in this repository, checked before the first start and after the last one.

| What | Version | Commit |
|---|---|---|
| GPU | AMD Radeon RX 9060, gfx1200, 14 WGPs (28 CUs), 8 GB, VBIOS 115-G264BP20-110, power limit at its default (132 W), performance level `auto` | |
| Driver | amdgpu-dkms 7.2.3.31700000, Linux 7.0.0-48-generic, Ubuntu 26.04.1 | |
| ROCm | 10.1.0 (amdclang++ 24.0.0, HIP runtime 7.16.26385, rocprofiler-sdk 1.4.1) | |
| FKL | `FlashAttentionMmaDPP` for `GPU_AMD`, pull request #456 | f6c69286c7cb9f82fe7251af457c560cd9382fda |
| fkl-benchmarks | `attention-rocm/`, pull request #146 | 34e8a683167c5f42966b8ce03b44a8e979f8638f |
| Composable Kernel, printed rows (own choice and fastest tile) and `flash_attn` | repository of 22 December 2026 | f8d3f0dae030d2eb8ca0b61df5ec4e1f46beed90 |
| flash-attention 2 | repository of 22 December 2026; it brings CK 6ea412f8 of 1 December 2026, the row runs the kernels of f8d3f0da | 928cdea0aaa96ea99a366109cc64d4207a69b84d |
| PyTorch | 2.14.1+rocm7.14, with AOTriton 0.13.0 | AOTriton 6e00ef3e335b45dfb49065259533b59c68995bfe |
| Triton (compiles E16's kernel and aiter's) | triton_rocm 3.8.0 | |
| aiter | repository of 19 September 2026 | f0966b0aed0b38198e2e1ca1cff8cca343bbcb7e |
| MIGraphX | 2.19.0, tweak 20250912-17-862-g92f34981c, AMD's package for ROCm 10.2 | 92f34981c |

Not timed in this record:

- **CK of ROCm 10.1** (tag therock-10.1 of ROCm/rocm-libraries, 39d8d60365d2272a5366f76ccb3bfba24b219eaf) **and of ROCm 10.2** (tag therock-10.2, 8faffed0f978198ccf6fcfbd57e8db6afc83f35f).
  For the 68 kernels of these configurations both give the same machine code, byte for byte. CK f8d3f0da is newer than both.
- **The last release of flash-attention 2** (2.8.3.post2) does not know this GPU. Its repository does.
- **aiter's FlyDSL kernel** refuses this GPU: `flydsl_flash_attn_func requires gfx1201`.
- **Three pipelines of CK** (`qr_async`, `qr_async_trload`, `whole_k_prefetch`) do not compile for this GPU at f8d3f0da; `qr`, the one of all timed rows, does. `ck-pipelines/` has the messages for one tile (bf16, D 64).
  CK's own generator never writes the first two for it: "TODO: update if >=gfx11 archs get qr_async and qr_async_trload support" (`codegen/ops/fmha_fwd.py`).
- **CK's pipelines `qr_tdm*`** are for gfx1250.
