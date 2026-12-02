# The fkl_batch kernel of e19_crop_sweep_hip: B (the 304492a re-time) / the 9139ee0 window / this window

`launchDPP_Kernel<MorphologyDPP, BatchRead<N>>` at every N, from the gfx1200 code objects (`../../e19-crop-sweep-retime-304492a/step0/e19_resources.py`;
B's rows from that record's `resources/e19-fkl-batch-resources.csv`). Listing sha256: the first 12 hex digits of devcode_compare's digest.

| N | binary | instructions | vgprs | vgprs_allocated | sgprs | lds_bytes | scratch_bytes | kernarg_bytes | vgpr_spills | sgpr_spills | listing sha256 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 376 | 0 | 0 | 0a923795e17f |
| 1 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 376 | 0 | 0 | 3cab7f6ff0fa |
| 1 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 376 | 0 | 0 | c4afaad4a439 |
| 10 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 592 | 0 | 0 | 000e5d657d5a |
| 10 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 592 | 0 | 0 | 13b572bcc671 |
| 10 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 592 | 0 | 0 | 6c136fc5aa5c |
| 20 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 832 | 0 | 0 | b5b4160a9677 |
| 20 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 832 | 0 | 0 | a43680a02070 |
| 20 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 832 | 0 | 0 | 76de45c1b303 |
| 30 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 1072 | 0 | 0 | 445c7222394b |
| 30 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 1072 | 0 | 0 | acc30568775e |
| 30 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 1072 | 0 | 0 | 0b9da8b07556 |
| 40 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 1312 | 0 | 0 | c18ca96b8f20 |
| 40 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 1312 | 0 | 0 | f3bd9679ca1d |
| 40 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 1312 | 0 | 0 | 93e32766b6fc |
| 50 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 1552 | 0 | 0 | ec930a0916d8 |
| 50 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 1552 | 0 | 0 | a2f7e10874e8 |
| 50 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 1552 | 0 | 0 | d50cc5f06f1a |
| 60 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 1792 | 0 | 0 | 8d95ec65dcf4 |
| 60 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 1792 | 0 | 0 | 9888f7d6f37f |
| 60 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 1792 | 0 | 0 | 4bbca89ae5c8 |
| 70 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 2032 | 0 | 0 | 5cc6fc6a2a92 |
| 70 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 2032 | 0 | 0 | d231d8f9719b |
| 70 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 2032 | 0 | 0 | c41bfd64ee3c |
| 80 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 2272 | 0 | 0 | 6aba09156004 |
| 80 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 2272 | 0 | 0 | 6f29614c4d17 |
| 80 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 2272 | 0 | 0 | 4253f8be796e |
| 90 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 2512 | 0 | 0 | c608bee4b665 |
| 90 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 2512 | 0 | 0 | 2832cff4c628 |
| 90 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 2512 | 0 | 0 | d988a33e4d2e |
| 100 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 2752 | 0 | 0 | 8a8dc26d3aac |
| 100 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 2752 | 0 | 0 | 93597acc6b11 |
| 100 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 2752 | 0 | 0 | 25eda23cc7f8 |
| 110 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 2992 | 0 | 0 | 4c557ee9d104 |
| 110 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 2992 | 0 | 0 | db9a6e2ab21e |
| 110 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 2992 | 0 | 0 | dc56884a0add |
| 120 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 3232 | 0 | 0 | 845cb4ea85ad |
| 120 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 3232 | 0 | 0 | feb7008b8478 |
| 120 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 3232 | 0 | 0 | 1755e4f1be9a |
| 130 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 3472 | 0 | 0 | 3333dd309288 |
| 130 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 3472 | 0 | 0 | bf8d1967f46f |
| 130 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 3472 | 0 | 0 | 7a5dbff7cfbb |
| 140 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 3712 | 0 | 0 | 6fbdacf633b8 |
| 140 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 3712 | 0 | 0 | b29446cb8fac |
| 140 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 3712 | 0 | 0 | 67a2ec606051 |
| 150 | B (304492a re-time, from its record) | 308 | 10 | 16 | 38 | 1232 | 0 | 3952 | 0 | 0 | a9db72b7859d |
| 150 | 9139ee0 window (61f8978, recomputed) | 357 | 10 | 16 | 38 | 1232 | 0 | 3952 | 0 | 0 | 2c582f3ca0e1 |
| 150 | window (481a133) | 308 | 10 | 16 | 38 | 1232 | 0 | 3952 | 0 | 0 | 805e5bbb7243 |
