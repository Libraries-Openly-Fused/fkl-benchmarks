# E3-LINEINFO comparisons (analyse.py)

The mangled kernel name (fk::launchDPP_Kernel<...> at FKL ad1dbbb, fk::launchTransformDPP_Kernel<...> in the record's programs, FKL 9e20bd4e) is written `<kernel>` in this file, and sections are matched by that masked name; the full names are in sections/*.csv. Kernel names: 6,421 characters, sha256 22efb78efec12492… (1000-L, 1000-N); 24,421 characters, sha256 50eb5cefab96eda3… (4000-L, 4000-N); 6,397 characters, sha256 cee9411f5dce9715… (record-1000); 24,397 characters, sha256 638c56f42a15da36… (record-4000)

## The entries of each fat binary (cuobjdump -elf; listings/fatbin-entries-*.txt)

| build | entry | kind | compressed | identifier | sections | sum of section sizes (B) |
|---|---:|---|---|---|---:|---:|
| 1000-L | 1 | ELF | no | yes | 7 | 810 |
| 1000-L | 2 | PTX | yes | yes | | |
| 1000-L | 3 | ELF | yes | yes | 22 | 13,313,411 |
| 1000-N | 1 | ELF | no | none | 7 | 810 |
| 1000-N | 2 | PTX | yes | none | | |
| 1000-N | 3 | ELF | no | none | 16 | 150,984 |
| 4000-L | 1 | ELF | no | yes | 7 | 810 |
| 4000-L | 2 | PTX | yes | yes | | |
| 4000-L | 3 | ELF | yes | yes | 22 | 197,215,733 |
| 4000-N | 1 | ELF | no | none | 7 | 810 |
| 4000-N | 2 | PTX | yes | none | | |
| 4000-N | 3 | ELF | no | none | 16 | 583,480 |
| record-1000 | 1 | ELF | no | yes | 7 | 810 |
| record-1000 | 2 | PTX | yes | yes | | |
| record-1000 | 3 | ELF | yes | yes | 22 | 13,264,225 |
| record-4000 | 1 | ELF | no | yes | 7 | 810 |
| record-4000 | 2 | PTX | yes | yes | | |
| record-4000 | 3 | ELF | yes | yes | 22 | 197,021,538 |

- 1000-L: cuobjdump -lelf lists 2 ELF and 1 PTX entries; -xelf all leaves 1 .cubin file(s): ad1dbbb_A_1000.sm_89.cubin 13315232 B (kernel)
- 1000-N: cuobjdump -lelf lists 2 ELF and 1 PTX entries; -xelf all leaves 2 .cubin file(s): ad1dbbb_A_1000.1.sm_89.cubin 1504 B (no .text section); ad1dbbb_A_1000.2.sm_89.cubin 152480 B (kernel)
- 4000-L: cuobjdump -lelf lists 2 ELF and 1 PTX entries; -xelf all leaves 1 .cubin file(s): ad1dbbb_A_4000.sm_89.cubin 197217568 B (kernel)
- 4000-N: cuobjdump -lelf lists 2 ELF and 1 PTX entries; -xelf all leaves 2 .cubin file(s): ad1dbbb_A_4000.1.sm_89.cubin 1504 B (no .text section); ad1dbbb_A_4000.2.sm_89.cubin 584864 B (kernel)
- record-1000: cuobjdump -lelf lists 2 ELF and 1 PTX entries; -xelf all leaves 1 .cubin file(s): 9e20bd4e_A_1000.sm_89.cubin 13266080 B (kernel)
- record-4000: cuobjdump -lelf lists 2 ELF and 1 PTX entries; -xelf all leaves 1 .cubin file(s): 9e20bd4e_A_4000.sm_89.cubin 197023392 B (kernel)

## N = 1,000: with -lineinfo (L) against without (N)

- .text sections: L 1, N 1; names equal: True; bytes identical (sha256 of every .text section): yes
- kernel .text: 58,240 B (L) / 58,240 B (N); sha256 edf813ea60bcc708… / edf813ea60bcc708…
- SASS of the kernel, normalised as the sweep does: identical (3,640 / 3,640 instructions); kernel name equal: True
- complete cuobjdump -sass text (all functions, encodings and addresses included), the lines naming the input file removed (3 in L, 0 in N): 7,317 / 7,316 lines; diff L N gives 3 changed line(s): `< ptxasOptions =  --generate-line-info`; `> ptxasOptions =`; `< compressed`
- ptxas and sweep quantities: registers 17 / 17; spill_stores 0 / 0; spill_loads 0 / 0; stack_bytes 0 / 0; cmem0_bytes 4408 / 4408; sass_instructions 3640 / 3640; text_bytes 58240 / 58240
- cubin: 13,315,232 B (L) / 152,480 B (N), difference 13,162,752 B; sections 22 / 16
- L .nv_debug_ptx_txt: 13,033,861 B; first 48 bytes b'\x00\x00\x00\x00\x00\x00\x00\x00.version 9.4\x00.target sm_89\x00.address_size'; 10,500 NUL bytes, the extracted PTX has 10,500 line ends; byte-equal to the extracted PTX: False; byte-equal to the extracted PTX with every line end written as NUL and the .loc/.file lines left empty (13,173,382 B): False, the first 6,481,876 B equal; at byte 6,481,876 the section has b'\t%p<336>;\x00.reg .f32 \t%f<', the transformed PTX b'%p<336>;\x00.reg .f32 %f<18'
- N .nv_debug_ptx_txt: absent
- output file of the sweep: 1,399,248 / 1,493,456 B; .nv_fatbin 85,320 / 179,480 B; PTX extracted 13,511,216 / 13,023,551 B (.loc lines 5,041 / 0; .file lines 11 / 0)

Sections only in L (with -lineinfo):

| section | type | bytes |
|---|---|---:|
| `.nv_debug_ptx_txt` | PROGBITS | 13,033,861 |
| `.debug_line` | PROGBITS | 73,666 |
| `.debug_str` | PROGBITS | 45,584 |
| `.nv_debug_line_sass` | PROGBITS | 8,940 |
| `.rel.debug_line` | REL | 16 |
| `.rel.nv_debug_line_sass` | REL | 16 |
| sum | | 13,162,083 |

Sections only in N: none

Sections in both whose size or type differs:

| section | L bytes | N bytes | L - N |
|---|---:|---:|---:|
| `.shstrtab` | 32,502 | 32,384 | +118 |
| `.strtab` | 39,057 | 38,939 | +118 |
| `.symtab` | 408 | 312 | +96 |
| `.note.nv.tkinfo` | 180 | 168 | +12 |
| sum | 72,147 | 71,803 | +344 |

Sections in both with equal size: 12. The sum of the sizes of all sections is 13,313,411 (L) and 150,984 (N); the rest of each cubin file (ELF header, program and section headers, alignment) is 1,822 / 1,497 B (NOBITS sections take no file space).

## N = 4,000: with -lineinfo (L) against without (N)

- .text sections: L 1, N 1; names equal: True; bytes identical (sha256 of every .text section): yes
- kernel .text: 226,304 B (L) / 226,304 B (N); sha256 e1146445025f73fb… / e1146445025f73fb…
- SASS of the kernel, normalised as the sweep does: identical (14,144 / 14,144 instructions); kernel name equal: True
- complete cuobjdump -sass text (all functions, encodings and addresses included), the lines naming the input file removed (3 in L, 0 in N): 28,325 / 28,324 lines; diff L N gives 3 changed line(s): `< ptxasOptions =  --generate-line-info`; `> ptxasOptions =`; `< compressed`
- ptxas and sweep quantities: registers 17 / 17; spill_stores 0 / 0; spill_loads 0 / 0; stack_bytes 0 / 0; cmem0_bytes 22840 / 22840; sass_instructions 14144 / 14144; text_bytes 226304 / 226304
- cubin: 197,217,568 B (L) / 584,864 B (N), difference 196,632,704 B; sections 22 / 16
- L .nv_debug_ptx_txt: 196,138,990 B; first 48 bytes b'\x00\x00\x00\x00\x00\x00\x00\x00.version 9.4\x00.target sm_89\x00.address_size'; 40,925 NUL bytes, the extracted PTX has 40,925 line ends; byte-equal to the extracted PTX: False; byte-equal to the extracted PTX with every line end written as NUL and the .loc/.file lines left empty (196,628,786 B): False, the first 97,924,876 B equal; at byte 97,924,876 the section has b'\t%p<1336>;\x00.reg .f32 \t%f', the transformed PTX b'%p<1336>;\x00.reg .f32 %f<7'
- N .nv_debug_ptx_txt: absent
- output file of the sweep: 2,260,232 / 2,645,256 B; .nv_fatbin 318,080 / 704,712 B; PTX extracted 197,968,120 / 196,101,255 B (.loc lines 20,041 / 0; .file lines 11 / 0)

Sections only in L (with -lineinfo):

| section | type | bytes |
|---|---|---:|
| `.nv_debug_ptx_txt` | PROGBITS | 196,138,990 |
| `.debug_line` | PROGBITS | 294,863 |
| `.debug_str` | PROGBITS | 162,584 |
| `.nv_debug_line_sass` | PROGBITS | 35,440 |
| `.rel.debug_line` | REL | 16 |
| `.rel.nv_debug_line_sass` | REL | 16 |
| sum | | 196,631,909 |

Sections only in N: none

Sections in both whose size or type differs:

| section | L bytes | N bytes | L - N |
|---|---:|---:|---:|
| `.shstrtab` | 122,502 | 122,384 | +118 |
| `.strtab` | 147,057 | 146,939 | +118 |
| `.symtab` | 408 | 312 | +96 |
| `.note.nv.tkinfo` | 180 | 168 | +12 |
| sum | 270,147 | 269,803 | +344 |

Sections in both with equal size: 12. The sum of the sizes of all sections is 197,215,733 (L) and 583,480 (N); the rest of each cubin file (ELF header, program and section headers, alignment) is 1,836 / 1,385 B (NOBITS sections take no file space).

## L against the record (repeat-pr423-9e20bd4e), as data

| N | quantity | record (e3_table_chains.csv) | L (sweep CSV) | equal |
|---:|---|---:|---:|---|
| 1,000 | cubin_bytes | 13,266,080 | 13,315,232 | no |
| 1,000 | registers | 17 | 17 | yes |
| 1,000 | spill_stores | 0 | 0 | yes |
| 1,000 | spill_loads | 0 | 0 | yes |
| 1,000 | stack_bytes | 0 | 0 | yes |
| 1,000 | cmem0_bytes | 4,408 | 4,408 | yes |
| 1,000 | sass_instructions | 3,640 | 3,640 | yes |
| 1,000 | text_bytes | 58,240 | 58,240 | yes |
| 4,000 | cubin_bytes | 197,023,392 | 197,217,568 | no |
| 4,000 | registers | 17 | 17 | yes |
| 4,000 | spill_stores | 0 | 0 | yes |
| 4,000 | spill_loads | 0 | 0 | yes |
| 4,000 | stack_bytes | 0 | 0 | yes |
| 4,000 | cmem0_bytes | 22,840 | 22,840 | yes |
| 4,000 | sass_instructions | 14,144 | 14,144 | yes |
| 4,000 | text_bytes | 226,304 | 226,304 | yes |

### N = 1,000: L against the record's program file (`9e20bd4e_A_1000`)

- kernel .text bytes identical: yes; normalised SASS identical: yes; cubin 13,266,080 (record) / 13,315,232 (L)

| section | record bytes | L bytes | L - record |
|---|---:|---:|---:|
| `.nv_debug_ptx_txt` | 12985687 | 13033861 | +48,174 |
| `.debug_line` | 73130 | 73666 | +536 |
| `.debug_str` | 45371 | 45584 | +213 |
| `.strtab` | 38914 | 39057 | +143 |
| `.shstrtab` | 32382 | 32502 | +120 |

Sections of equal size: 17; output file 1,399,056 (record) / 1,399,248 (L); PTX 13,461,566 / 13,511,216; .nv_fatbin 85,208 / 85,320

### N = 4,000: L against the record's program file (`9e20bd4e_A_4000`)

- kernel .text bytes identical: yes; normalised SASS identical: yes; cubin 197,023,392 (record) / 197,217,568 (L)

| section | record bytes | L bytes | L - record |
|---|---:|---:|---:|
| `.nv_debug_ptx_txt` | 195946816 | 196138990 | +192,174 |
| `.debug_line` | 293318 | 294863 | +1,545 |
| `.debug_str` | 162371 | 162584 | +213 |
| `.strtab` | 146914 | 147057 | +143 |
| `.shstrtab` | 122382 | 122502 | +120 |

Sections of equal size: 17; output file 2,264,128 (record) / 2,260,232 (L); PTX 197,772,976 / 197,968,120; .nv_fatbin 322,344 / 318,080

