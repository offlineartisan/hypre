# Flow Ledger: `hypre-space/hypre`

## Policy & Scope
- Branch (proofs): `rattle-opt` (based on `upstream/master`)
- Branch (PR): `perf/csr-matvec-multivec-block4` (commit `002e60e`, signed off with `-s`)
- License: Dual `Apache-2.0 OR MIT` (permissive; `--push-rattle-opt` allowed)
- AI policy: Allowed with disclosure (`CONTRIBUTING.md`: disclose AI assistance, e.g., AI-assisted label)
- Patch size: 1 file changed (`src/seq_mv/csr_matvec.c`), +73 / -20 lines (under the 100-line discussion threshold)
- Contract regime: Regime B (0 ULP per-vector IEEE-754 accumulation order at `-ffp-contract=off` and default x86-64 GCC `-O3` without `-mfma`)

## Step 1: Shipped Baseline & Frozen Oracle
- Configure: `cmake -S src -B build_baseline -G Ninja -DCMAKE_BUILD_TYPE=Release -DHYPRE_ENABLE_MPI=OFF`
- Flags: `-O3 -DNDEBUG -std=gnu99` (GCC 16.2.1, AMD Ryzen 9 7900X3D, x86-64 Linux)
- Oracle: `VERIFY checks=1191 fails=0 hash=0x8634e77d548eaba9`

## Step 2: Rattle Proofs (`rattle_opt/`)
- Crates: `//base:hypre_base`, `//opt:hypre_opt`, `//:hypre_bridge`, `//:libhypre_rattle.so`
- All `#![targets("x86_64-linux")]`, `#![total]`, `proved = True`, **0 axioms**, **0 `unsafe` blocks**
- Reuse of `@rattle_dsp_proofs//dsp_core`: `valid_csr`, `u32_at`, `lane_f64`, `clane_f64`, `zero64`, `fir_mac64`, `add64`, `mul64`, `sub64`, `Canon` (`canon`)
- Duplicate scan: `dup_scan.py --min 2 --extra rattle_opt` -> **0 duplicates** of `dsp_core`
- Tests: `//base:hypre_base_test PASSED in 0.0s`, `//opt:hypre_opt_test PASSED in 0.0s`
- Planted-bug check (Rattle): changed `x[xidx + vx]` -> `x[xidx]` in `spmm_dot4_f64` -> `bazel build //opt:hypre_opt` FAILED with 3 theorem errors; restored and rebuilt cleanly
- Codegen audit: `objdump -d libhypre_rattle.so` shows 2 `ud2` instructions total, only in `_overflow` and `_panic` stubs (0 in hot SpMM loops)
- Direct FFI parity (`-ffp-contract=off`, linking `libhypre_rattle.so` against unmodified upstream `csr_matvec.c.o`): `VERIFY checks=1247 fails=0 hash=0x8634e77d548eaba9`

## Step 3: Native Backport Verification (`src/seq_mv/csr_matvec.c`)
- Strict warnings (`-std=gnu99 -Wall -Wextra -Wshadow -pedantic -Wfloat-conversion -fsingle-precision-constant -Werror -Werror=vla -Wconversion -Wno-unused-parameter -Wno-unused-variable`): PASS
- `-ffp-contract=off` + Rattle FFI parity: `VERIFY checks=1247 fails=0 hash=0x8634e77d548eaba9`
- ASan + UBSan (`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`): `VERIFY checks=1191 fails=0 hash=0x8634e77d548eaba9`
- OpenMP (`-fopenmp -DHYPRE_USING_OPENMP`, `OMP_NUM_THREADS=4`): `VERIFY checks=1191 fails=0 hash=0x8634e77d548eaba9`
- `HYPRE_SINGLE` compile check: PASS
- `HYPRE_USING_COMPLEX` compile check: PASS
- Stack frame (`-fstack-usage`): `hypre_CSRMatrixMatvecOutOfPlaceHost`: 272 bytes -> 272 bytes (+0 bytes)
- Native planted-bug checks (4/4 caught): `xidx_lane3`, `rem_gt1`, `rem_gt2`, `stride_y3`

## Interleaved Pinned CPU-0 Benchmark (30 rounds, `taskset -c 0`, GCC 16.2.1 `-O3 -DNDEBUG -std=gnu99`, Ryzen 9 7900X3D)
| Case | nnz | nv | Layout | base med (ms) | opt med (ms) | Speedup (med) | base min (ms) | opt min (ms) |
|---|---|---|---|---|---|---|---|---|
| full-row | 297557 | 5 | col-major | 11.9034 | 3.3915 | 3.51x | 5.4386 | 0.8639 |
| full-row | 297557 | 6 | col-major | 16.9404 | 4.6762 | 3.62x | 11.2511 | 1.0216 |
| full-row | 297557 | 7 | col-major | 21.0590 | 4.3705 | 4.82x | 11.8109 | 1.1687 |
| full-row | 297557 | 8 | col-major | 23.3737 | 7.9562 | 2.94x | 15.4211 | 1.9156 |
| full-row | 297557 | 12 | col-major | 42.2768 | 11.6576 | 3.63x | 30.4077 | 7.2320 |
| full-row | 297557 | 16 | col-major | 70.9161 | 13.4924 | 5.26x | 41.7897 | 5.2813 |
| full-row | 297557 | 20 | col-major | 168.8092 | 31.0301 | 5.44x | 72.3490 | 11.0261 |
| full-row | 297557 | 32 | col-major | 241.4085 | 57.2463 | 4.22x | 129.1153 | 21.9328 |
| full-row | 297557 | 5 | row-major | 5.1732 | 4.7985 | 1.08x | 1.1174 | 0.7480 |
| full-row | 297557 | 6 | row-major | 7.5466 | 3.6031 | 2.09x | 1.3365 | 0.8347 |
| full-row | 297557 | 7 | row-major | 10.6132 | 12.3216 | 0.86x | 1.8940 | 0.9237 |
| full-row | 297557 | 8 | row-major | 18.9294 | 8.3795 | 2.26x | 1.9012 | 0.9960 |
| full-row | 297557 | 12 | row-major | 16.3840 | 12.1248 | 1.35x | 6.7591 | 3.7269 |
| full-row | 297557 | 16 | row-major | 23.6644 | 10.2793 | 2.30x | 9.5419 | 1.8327 |
| full-row | 297557 | 20 | row-major | 27.9251 | 14.9678 | 1.87x | 12.5122 | 5.9787 |
| full-row | 297557 | 32 | row-major | 54.1675 | 26.7404 | 2.03x | 26.9462 | 11.7331 |
| rownnz | 148200 | 8 | col-major | 18.9344 | 0.6978 | 27.13x | 10.8846 | 0.6559 |
| rownnz | 148200 | 16 | col-major | 46.9141 | 11.5777 | 4.05x | 18.6881 | 1.5044 |
| rownnz | 148200 | 8 | row-major | 4.8741 | 0.5256 | 9.27x | 0.8142 | 0.4867 |
| rownnz | 148200 | 16 | row-major | 13.1059 | 7.4309 | 1.76x | 1.5903 | 0.8965 |

Note: the host had concurrent background CPU load during the interleaved run; both medians and minimums are reported.

## Cleanroom `dsp_core` Proof Candidates
- None required; all primitives (`valid_csr`, `u32_at`, `lane_f64`, `clane_f64`, `zero64`, `fir_mac64`, `add64`, `mul64`, `sub64`, `canon`) were reused directly from `@rattle_dsp_proofs//dsp_core`.
