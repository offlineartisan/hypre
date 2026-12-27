# Target Sheet: `hypre-space/hypre`

## 1. Integration & Policy Rules
- **Repository:** `hypre-space/hypre` (`upstream`)
- **Base branch:** `master` (per `CONTRIBUTING.md`)
- **Effective license:** Dual-licensed `Apache-2.0 OR MIT` (`COPYRIGHT`, `LICENSE-APACHE`, `LICENSE-MIT`, and `SPDX-License-Identifier: (Apache-2.0 OR MIT)` in `src/seq_mv/csr_matvec.c`).
- **AI policy:** Explicitly allowed with disclosure (`CONTRIBUTING.md` lines 26-30): "1. Use of AI code generation in hypre is allowed but must be disclosed, e.g. by selecting the AI-assisted label on the PR. 2. By submitting a PR, the author acknowledges that they have reviewed and understand the changes they are proposing. 3. PR authors are still responsible for correctness, licensing, and attribution of all changes."
- **Patch size guideline:** `CONTRIBUTING.md` line 10 asks to discuss substantial contributions `> 100` lines first -> keep native C patch strictly `< 100` lines.
- **DCO / CLA:** No copyright assignment required (`COPYRIGHT`). Commit with `git commit -s`.
- **C standard & warning gates (`src/CMakeLists.txt`):** C99 required (`CMAKE_C_STANDARD 99`). Strict warning set tested in CI/options: `-Wall -Wextra -Wshadow -pedantic -Wfloat-conversion -fsingle-precision-constant -Werror -Werror=vla -Wconversion`.
- **Open overlapping PRs (checked via `gh pr list`):** None touch `src/seq_mv/csr_matvec.c` (`#1708` HIP block reduction, `#1707` device SpGEMM, `#1706` solver div-by-zero, `#1699` level-set ILUBJ, `#1670` GPU interp, `#1579` HMIS device, `#1578` SStruct matvec, `#1188` OMP fixes).

## 2. Target Kernel & Shipped Impact Map
- **File:** `src/seq_mv/csr_matvec.c:250-364`
- **Symbol:** `hypre_CSRMatrixMatvecOutOfPlaceHost`
- **Shipped callers:** `hypre_CSRMatrixMatvecOutOfPlace` (`csr_matvec.c:883`) <- `hypre_CSRMatrixMatvec` (`csr_matvec.c:900`) <- ParCSR / Krylov / LOBPCG multi-vector SpMM.
- **Hot path:** `num_vectors >= 5` (`default:` cases for both `num_rownnz < xpar * num_rows` at lines 250-267 and full-row path at lines 346-362).
- **Existing behavior:** Loops `row -> vec -> nnz`, reading `A_data[jj]` and `A_j[jj]` from memory `num_vectors` times per row and recomputing `A_j[jj] * idxstride_x` each time. Cases 2, 3, and 4 already invert the loops with a `tmp[k]` accumulator array.
- **Execution configurations:**
  - Default Release CPU: `cmake -S src -B build_baseline -G Ninja -DCMAKE_BUILD_TYPE=Release -DHYPRE_ENABLE_MPI=OFF` (`-O3 -DNDEBUG -std=gnu99`, no `-march=native`).
  - Also supports `HYPRE_USING_OPENMP`, `HYPRE_SINGLE`, `HYPRE_LONG_DOUBLE`, and `HYPRE_USING_COMPLEX`.
  - Default FP contraction on x86-64 GCC without `-mfma`/`-march=native`: unfused SSE2 (`mulsd`/`addsd`).

## 3. Numerical Contract
- **Regime B** (bit-exact IEEE-754, 0 ULP at `-ffp-contract=off` and default x86-64 `-O3` without FMA):
  - For each output `(row, j)`, `tmp` starts at `0.0` and accumulates `tmp += A_data[jj] * x_data[j * vecstride_x + A_j[jj] * idxstride_x]` in strictly ascending `jj = A_i[m] .. A_i[m + 1] - 1` order, followed by `y_data[j * vecstride_y + m * idxstride_y] += tmp`.
  - Strip-mining `j` into blocks of 4 (plus tails 3/2/1) reuses `A_data[jj]` and `A_j[jj]` across up to 4 vectors without altering the per-vector operation sequence.

## 4. Verification Coverage
- **Host:** AMD Ryzen 9 7900X3D, x86-64 Linux, GCC 16.2.1, CMake 4.5.1, Ninja 1.13.2.
- **Native checks:**
  - Default Release build of `seq_mv/csr_matvec.c.o` linked into standalone C parity + pinned CPU-0 benchmark harness.
  - Strict warning build (`-Wall -Wextra -Wshadow -pedantic -Wfloat-conversion -fsingle-precision-constant -Werror -Werror=vla -Wconversion`).
  - `-ffp-contract=off` 0-ULP parity against unmodified upstream AND against Rattle `libhypre_rattle.so`.
  - ASan + UBSan (`-fsanitize=address,undefined`).
  - OpenMP compile + runtime parity (`-fopenmp -DHYPRE_USING_OPENMP`, `OMP_NUM_THREADS=4`).
  - `HYPRE_SINGLE` and `HYPRE_USING_COMPLEX` compile checks (and `HYPRE_SINGLE` runtime check).
  - `-fstack-usage` frame size comparison.
- **Rattle proof (`rattle_opt/` on branch `rattle-opt`):**
  - `#![targets("x86_64-linux")]`, `#![total]`, `proved = True`, 0 axioms, 0 `unsafe`, reusing `@rattle_dsp_proofs//dsp_core` (`valid_csr`, `u32_at`, `add64`, `mul64`, `SimdLanes64`, `Dot`, `DotAlgebra`).
