# Own batched linear algebra vs padded cuBLAS / cuSOLVER (Go2 hard-contact step)

Question: should the hard-contact kernels (`cusadi2/cusadi2_hard_contact.h`) factor exactly the active rows with their
own device functions, or pad every instance to capacity and call batched library routines?
Measured 2026-11-28 on an RTX 4080 (consumer card, FP64 at 1/64 of FP32), CUDA 13 wheels of the cuddp venv, double precision.

    cd ~/code/cuddp && LINALG_BENCH_DIR=<scratch dir> uv run python ../cusecmpc/cusadi2-hard-contact/examples/hard_contact/linalg_bench.py 300

Files: `linalg_bench.py` (inputs, build, agreement check), `linalg_bench.cu` (both routes, timing, graph test, `api` mode for
nsys).

## Inputs

The 240 Go2 states of `tests/test_hard_contact_kernel.py` (margin 0.1, Gauss-Seidel, rho = 0). Candidate pairs, closed pairs,
lam, theta and v_next come from the real forward kernel (`HardStepLib`); M, b0, contact Jacobians, resid_jac / twist /
twist_jac come from the oracle's CasADi functions (`cuddp/tests/oracles/hard_step.py`). A and Bm are built on the host
exactly as `derivative_rows` does. Check: X + Y A^-1 Bm equals the derivative kernel's dv_next rows of [fx fu] to 1.65e-15.
Candidate contacts per state (0..4): 20, 0, 0, 9, 211. Closed contacts: 49, 54, 62, 38, 37.
Batches tile the states by `arange(B) % 240` as `bench.py` does (so B = 21 is 20 standing states plus one in the air).

## Operations

| part | own (one block of 128 threads per instance, shared memory) | library (padded to 4 contacts = 12 rows) |
|---|---|---|
| (a) forward | `chol_factor` 18x18; `chol_solve_cols` on b0 (1 column); v_free; `delassus`: `chol_solve_cols` on 3nc columns, G = Jc Y (3nc x 3nc), g | pad kernel (M copy, R = [Jc^T zero-padded to 12 columns, b0] 18x13, Jc^T 18x12); `cusolverDnDpotrfBatched` 18x18; `cublasDtrsmBatched` L and L^T on 18x13; `cublasDgemmStridedBatched` 12x13x18; glue kernel (v_free, g) |
| (b) derivative | `lu_factor` 3nc x 3nc (thread 0), `lu_solve_cols` with N = 2nv + nu = 48 columns; nothing when nc = 0 | pad kernel (A to 12x12 with identity, Bm zero rows, column-major); `cublasDgetrfBatched` 12x12; `cublasDgetrsBatched` 48 columns |

nc in (a) = candidate contacts (gap < margin), in (b) = closed contacts (mode != open). `potrsBatched` supports one
right-hand side only, so the multi-column solves use `trsmBatched`. Pointer arrays point into fixed buffers and are built
once at setup, so they cost nothing per step. "lib (no pad)" assumes the producer writes the padded column-major layout
directly. "lib + pad" adds the pad kernel that has to run every step because the active set changes. The own kernels write
Y, G, g, v_free (or dlam) to global memory, which the real fused kernel does not do.

## Agreement (240 base states, max |a - b| / max(1, max |b|))

L 5.9e-17; Y 1.1e-15; G 8.2e-16; g 8.2e-16; v_free 1.3e-15; dlam 6.6e-16 (own vs library). Both routes are within 1.1e-15
of NumPy. The library's padded rows of dlam are exactly 0. No potrf / getrf info flags, no own singular flags.

## Timing (microseconds, median [p10, p90] of 300 repetitions after 20 warm-up, CUDA events, one stream)

All 240 states:

| B | (a) own | (a) lib no pad | (a) lib + pad | (b) own | (b) lib no pad | (b) lib + pad |
|---|---|---|---|---|---|---|
| 21 | 61.4 [61.4, 62.3] | 79.9 [79.9, 80.9] | 82.6 [81.9, 82.9] | 56.1 [55.3, 56.3] | 36.9 [36.9, 37.9] | 38.9 [38.7, 39.6] |
| 672 | 129.9 [129.0, 130.1] | 326.9 [326.7, 327.7] | 331.6 [330.8, 337.9] | 109.6 [109.0, 109.6] | 195.7 [193.5, 198.7] | 199.7 [197.3, 202.8] |
| 4096 | 687.1 [685.1, 689.2] | 1501.2 [1495.0, 1509.4] | 1518.6 [1512.5, 1526.8] | 268.4 [264.2, 274.4] | 1019.9 [1018.9, 1022.0] | 1036.0 [1034.2, 1038.3] |

CUDA-graph replay at B = 21: (a) own 55.1, lib + pad 68.3; (b) own 55.6, lib + pad 36.8. At 672 and 4096 graph replay
matches direct launches within 1%.
Library split at 4096: potrf 308, trsm L 410, trsm L^T 383, gemm 395, getrf 61, getrs 960, pad 16-18.

Split by contact count, B = 4096 (B = 672 in brackets):

| states | (a) own | (a) lib + pad | (b) own | (b) lib + pad |
|---|---|---|---|---|
| nc <= 1 | 430 (81) | 1842 (352) | 34.8 (11.3) | 1210 (224) |
| nc >= 3 | 695 (132) | 1482 (304) | 575 (118) | 820 (159) |

The (a) nc <= 1 set contains only the 20 in-air states (nc = 0). The library time depends on the data: its trsm kernels
are slower on the mostly-zero / identity padded inputs (nsys). This was observed, not explained.

## Side questions

- Graph capture: pad + potrf + 2 trsm + gemm + glue + pad + getrf + getrs capture under `cudaStreamCaptureModeGlobal`
  (16 nodes). The replay is bitwise equal to direct launches.
- Allocation / sync: libcublas / libcusolver link cudart statically (`ldd`), so an LD_PRELOAD cudaMalloc counter would not
  see their calls. Instead, nsys (CUPTI) API traces of K = 10 and K = 110 back-to-back iterations of (a) + (b) at B = 4096
  were differenced. Per iteration: 16 kernel launches, 2 cuStreamGetGreenCtx, 15 cuKernelGetName; 0 cudaMalloc / cuMemAlloc,
  0 memcpy, 0 synchronize. All allocations (7 beyond the benchmark's own 30) happen at handle creation. getrsBatched's
  `info` is a host int that reports argument errors only. The per-matrix status (potrf / getrf infoArray) stays on the
  device unless the caller copies it back.

## Context: whole kernels (bench.py, Gauss-Seidel, all states, ms, medians of 200)

| B | forward kernel | derivative kernel |
|---|---|---|
| 21 | 0.777 | 0.162 |
| 672 | 2.241 | 0.552 |
| 4096 | 8.406 | 2.870 |

## Limits

The library route is timed as stand-alone calls. Using it in the real step would also split each fused kernel around the
calls and move Y / G / X through global memory, and that cost was not measured. The stripped own kernels use less shared
memory than the real ones (higher occupancy). The derivative kernel's other linear algebra was not part of (b): the
Cholesky, M^-1 on 48 + 3nc columns, and the products Jc Y, Jc X, Y dlam. One consumer GPU only: data-centre FP64 hardware
may change the library numbers. gemm uses the strided-batched variant (no pointer array) instead of `gemmBatched`.
