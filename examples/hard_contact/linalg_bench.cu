// linalg_bench.cu: the hard-contact kernels' own batched linear algebra (device functions of cusadi2_hard_contact.h,
// one block per instance, shared memory, exactly the active rows) vs the same work padded to capacity and done by
// cuSOLVER / cuBLAS batched routines. Double precision, Go2 sizes (nv 18, nu 12, cap 4 contacts = 12 rows, N 48).
// Driven by linalg_bench.py (inputs, build, agreement check); see LINALG_BENCH.md.
//
//   linalg_bench <data_dir> <n_rep>          verification dump + graph-capture test + timing tables
//   linalg_bench <data_dir> api <K> [all|lo|hi]  K back-to-back library iterations (a + b, incl. pad / glue), no events,
//                                            one final sync: for counting CUDA API calls per iteration under nsys
//
// (a) forward part (forward_kernel stages 3 + 4): Cholesky of M; M^-1 b0 -> v_free = v - dt M^-1 b0;
//     Y = M^-1 Jc^T; G = Jc Y; g = Jc v_free + (phi / dt) e_n, over the nc candidate contacts (3 nc rows).
//     own:     own_forward: chol_factor, chol_solve_cols (1 col), delassus (chol_solve_cols on 3 nc cols, G, g).
//     library: pad_forward (M copy, R = [Jc^T padded with zero columns to 12 | b0] 18 x 13, Jc^T padded 18 x 12);
//              cusolverDnDpotrfBatched (18 x 18); cublasDtrsmBatched L, then L^T (18 x 13 right-hand sides);
//              cublasDgemmStridedBatched [G | Jc M^-1 b0] = Jc^T' R (12 x 13, k 18); glue_forward (v_free, g).
// (b) derivative part (derivative_kernel's lu_factor + lu_solve_cols): A (3 nc x 3 nc, closed contacts) dlam = Bm (48 cols).
//     own:     own_derivative: lu_factor (thread 0), lu_solve_cols (thread per column).
//     library: pad_derivative (A padded to 12 x 12 with identity, Bm padded with zero rows, column-major);
//              cublasDgetrfBatched (12 x 12, pivoting); cublasDgetrsBatched (48 right-hand sides).
// Pointer arrays of the batched APIs point into fixed buffers: built once at setup, never per step.
#define CUSADI2_HARD_CONTACT_NO_DRIVER
#include "cusadi2_hard_contact.h"
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace cusadi2_hard_contact;
using S = double;
constexpr int NV = 18, CAP = 4, R = 12, N = 48, NA = R + 1, NS = 240, BMAX = 4096, THREADS = 128;
constexpr double DT = 0.025, PIVOT_TOL = 1e-12;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS %d at %s:%d\n", (int)e_, __FILE__, __LINE__); exit(1); } } while (0)
#define CS(x) do { cusolverStatus_t e_ = (x); if (e_ != CUSOLVER_STATUS_SUCCESS) { fprintf(stderr, "cuSOLVER %d at %s:%d\n", (int)e_, __FILE__, __LINE__); exit(1); } } while (0)

// ------------------------------------------------------------------------------------------------ own route
// Inputs: M (B x 18 x 18 dense), b0, v (B x 18), Jf (B x 12 x 18, rows 0 .. 3 nc - 1 valid), phi (B x 4), ncf (B).
// Outputs: Y (B x 18 x 12 slots, row-major 18 x 3nc), G (B x 144 slots, 3nc x 3nc), g (B x 12), vfree (B x 18), L if WL.
template <bool WL>
__global__ void own_forward(int B, const S* __restrict__ M, const S* __restrict__ b0, const S* __restrict__ v, const S* __restrict__ Jf,
                            const S* __restrict__ phi, const int* __restrict__ ncf, S* __restrict__ Yo, S* __restrict__ Go,
                            S* __restrict__ go, S* __restrict__ vfo, S* __restrict__ Lo) {
    __shared__ S L[NV * NV], Jc[R * NV], Y[NV * R], G[R * R], g[R], tmp[NV], vfree[NV];
    __shared__ Contact<S> con[CAP];
    __shared__ int bad;
    Model<S> m{}; m.nv = NV; m.dt = DT;
    const int t = threadIdx.x, NT = blockDim.x;
    for (int inst = blockIdx.x; inst < B; inst += gridDim.x) {
        const int nc = ncf[inst], r = 3 * nc;
        for (int e = t; e < NV * NV; e += NT) L[e] = M[(size_t)inst * NV * NV + e];
        for (int e = t; e < r * NV; e += NT) Jc[e] = Jf[(size_t)inst * R * NV + e];
        for (int k = t; k < NV; k += NT) tmp[k] = b0[(size_t)inst * NV + k];
        for (int c = t; c < nc; c += NT) con[c].phi = phi[(size_t)inst * CAP + c];
        __syncthreads();
        chol_factor(L, NV, &bad);
        chol_solve_cols(L, NV, tmp, 1, 1);
        for (int k = t; k < NV; k += NT) vfree[k] = v[(size_t)inst * NV + k] - DT * tmp[k];
        __syncthreads();
        delassus(m, nc, con, L, Jc, vfree, Y, G, g);
        for (int e = t; e < NV * r; e += NT) Yo[(size_t)inst * NV * R + e] = Y[e];
        for (int e = t; e < r * r; e += NT) Go[(size_t)inst * R * R + e] = G[e];
        for (int e = t; e < r; e += NT) go[(size_t)inst * R + e] = g[e];
        for (int e = t; e < NV; e += NT) vfo[(size_t)inst * NV + e] = vfree[e];
        if (WL) for (int e = t; e < NV * NV; e += NT) Lo[(size_t)inst * NV * NV + e] = L[e];
        __syncthreads();
    }
}

// Inputs: A (B x 12 x 12, top-left 3nc x 3nc row-major with ld 12), Bm (B x 12 x 48, rows 0 .. 3nc - 1), ncd (B).
// Output: D (B x 576 slots, 3nc x 48 row-major) = A^-1 Bm.
__global__ void own_derivative(int B, const S* __restrict__ A, const S* __restrict__ Bm, const int* __restrict__ ncd, S* __restrict__ D,
                               int* __restrict__ sing) {
    __shared__ S sA[R * R], sB[R * N];
    __shared__ int piv[R], flag;
    const int t = threadIdx.x, NT = blockDim.x;
    for (int inst = blockIdx.x; inst < B; inst += gridDim.x) {
        const int nc = ncd[inst], r = 3 * nc;
        for (int e = t; e < r * r; e += NT) { const int i = e / r, k = e - i * r; sA[e] = A[(size_t)inst * R * R + i * R + k]; }
        for (int e = t; e < r * N; e += NT) sB[e] = Bm[(size_t)inst * R * N + e];
        __syncthreads();
        const bool ok = nc == 0 || lu_factor(sA, r, piv, (S)PIVOT_TOL, &flag);
        if (ok && nc) lu_solve_cols(sA, piv, r, sB, N, N);
        for (int e = t; e < r * N; e += NT) D[(size_t)inst * R * N + e] = sB[e];
        if (t == 0) sing[inst] = ok ? 0 : 1;
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------ library route glue
// per step: padded, column-major copies (thread per element)
__global__ void pad_forward(int B, const S* __restrict__ M, const S* __restrict__ b0, const S* __restrict__ Jf, const int* __restrict__ ncf,
                            S* __restrict__ lM, S* __restrict__ lR, S* __restrict__ lJ) {
    const int per = NV * NV + NV * NA + NV * R;
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < (size_t)B * per; e += (size_t)gridDim.x * blockDim.x) {
        const int inst = (int)(e / per), k = (int)(e % per), r = 3 * ncf[inst];
        if (k < NV * NV) { lM[(size_t)inst * NV * NV + k] = M[(size_t)inst * NV * NV + k]; continue; }
        if (k < NV * NV + NV * NA) {              // R column-major 18 x 13: column c = Jc row c (c < 3nc), 0, column 12 = b0
            const int kk = k - NV * NV, c = kk / NV, j = kk % NV;
            lR[(size_t)inst * NV * NA + kk] = c < r ? Jf[(size_t)inst * R * NV + c * NV + j] : (c == R ? b0[(size_t)inst * NV + j] : S(0));
            continue;
        }
        const int kk = k - NV * NV - NV * NA, c = kk / NV;      // Jc^T column-major 18 x 12, zero columns past 3nc
        lJ[(size_t)inst * NV * R + kk] = c < r ? Jf[(size_t)inst * R * NV + kk] : S(0);
    }
}
// after trsm + gemm: v_free = v - dt M^-1 b0 (into column 12 of R), g = Jc v - dt (Jc M^-1 b0) + phi / dt (padded rows 0)
__global__ void glue_forward(int B, const S* __restrict__ v, const S* __restrict__ lJ, const S* __restrict__ phi, const int* __restrict__ ncf,
                             S* __restrict__ lR, const S* __restrict__ lC, S* __restrict__ lg) {
    const int per = NV + R;
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < (size_t)B * per; e += (size_t)gridDim.x * blockDim.x) {
        const int inst = (int)(e / per), k = (int)(e % per);
        const S* vi = v + (size_t)inst * NV;
        if (k < NV) { S* col = lR + (size_t)inst * NV * NA + R * NV; col[k] = vi[k] - DT * col[k]; continue; }
        const int i = k - NV, r = 3 * ncf[inst];
        S acc = 0;
        if (i < r) {
            const S* Ji = lJ + (size_t)inst * NV * R + i * NV;
            for (int j = 0; j < NV; ++j) acc += Ji[j] * vi[j];
            acc -= DT * lC[(size_t)inst * R * NA + R * R + i];
            if (i % 3 == 2) acc += phi[(size_t)inst * CAP + i / 3] / DT;
        }
        lg[(size_t)inst * R + i] = acc;
    }
}
__global__ void pad_derivative(int B, const S* __restrict__ A, const S* __restrict__ Bm, const int* __restrict__ ncd, S* __restrict__ lA,
                               S* __restrict__ lB) {
    const int per = R * R + R * N;
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < (size_t)B * per; e += (size_t)gridDim.x * blockDim.x) {
        const int inst = (int)(e / per), k = (int)(e % per), r = 3 * ncd[inst];
        if (k < R * R) {                          // column-major: element (i, c) at c * 12 + i
            const int c = k / R, i = k % R;
            lA[(size_t)inst * R * R + k] = (i < r && c < r) ? A[(size_t)inst * R * R + i * R + c] : (i == c ? S(1) : S(0));
        } else {
            const int kk = k - R * R, j = kk / R, i = kk % R;
            lB[(size_t)inst * R * N + kk] = i < r ? Bm[(size_t)inst * R * N + i * N + j] : S(0);
        }
    }
}

// ------------------------------------------------------------------------------------------------ host
struct Dev {
    S *M, *b0, *v, *Jf, *phi, *A, *Bm; int *ncf, *ncd;                    // inputs (tiled)
    S *oY, *oG, *og, *ovf, *oL, *oD; int* osing;                           // own outputs
    S *lM, *lR, *lJ, *lC, *lg, *lA, *lB; int *piv, *info1, *info2;        // library buffers
    S **pM, **pR, **pA, **pB;                                              // pointer arrays (setup)
};
struct Host { std::vector<S> M, b0, v, Jf, phi, A, Bm; std::vector<int> ncf, ncd; };

template <class T> std::vector<T> readf(const std::string& p, size_t n) {
    std::vector<T> v(n);
    FILE* f = fopen(p.c_str(), "rb");
    if (!f || fread(v.data(), sizeof(T), n, f) != n) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(1); }
    fclose(f);
    return v;
}
template <class T> void writef(const std::string& p, const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    FILE* f = fopen(p.c_str(), "wb"); fwrite(h.data(), sizeof(T), n, f); fclose(f);
}
template <class T> T* dal(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }

// tile the states idx[] to B instances and upload
void upload(const Host& h, const std::vector<int>& idx, int B, Dev& d) {
    auto tile = [&](const auto& src, size_t per, auto* dst) {
        using T = typename std::decay<decltype(src)>::type::value_type;
        std::vector<T> t((size_t)B * per);
        for (int b = 0; b < B; ++b) std::copy(src.begin() + (size_t)idx[b % idx.size()] * per, src.begin() + (size_t)(idx[b % idx.size()] + 1) * per, t.begin() + (size_t)b * per);
        CK(cudaMemcpy(dst, t.data(), t.size() * sizeof(T), cudaMemcpyHostToDevice));
    };
    tile(h.M, NV * NV, d.M); tile(h.b0, NV, d.b0); tile(h.v, NV, d.v); tile(h.Jf, R * NV, d.Jf); tile(h.phi, CAP, d.phi);
    tile(h.A, R * R, d.A); tile(h.Bm, R * N, d.Bm); tile(h.ncf, 1, d.ncf); tile(h.ncd, 1, d.ncd);
}

struct Ctx { Dev d; cublasHandle_t bh; cusolverDnHandle_t sh; cudaStream_t st; };
const S ONE = 1.0, ZERO = 0.0;
int grid_for(size_t n) { return (int)std::min<size_t>((n + 255) / 256, 65535); }

void own_a(Ctx& c, int B, bool wl = false) {
    if (wl) own_forward<true><<<B, THREADS, 0, c.st>>>(B, c.d.M, c.d.b0, c.d.v, c.d.Jf, c.d.phi, c.d.ncf, c.d.oY, c.d.oG, c.d.og, c.d.ovf, c.d.oL);
    else own_forward<false><<<B, THREADS, 0, c.st>>>(B, c.d.M, c.d.b0, c.d.v, c.d.Jf, c.d.phi, c.d.ncf, c.d.oY, c.d.oG, c.d.og, c.d.ovf, c.d.oL);
    CK(cudaGetLastError());
}
void own_b(Ctx& c, int B) { own_derivative<<<B, THREADS, 0, c.st>>>(B, c.d.A, c.d.Bm, c.d.ncd, c.d.oD, c.d.osing); CK(cudaGetLastError()); }
void pad_a(Ctx& c, int B) {
    pad_forward<<<grid_for((size_t)B * (NV * NV + NV * NA + NV * R)), 256, 0, c.st>>>(B, c.d.M, c.d.b0, c.d.Jf, c.d.ncf, c.d.lM, c.d.lR, c.d.lJ);
    CK(cudaGetLastError());
}
void lib_a(Ctx& c, int B) {
    CS(cusolverDnDpotrfBatched(c.sh, CUBLAS_FILL_MODE_LOWER, NV, c.d.pM, NV, c.d.info1, B));
    CB(cublasDtrsmBatched(c.bh, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, NV, NA, &ONE,
                          (const S* const*)c.d.pM, NV, c.d.pR, NV, B));
    CB(cublasDtrsmBatched(c.bh, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, NV, NA, &ONE,
                          (const S* const*)c.d.pM, NV, c.d.pR, NV, B));
    CB(cublasDgemmStridedBatched(c.bh, CUBLAS_OP_T, CUBLAS_OP_N, R, NA, NV, &ONE, c.d.lJ, NV, NV * R, c.d.lR, NV, NV * NA, &ZERO,
                                 c.d.lC, R, R * NA, B));
    glue_forward<<<grid_for((size_t)B * (NV + R)), 256, 0, c.st>>>(B, c.d.v, c.d.lJ, c.d.phi, c.d.ncf, c.d.lR, c.d.lC, c.d.lg);
    CK(cudaGetLastError());
}
void pad_b(Ctx& c, int B) {
    pad_derivative<<<grid_for((size_t)B * (R * R + R * N)), 256, 0, c.st>>>(B, c.d.A, c.d.Bm, c.d.ncd, c.d.lA, c.d.lB);
    CK(cudaGetLastError());
}
int g_hinfo = 0;
void lib_b(Ctx& c, int B) {
    CB(cublasDgetrfBatched(c.bh, R, c.d.pA, R, c.d.piv, c.d.info2, B));
    CB(cublasDgetrsBatched(c.bh, CUBLAS_OP_N, R, N, (const S* const*)c.d.pA, R, c.d.piv, c.d.pB, R, &g_hinfo, B));
    if (g_hinfo) { fprintf(stderr, "getrsBatched info %d\n", g_hinfo); exit(1); }
}

struct Stat { double med, p10, p90; };
// pre(): untimed work before the first event (restores the in-place library inputs); body(): the timed work
Stat time_it(Ctx& c, int n_rep, const std::function<void()>& pre, const std::function<void()>& body) {
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::vector<float> t;
    for (int r = 0; r < n_rep + 20; ++r) {
        if (pre) pre();
        CK(cudaEventRecord(e0, c.st));
        body();
        CK(cudaEventRecord(e1, c.st));
        CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        if (r >= 20) t.push_back(ms * 1000.f);
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    std::sort(t.begin(), t.end());
    auto q = [&](double p) { return (double)t[std::min(t.size() - 1, (size_t)(p * (t.size() - 1) + 0.5))]; };
    return {q(0.5), q(0.1), q(0.9)};
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: linalg_bench <data_dir> <n_rep> | <data_dir> api <K>\n"); return 2; }
    const std::string dir = argv[1];
    Host h;
    h.M = readf<S>(dir + "/M.bin", NS * NV * NV); h.b0 = readf<S>(dir + "/b0.bin", NS * NV); h.v = readf<S>(dir + "/v.bin", NS * NV);
    h.Jf = readf<S>(dir + "/Jf.bin", NS * R * NV); h.phi = readf<S>(dir + "/phi.bin", NS * CAP); h.A = readf<S>(dir + "/A.bin", NS * R * R);
    h.Bm = readf<S>(dir + "/Bm.bin", NS * R * N); h.ncf = readf<int>(dir + "/ncf.bin", NS); h.ncd = readf<int>(dir + "/ncd.bin", NS);

    Ctx c;
    Dev& d = c.d;
    const size_t B = BMAX;
    d.M = dal<S>(B * NV * NV); d.b0 = dal<S>(B * NV); d.v = dal<S>(B * NV); d.Jf = dal<S>(B * R * NV); d.phi = dal<S>(B * CAP);
    d.A = dal<S>(B * R * R); d.Bm = dal<S>(B * R * N); d.ncf = dal<int>(B); d.ncd = dal<int>(B);
    d.oY = dal<S>(B * NV * R); d.oG = dal<S>(B * R * R); d.og = dal<S>(B * R); d.ovf = dal<S>(B * NV); d.oL = dal<S>(B * NV * NV);
    d.oD = dal<S>(B * R * N); d.osing = dal<int>(B);
    d.lM = dal<S>(B * NV * NV); d.lR = dal<S>(B * NV * NA); d.lJ = dal<S>(B * NV * R); d.lC = dal<S>(B * R * NA); d.lg = dal<S>(B * R);
    d.lA = dal<S>(B * R * R); d.lB = dal<S>(B * R * N); d.piv = dal<int>(B * R); d.info1 = dal<int>(B); d.info2 = dal<int>(B);
    {
        std::vector<S*> pM(B), pR(B), pA(B), pB(B);
        for (size_t b = 0; b < B; ++b) { pM[b] = d.lM + b * NV * NV; pR[b] = d.lR + b * NV * NA; pA[b] = d.lA + b * R * R; pB[b] = d.lB + b * R * N; }
        d.pM = dal<S*>(B); d.pR = dal<S*>(B); d.pA = dal<S*>(B); d.pB = dal<S*>(B);
        CK(cudaMemcpy(d.pM, pM.data(), B * sizeof(S*), cudaMemcpyHostToDevice)); CK(cudaMemcpy(d.pR, pR.data(), B * sizeof(S*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.pA, pA.data(), B * sizeof(S*), cudaMemcpyHostToDevice)); CK(cudaMemcpy(d.pB, pB.data(), B * sizeof(S*), cudaMemcpyHostToDevice));
    }
    CK(cudaStreamCreateWithFlags(&c.st, cudaStreamNonBlocking));
    CB(cublasCreate(&c.bh)); CB(cublasSetStream(c.bh, c.st));
    CS(cusolverDnCreate(&c.sh)); CS(cusolverDnSetStream(c.sh, c.st));

    std::vector<int> all(NS);
    for (int i = 0; i < NS; ++i) all[i] = i;

    if (std::string(argv[2]) == "api") {             // API-call counting mode (run under nsys)
        const int K = atoi(argv[3]);
        const std::string sub = argc > 4 ? argv[4] : "all";      // all | lo (nc <= 1) | hi (nc >= 3); forward counts for a and b
        std::vector<int> idx;
        for (int i = 0; i < NS; ++i)
            if (sub == "all" || (sub == "lo" && h.ncf[i] <= 1 && h.ncd[i] <= 1) || (sub == "hi" && h.ncf[i] >= 3 && h.ncd[i] >= 3)) idx.push_back(i);
        upload(h, idx, BMAX, d);
        CK(cudaDeviceSynchronize());
        for (int k = 0; k < K; ++k) { pad_a(c, BMAX); lib_a(c, BMAX); pad_b(c, BMAX); lib_b(c, BMAX); }
        CK(cudaStreamSynchronize(c.st));
        printf("api: %d iterations done\n", K);
        return 0;
    }
    const int n_rep = atoi(argv[2]);

    // ---- verification: all 240 states tiled to 4096 (the first 240 instances are the base states); dumps for linalg_bench.py
    upload(h, all, BMAX, d);
    own_a(c, BMAX, true); own_b(c, BMAX);
    pad_a(c, BMAX); lib_a(c, BMAX); pad_b(c, BMAX); lib_b(c, BMAX);
    CK(cudaStreamSynchronize(c.st));
    {
        std::vector<int> i1(BMAX), i2(BMAX), sg(BMAX);
        CK(cudaMemcpy(i1.data(), d.info1, BMAX * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(i2.data(), d.info2, BMAX * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sg.data(), d.osing, BMAX * sizeof(int), cudaMemcpyDeviceToHost));
        int n1 = 0, n2 = 0, n3 = 0;
        for (int b = 0; b < BMAX; ++b) { n1 += i1[b] != 0; n2 += i2[b] != 0; n3 += sg[b] != 0; }
        printf("verification run (B 4096): potrfBatched info != 0: %d; getrfBatched info != 0: %d; own lu_factor singular: %d\n", n1, n2, n3);
    }
    writef(dir + "/own_Y.bin", d.oY, (size_t)NS * NV * R); writef(dir + "/own_G.bin", d.oG, (size_t)NS * R * R);
    writef(dir + "/own_g.bin", d.og, (size_t)NS * R); writef(dir + "/own_vf.bin", d.ovf, (size_t)NS * NV);
    writef(dir + "/own_L.bin", d.oL, (size_t)NS * NV * NV); writef(dir + "/own_D.bin", d.oD, (size_t)NS * R * N);
    writef(dir + "/lib_R.bin", d.lR, (size_t)NS * NV * NA); writef(dir + "/lib_C.bin", d.lC, (size_t)NS * R * NA);
    writef(dir + "/lib_g.bin", d.lg, (size_t)NS * R); writef(dir + "/lib_L.bin", d.lM, (size_t)NS * NV * NV);
    writef(dir + "/lib_A.bin", d.lA, (size_t)NS * R * R); writef(dir + "/lib_B.bin", d.lB, (size_t)NS * R * N);

    // ---- graph capture of the library route (pad + a + b), global capture mode; compare with the direct results bitwise
    {
        auto grab = [&]() {
            std::vector<S> o((size_t)BMAX * (NV * NV + NV * NA + R * NA + R + R * N));
            size_t off = 0;
            auto cp = [&](const S* p, size_t n) { CK(cudaMemcpy(o.data() + off, p, n * sizeof(S), cudaMemcpyDeviceToHost)); off += n; };
            cp(d.lM, (size_t)BMAX * NV * NV); cp(d.lR, (size_t)BMAX * NV * NA); cp(d.lC, (size_t)BMAX * R * NA); cp(d.lg, (size_t)BMAX * R);
            cp(d.lB, (size_t)BMAX * R * N);
            return o;
        };
        const std::vector<S> direct = grab();
        CK(cudaMemset(d.lM, 0xff, BMAX * NV * NV * sizeof(S))); CK(cudaMemset(d.lR, 0xff, BMAX * NV * NA * sizeof(S)));
        CK(cudaMemset(d.lC, 0xff, BMAX * R * NA * sizeof(S))); CK(cudaMemset(d.lg, 0xff, BMAX * R * sizeof(S)));
        CK(cudaMemset(d.lB, 0xff, BMAX * R * N * sizeof(S)));
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(c.st, cudaStreamCaptureModeGlobal));
        pad_a(c, BMAX); lib_a(c, BMAX); pad_b(c, BMAX); lib_b(c, BMAX);
        CK(cudaStreamEndCapture(c.st, &g));
        size_t nn = 0; CK(cudaGraphGetNodes(g, nullptr, &nn));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphLaunch(ge, c.st)); CK(cudaStreamSynchronize(c.st));
        const std::vector<S> graphed = grab();
        const bool same = memcmp(direct.data(), graphed.data(), direct.size() * sizeof(S)) == 0;
        printf("graph capture (cudaStreamCaptureModeGlobal) of pad + potrf + 2 trsm + gemm + glue + pad + getrf + getrs at B 4096: "
               "captured OK, %zu graph nodes, replay == direct launches bitwise: %s\n", nn, same ? "yes" : "NO");
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    }

    // ---- timing
    printf("\ntiming: microseconds per call over %d repetitions after 20 warm-up (CUDA events on one stream), %d threads per block for own kernels\n", n_rep, THREADS);
    printf("%-10s %-24s %-8s %5s | %9s %9s %9s\n", "part", "route", "states", "B", "median", "p10", "p90");
    std::vector<int> lo_f, hi_f, lo_d, hi_d;
    for (int i = 0; i < NS; ++i) {
        if (h.ncf[i] <= 1) lo_f.push_back(i); if (h.ncf[i] >= 3) hi_f.push_back(i);
        if (h.ncd[i] <= 1) lo_d.push_back(i); if (h.ncd[i] >= 3) hi_d.push_back(i);
    }
    struct Sub { const char* name; const std::vector<int>* a; const std::vector<int>* b; };
    const Sub subs[] = {{"all", &all, &all}, {"nc<=1", &lo_f, &lo_d}, {"nc>=3", &hi_f, &hi_d}};
    const int Bs[] = {21, 672, 4096};
    auto row = [](const char* part, const char* route, const char* sub, int B, Stat s) {
        printf("%-10s %-24s %-8s %5d | %9.2f %9.2f %9.2f\n", part, route, sub, B, s.med, s.p10, s.p90);
        fflush(stdout);
    };
    for (const Sub& s : subs) {
        for (int Bb : Bs) {
            upload(h, *s.a, Bb, d);
            CK(cudaDeviceSynchronize());
            row("a forward", "own", s.name, Bb, time_it(c, n_rep, nullptr, [&] { own_a(c, Bb); }));
            row("a forward", "lib (no pad)", s.name, Bb, time_it(c, n_rep, [&] { pad_a(c, Bb); }, [&] { lib_a(c, Bb); }));
            row("a forward", "lib + pad", s.name, Bb, time_it(c, n_rep, nullptr, [&] { pad_a(c, Bb); lib_a(c, Bb); }));
            row("a forward", "  pad kernel alone", s.name, Bb, time_it(c, n_rep, nullptr, [&] { pad_a(c, Bb); }));
            row("a forward", "  potrfBatched alone", s.name, Bb, time_it(c, n_rep, [&] { pad_a(c, Bb); },
                [&] { CS(cusolverDnDpotrfBatched(c.sh, CUBLAS_FILL_MODE_LOWER, NV, c.d.pM, NV, c.d.info1, Bb)); }));
            auto graphed = [&](const std::function<void()>& f) {       // the same work captured once, replayed
                cudaGraph_t g; cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(c.st, cudaStreamCaptureModeGlobal)); f(); CK(cudaStreamEndCapture(c.st, &g));
                CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
                return ge;
            };
            if (s.a == &all) {
                cudaGraphExec_t ga = graphed([&] { pad_a(c, Bb); lib_a(c, Bb); }), go = graphed([&] { own_a(c, Bb); });
                row("a forward", "own (graph replay)", s.name, Bb, time_it(c, n_rep, nullptr, [&] { CK(cudaGraphLaunch(go, c.st)); }));
                row("a forward", "lib + pad (graph replay)", s.name, Bb, time_it(c, n_rep, nullptr, [&] { CK(cudaGraphLaunch(ga, c.st)); }));
                cudaGraphExecDestroy(ga); cudaGraphExecDestroy(go);
            }
            if (s.a == &all) {                         // per-call split of the library route (inputs restored untimed)
                auto potrf = [&] { CS(cusolverDnDpotrfBatched(c.sh, CUBLAS_FILL_MODE_LOWER, NV, c.d.pM, NV, c.d.info1, Bb)); };
                auto trsm = [&](cublasOperation_t op) {
                    CB(cublasDtrsmBatched(c.bh, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, op, CUBLAS_DIAG_NON_UNIT, NV, NA, &ONE,
                                          (const S* const*)c.d.pM, NV, c.d.pR, NV, Bb)); };
                row("a forward", "  trsmBatched L alone", s.name, Bb, time_it(c, n_rep, [&] { pad_a(c, Bb); potrf(); }, [&] { trsm(CUBLAS_OP_N); }));
                row("a forward", "  trsmBatched L^T alone", s.name, Bb, time_it(c, n_rep, [&] { pad_a(c, Bb); potrf(); trsm(CUBLAS_OP_N); },
                                                                                 [&] { trsm(CUBLAS_OP_T); }));
                row("a forward", "  gemmStridedB. alone", s.name, Bb, time_it(c, n_rep, nullptr, [&] {
                    CB(cublasDgemmStridedBatched(c.bh, CUBLAS_OP_T, CUBLAS_OP_N, R, NA, NV, &ONE, c.d.lJ, NV, NV * R, c.d.lR, NV, NV * NA,
                                                 &ZERO, c.d.lC, R, R * NA, Bb)); }));
            }
            upload(h, *s.b, Bb, d);
            CK(cudaDeviceSynchronize());
            row("b deriv", "own", s.name, Bb, time_it(c, n_rep, nullptr, [&] { own_b(c, Bb); }));
            row("b deriv", "lib (no pad)", s.name, Bb, time_it(c, n_rep, [&] { pad_b(c, Bb); }, [&] { lib_b(c, Bb); }));
            row("b deriv", "lib + pad", s.name, Bb, time_it(c, n_rep, nullptr, [&] { pad_b(c, Bb); lib_b(c, Bb); }));
            row("b deriv", "  pad kernel alone", s.name, Bb, time_it(c, n_rep, nullptr, [&] { pad_b(c, Bb); }));
            if (s.a == &all) {
                cudaGraphExec_t gb = graphed([&] { pad_b(c, Bb); lib_b(c, Bb); }), go = graphed([&] { own_b(c, Bb); });
                row("b deriv", "own (graph replay)", s.name, Bb, time_it(c, n_rep, nullptr, [&] { CK(cudaGraphLaunch(go, c.st)); }));
                row("b deriv", "lib + pad (graph replay)", s.name, Bb, time_it(c, n_rep, nullptr, [&] { CK(cudaGraphLaunch(gb, c.st)); }));
                cudaGraphExecDestroy(gb); cudaGraphExecDestroy(go);
                auto getrf = [&] { CB(cublasDgetrfBatched(c.bh, R, c.d.pA, R, c.d.piv, c.d.info2, Bb)); };
                row("b deriv", "  getrfBatched alone", s.name, Bb, time_it(c, n_rep, [&] { pad_b(c, Bb); }, getrf));
                row("b deriv", "  getrsBatched alone", s.name, Bb, time_it(c, n_rep, [&] { pad_b(c, Bb); getrf(); }, [&] {
                    CB(cublasDgetrsBatched(c.bh, CUBLAS_OP_N, R, N, (const S* const*)c.d.pA, R, c.d.piv, c.d.pB, R, &g_hinfo, Bb)); }));
            }
        }
    }
    cublasDestroy(c.bh); cusolverDnDestroy(c.sh);
    return 0;
}
