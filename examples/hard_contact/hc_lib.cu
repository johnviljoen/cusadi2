// Test harness: the HardStep driver (cusadi2_hard_contact.h) behind an extern "C" API on HOST arrays, for ctypes.
// NOT the product interface (that is a JAX FFI object, later). Built by build.py with nvcc together with the
// cusadi2 plan kernel source (cusadi2.write_kernel_source), -DCUSADI2_SCALAR=double.
//
//   h = hc_create(plan_dir, max_batch, cap, margin, tol, max_iter, n_scan, pivot_tol, threads, force_scan, solver, admm_tol,
//                 admm_max_iter, forward)   solver: 0 Gauss-Seidel, 1 ADMM (HardStepOptions::solver); forward: 0 strict,
//                                           1 relaxed (HardStepOptions::forward; step() then reads the uploaded rho)
//   hc_upload(h, B, q, v, u, hgt, lam_warm, active, rho)     inputs to the handle's device staging buffers (nulls allowed
//                                                            for hgt, lam_warm, active, rho: zeros / all active)
//   hc_run(h, B, what, graph)        what: 1 step, 2 jacobian, 3 step then jacobian; graph: 0 direct launches, 1 replay a
//                                    CUDA graph captured (once per (B, what)) from the same calls; then synchronises
//   hc_download(h, B, q_next, v_next, lam, mode, theta, gap, stats, resid, W, fx, fu, jflags)   (nulls skipped)
//   hc_time(h, B, n, out)            n timed repetitions with CUDA events; out[10] medians in ms of: step plans, forward
//                                    kernel, integrate plan, step total (direct), step graph, jacobian plans,
//                                    derivative kernel, jacobian total (direct), jacobian graph, (unused)
//   hc_info(h, out)                  out[11]: nq, nv, nu, nb, npair, cap, forward smem bytes, derivative smem bytes,
//                                    max plan peak_live_slots * sizeof(S), solver, forward
//   hc_destroy(h)
//   hc_solve(B, nc, tol, max_iter, n_scan, force_scan, G, g, mu, lam0, lam, mode, theta, iters, resid, flags, solver,
//            admm_tol, admm_max_iter, refactors, rho)
//                                    the contact solve alone on B host problems (allocates; test entry, no handle);
//                                    refactors (B ints, may be null): ADMM's Cholesky factorisations per problem;
//                                    solver 2: RelaxedGS with SolveParams::rho = rho (the same for every problem)
#include "cusadi2_hard_contact.h"
#include <algorithm>
#include <cstdio>
#include <map>
#include <vector>

using S = cusadi2::Scalar;
using namespace cusadi2_hard_contact;

#define CK(x) do { cudaError_t e_ = (cudaError_t)(x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return (int)e_; } } while (0)

namespace {
struct Handle {
    HardStep<S>* hs = nullptr;
    cudaStream_t st = nullptr;
    S *q = nullptr, *v = nullptr, *u = nullptr, *hgt = nullptr, *lamw = nullptr, *rho = nullptr;
    int* active = nullptr;
    bool use_h = false, use_lamw = false, use_active = false, use_rho = false;
    std::map<std::pair<int, int>, cudaGraphExec_t> graphs;   // (B, what) -> exec; key also encodes the null pattern
    int launch(int B, int what) {
        int e = 0;
        if (what & 1) e = hs->step(B, q, v, u, use_h ? hgt : nullptr, use_lamw ? lamw : nullptr, use_active ? active : nullptr, st,
                                   use_rho ? rho : nullptr);
        if (!e && (what & 2)) e = hs->jacobian(B, q, v, u, use_rho ? rho : nullptr, use_active ? active : nullptr, st);
        return e;
    }
    int pattern() const { return (use_h ? 1 : 0) | (use_lamw ? 2 : 0) | (use_active ? 4 : 0) | (use_rho ? 8 : 0); }
};
template <class T> int up(T* d, const T* h, size_t n, cudaStream_t st) {
    if (!h) return 0;
    CK(cudaMemcpyAsync(d, h, n * sizeof(T), cudaMemcpyHostToDevice, st));
    return 0;
}
template <class T> int down(T* h, const T* d, size_t n, cudaStream_t st) {
    if (!h) return 0;
    CK(cudaMemcpyAsync(h, d, n * sizeof(T), cudaMemcpyDeviceToHost, st));
    return 0;
}
}  // namespace

extern "C" {

void* hc_create(const char* plan_dir, int max_batch, int cap, double margin, double tol, int max_iter, int n_scan,
                double pivot_tol, int threads, int force_scan, int solver, double admm_tol, int admm_max_iter, int forward) {
    try {
        Handle* h = new Handle();
        HardStepOptions o;
        o.cap = cap; o.margin = margin; o.tol = tol; o.max_iter = max_iter; o.n_scan = n_scan; o.pivot_tol = pivot_tol;
        o.threads = threads; o.force_scan = force_scan; o.solver = solver; o.admm_tol = admm_tol; o.admm_max_iter = admm_max_iter;
        o.forward = forward;
        h->hs = new HardStep<S>(plan_dir, max_batch, o);
        if (cudaStreamCreateWithFlags(&h->st, cudaStreamNonBlocking)) return nullptr;
        const size_t B = max_batch;
        auto al = [](S** p, size_t n) { return cudaMalloc(p, n * sizeof(S)) == cudaSuccess; };
        if (!al(&h->q, B * h->hs->nq()) || !al(&h->v, B * h->hs->nv()) || !al(&h->u, B * h->hs->nu()) || !al(&h->hgt, B)
            || !al(&h->lamw, B * 3 * h->hs->npair()) || !al(&h->rho, B) || cudaMalloc(&h->active, B * sizeof(int)))
            return nullptr;
        return h;
    } catch (const std::exception& ex) {
        fprintf(stderr, "hc_create: %s\n", ex.what());
        return nullptr;
    }
}

int hc_upload(void* hp, int B, const double* q, const double* v, const double* u, const double* hgt, const double* lam_warm,
              const int* active, const double* rho) {
    Handle* h = (Handle*)hp;
    HardStep<S>& s = *h->hs;
    if (B > s.max_batch()) return -1;
    if (up(h->q, q, (size_t)B * s.nq(), h->st) || up(h->v, v, (size_t)B * s.nv(), h->st) || up(h->u, u, (size_t)B * s.nu(), h->st)) return -2;
    h->use_h = hgt != nullptr; h->use_lamw = lam_warm != nullptr; h->use_active = active != nullptr; h->use_rho = rho != nullptr;
    if (up(h->hgt, hgt, B, h->st) || up(h->lamw, lam_warm, (size_t)B * 3 * s.npair(), h->st) || up(h->active, active, B, h->st)
        || up(h->rho, rho, B, h->st)) return -2;
    CK(cudaStreamSynchronize(h->st));
    return 0;
}

int hc_run(void* hp, int B, int what, int graph) {
    Handle* h = (Handle*)hp;
    if (!graph) {
        int e = h->launch(B, what);
        if (e) return e;
        CK(cudaStreamSynchronize(h->st));
        return 0;
    }
    auto key = std::make_pair(B, what | (h->pattern() << 4));
    auto it = h->graphs.find(key);
    if (it == h->graphs.end()) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(h->st, cudaStreamCaptureModeThreadLocal));
        int e = h->launch(B, what);
        cudaError_t e2 = cudaStreamEndCapture(h->st, &g);
        if (e) return e;
        CK(e2);
        cudaGraphExec_t ge;
        CK(cudaGraphInstantiate(&ge, g, 0));
        cudaGraphDestroy(g);
        it = h->graphs.emplace(key, ge).first;
    }
    CK(cudaGraphLaunch(it->second, h->st));
    CK(cudaStreamSynchronize(h->st));
    return 0;
}

int hc_download(void* hp, int B, double* q_next, double* v_next, double* lam, int* mode, double* theta, double* gap, int* stats,
                double* resid, double* W, double* fx, double* fu, int* jflags) {
    Handle* h = (Handle*)hp;
    HardStep<S>& s = *h->hs;
    const size_t b = B;
    if (down(q_next, s.q_next(), b * s.nq(), h->st) || down(v_next, s.v_next(), b * s.nv(), h->st)
        || down(lam, (const S*)s.lam(), b * 3 * s.npair(), h->st) || down(mode, s.mode(), b * s.npair(), h->st)
        || down(theta, s.theta(), b * s.npair(), h->st) || down(gap, s.gap(), b * s.npair(), h->st)
        || down(stats, (const int*)s.stats(), b * 4, h->st) || down(resid, s.resid(), b, h->st) || down(W, s.W(), b * 6 * s.nb(), h->st)
        || down(fx, s.fx(), b * 4 * s.nv() * s.nv(), h->st) || down(fu, s.fu(), b * 2 * s.nv() * s.nu(), h->st)
        || down(jflags, s.jac_flags(), b, h->st)) return -2;
    CK(cudaStreamSynchronize(h->st));
    return 0;
}

int hc_time(void* hp, int B, int n, double* out) {
    Handle* h = (Handle*)hp;
    HardStep<S>& s = *h->hs;
    const S* hg = h->use_h ? h->hgt : nullptr; const S* lw = h->use_lamw ? h->lamw : nullptr;
    const int* ac = h->use_active ? h->active : nullptr; const S* rh = h->use_rho ? h->rho : nullptr;
    const int NE = 8;
    cudaEvent_t ev[NE];
    for (int k = 0; k < NE; ++k) CK(cudaEventCreate(&ev[k]));
    std::vector<std::vector<float>> t(10);
    for (int r = 0; r < n + 2; ++r) {            // 2 warm-up repetitions
        CK(cudaEventRecord(ev[0], h->st));
        if (s.plans_eval_step(B, h->q, h->v, h->u, h->st)) return -3;
        CK(cudaEventRecord(ev[1], h->st));
        CK(s.forward_only(B, h->v, hg, lw, ac, h->st, rh));
        CK(cudaEventRecord(ev[2], h->st));
        if (s.integrate_only(B, h->q, h->st)) return -3;
        CK(cudaEventRecord(ev[3], h->st));
        if (s.plans_eval_jacobian(B, h->q, h->v, h->u, h->st)) return -3;
        CK(cudaEventRecord(ev[4], h->st));
        CK(s.derivative_only(B, rh, ac, h->st));
        CK(cudaEventRecord(ev[5], h->st));
        CK(cudaEventSynchronize(ev[5]));
        float a[5];
        for (int k = 0; k < 5; ++k) CK(cudaEventElapsedTime(&a[k], ev[k], ev[k + 1]));
        if (r >= 2) { t[0].push_back(a[0]); t[1].push_back(a[1]); t[2].push_back(a[2]); t[3].push_back(a[0] + a[1] + a[2]);
                      t[5].push_back(a[3]); t[7].push_back(a[3] + a[4]); t[6].push_back(a[4]); }
    }
    // graph replays (captured once per (B, what) by hc_run)
    for (int what = 1; what <= 2; ++what) {
        if (int e = hc_run(hp, B, what, 1)) return e;
        auto it = h->graphs.find(std::make_pair(B, what | (h->pattern() << 4)));
        for (int r = 0; r < n; ++r) {
            CK(cudaEventRecord(ev[6], h->st));
            CK(cudaGraphLaunch(it->second, h->st));
            CK(cudaEventRecord(ev[7], h->st));
            CK(cudaEventSynchronize(ev[7]));
            float a; CK(cudaEventElapsedTime(&a, ev[6], ev[7]));
            t[what == 1 ? 4 : 8].push_back(a);
        }
    }
    for (int k = 0; k < 10; ++k) {
        if (t[k].empty()) { out[k] = 0; continue; }
        std::sort(t[k].begin(), t[k].end());
        out[k] = t[k][t[k].size() / 2];
    }
    for (int k = 0; k < NE; ++k) cudaEventDestroy(ev[k]);
    return 0;
}

int hc_info(void* hp, long long* out) {
    Handle* h = (Handle*)hp;
    HardStep<S>& s = *h->hs;
    int peak = 0;
    for (int k = 0; k < HardStep<S>::NPLAN; ++k) peak = std::max(peak, s.plan_peak_live(k));
    long long v[11] = {s.nq(), s.nv(), s.nu(), s.nb(), s.npair(), s.cap(), (long long)s.forward_smem(), (long long)s.derivative_smem(),
                       (long long)peak * (long long)sizeof(S), s.solver(), s.forward()};
    for (int k = 0; k < 11; ++k) out[k] = v[k];
    return 0;
}

void hc_destroy(void* hp) {
    Handle* h = (Handle*)hp;
    for (auto& kv : h->graphs) cudaGraphExecDestroy(kv.second);
    delete h->hs;
    cudaFree(h->q); cudaFree(h->v); cudaFree(h->u); cudaFree(h->hgt); cudaFree(h->lamw); cudaFree(h->rho); cudaFree(h->active);
    cudaStreamDestroy(h->st);
    delete h;
}

int hc_solve(int B, int nc, double tol, int max_iter, int n_scan, int force_scan, const double* G, const double* g, const double* mu,
             const double* lam0, double* lam, int* mode, double* theta, int* iters, double* resid, int* flags, int solver,
             double admm_tol, int admm_max_iter, int* refactors, double rho) {
    const int r = 3 * nc;
    S *dG, *dg, *dmu, *dl0 = nullptr, *dl, *dth, *dres; int *dmode, *dit, *dfl, *dref;
    CK(cudaMalloc(&dG, (size_t)B * r * r * sizeof(S))); CK(cudaMalloc(&dg, (size_t)B * r * sizeof(S)));
    CK(cudaMalloc(&dmu, (size_t)B * nc * sizeof(S))); CK(cudaMalloc(&dl, (size_t)B * r * sizeof(S)));
    CK(cudaMalloc(&dth, (size_t)B * nc * sizeof(S))); CK(cudaMalloc(&dres, (size_t)B * sizeof(S)));
    CK(cudaMalloc(&dmode, (size_t)B * nc * sizeof(int))); CK(cudaMalloc(&dit, (size_t)B * sizeof(int))); CK(cudaMalloc(&dfl, (size_t)B * sizeof(int)));
    CK(cudaMalloc(&dref, (size_t)B * sizeof(int)));
    CK(cudaMemcpy(dG, G, (size_t)B * r * r * sizeof(S), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dg, g, (size_t)B * r * sizeof(S), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dmu, mu, (size_t)B * nc * sizeof(S), cudaMemcpyHostToDevice));
    if (lam0) { CK(cudaMalloc(&dl0, (size_t)B * r * sizeof(S))); CK(cudaMemcpy(dl0, lam0, (size_t)B * r * sizeof(S), cudaMemcpyHostToDevice)); }
    SolveParams<S> p{(S)tol, max_iter, n_scan, force_scan};
    p.admm_tol = (S)admm_tol; p.admm_max_iter = admm_max_iter; p.rho = (S)rho;
    if (solver == 2) {
        const size_t sm = solve_shared_bytes<S, RelaxedGS<S>>(nc);
        CK(cudaFuncSetAttribute(solve_kernel<S, RelaxedGS<S>>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
        solve_kernel<S, RelaxedGS<S>><<<B, 32, sm>>>(B, nc, p, dG, dg, dmu, dl0, dl, dmode, dth, dit, dres, dfl, dref);
    } else if (solver == SOLVER_ADMM) {
        const size_t sm = solve_shared_bytes<S, NcpADMM<S>>(nc);
        CK(cudaFuncSetAttribute(solve_kernel<S, NcpADMM<S>>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
        solve_kernel<S, NcpADMM<S>><<<B, 32, sm>>>(B, nc, p, dG, dg, dmu, dl0, dl, dmode, dth, dit, dres, dfl, dref);
    } else {
        const size_t sm = solve_shared_bytes<S>(nc);
        CK(cudaFuncSetAttribute(solve_kernel<S, PerContactGS<S>>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
        solve_kernel<S, PerContactGS<S>><<<B, 32, sm>>>(B, nc, p, dG, dg, dmu, dl0, dl, dmode, dth, dit, dres, dfl, dref);
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(lam, dl, (size_t)B * r * sizeof(S), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(mode, dmode, (size_t)B * nc * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(theta, dth, (size_t)B * nc * sizeof(S), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(iters, dit, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(resid, dres, (size_t)B * sizeof(S), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(flags, dfl, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost));
    if (refactors) CK(cudaMemcpy(refactors, dref, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost));
    for (void* q : {(void*)dG, (void*)dg, (void*)dmu, (void*)dl0, (void*)dl, (void*)dth, (void*)dres, (void*)dmode, (void*)dit, (void*)dfl, (void*)dref})
        if (q) cudaFree(q);
    return 0;
}

}  // extern "C"
