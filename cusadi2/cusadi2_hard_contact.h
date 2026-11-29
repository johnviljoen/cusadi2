// cusadi2_hard_contact.h: the hard-contact (contact-implicit) time step of cusadi2.jax.contact as CUDA kernels
// plus a driver that chains them with the eight cusadi2 plans written by contact.compile_plans.
// Specification: Interface v0 (cuddp DESIGN_NOTES.md) and its NumPy oracle cuddp/tests/oracles/hard_step.py
// (`HardStep.step`, `HardStep.jacobian`); per-contact solve: cuddp/docs/exploration/hard_contact_solvers.md sec. 1.
//
//   kin(q) -> body_pos, body_rot, Jb      mass(q) -> M      resid(q, v, v, u, 0) -> b0          (plans)
//   forward_kernel                        -> v_next, W, per-pair impulses / modes / angles / gaps, stats
//   integrate(q, v_next) -> q_next                                                             (plan)
//   resid_jac(q, v, v_next, u, W), twist(q, v_next), twist_jac(q, v_next), integrate_jac(q, v_next)  (plans)
//   derivative_kernel(rho)                -> fx (2nv x 2nv), fu (2nv x nu), flags
//
// THE MODEL IS RUN-TIME DATA. Nothing here is generated per model: sizes, the scene and the CCS index arrays
// of the plan outputs are device arrays carried by the POD `Model<S>` (passed by value to the kernels); the
// dynamic shared memory per block is sized from the model at setup (`forward_shared_bytes`,
// `derivative_shared_bytes`). One compiled library serves any model.
//
// Kernels: one thread block per instance, grid-stride loop over instances, early `continue` for instances
// whose `active` entry is 0 (`active` may be null = all active; their outputs are left untouched).
// Stages are separate __device__ functions (all threads of the block call them; each syncs before it returns):
//   1. narrowphase      `narrowphase_pair` (dispatch on the pair type) -> `narrow_sphere_plane`; `detect` = gaps of
//                       every pair, the candidate filter (gap < margin) and the deterministic compaction
//   2. contact Jacobian `contact_jacobian`  (rows from the dense scatter of kin's Jb CCS)
//   3. mass matrix      `chol_factor`, `chol_solve_cols` (dense Cholesky of the nv x nv matrix scattered from the
//                       plan's CCS; TREE SPARSITY would go here: an LTDL factor over the parent array, as MuJoCo's
//                       mj_factorM, needs the dof parent list in Model and replaces both functions)
//   4. Delassus         `delassus`: G = Jc M^-1 Jc^T and g = Jc v_free + (phi / dt) e_n over the active contacts only
//   5. contact solve    `Solver::solve` (interface below), implemented by `PerContactGS` (default), `NcpADMM` and
//                       `RelaxedGS` (the RELAXED forward model, v_n lam_n = rho on every normal row; HardStepOptions::forward)
//   6. forward outputs  `forward_outputs`
//   7. derivative       `derivative_rows`, `lu_factor`, `lu_solve_cols`, `derivative_outputs`
//
// Layouts. Every per-instance buffer is (instance, element) with instance-major strides. Plan buffers: CCS nonzero
// order (cusadi2's layout). Per-pair outputs: pair order of the scene (3 impulse components [t1, t2, n] per pair).
// Dense matrices in shared memory and the fx / fu outputs are ROW-MAJOR: fx[i * 2nv + j] = d x_next_i / d x_j,
// fu[i * nu + j] = d x_next_i / d u_j, x = (q tangent, v) as in HardStep.jacobian.
#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace cusadi2_hard_contact {

enum Mode { MODE_OPEN = 0, MODE_STICK = 1, MODE_SLIDE = 2 };
enum Flag {
    FLAG_OVERFLOW = 1,         // more candidate contacts than `cap`: the result is INVALID (NaN v_next / impulses)
    FLAG_NOT_CONVERGED = 2,    // the contact solve hit its iteration cap
    FLAG_SLIDE_FALLBACK = 4,   // a slipping sub-problem needed the fallback scan (bracketing failed); result still valid
    FLAG_M_NOT_SPD = 8,        // non-positive pivot in the mass-matrix Cholesky: INVALID
    FLAG_SINGULAR = 16,        // derivative: the (<= 3 nc)^2 system is singular (pivot test): fx, fu are NaN
    FLAG_INVALID_STEP = 32,    // derivative: the forward step it differentiates was invalid: fx, fu are NaN
    FLAG_SOLVE_FAILED = 64,    // ADMM: non-positive pivot in G + (rho + eta) I: INVALID (NaN impulses / v_next)
    FLAG_RELAXED_AMBIGUOUS = 128,       // relaxed: a final slide had two positive normal roots; the smaller taken (RelaxedGS)
    FLAG_RELAXED_STRICT_FALLBACK = 256, // relaxed forward selected but rho <= 0 for this instance: the STRICT solve ran
    FLAG_RELAXED_SLIDE_CHOICE = 512,    // relaxed: a final slide had several dissipative roots; the nearest taken
    FLAG_RELAXED_NO_DISSIPATIVE = 1024  // relaxed: a final slide had no dissipative root (placeholder angle; RelaxedGS)
};
enum SolverId { SOLVER_GAUSS_SEIDEL = 0, SOLVER_ADMM = 1 };   // HardStepOptions::solver
enum ForwardId { FORWARD_STRICT = 0, FORWARD_RELAXED = 1 };   // HardStepOptions::forward
enum PairType { PAIR_SPHERE_PLANE = 0 };

// one CasADi CCS pattern (index arrays on the device)
struct Ccs { const int* colptr; const int* rowidx; int rows, cols, nnz; };

// The model, by value into every kernel. All pointers are device pointers.
template <class S> struct Model {
    int nq, nv, nu, nb, npair, cap;       // cap: contact-list capacity per instance (<= npair is enough)
    S dt;
    Ccs Jb, M, dR_dq, dR_dv, dtw_dq, dqn_dq, dqn_dv, ST;   // plan output patterns; ST: S^T (nv x nu) with values
    const S* ST_vals;
    // scene: pairs (type, geometry a, geometry b, friction); spheres (collision-body slot, centre in the body frame,
    // radius); planes (unit normal, offset: n . x = offset + h, h the per-instance ground shift)
    const int* pair_type; const int* pair_a; const int* pair_b; const S* pair_mu;
    const int* sphere_slot; const S* sphere_pos; const S* sphere_radius;
    const S* plane_normal; const S* plane_offset;
};

// the contact record every narrowphase writes (rows of T: [t1; t2; n], world axes)
template <class S> struct Contact {
    S phi;        // gap
    S T[9];       // frame rows
    S arm[3];     // contact point - body origin (world)
    S Ro[3];      // the body-fixed part of the arm (moves with the body: d arm = dtheta x Ro)
    S mu;
    int slot;     // collision-body index (row block 6 slot of Jb, W, twist)
    int pair;     // pair index in the scene
};
template <class S> __host__ __device__ constexpr int contact_scalars() { return (int)((sizeof(Contact<S>) + sizeof(S) - 1) / sizeof(S)); }

struct Stats { int n_active, iters, flags, n_closed; };   // n_active: candidate contacts (also when > cap)

// tol .. force_scan: PerContactGS (force_scan: test knob, skip bracketing). admm_*: NcpADMM only (defaults = Pinocchio
// 3.9's ADMMContactSolver, except tol / max_iter / mode_tol, which are ours); PerContactGS never reads them.
template <class S> struct SolveParams {
    S tol; int max_iter; int n_scan; int force_scan;
    S admm_tol = S(1e-10);               // absolute: primal, dual and complementarity residuals (inf-norms)
    int admm_max_iter = 2000;
    S admm_mu_prox = S(1e-6);            // proximal weight eta (Pinocchio mu_prox)
    S admm_tau = S(0.5);                 // the penalty acts as tau rho
    S admm_rho_power = S(0.2);           // initial rho = sqrt(L m) (L / m)^rho_power, m = eta
    S admm_rho_power_factor = S(0.05);   // rho update factor (L / m)^rho_power_factor
    S admm_ratio = S(10);                // update rho when primal / dual (or dual / primal) exceeds this
    int admm_power_iters = 20;           // power iteration for L = largest eigenvalue of G
    S admm_mode_tol = S(1e-7);           // mode classification (NcpADMM::solve)
    S rho = S(0);                        // RelaxedGS only: the instance's relaxation (set per instance by forward_kernel)
};
template <class S> struct SolveResult { int iters; S residual; int flags; int refactors; };   // refactors: ADMM only

template <class S> struct ForwardParams { S margin; SolveParams<S> solve; };
template <class S> struct DerivativeParams { S pivot_tol; };      // singular when |pivot| <= pivot_tol * max |A|

// ---------------------------------------------------------------------------------------------------- small math
template <class S> __device__ __forceinline__ void cross3(const S* a, const S* b, S* c) {
    c[0] = a[1] * b[2] - a[2] * b[1]; c[1] = a[2] * b[0] - a[0] * b[2]; c[2] = a[0] * b[1] - a[1] * b[0];
}
template <class S> __device__ __forceinline__ S dot3(const S* a, const S* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
template <class S> __device__ __forceinline__ S quiet_nan() { return S(NAN); }

// rows [t1; t2; n] of the contact frame (mujoco-warp's orthogonals, the oracle's `frame`)
template <class S> __device__ void contact_frame(const S* n, S* T) {
    S b[3] = {0, 0, 0};
    if (S(-0.5) < n[1] && n[1] < S(0.5)) b[1] = 1; else b[2] = 1;
    const S nb = dot3(n, b);
    S t1[3] = {b[0] - n[0] * nb, b[1] - n[1] * nb, b[2] - n[2] * nb};
    const S nr = sqrt(dot3(t1, t1));
    for (int a = 0; a < 3; ++a) t1[a] /= nr;
    S t2[3]; cross3(n, t1, t2);
    for (int a = 0; a < 3; ++a) { T[a] = t1[a]; T[3 + a] = t2[a]; T[6 + a] = n[a]; }
}

// ---------------------------------------------------------------------------------------------------- 1. narrowphase
// Sphere (geometry a) on plane (geometry b) of pair k: c = p_b + R_b o, phi = n . c - r - (offset + h),
// arm = R_b o - r n, Ro = R_b o. body_pos (nb x 3), body_rot (nb x 9, row-major body -> world) of this instance.
template <class S>
__device__ void narrow_sphere_plane(const Model<S>& m, int k, const S* body_pos, const S* body_rot, S h, Contact<S>& c) {
    const int i = m.pair_a[k], j = m.pair_b[k];
    const int b = m.sphere_slot[i];
    const S* R = body_rot + 9 * b;
    const S* o = m.sphere_pos + 3 * i;
    const S* n = m.plane_normal + 3 * j;
    const S r = m.sphere_radius[i];
    for (int a = 0; a < 3; ++a) c.Ro[a] = R[3 * a] * o[0] + R[3 * a + 1] * o[1] + R[3 * a + 2] * o[2];
    contact_frame(n, c.T);
    for (int a = 0; a < 3; ++a) c.arm[a] = c.Ro[a] - r * n[a];
    const S* p = body_pos + 3 * b;
    S cen[3] = {p[0] + c.Ro[0], p[1] + c.Ro[1], p[2] + c.Ro[2]};
    c.phi = dot3(n, cen) - r - (m.plane_offset[j] + h);
    c.mu = m.pair_mu[k];
    c.slot = b;
    c.pair = k;
}

// One geometry pair -> one contact record. Another pair type is another device function writing the same record.
template <class S>
__device__ __forceinline__ void narrowphase_pair(const Model<S>& m, int k, const S* body_pos, const S* body_rot, S h, Contact<S>& c) {
    switch (m.pair_type[k]) {
        case PAIR_SPHERE_PLANE:
        default: narrow_sphere_plane(m, k, body_pos, body_rot, h, c); break;
    }
}

// Gaps of all pairs (gap_out, npair), candidate filter gap < margin, deterministic compaction into `list`
// (ascending pair order, capacity m.cap), `pmap[k]` = list position of pair k or -1. Returns the number of
// candidates (may exceed cap: the caller flags the overflow; nothing is dropped silently). Then the records
// of the listed pairs (`con`). All threads; syncs.
template <class S>
__device__ int detect(const Model<S>& m, S margin, const S* body_pos, const S* body_rot, S h,
                      S* gap_out, int* list, int* pmap, Contact<S>* con, int* sh_count) {
    const int t = threadIdx.x, NT = blockDim.x;
    for (int k = t; k < m.npair; k += NT) {
        Contact<S> c;
        narrowphase_pair(m, k, body_pos, body_rot, h, c);
        gap_out[k] = c.phi;
    }
    __syncthreads();
    if (t == 0) {        // serial scan over pairs: deterministic order (a block prefix sum for large npair)
        int n = 0;
        for (int k = 0; k < m.npair; ++k) {
            pmap[k] = -1;
            if (gap_out[k] < margin) { if (n < m.cap) { list[n] = k; pmap[k] = n; } ++n; }
        }
        *sh_count = n;
    }
    __syncthreads();
    const int n = *sh_count, nc = n < m.cap ? n : m.cap;
    for (int c = t; c < nc; c += NT) narrowphase_pair(m, list[c], body_pos, body_rot, h, con[c]);
    __syncthreads();
    return n;
}

// ---------------------------------------------------------------------------------------------------- scatter helpers
// dense row-major (rows x ld, columns col0 + j) <- CCS values; caller zeroes first if the pattern is not full
template <class S>
__device__ void scatter_ccs(const Ccs& p, const S* vals, S* dense, int ld, int col0, S scale) {
    for (int j = threadIdx.x; j < p.cols; j += blockDim.x)
        for (int e = p.colptr[j]; e < p.colptr[j + 1]; ++e) dense[p.rowidx[e] * ld + col0 + j] = scale * vals[e];
}
template <class S> __device__ void fill(S* x, int n, S v) { for (int e = threadIdx.x; e < n; e += blockDim.x) x[e] = v; }

// ---------------------------------------------------------------------------------------------------- 2. contact Jacobian
// Jc (3 nc x nv, row-major): rows 3c + a = T_a (Jlin_b - [arm]x Jang_b), Jb dense (6 nb x nv). All threads; syncs.
template <class S>
__device__ void contact_jacobian(const Model<S>& m, int nc, const Contact<S>* con, const S* Jb, S* Jc) {
    const int nv = m.nv;
    for (int e = threadIdx.x; e < 3 * nc * nv; e += blockDim.x) {
        const int r = e / nv, j = e - r * nv, c = r / 3, a = r - 3 * c;
        const Contact<S>& k = con[c];
        const S* Jl = Jb + (6 * k.slot) * nv + j;
        const S lin[3] = {Jl[0], Jl[nv], Jl[2 * nv]}, ang[3] = {Jl[3 * nv], Jl[4 * nv], Jl[5 * nv]};
        S ax[3]; cross3(k.arm, ang, ax);
        Jc[e] = k.T[3 * a] * (lin[0] - ax[0]) + k.T[3 * a + 1] * (lin[1] - ax[1]) + k.T[3 * a + 2] * (lin[2] - ax[2]);
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------------- 3. mass matrix
// In-place lower Cholesky of the dense row-major n x n matrix L (upper triangle untouched / ignored).
// Returns false (in all threads) on a non-positive pivot. All threads; syncs.
template <class S>
__device__ bool chol_factor(S* L, int n, int* sh_bad) {
    const int t = threadIdx.x, NT = blockDim.x;
    if (t == 0) *sh_bad = 0;
    for (int j = 0; j < n; ++j) {
        __syncthreads();
        if (t == 0) { const S d = L[j * n + j]; if (!(d > S(0))) *sh_bad = 1; L[j * n + j] = sqrt(d); }
        __syncthreads();
        const S d = L[j * n + j];
        for (int i = j + 1 + t; i < n; i += NT) L[i * n + j] /= d;
        __syncthreads();
        for (int i = j + 1 + t; i < n; i += NT) {
            const S lij = L[i * n + j];
            for (int k = j + 1; k <= i; ++k) L[i * n + k] -= lij * L[k * n + j];
        }
    }
    __syncthreads();
    return *sh_bad == 0;
}

// X (n x ncol, row-major, leading dimension ldx) <- (L L^T)^-1 X; thread per column. All threads; syncs.
template <class S>
__device__ void chol_solve_cols(const S* L, int n, S* X, int ncol, int ldx) {
    for (int c = threadIdx.x; c < ncol; c += blockDim.x) {
        for (int i = 0; i < n; ++i) {
            S x = X[i * ldx + c];
            for (int k = 0; k < i; ++k) x -= L[i * n + k] * X[k * ldx + c];
            X[i * ldx + c] = x / L[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            S x = X[i * ldx + c];
            for (int k = i + 1; k < n; ++k) x -= L[k * n + i] * X[k * ldx + c];
            X[i * ldx + c] = x / L[i * n + i];
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------------- 4. Delassus
// Over exactly the nc active contacts (r = 3 nc rows, no padding): Y = M^-1 Jc^T (nv x r), G = Jc Y (r x r),
// g = Jc v_free + (phi / dt) e_n. All threads; syncs.
template <class S>
__device__ void delassus(const Model<S>& m, int nc, const Contact<S>* con, const S* L, const S* Jc, const S* vfree,
                         S* Y, S* G, S* g) {
    const int nv = m.nv, r = 3 * nc;
    for (int e = threadIdx.x; e < nv * r; e += blockDim.x) { const int j = e / r, i = e - j * r; Y[e] = Jc[i * nv + j]; }
    __syncthreads();
    chol_solve_cols(L, nv, Y, r, r);
    for (int e = threadIdx.x; e < r * r; e += blockDim.x) {
        const int i = e / r, k = e - i * r;
        S acc = 0;
        for (int j = 0; j < nv; ++j) acc += Jc[i * nv + j] * Y[j * r + k];
        G[e] = acc;
    }
    for (int i = threadIdx.x; i < r; i += blockDim.x) {
        S acc = 0;
        for (int j = 0; j < nv; ++j) acc += Jc[i * nv + j] * vfree[j];
        if (i % 3 == 2) acc += con[i / 3].phi / m.dt;
        g[i] = acc;
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------------- 5. contact solve
// Solver interface, implemented by PerContactGS and NcpADMM: a struct with
//   static __host__ __device__ int scratch_scalars(int nc);
//   static __device__ void solve(int nc, const S* G, const S* g, const S* mu, S* lam, int* mode, S* theta,
//                                S* scratch, const SolveParams<S>& p, SolveResult<S>* res);
// G (3nc x 3nc row-major), g (3nc), mu (nc): the problem v = G lam + g, components [t1, t2, n] per contact.
// lam (3nc): in = warm start, out = impulses; mode (nc): 0 open, 1 stick, 2 slide; theta (nc): slip angle
// (atan2 of the tangential impulse, in [0, 2 pi); 0 unless sliding); scratch >= scratch_scalars(nc);
// res (shared memory): iterations, final residual, flags (refactors: written by NcpADMM only). Called by all
// threads; returns after a sync with the outputs visible to every thread.

// 3x3 solve with partial pivoting: x = A^-1 b
template <class S> __device__ void solve3(const S* A, const S* b, S* x) {
    S M[3][4];
    for (int i = 0; i < 3; ++i) { for (int j = 0; j < 3; ++j) M[i][j] = A[3 * i + j]; M[i][3] = b[i]; }
    for (int k = 0; k < 3; ++k) {
        int p = k; S best = fabs(M[k][k]);
        for (int i = k + 1; i < 3; ++i) if (fabs(M[i][k]) > best) { best = fabs(M[i][k]); p = i; }
        if (p != k) for (int j = 0; j < 4; ++j) { S tmp = M[k][j]; M[k][j] = M[p][j]; M[p][j] = tmp; }
        for (int i = k + 1; i < 3; ++i) { const S f = M[i][k] / M[k][k]; for (int j = k; j < 4; ++j) M[i][j] -= f * M[k][j]; }
    }
    for (int i = 2; i >= 0; --i) { S s = M[i][3]; for (int j = i + 1; j < 3; ++j) s -= M[i][j] * x[j]; x[i] = s / M[i][i]; }
}

// The slipping sub-problem of one contact (Le Lidec et al. eq. 23): min 0.5 l^T Gi l + c^T l on the conic
// (cone surface) x (plane v_n = 0), parametrised by the polar angle: r(th) = -c_n / den(th),
// den(th) = G_nn / mu + G_nt1 cos th + G_nt2 sin th, l(th) = r (cos th, sin th, 1 / mu); feasible iff r > 0.
template <class S> struct SlideProblem {
    S Gi[9], c[3], mu;
    __device__ S den(S th) const { S sn, cs; sincos(th, &sn, &cs); return Gi[8] / mu + Gi[6] * cs + Gi[7] * sn; }
    __device__ bool point(S th, S* l) const {
        S sn, cs; sincos(th, &sn, &cs);
        const S d = Gi[8] / mu + Gi[6] * cs + Gi[7] * sn;
        const S r = d != S(0) ? -c[2] / d : S(-1);
        l[0] = r * cs; l[1] = r * sn; l[2] = r / mu;
        return r > S(0);
    }
    __device__ S cost(S th) const {
        S l[3];
        if (!point(th, l)) return S(INFINITY);
        S v = 0;
        for (int a = 0; a < 3; ++a) v += l[a] * (S(0.5) * (Gi[3 * a] * l[0] + Gi[3 * a + 1] * l[1] + Gi[3 * a + 2] * l[2]) + c[a]);
        return v;
    }
    // d cost / d th = (Gi l + c) . dl / dth (the post-contact velocity along the conic's tangent); NaN if infeasible
    __device__ S dcost(S th) const {
        S sn, cs; sincos(th, &sn, &cs);
        const S d = Gi[8] / mu + Gi[6] * cs + Gi[7] * sn;
        const S r = d != S(0) ? -c[2] / d : S(-1);
        if (!(r > S(0))) return quiet_nan<S>();
        const S dr = c[2] * (-Gi[6] * sn + Gi[7] * cs) / (d * d);
        const S l[3] = {r * cs, r * sn, r / mu};
        const S dl[3] = {dr * cs - r * sn, dr * sn + r * cs, dr / mu};
        S out = 0;
        for (int a = 0; a < 3; ++a) out += (Gi[3 * a] * l[0] + Gi[3 * a + 1] * l[1] + Gi[3 * a + 2] * l[2] + c[a]) * dl[a];
        return out;
    }
    // den > 0 on the whole closed arc [a, b] (a < b): den = A + Rb cos(th - phi) has its minimum at phi + pi
    __device__ bool arc_feasible(S a, S b) const {
        const S A = Gi[8] / mu, Rb = hypot(Gi[6], Gi[7]);
        if (A - Rb > S(0)) return true;                       // feasible everywhere (the conic is an ellipse)
        if (!(den(a) > S(0)) || !(den(b) > S(0))) return false;
        const S two_pi = S(6.283185307179586476925286766559);
        if (b - a >= two_pi) return false;
        const S thm = atan2(Gi[7], Gi[6]) + S(3.1415926535897932384626433832795);
        const S kk = ceil((a - thm) / two_pi);
        return !(thm + kk * two_pi <= b);
    }
    // bisection on a sign change of dcost: dcost(lo) < 0 < dcost(hi), lo < hi; to machine precision
    __device__ S bisect(S lo, S hi) const {
        for (int it = 0; it < 200; ++it) {
            const S mid = lo + S(0.5) * (hi - lo);
            if (!(mid > lo && mid < hi)) break;
            const S dm = dcost(mid);
            if (dm < S(0)) lo = mid; else if (dm > S(0)) hi = mid; else return mid;
        }
        return lo + S(0.5) * (hi - lo);
    }
    // bracketing from th0 (ContactBench bisectionStep: step 0.01 against the sign of dcost, x1.3 while the sign holds,
    // x0.5 when the trial point / arc leaves the feasible set); false when no sign change is bracketed
    __device__ bool bracket_bisect(S th0, S& th) const {
        S d0 = dcost(th0);
        if (!(d0 == d0)) return false;
        if (d0 == S(0)) { th = th0; return true; }
        const S dir = d0 < S(0) ? S(1) : S(-1);
        S step = S(0.01), travelled = 0, cur = th0;
        for (int it = 0; it < 400; ++it) {
            const S nxt = cur + dir * step;
            const S a = dir > S(0) ? cur : nxt, b = dir > S(0) ? nxt : cur;
            if (!arc_feasible(a, b)) { step *= S(0.5); if (step < S(1e-14)) return false; continue; }
            const S d1 = dcost(nxt);
            if (dir > S(0) ? d1 >= S(0) : d1 <= S(0)) {
                if (d1 == S(0)) { th = nxt; return true; }
                th = dir > S(0) ? bisect(cur, nxt) : bisect(nxt, cur);
                return true;
            }
            cur = nxt; travelled += step; step *= S(1.3);
            if (travelled > S(6.283185307179586476925286766559)) return false;
        }
        return false;
    }
    // fallback (Tsounis et al. Alg. 9): scan n_scan angles for the least cost, then refine in the neighbouring cells
    // (bisection on dcost if it changes sign there, else golden section on the cost)
    __device__ S scan(int n_scan) const {
        const S two_pi = S(6.283185307179586476925286766559), hstep = two_pi / (S)n_scan;
        int best = -1; S fb = S(INFINITY);
        for (int i = 0; i < n_scan; ++i) { const S f = cost(hstep * (S)i); if (f < fb) { fb = f; best = i; } }
        if (best < 0) return S(0);
        const S thb = hstep * (S)best, a = thb - hstep, b = thb + hstep;
        const S da = dcost(a), db = dcost(b);
        if (da < S(0) && S(0) < db) return bisect(a, b);
        S lo = a, hi = b;
        const S gr = S(0.6180339887498948482045868343656);
        S x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo), f1 = cost(x1), f2 = cost(x2);
        for (int it = 0; it < 120; ++it) {
            if (f1 < f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - gr * (hi - lo); f1 = cost(x1); }
            else { lo = x1; x1 = x2; f1 = f2; x2 = lo + gr * (hi - lo); f2 = cost(x2); }
        }
        const S x = S(0.5) * (lo + hi);
        return cost(x) <= fb ? x : thb;
    }
};

// One contact with the others' impulses folded into c (the oracle's contact_update); returns the mode
template <class S>
__device__ int contact_update(const S* Gi, const S* c, S mu, int n_scan, int force_scan, S* l, S& theta, int& flags) {
    theta = 0;
    if (c[2] > S(0)) { l[0] = l[1] = l[2] = 0; return MODE_OPEN; }
    S lv0[3], mc[3] = {-c[0], -c[1], -c[2]};
    solve3(Gi, mc, lv0);
    if (mu * lv0[2] >= hypot(lv0[0], lv0[1])) { l[0] = lv0[0]; l[1] = lv0[1]; l[2] = lv0[2]; return MODE_STICK; }
    if (mu == S(0)) { l[0] = l[1] = 0; l[2] = -c[2] / Gi[8]; return MODE_SLIDE; }
    SlideProblem<S> sp;
    for (int a = 0; a < 9; ++a) sp.Gi[a] = Gi[a];
    sp.c[0] = c[0]; sp.c[1] = c[1]; sp.c[2] = c[2]; sp.mu = mu;
    if (c[2] == S(0)) { l[0] = l[1] = l[2] = 0; return MODE_SLIDE; }   // plane through the apex: l = 0
    S th0 = atan2(lv0[1], lv0[0]);
    if (!(sp.den(th0) > S(0))) th0 = atan2(Gi[7], Gi[6]);              // start where den is largest
    S th;
    if (force_scan || !sp.bracket_bisect(th0, th)) { th = sp.scan(n_scan); flags |= FLAG_SLIDE_FALLBACK; }
    sp.point(th, l);
    const S two_pi = S(6.283185307179586476925286766559);
    th = fmod(th, two_pi);
    if (th < S(0)) th += two_pi;
    if (th >= two_pi) th -= two_pi;
    theta = th;
    return MODE_SLIDE;
}

// Per-contact Gauss-Seidel (Hwangbo et al. 2018 as described by Le Lidec et al., relaxation factor 1), stopping
// test of the oracle: max |lam - lam_prev| <= tol max(1, max |lam|); residual = that relative change.
// Serial over contacts by construction; run by thread 0.
template <class S> struct PerContactGS {
    static __host__ __device__ int scratch_scalars(int nc) { return 3 * nc; }
    static __device__ void solve(int nc, const S* G, const S* g, const S* mu, S* lam, int* mode, S* theta, S* scratch,
                                 const SolveParams<S>& p, SolveResult<S>* res) {
        if (threadIdx.x == 0) {
            const int r = 3 * nc;
            int flags = 0, it = 0;
            S resid = 0;
            bool conv = nc == 0;
            for (int i = 0; i < nc; ++i) { mode[i] = MODE_OPEN; theta[i] = 0; }
            for (it = 1; !conv && it <= p.max_iter; ++it) {
                for (int e = 0; e < r; ++e) scratch[e] = lam[e];
                for (int i = 0; i < nc; ++i) {
                    S Gi[9], c[3], l[3], th;
                    for (int a = 0; a < 3; ++a) {
                        const S* row = G + (3 * i + a) * r;
                        S acc = 0, own = 0;
                        for (int j = 0; j < r; ++j) acc += row[j] * lam[j];
                        for (int b2 = 0; b2 < 3; ++b2) { Gi[3 * a + b2] = row[3 * i + b2]; own += row[3 * i + b2] * lam[3 * i + b2]; }
                        c[a] = g[3 * i + a] + acc - own;
                    }
                    mode[i] = contact_update(Gi, c, mu[i], p.n_scan, p.force_scan, l, th, flags);
                    theta[i] = th;
                    lam[3 * i] = l[0]; lam[3 * i + 1] = l[1]; lam[3 * i + 2] = l[2];
                }
                S dmax = 0, amax = 0;
                for (int e = 0; e < r; ++e) { dmax = fmax(dmax, fabs(lam[e] - scratch[e])); amax = fmax(amax, fabs(lam[e])); }
                resid = dmax / fmax(S(1), amax);
                if (dmax <= p.tol * fmax(S(1), amax)) { conv = true; break; }
            }
            if (!conv) { flags |= FLAG_NOT_CONVERGED; it = p.max_iter; }
            res->iters = nc ? it : 0; res->residual = resid; res->flags = flags;
        }
        __syncthreads();
    }
};

// Explicitly rounded multiply / add (never fused into an FMA by the compiler or ptxas): the relaxed solve uses them for
// every product and sum, so its bits do not depend on where a function is inlined or which thread evaluates it.
__device__ __forceinline__ double rmul(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ double radd(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ float rmul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float radd(float a, float b) { return __fadd_rn(a, b); }

// ---- RELAXED forward model (HardStepOptions::forward = FORWARD_RELAXED; cuddp tests/oracles/contact_solve.py relaxed_gs).
// Every contact's normal row is v_n lam_n = rho (rho per instance, > 0; v_n includes the drift phi / dt; no open mode:
// a contact with a positive gap gets lam_n = rho / v_n), the tangential rows keep the per-contact Coulomb law given lam_n:
//   stick  v_t = 0: lam_t = -Gtt^-1 (Gtn lam_n + c_t), (S lam_n + c~) lam_n = rho, S = Gnn - Gnt Gtt^-1 Gtn,
//          c~ = c_n - Gnt Gtt^-1 c_t, the positive root; accepted if |lam_t| <= mu lam_n
//   slide  lam = r (cos th, sin th, 1 / mu) with den(th) r^2 + c_n r - mu rho = 0 (den as SlideProblem's), r its positive
//          root; th a root of the TANGENTIAL stationarity f(th) = v_t . d lam_t / d th (SlideProblem's derivative without
//          the v_n d lam_n / d th term: the strict rule at rho = 0, continuous with stick at the cone boundary)
//   root selection: sign changes of f on the grid th_k = 2 pi k / n_scan over feasible cells, bisection to machine
//          precision; among the DISSIPATIVE roots (v_t . lam_t <= 0) the nearest (wrapped) to the stick candidate's angle.
//          Several dissipative roots: FLAG_RELAXED_SLIDE_CHOICE; none: FLAG_RELAXED_NO_DISSIPATIVE and the nearest root of
//          any kind (no root at all: the grid angle of least |f|) -- placeholders, not rules. Both flags and
//          FLAG_RELAXED_AMBIGUOUS are of the final sweep.
// Ill-posed normal case: c_n > 0 and den(th) < 0 has two positive roots (or none): the SMALLER, 2 mu rho / (c_n +
// sqrt(disc)), is taken (continuous through den = 0, -> 0 as rho -> 0); FLAG_RELAXED_AMBIGUOUS.
// The derivative kernel with the same rho is this step's Jacobian with modes and slip angles frozen.
template <class S> struct RelaxedSlideProblem {
    S Gi[9], c[3], mu, rho;
    __device__ S den_cs(S cs, S sn) const { return radd(radd(Gi[8] / mu, rmul(Gi[6], cs)), rmul(Gi[7], sn)); }
    __device__ S den(S th) const { S sn, cs; sincos(th, &sn, &cs); return den_cs(cs, sn); }
    // positive root r of d r^2 + c_n r - mu rho = 0 (smaller of two), its derivative w.r.t. d; r <= 0: infeasible
    __device__ S root(S d, S* drdd, bool* amb) const {
        const S cn = c[2], disc = radd(rmul(cn, cn), rmul(rmul(rmul(S(4), d), mu), rho));
        if (amb) *amb = cn > S(0) && d < S(0);
        if (!(disc >= S(0))) return S(-1);
        const S sq = sqrt(disc);
        S r;
        if (cn <= S(0)) { if (!(d > S(0))) return S(-1); r = radd(-cn, sq) / rmul(S(2), d); }
        else r = rmul(rmul(S(2), mu), rho) / radd(cn, sq);
        if (drdd) *drdd = -rmul(r, r) / sq;
        return r;
    }
    __device__ bool point(S th, S* l, bool* amb = nullptr) const {
        S sn, cs; sincos(th, &sn, &cs);
        const S r = root(den_cs(cs, sn), nullptr, amb);
        l[0] = rmul(r, cs); l[1] = rmul(r, sn); l[2] = r / mu;
        return r > S(0);
    }
    // f(th) = v_t . d lam_t / d th; diss = v_t . lam_t; NaN if infeasible
    __device__ S f(S th, S* diss = nullptr) const {
        S sn, cs; sincos(th, &sn, &cs);
        S drdd = 0;
        const S r = root(den_cs(cs, sn), &drdd, nullptr);
        if (!(r > S(0))) { if (diss) *diss = quiet_nan<S>(); return quiet_nan<S>(); }
        const S dr = rmul(drdd, radd(rmul(-Gi[6], sn), rmul(Gi[7], cs)));
        const S l[3] = {rmul(r, cs), rmul(r, sn), r / mu};
        const S v0 = radd(radd(radd(rmul(Gi[0], l[0]), rmul(Gi[1], l[1])), rmul(Gi[2], l[2])), c[0]);
        const S v1 = radd(radd(radd(rmul(Gi[3], l[0]), rmul(Gi[4], l[1])), rmul(Gi[5], l[2])), c[1]);
        if (diss) *diss = radd(rmul(v0, l[0]), rmul(v1, l[1]));
        return radd(rmul(v0, radd(rmul(dr, cs), -rmul(r, sn))), rmul(v1, radd(rmul(dr, sn), rmul(r, cs))));
    }
    // feasible on the whole closed arc [a, b]: den > dmin there (dmin = 0 for c_n <= 0, -c_n^2 / (4 mu rho) for c_n > 0)
    __device__ bool arc_feasible(S a, S b) const {
        const S dmin = c[2] > S(0) ? -rmul(c[2], c[2]) / rmul(rmul(S(4), mu), rho) : S(0);
        const S A = Gi[8] / mu, Rb = hypot(Gi[6], Gi[7]);
        if (A - Rb > dmin) return true;
        if (!(den(a) > dmin) || !(den(b) > dmin)) return false;
        const S two_pi = S(6.283185307179586476925286766559);
        if (b - a >= two_pi) return false;
        const S thm = atan2(Gi[7], Gi[6]) + S(3.1415926535897932384626433832795);
        const S kk = ceil((a - thm) / two_pi);
        return !(radd(thm, rmul(kk, two_pi)) <= b);
    }
    // bisection on a sign change of f: f(lo), f(hi) of opposite signs, lo < hi; to machine precision
    __device__ S bisect(S lo, S hi, S flo) const {
        for (int it = 0; it < 200; ++it) {
            const S mid = radd(lo, rmul(S(0.5), radd(hi, -lo)));
            if (!(mid > lo && mid < hi)) break;
            const S fm = f(mid);
            if (fm == S(0)) return mid;
            if ((fm < S(0)) == (flo < S(0))) { lo = mid; flo = fm; } else hi = mid;
        }
        return radd(lo, rmul(S(0.5), radd(hi, -lo)));
    }
    // cell k = [a_k, a_k+1] holds a root of the selection (the serial scan's test): both ends finite, the arc feasible,
    // a sign change or fa = 0, and not a root exactly at b (that belongs to the next cell)
    __device__ bool cell_candidate(const S* F, int k, int n_scan, S hstep) const {
        const S a = hstep * (S)k, b = hstep * (S)(k + 1), fa = F[k], fb = F[k + 1 < n_scan ? k + 1 : 0];
        return fa == fa && fb == fb && arc_feasible(a, b) && (fa == S(0) || (fa < S(0)) != (fb < S(0)))
            && (fb != S(0) || fa == S(0));
    }
    // the root selection above from the grid values F[k] = f(2 pi k / n_scan) and the candidate cells cand[k] (both
    // evaluated by the whole block); choice 0 one dissipative root, 1 several, 2 none. Candidate cells in grid order,
    // roots refined by bisection, the least-|f| placeholder only when no root exists: serial, in the scan's order.
    __device__ S solve_scanned(const S* F, const int* cand, S th0, int n_scan, int& choice) const {
        const S two_pi = S(6.283185307179586476925286766559), pi = S(3.1415926535897932384626433832795);
        const S hstep = two_pi / (S)n_scan;
        int ndiss = 0, nroot = 0; S best_d = S(INFINITY), best_any = S(INFINITY), th_d = 0, th_any = 0;
        for (int k = 0; k < n_scan; ++k) {
            if (!cand[k]) continue;
            const S a = hstep * (S)k, b = hstep * (S)(k + 1), fa = F[k];
            const S t = fa == S(0) ? a : bisect(a, b, fa);
            S diss; f(t, &diss);
            S dd = fmod(t - th0 + pi, two_pi); if (dd < S(0)) dd += two_pi; dd = fabs(dd - pi);
            ++nroot;
            if (dd < best_any) { best_any = dd; th_any = t; }
            if (diss <= S(0)) { ++ndiss; if (dd < best_d) { best_d = dd; th_d = t; } }
        }
        choice = ndiss == 1 ? 0 : ndiss > 1 ? 1 : 2;
        if (ndiss) return th_d;
        if (nroot) return th_any;
        S th_f = 0, fmin = S(INFINITY);
        for (int k = 0; k < n_scan; ++k) { const S fa = F[k]; if (fa == fa && fabs(fa) < fmin) { fmin = fabs(fa); th_f = hstep * (S)k; } }
        return th_f;
    }
};

// One contact of the relaxed model, split around the block-wide grid evaluation (the oracle's relaxed_update).
// begin (one thread): the stick candidate; returns MODE_STICK (l set), MODE_SLIDE with mu = 0 (l set, *amb), or -1: a
// slide that needs the scan (sp filled, th0 = the stick candidate's angle). finish (one thread): selection from F, l,
// theta (wrapped to [0, 2 pi)), amb, choice.
template <class S>
__device__ int contact_update_relaxed_begin(const S* Gi, const S* c, S mu, S rho, S* l, bool& amb,
                                            RelaxedSlideProblem<S>& sp, S& th0) {
    amb = false;
    // stick candidate: Gtt^-1 [Gtn, c_t] by Cramer's rule, then the normal quadratic
    const S det = radd(rmul(Gi[0], Gi[4]), -rmul(Gi[1], Gi[3]));
    const S w0 = radd(rmul(Gi[4], Gi[2]), -rmul(Gi[1], Gi[5])) / det, w1 = radd(rmul(Gi[0], Gi[5]), -rmul(Gi[3], Gi[2])) / det;
    const S z0 = radd(rmul(Gi[4], c[0]), -rmul(Gi[1], c[1])) / det, z1 = radd(rmul(Gi[0], c[1]), -rmul(Gi[3], c[0])) / det;
    const S Sc = radd(Gi[8], -radd(rmul(Gi[6], w0), rmul(Gi[7], w1))), ct = radd(c[2], -radd(rmul(Gi[6], z0), rmul(Gi[7], z1)));
    const S sq = sqrt(radd(rmul(ct, ct), rmul(rmul(S(4), Sc), rho)));
    const S ln = ct >= S(0) ? rmul(S(2), rho) / radd(ct, sq) : radd(-ct, sq) / rmul(S(2), Sc);
    const S lt0 = -radd(rmul(w0, ln), z0), lt1 = -radd(rmul(w1, ln), z1);
    if (rmul(mu, ln) >= hypot(lt0, lt1)) { l[0] = lt0; l[1] = lt1; l[2] = ln; return MODE_STICK; }
    for (int a = 0; a < 9; ++a) sp.Gi[a] = Gi[a];
    sp.c[0] = c[0]; sp.c[1] = c[1]; sp.c[2] = c[2]; sp.mu = mu; sp.rho = rho;
    if (mu == S(0)) {                                                  // frictionless: lam_t = 0, Gnn x^2 + c_n x = rho
        sp.mu = S(1);
        l[0] = l[1] = 0; l[2] = sp.root(Gi[8], nullptr, &amb);
        return MODE_SLIDE;
    }
    th0 = atan2(lt1, lt0);
    return -1;
}
template <class S>
__device__ void contact_update_relaxed_finish(const RelaxedSlideProblem<S>& sp, const S* F, const int* cand, S th0, int n_scan,
                                              S* l, S& theta, bool& amb, int& choice) {
    S th = sp.solve_scanned(F, cand, th0, n_scan, choice);
    sp.point(th, l, &amb);
    const S two_pi = S(6.283185307179586476925286766559);
    th = fmod(th, two_pi);
    if (th < S(0)) th += two_pi;
    if (th >= two_pi) th -= two_pi;
    theta = th;
}

// Per-contact Gauss-Seidel on the relaxed model: PerContactGS's sweep, stopping test and flags, rho = p.rho (the
// instance's; set by the forward kernel). rho <= 0 (or NaN): the STRICT solve (PerContactGS) for that instance and
// FLAG_RELAXED_STRICT_FALLBACK. FLAG_RELAXED_AMBIGUOUS / _SLIDE_CHOICE / _NO_DISSIPATIVE: of the final sweep.
// force_scan is not read (the slide always scans). The sweep logic runs on thread 0; for a slide, the n_scan grid values
// of f are evaluated by ALL threads of the block (one grid point per thread and step, written to its own slot: no
// reduction), then the per-cell candidate test likewise, then thread 0 bisects the candidate cells and selects. Needs
// n_scan <= kRelaxedMaxScan (HardStep checks). Scratch: 3 nc (previous iterate) + 16 (the slide problem, the control
// word) + kRelaxedMaxScan (the grid values) + kRelaxedMaxScan / 2 (the candidate flags, as ints).
constexpr int kRelaxedMaxScan = 1024;
template <class S> struct RelaxedGS {
    static __host__ __device__ int scratch_scalars(int nc) { return 3 * nc + 16 + kRelaxedMaxScan + kRelaxedMaxScan / 2; }
    static __device__ void solve(int nc, const S* G, const S* g, const S* mu, S* lam, int* mode, S* theta, S* scratch,
                                 const SolveParams<S>& p, SolveResult<S>* res) {
        if (!(p.rho > S(0))) {
            PerContactGS<S>::solve(nc, G, g, mu, lam, mode, theta, scratch, p, res);
            if (threadIdx.x == 0) res->flags |= FLAG_RELAXED_STRICT_FALLBACK;
            __syncthreads();
            return;
        }
        static_assert(sizeof(RelaxedSlideProblem<S>) <= 14 * sizeof(S), "RelaxedSlideProblem must fit its scratch slot");
        const int r = 3 * nc, t = threadIdx.x, NT = blockDim.x;
        S* prev = scratch;
        RelaxedSlideProblem<S>* sp = reinterpret_cast<RelaxedSlideProblem<S>*>(scratch + r);
        volatile S* ctrl = scratch + r + 14;                  // [0]: 1 = the current contact needs the scan; [1]: 1 = stop
        S* F = scratch + r + 16;
        int* cand = reinterpret_cast<int*>(F + kRelaxedMaxScan);
        static_assert(sizeof(S) >= 2 * sizeof(int) || sizeof(S) == sizeof(int), "candidate flags packing");
        const S two_pi = S(6.283185307179586476925286766559), hstep = two_pi / (S)p.n_scan;
        // thread-0 state (the serial algorithm's variables)
        int flags = 0, it = 1;
        S resid = 0;
        bool conv = nc == 0, amb_sweep = false, many_sweep = false, none_sweep = false;
        if (t == 0) for (int i = 0; i < nc; ++i) { mode[i] = MODE_STICK; theta[i] = 0; }
        for (;;) {
            if (t == 0) {                                   // for (it = 1; !conv && it <= max_iter; ++it)
                const bool stop = conv || it > p.max_iter;
                ctrl[1] = stop ? S(1) : S(0);
                if (!stop) { for (int e = 0; e < r; ++e) prev[e] = lam[e]; amb_sweep = many_sweep = none_sweep = false; }
            }
            __syncthreads();
            if (ctrl[1] != S(0)) break;
            for (int i = 0; i < nc; ++i) {
                S l[3], th0 = 0;
                bool amb = false;
                int md = 0;
                if (t == 0) {
                    S Gi[9], c[3];
                    for (int a = 0; a < 3; ++a) {
                        const S* row = G + (3 * i + a) * r;
                        S acc = 0, own = 0;
                        for (int j = 0; j < r; ++j) acc = radd(acc, rmul(row[j], lam[j]));
                        for (int b2 = 0; b2 < 3; ++b2) { Gi[3 * a + b2] = row[3 * i + b2]; own = radd(own, rmul(row[3 * i + b2], lam[3 * i + b2])); }
                        c[a] = radd(radd(g[3 * i + a], acc), -own);
                    }
                    md = contact_update_relaxed_begin(Gi, c, mu[i], p.rho, l, amb, *sp, th0);
                    ctrl[0] = md < 0 ? S(1) : S(0);
                }
                __syncthreads();
                const bool scan = ctrl[0] != S(0);
                if (scan) {                                 // the grid, block-wide (same points, same f as the serial scan)
                    for (int k = t; k < p.n_scan; k += NT) F[k] = sp->f(hstep * (S)k);
                    __syncthreads();
                    for (int k = t; k < p.n_scan; k += NT) cand[k] = sp->cell_candidate(F, k, p.n_scan, hstep) ? 1 : 0;
                }
                __syncthreads();                            // always: thread 0 rewrites ctrl / sp only after everyone read them
                if (t == 0) {
                    S th = 0; int choice = 0;
                    if (md < 0) { contact_update_relaxed_finish(*sp, F, cand, th0, p.n_scan, l, th, amb, choice); md = MODE_SLIDE; }
                    mode[i] = md;
                    amb_sweep |= amb && md == MODE_SLIDE;
                    many_sweep |= choice == 1; none_sweep |= choice == 2;
                    theta[i] = th;
                    lam[3 * i] = l[0]; lam[3 * i + 1] = l[1]; lam[3 * i + 2] = l[2];
                }
            }
            if (t == 0) {
                S dmax = 0, amax = 0;
                for (int e = 0; e < r; ++e) { dmax = fmax(dmax, fabs(lam[e] - prev[e])); amax = fmax(amax, fabs(lam[e])); }
                resid = dmax / fmax(S(1), amax);
                if (dmax <= p.tol * fmax(S(1), amax)) conv = true; else ++it;
            }
        }
        if (t == 0) {
            if (!conv) { flags |= FLAG_NOT_CONVERGED; it = p.max_iter; }
            if (amb_sweep) flags |= FLAG_RELAXED_AMBIGUOUS;
            if (many_sweep) flags |= FLAG_RELAXED_SLIDE_CHOICE;
            if (none_sweep) flags |= FLAG_RELAXED_NO_DISSIPATIVE;
            res->iters = nc ? it : 0; res->residual = resid; res->flags = flags;
        }
        __syncthreads();
    }
};

// ---- NCP ADMM helpers: per-contact cone projections and warp-cooperative dense Cholesky (lanes 0..NL-1 of warp 0;
// `mask` the participating lanes; every helper ends with a __syncwarp)
// Euclidean projection onto K = {|l_t| <= mu l_n} (Pinocchio CoulombFrictionCone::project)
template <class S> __device__ void cone_project(const S* x, S mu, S* y) {
    const S t = hypot(x[0], x[1]);
    if (mu * t <= -x[2]) { y[0] = y[1] = y[2] = 0; return; }
    if (t <= mu * x[2]) { y[0] = x[0]; y[1] = x[1]; y[2] = x[2]; return; }
    const S nr = sqrt(mu * mu + S(1)), d[3] = {mu * x[0] / t / nr, mu * x[1] / t / nr, S(1) / nr};
    const S sc = x[0] * d[0] + x[1] * d[1] + x[2] * d[2];
    y[0] = sc * d[0]; y[1] = sc * d[1]; y[2] = sc * d[2];
}
// Euclidean projection onto K* = {mu |w_t| <= w_n} (Pinocchio DualCoulombFrictionCone::project)
template <class S> __device__ void dual_cone_project(const S* x, S mu, S* y) {
    const S t = hypot(x[0], x[1]);
    if (t <= -mu * x[2]) { y[0] = y[1] = y[2] = 0; return; }
    if (mu * t <= x[2]) { y[0] = x[0]; y[1] = x[1]; y[2] = x[2]; return; }
    const S nr = t * sqrt(S(1) + mu * mu), d[3] = {x[0] / nr, x[1] / nr, mu * t / nr};
    const S sc = x[0] * d[0] + x[1] * d[1] + x[2] * d[2];
    y[0] = sc * d[0]; y[1] = sc * d[1]; y[2] = sc * d[2];
}
// In-place lower Cholesky of the row-major n x n L (right-looking, a column per step). false on a non-positive pivot
// (the factor is then garbage; same value in every lane).
template <class S> __device__ bool chol_factor_warp(S* L, int n, int lane, int NL, unsigned mask) {
    bool ok = true;
    for (int j = 0; j < n; ++j) {
        const S d = L[j * n + j];
        if (!(d > S(0))) ok = false;
        const S sd = sqrt(d);
        __syncwarp(mask);                                   // every lane has read the pivot before it is overwritten
        if (lane == 0) L[j * n + j] = sd;
        for (int i = j + 1 + lane; i < n; i += NL) L[i * n + j] /= sd;
        __syncwarp(mask);
        for (int i = j + 1 + lane; i < n; i += NL) {
            const S lij = L[i * n + j];
            for (int k = j + 1; k <= i; ++k) L[i * n + k] -= lij * L[k * n + j];
        }
        __syncwarp(mask);
    }
    return ok;
}
// out <- (L L^T)^-1 b by column sweeps (one __syncwarp per column); b is destroyed, tmp (n) scratch; out != b, tmp
template <class S> __device__ void chol_solve_warp(const S* L, int n, S* b, S* tmp, S* out, int lane, int NL, unsigned mask) {
    for (int j = 0; j < n; ++j) {                           // L t = b
        const S xj = b[j] / L[j * n + j];
        for (int i = j + 1 + lane; i < n; i += NL) b[i] -= L[i * n + j] * xj;
        if (lane == 0) tmp[j] = xj;
        __syncwarp(mask);
    }
    for (int j = n - 1; j >= 0; --j) {                      // L^T out = t
        const S xj = tmp[j] / L[j * n + j];
        for (int i = lane; i < j; i += NL) tmp[i] -= L[j * n + i] * xj;
        if (lane == 0) out[j] = xj;
        __syncwarp(mask);
    }
}

// ADMM on the Signorini-Coulomb NCP with the De Saxce shift (Carpentier et al., RSS 2024, arXiv 2405.17020, Alg. 1),
// in the form and with the defaults of its reference implementation, Pinocchio 3.9's ADMMContactSolver; the NumPy twin
// is cuddp/tests/oracles/contact_solve.py `ncp_admm` (same steps, same order). eta = admm_mu_prox, tr = tau rho:
//   L = largest eigenvalue of G (power iteration from 1 / sqrt(r)); rho = sqrt(L eta) (L / eta)^rho_power;
//   C = chol(G + (eta + tr) I), refactored only when rho changes
//   init: x = lam (warm start), y = P_K(x), z = P_K*(w + Gamma(w)), w = G y - (eta + tr) y + g
//   iterate: s = Gamma(z) = [0, 0, mu |z_t|];  x = -C^-T C^-1 (g + s - tr y - eta x - z);  y = P_K(x - z / tr);
//            z -= tr (x - y);  primal |x - y|, dual |tr dy + eta dx| (= |G x + g + s - z|), complementarity max |z_c . y_c|
//            (inf-norms); stop when all three <= admm_tol; else rho *= / /= (L / eta)^rho_power_factor when primal >
//            admm_ratio dual / dual > admm_ratio primal
// Outputs: lam = y; modes from (lam, v = G lam + g) with e = admm_mode_tol: open if lam_n <= e max(1, |lam|_inf), else
// slide if |v_t| > e max(1, |v|_inf over the closed contacts), else stick; theta = atan2(lam_t2, lam_t1) in [0, 2 pi) when
// sliding. residual = max(primal, dual, complementarity). Not converged: FLAG_NOT_CONVERGED, lam = the last y (in K).
// A non-positive Cholesky pivot: FLAG_SOLVE_FAILED, lam = NaN. Runs on warp 0 (every quantity that decides control
// flow is computed redundantly by every lane in the same order: no reductions, deterministic); the other warps wait.
template <class S> struct NcpADMM {
    static __host__ __device__ int scratch_scalars(int nc) { const int r = 3 * nc; return r * r + 7 * r; }
    static __device__ void solve(int nc, const S* G, const S* g, const S* mu, S* lam, int* mode, S* theta, S* scratch,
                                 const SolveParams<S>& p, SolveResult<S>* res) {
        if (threadIdx.x < 32) {
            const int r = 3 * nc, lane = threadIdx.x, NL = blockDim.x < 32 ? (int)blockDim.x : 32;
            const unsigned mask = NL == 32 ? 0xffffffffu : ((1u << NL) - 1u);
            S *C = scratch, *x = C + r * r, *y = x + r, *z = y + r, *w = z + r, *u = w + r, *xp = u + r, *yp = xp + r;
            const S eta = p.admm_mu_prox, tau = p.admm_tau;
            int flags = 0, it = 0, refactors = 0;
            bool conv = nc == 0, failed = false;
            S primal = 0, dual = 0, comp = 0;
            if (nc > 0) {
                // ---- L by power iteration (w, u as the two vectors)
                for (int e = lane; e < r; e += NL) w[e] = S(1) / sqrt((S)r);
                __syncwarp(mask);
                S est = 0;
                for (int e = 0; e < r; ++e) est += w[e] * w[e];
                est = sqrt(est);
                for (int k = 0; k < p.admm_power_iters; ++k) {
                    const S prev = est;
                    for (int i = lane; i < r; i += NL) {
                        S acc = 0;
                        for (int j = 0; j < r; ++j) acc += G[i * r + j] * (w[j] / est);
                        u[i] = acc;
                    }
                    __syncwarp(mask);
                    est = 0;
                    for (int e = 0; e < r; ++e) est += u[e] * u[e];
                    est = sqrt(est);
                    S* t = w; w = u; u = t;
                    if (fabs(prev - est) <= S(1e-8) * fmax(fabs(prev), fabs(est))) break;
                }
                const S Lmax = est, cond = Lmax / eta, f = pow(cond, p.admm_rho_power_factor);
                S rho = sqrt(Lmax * eta) * pow(cond, p.admm_rho_power);
                w = C + r * r + 3 * r; u = w + r;                       // restore the names after the swaps
                __syncwarp(mask);
                // ---- factor C = chol(G + (eta + tau rho) I)
                S prox = eta + tau * rho;
                for (int e = lane; e < r * r; e += NL) C[e] = G[e] + ((e / r) == (e % r) ? prox : S(0));
                __syncwarp(mask);
                failed = !chol_factor_warp(C, r, lane, NL, mask);
                refactors = 1;
                // ---- init: x = lam, y = P_K(x), z = P_K*(w + Gamma(w)), w = G y - prox y + g
                for (int c = lane; c < nc; c += NL) {
                    for (int a = 0; a < 3; ++a) x[3 * c + a] = lam[3 * c + a];
                    cone_project(lam + 3 * c, mu[c], y + 3 * c);
                }
                __syncwarp(mask);
                for (int i = lane; i < r; i += NL) {
                    S acc = 0;
                    for (int j = 0; j < r; ++j) acc += G[i * r + j] * y[j];
                    w[i] = acc - prox * y[i] + g[i];
                }
                __syncwarp(mask);
                for (int c = lane; c < nc; c += NL) {
                    const S* wc = w + 3 * c;
                    const S sh[3] = {wc[0], wc[1], wc[2] + mu[c] * hypot(wc[0], wc[1])};
                    dual_cone_project(sh, mu[c], z + 3 * c);
                }
                __syncwarp(mask);
                // ---- iterations
                for (it = 1; !failed && it <= p.admm_max_iter; ++it) {
                    const S tr = tau * rho;
                    for (int e = lane; e < r; e += NL) {
                        const int c = e / 3;
                        const S s = e % 3 == 2 ? mu[c] * hypot(z[3 * c], z[3 * c + 1]) : S(0);
                        xp[e] = x[e]; yp[e] = y[e];
                        w[e] = -(g[e] + s - tr * y[e] - eta * x[e] - z[e]);
                    }
                    __syncwarp(mask);
                    chol_solve_warp(C, r, w, u, x, lane, NL, mask);
                    for (int c = lane; c < nc; c += NL) {
                        S vv[3];
                        for (int a = 0; a < 3; ++a) vv[a] = x[3 * c + a] - z[3 * c + a] / tr;
                        cone_project(vv, mu[c], y + 3 * c);
                        for (int a = 0; a < 3; ++a) z[3 * c + a] -= tr * (x[3 * c + a] - y[3 * c + a]);
                    }
                    __syncwarp(mask);
                    primal = 0; dual = 0; comp = 0;
                    for (int e = 0; e < r; ++e) {
                        primal = fmax(primal, fabs(x[e] - y[e]));
                        dual = fmax(dual, fabs(tr * (y[e] - yp[e]) + eta * (x[e] - xp[e])));
                    }
                    for (int c = 0; c < nc; ++c)
                        comp = fmax(comp, fabs(z[3 * c] * y[3 * c] + z[3 * c + 1] * y[3 * c + 1] + z[3 * c + 2] * y[3 * c + 2]));
                    __syncwarp(mask);                                   // every lane is done reading before the next writes
                    if (primal <= p.admm_tol && dual <= p.admm_tol && comp <= p.admm_tol) { conv = true; break; }
                    if (primal > p.admm_ratio * dual) rho *= f;
                    else if (dual > p.admm_ratio * primal) rho /= f;
                    else continue;
                    prox = eta + tau * rho;
                    for (int e = lane; e < r * r; e += NL) C[e] = G[e] + ((e / r) == (e % r) ? prox : S(0));
                    __syncwarp(mask);
                    failed = !chol_factor_warp(C, r, lane, NL, mask);
                    ++refactors;
                }
                if (failed) { flags |= FLAG_SOLVE_FAILED; for (int e = lane; e < r; e += NL) y[e] = quiet_nan<S>(); }
                else if (!conv) { flags |= FLAG_NOT_CONVERGED; it = p.admm_max_iter; }
                __syncwarp(mask);
                // ---- outputs: lam = y; v = G y + g (in w); modes
                for (int i = lane; i < r; i += NL) {
                    S acc = 0;
                    for (int j = 0; j < r; ++j) acc += G[i * r + j] * y[j];
                    w[i] = acc + g[i];
                    lam[i] = y[i];
                }
                __syncwarp(mask);
                S lmax = 0, vmax = 1;
                for (int e = 0; e < r; ++e) lmax = fmax(lmax, fabs(y[e]));
                const S lthr = p.admm_mode_tol * fmax(S(1), lmax);
                for (int c = 0; c < nc; ++c)
                    if (y[3 * c + 2] > lthr) for (int a = 0; a < 3; ++a) vmax = fmax(vmax, fabs(w[3 * c + a]));
                for (int c = lane; c < nc; c += NL) {
                    int md = MODE_OPEN; S th = 0;
                    if (y[3 * c + 2] > lthr) {
                        if (hypot(w[3 * c], w[3 * c + 1]) > p.admm_mode_tol * vmax) {
                            const S two_pi = S(6.283185307179586476925286766559);
                            md = MODE_SLIDE; th = atan2(y[3 * c + 1], y[3 * c]);
                            if (th < S(0)) th += two_pi;
                            if (th >= two_pi) th -= two_pi;
                        } else md = MODE_STICK;
                    }
                    mode[c] = md; theta[c] = th;
                }
            }
            if (lane == 0) {
                res->iters = nc ? it : 0; res->residual = fmax(primal, fmax(dual, comp)); res->flags = flags;
                res->refactors = refactors;
            }
        }
        __syncthreads();
    }
};

// ---------------------------------------------------------------------------------------------------- shared layouts
// Offsets in scalars (S region first, then ints); identical on host and device (pure functions of the sizes).
struct ForwardLayout {
    int L, Jb, vfree, tmp, gap, Jc, Y, G, g, lam, mu, theta, scratch, con, res, nS;   // scalars
    int list, pmap, mode, misc, nI;                                                   // ints
    template <class S, class Solver = PerContactGS<S>> __host__ __device__ static ForwardLayout make(const Model<S>& m) {
        ForwardLayout o; int s = 0; const int r = 3 * m.cap, nv = m.nv;
        o.L = s; s += nv * nv; o.Jb = s; s += 6 * m.nb * nv; o.vfree = s; s += nv; o.tmp = s; s += nv;
        o.gap = s; s += m.npair; o.Jc = s; s += r * nv; o.Y = s; s += nv * r; o.G = s; s += r * r; o.g = s; s += r;
        o.lam = s; s += r; o.mu = s; s += m.cap; o.theta = s; s += m.cap; o.scratch = s; s += Solver::scratch_scalars(m.cap);
        o.con = s; s += m.cap * contact_scalars<S>(); o.res = s; s += (int)((sizeof(SolveResult<S>) + sizeof(S) - 1) / sizeof(S));
        o.nS = s; int i = 0;
        o.list = i; i += m.cap; o.pmap = i; i += m.npair; o.mode = i; i += m.cap; o.misc = i; i += 4; o.nI = i;
        return o;
    }
    template <class S> __host__ __device__ size_t bytes() const { return (size_t)nS * sizeof(S) + (size_t)nI * sizeof(int); }
};

struct DerivativeLayout {
    int L, Jb, dtw, tw, Ev, Eq, X, Jc, Y, Vq, A, Bm, con, lam, theta, P, gap, nS;
    int list, pmap, mode, piv, misc, nI;
    template <class S> __host__ __device__ static DerivativeLayout make(const Model<S>& m) {
        DerivativeLayout o; int s = 0; const int r = 3 * m.cap, nv = m.nv, N = 2 * m.nv + m.nu;
        o.L = s; s += nv * nv; o.Jb = s; s += 6 * m.nb * nv; o.dtw = s; s += 6 * m.nb * nv; o.tw = s; s += 6 * m.nb;
        o.Ev = s; s += nv * nv; o.Eq = s; s += nv * nv; o.X = s; s += nv * N; o.Jc = s; s += r * nv; o.Y = s; s += nv * r;
        o.Vq = s; s += r * nv; o.A = s; s += r * r; o.Bm = s; s += r * N; o.con = s; s += m.cap * contact_scalars<S>();
        o.lam = s; s += r; o.theta = s; s += m.cap; o.P = s; s += 9 * m.cap; o.gap = s; s += m.npair; o.nS = s;
        int i = 0; o.list = i; i += m.cap; o.pmap = i; i += m.npair; o.mode = i; i += m.cap; o.piv = i; i += r; o.misc = i; i += 4;
        o.nI = i;
        return o;
    }
    template <class S> __host__ __device__ size_t bytes() const { return (size_t)nS * sizeof(S) + (size_t)nI * sizeof(int); }
};

template <class S, class Solver = PerContactGS<S>> inline size_t forward_shared_bytes(const Model<S>& m) {
    return ForwardLayout::make<S, Solver>(m).template bytes<S>();
}
template <class S> inline size_t derivative_shared_bytes(const Model<S>& m) { return DerivativeLayout::make(m).template bytes<S>(); }

// ---------------------------------------------------------------------------------------------------- 6. forward outputs
// v_next = v_free + Y lam; W (nb x 6) [force; torque about the body origin] summed over the contacts in list order;
// per-pair impulses / modes / angles in pair order (zeros for pairs not in the list) and the gaps of every pair.
template <class S>
__device__ void forward_outputs(const Model<S>& m, int nc, const Contact<S>* con, const int* pmap, const S* vfree,
                                const S* Y, const S* lam, const int* mode, const S* theta, const S* gap,
                                S* v_next, S* W, S* lam_pair, int* mode_pair, S* theta_pair, S* gap_pair) {
    const int t = threadIdx.x, NT = blockDim.x, r = 3 * nc;
    for (int k = t; k < m.nv; k += NT) {
        S acc = 0;
        for (int i = 0; i < r; ++i) acc += Y[k * r + i] * lam[i];
        v_next[k] = vfree[k] + acc;
    }
    for (int b = t; b < m.nb; b += NT) {
        S w[6] = {0, 0, 0, 0, 0, 0};
        for (int c = 0; c < nc; ++c) {
            if (con[c].slot != b) continue;
            const S* l = lam + 3 * c; const S* T = con[c].T;
            S f[3], tq[3];
            for (int a = 0; a < 3; ++a) f[a] = T[a] * l[0] + T[3 + a] * l[1] + T[6 + a] * l[2];
            cross3(con[c].arm, f, tq);
            for (int a = 0; a < 3; ++a) { w[a] += f[a]; w[3 + a] += tq[a]; }
        }
        for (int a = 0; a < 6; ++a) W[6 * b + a] = w[a];
    }
    for (int k = t; k < m.npair; k += NT) {
        const int c = pmap[k];
        for (int a = 0; a < 3; ++a) lam_pair[3 * k + a] = c >= 0 ? lam[3 * c + a] : S(0);
        mode_pair[k] = c >= 0 ? mode[c] : MODE_OPEN;
        theta_pair[k] = c >= 0 ? theta[c] : S(0);
        gap_pair[k] = gap[k];
    }
}

// ---------------------------------------------------------------------------------------------------- forward kernel
// Inputs per instance: v (nv), h (1), lam_warm (3 npair, pair order; may be null = zeros; may alias lam_pair),
// the plan outputs body_pos (3 nb), body_rot (9 nb), Jb (Jb.nnz), M (M.nnz), b0 = resid(q, v, v, u, 0) (nv).
// Outputs per instance: v_next (nv), W (6 nb), lam_pair (3 npair), mode_pair (npair), theta_pair (npair),
// gap_pair (npair), stats, resid (final relative change of the solve). Invalid result (overflow, M not SPD):
// v_next, W, lam_pair = NaN, flags set. rho (B; may be null = 0): copied into the solve parameters per instance (read by
// RelaxedGS only).
template <class S, class Solver>
__global__ void forward_kernel(Model<S> m, ForwardParams<S> p, int B, const int* __restrict__ active,
                               const S* __restrict__ v, const S* __restrict__ h, const S* lam_warm,
                               const S* __restrict__ body_pos, const S* __restrict__ body_rot, const S* __restrict__ Jb_nnz,
                               const S* __restrict__ M_nnz, const S* __restrict__ b0,
                               S* __restrict__ v_next, S* __restrict__ W, S* lam_pair, int* __restrict__ mode_pair,
                               S* __restrict__ theta_pair, S* __restrict__ gap_pair, Stats* __restrict__ stats,
                               S* __restrict__ resid, const S* __restrict__ rho) {
    extern __shared__ __align__(16) unsigned char smem[];
    const ForwardLayout o = ForwardLayout::make<S, Solver>(m);
    S* sS = reinterpret_cast<S*>(smem);
    int* sI = reinterpret_cast<int*>(sS + o.nS);
    S *L = sS + o.L, *Jb = sS + o.Jb, *vfree = sS + o.vfree, *tmp = sS + o.tmp, *gap = sS + o.gap, *Jc = sS + o.Jc,
      *Y = sS + o.Y, *G = sS + o.G, *g = sS + o.g, *lam = sS + o.lam, *mu = sS + o.mu, *theta = sS + o.theta,
      *scratch = sS + o.scratch;
    Contact<S>* con = reinterpret_cast<Contact<S>*>(sS + o.con);
    SolveResult<S>* res = reinterpret_cast<SolveResult<S>*>(sS + o.res);
    int *list = sI + o.list, *pmap = sI + o.pmap, *mode = sI + o.mode, *misc = sI + o.misc;
    const int t = threadIdx.x, NT = blockDim.x, nv = m.nv, NP = m.npair;
    for (int inst = blockIdx.x; inst < B; inst += gridDim.x) {
        if (active && !active[inst]) continue;
        // ---- 3. mass matrix: scatter, factor; v_free = v - dt M^-1 b0
        fill(L, nv * nv, S(0)); fill(Jb, 6 * m.nb * nv, S(0));
        __syncthreads();
        scatter_ccs(m.M, M_nnz + (size_t)inst * m.M.nnz, L, nv, 0, S(1));
        scatter_ccs(m.Jb, Jb_nnz + (size_t)inst * m.Jb.nnz, Jb, nv, 0, S(1));
        for (int k = t; k < nv; k += NT) tmp[k] = b0[(size_t)inst * nv + k];
        __syncthreads();
        const bool spd = chol_factor(L, nv, misc + 1);
        chol_solve_cols(L, nv, tmp, 1, 1);
        for (int k = t; k < nv; k += NT) vfree[k] = v[(size_t)inst * nv + k] - m.dt * tmp[k];
        // ---- 1. narrowphase, filter, compaction
        const S* pos = body_pos + (size_t)inst * 3 * m.nb;
        const S* rot = body_rot + (size_t)inst * 9 * m.nb;
        const int n_cand = detect(m, p.margin, pos, rot, h ? h[inst] : S(0), gap, list, pmap, con, misc);
        S* vn = v_next + (size_t)inst * nv;
        S* Wi = W + (size_t)inst * 6 * m.nb;
        S* lp = lam_pair + (size_t)inst * 3 * NP;
        if (n_cand > m.cap || !spd) {          // invalid: flag, NaN outputs, never a silent drop
            for (int k = t; k < nv; k += NT) vn[k] = quiet_nan<S>();
            for (int k = t; k < 6 * m.nb; k += NT) Wi[k] = quiet_nan<S>();
            for (int k = t; k < NP; k += NT) {
                for (int a = 0; a < 3; ++a) lp[3 * k + a] = quiet_nan<S>();
                mode_pair[(size_t)inst * NP + k] = MODE_OPEN; theta_pair[(size_t)inst * NP + k] = 0;
                gap_pair[(size_t)inst * NP + k] = gap[k];
            }
            if (t == 0) {
                stats[inst] = Stats{n_cand, 0, (n_cand > m.cap ? FLAG_OVERFLOW : 0) | (spd ? 0 : FLAG_M_NOT_SPD), 0};
                resid[inst] = quiet_nan<S>();
            }
            __syncthreads();
            continue;
        }
        const int nc = n_cand, r = 3 * nc;
        // ---- 2. contact Jacobian; 4. Delassus over the active contacts
        contact_jacobian(m, nc, con, Jb, Jc);
        delassus(m, nc, con, L, Jc, vfree, Y, G, g);
        for (int e = t; e < r; e += NT) lam[e] = lam_warm ? lam_warm[(size_t)inst * 3 * NP + 3 * list[e / 3] + e % 3] : S(0);
        for (int c = t; c < nc; c += NT) mu[c] = con[c].mu;
        __syncthreads();
        // ---- 5. solve
        SolveParams<S> sp = p.solve;
        if (rho) sp.rho = rho[inst];
        Solver::solve(nc, G, g, mu, lam, mode, theta, scratch, sp, res);
        // ---- 6. outputs
        forward_outputs(m, nc, con, pmap, vfree, Y, lam, mode, theta, gap, vn, Wi, lp, mode_pair + (size_t)inst * NP,
                        theta_pair + (size_t)inst * NP, gap_pair + (size_t)inst * NP);
        if (t == 0) {
            int ncl = 0;
            for (int c = 0; c < nc; ++c) ncl += mode[c] != MODE_OPEN;
            stats[inst] = Stats{n_cand, res->iters, res->flags, ncl};
            resid[inst] = res->residual;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------- solver entry
// The contact solve alone (solver tests, solver comparisons): per instance a problem of nc contacts, G (3nc x 3nc
// row-major), g (3nc), mu (nc), warm start lam0 (3nc; null = zeros) -> lam, mode, theta, iters, resid, flags.
// refactors (B; may be null): NcpADMM's Cholesky factorisations per problem (0 for PerContactGS).
template <class S, class Solver = PerContactGS<S>> __host__ __device__ inline size_t solve_shared_bytes(int nc) {
    const int r = 3 * nc;
    return (size_t)(r * r + r + nc + r + nc + Solver::scratch_scalars(nc) + 4) * sizeof(S) + sizeof(SolveResult<S>)
         + (size_t)nc * sizeof(int) + 16;
}
template <class S, class Solver>
__global__ void solve_kernel(int B, int nc, SolveParams<S> p, const S* __restrict__ G, const S* __restrict__ g,
                             const S* __restrict__ mu, const S* __restrict__ lam0, S* __restrict__ lam, int* __restrict__ mode,
                             S* __restrict__ theta, int* __restrict__ iters, S* __restrict__ resid, int* __restrict__ flags,
                             int* __restrict__ refactors) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int r = 3 * nc;
    S* sG = reinterpret_cast<S*>(smem);
    S *sg = sG + r * r, *smu = sg + r, *sl = smu + nc, *sth = sl + r, *scr = sth + nc;
    SolveResult<S>* res = reinterpret_cast<SolveResult<S>*>(scr + Solver::scratch_scalars(nc) + 4);
    int* smode = reinterpret_cast<int*>(res + 1);
    for (int inst = blockIdx.x; inst < B; inst += gridDim.x) {
        for (int e = threadIdx.x; e < r * r; e += blockDim.x) sG[e] = G[(size_t)inst * r * r + e];
        for (int e = threadIdx.x; e < r; e += blockDim.x) { sg[e] = g[(size_t)inst * r + e]; sl[e] = lam0 ? lam0[(size_t)inst * r + e] : S(0); }
        for (int e = threadIdx.x; e < nc; e += blockDim.x) smu[e] = mu[(size_t)inst * nc + e];
        if (threadIdx.x == 0) res->refactors = 0;
        __syncthreads();
        Solver::solve(nc, sG, sg, smu, sl, smode, sth, scr, p, res);
        for (int e = threadIdx.x; e < r; e += blockDim.x) lam[(size_t)inst * r + e] = sl[e];
        for (int e = threadIdx.x; e < nc; e += blockDim.x) { mode[(size_t)inst * nc + e] = smode[e]; theta[(size_t)inst * nc + e] = sth[e]; }
        if (threadIdx.x == 0) {
            iters[inst] = res->iters; resid[inst] = res->residual; flags[inst] = res->flags;
            if (refactors) refactors[inst] = res->refactors;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------- 7. derivative
// LU with partial pivoting of the n x n row-major A in place (thread 0), piv (n). Singular when a pivot satisfies
// |pivot| <= tol * max |A| (max over the input). Returns false in all threads when singular. Syncs.
template <class S>
__device__ bool lu_factor(S* A, int n, int* piv, S tol, int* sh_flag) {
    if (threadIdx.x == 0) {
        S amax = 0;
        for (int e = 0; e < n * n; ++e) amax = fmax(amax, fabs(A[e]));
        int sing = 0;
        for (int k = 0; k < n; ++k) {
            int p = k; S best = fabs(A[k * n + k]);
            for (int i = k + 1; i < n; ++i) if (fabs(A[i * n + k]) > best) { best = fabs(A[i * n + k]); p = i; }
            piv[k] = p;
            if (p != k) for (int j = 0; j < n; ++j) { const S tmp = A[k * n + j]; A[k * n + j] = A[p * n + j]; A[p * n + j] = tmp; }
            if (!(best > tol * amax)) { sing = 1; break; }
            for (int i = k + 1; i < n; ++i) {
                const S f = A[i * n + k] / A[k * n + k];
                A[i * n + k] = f;
                for (int j = k + 1; j < n; ++j) A[i * n + j] -= f * A[k * n + j];
            }
        }
        *sh_flag = sing;
    }
    __syncthreads();
    return *sh_flag == 0;
}

// X (n x ncol row-major, ld ldx) <- A^-1 X with the factor of lu_factor; thread per column. Syncs.
template <class S>
__device__ void lu_solve_cols(const S* A, const int* piv, int n, S* X, int ncol, int ldx) {
    for (int c = threadIdx.x; c < ncol; c += blockDim.x) {
        for (int k = 0; k < n; ++k) if (piv[k] != k) { const S tmp = X[k * ldx + c]; X[k * ldx + c] = X[piv[k] * ldx + c]; X[piv[k] * ldx + c] = tmp; }
        for (int i = 0; i < n; ++i) { S x = X[i * ldx + c]; for (int k = 0; k < i; ++k) x -= A[i * n + k] * X[k * ldx + c]; X[i * ldx + c] = x; }
        for (int i = n - 1; i >= 0; --i) { S x = X[i * ldx + c]; for (int k = i + 1; k < n; ++k) x -= A[i * n + k] * X[k * ldx + c]; X[i * ldx + c] = x / A[i * n + i]; }
    }
    __syncthreads();
}

// The rows of the implicit-function system over the nc CLOSED contacts (r = 3 nc unknowns dlam; open contacts have
// dlam = 0 and drop out), HardStep.jacobian:
//   X = dt M^-1 rhs1, rhs1 = [-(R_q - K_geo / dt), -R_v, S^T]       (nv x N, N = 2 nv + nu)   [in X on entry]
//   Y = M^-1 Jc^T;  A = Cv G + Cl;  Bm = -(Cv Jc X) - [Cq, 0]
//   normal row: Cv = e_n, Cl = rho / lam_n^2 (rho > 0), Cq = Vq_n;  stick tangents: Cv = e_t, Cq = Vq_t;
//   slide tangents: Cl: dlam_t - mu (cos th, sin th) dlam_n, no Cv / Cq.
template <class S>
__device__ void derivative_rows(const Model<S>& m, int nc, const Contact<S>* con, const int* mode, const S* lam,
                                const S* theta, S rho, const S* Jc, const S* Y, const S* X, const S* Vq, S* A, S* Bm) {
    const int nv = m.nv, r = 3 * nc, N = 2 * m.nv + m.nu;
    for (int e = threadIdx.x; e < r * r; e += blockDim.x) {
        const int i = e / r, k = e - i * r, c = i / 3, a = i - 3 * c;
        S val;
        if (a < 2 && mode[c] == MODE_SLIDE) {
            const S cs = cos(theta[c]), sn = sin(theta[c]);
            val = (k == i ? S(1) : S(0)) - (k == 3 * c + 2 ? con[c].mu * (a == 0 ? cs : sn) : S(0));
        } else {
            S acc = 0;
            for (int j = 0; j < nv; ++j) acc += Jc[i * nv + j] * Y[j * r + k];
            val = acc;
            if (a == 2 && k == i && rho > S(0)) { const S ln = lam[3 * c + 2]; val += rho / (ln * ln); }
        }
        A[e] = val;
    }
    for (int e = threadIdx.x; e < r * N; e += blockDim.x) {
        const int i = e / N, j = e - i * N, c = i / 3, a = i - 3 * c;
        S val = 0;
        if (!(a < 2 && mode[c] == MODE_SLIDE)) {
            S acc = 0;
            for (int k = 0; k < nv; ++k) acc += Jc[i * nv + k] * X[k * N + j];
            val = -acc;
            if (j < nv) val -= Vq[i * nv + j];
        }
        Bm[e] = val;
    }
    __syncthreads();
}

// Vq (r x nv) = T (dtw_lin - [a]x dtw_ang - [omega]x [Ro]x Jang) + e_n Jc_n / dt   (velocity of the contact point
// w.r.t. the q tangent with v_next and lam fixed, incl. the moving arm), per closed contact
template <class S>
__device__ void contact_velocity_q(const Model<S>& m, int nc, const Contact<S>* con, const S* Jb, const S* dtw, const S* tw,
                                   const S* Jc, S* Vq) {
    const int nv = m.nv;
    for (int e = threadIdx.x; e < 3 * nc * nv; e += blockDim.x) {
        const int i = e / nv, j = e - i * nv, c = i / 3, a = i - 3 * c;
        const Contact<S>& k = con[c];
        const S* D = dtw + (6 * k.slot) * nv + j;
        const S* J = Jb + (6 * k.slot) * nv + j;
        const S dl[3] = {D[0], D[nv], D[2 * nv]}, da[3] = {D[3 * nv], D[4 * nv], D[5 * nv]};
        const S ja[3] = {J[3 * nv], J[4 * nv], J[5 * nv]};
        const S* om = tw + 6 * k.slot + 3;
        S x1[3], x2[3], x3[3];
        cross3(k.arm, da, x1);           // [a]x dtw_ang
        cross3(k.Ro, ja, x2);            // [Ro]x Jang
        cross3(om, x2, x3);              // [omega]x [Ro]x Jang
        S val = 0;
        for (int b = 0; b < 3; ++b) val += k.T[3 * a + b] * (dl[b] - x1[b] - x3[b]);
        if (a == 2) val += Jc[i * nv + j] / m.dt;
        Vq[e] = val;
    }
    __syncthreads();
}

// Inputs per instance: rho (1; may be null = 0), the forward step's body_pos, body_rot, Jb, M, lam_pair, mode_pair,
// theta_pair, stats, and the plan outputs at the solution dR_dq, dR_dv (CCS), twist (6 nb), dtwist_dq (CCS),
// dqnext_dq, dqnext_dv (CCS). Outputs per instance: fx (2nv x 2nv), fu (2nv x nu), row-major, flags.
template <class S>
__global__ void derivative_kernel(Model<S> m, DerivativeParams<S> p, int B, const int* __restrict__ active,
                                  const S* __restrict__ rho_in, const S* __restrict__ body_pos, const S* __restrict__ body_rot,
                                  const S* __restrict__ Jb_nnz, const S* __restrict__ M_nnz, const S* __restrict__ lam_pair,
                                  const int* __restrict__ mode_pair, const S* __restrict__ theta_pair,
                                  const Stats* __restrict__ fstats, const S* __restrict__ dRdq, const S* __restrict__ dRdv,
                                  const S* __restrict__ twist, const S* __restrict__ dtw_nnz, const S* __restrict__ Eq_nnz,
                                  const S* __restrict__ Ev_nnz, S* __restrict__ fx, S* __restrict__ fu, int* __restrict__ flags) {
    extern __shared__ __align__(16) unsigned char smem[];
    const DerivativeLayout o = DerivativeLayout::make(m);
    S* sS = reinterpret_cast<S*>(smem);
    int* sI = reinterpret_cast<int*>(sS + o.nS);
    S *L = sS + o.L, *Jb = sS + o.Jb, *dtw = sS + o.dtw, *tw = sS + o.tw, *Ev = sS + o.Ev, *Eq = sS + o.Eq, *X = sS + o.X,
      *Jc = sS + o.Jc, *Y = sS + o.Y, *Vq = sS + o.Vq, *A = sS + o.A, *Bm = sS + o.Bm, *lam = sS + o.lam,
      *theta = sS + o.theta, *P = sS + o.P;
    Contact<S>* con = reinterpret_cast<Contact<S>*>(sS + o.con);
    int *list = sI + o.list, *mode = sI + o.mode, *piv = sI + o.piv, *misc = sI + o.misc;
    const int t = threadIdx.x, NT = blockDim.x, nv = m.nv, nu = m.nu, N = 2 * nv + nu, NP = m.npair;
    for (int inst = blockIdx.x; inst < B; inst += gridDim.x) {
        if (active && !active[inst]) continue;
        S* fxi = fx + (size_t)inst * 4 * nv * nv;
        S* fui = fu + (size_t)inst * 2 * nv * nu;
        const int fflags = fstats[inst].flags;
        if (fflags & (FLAG_OVERFLOW | FLAG_M_NOT_SPD | FLAG_SOLVE_FAILED)) {
            fill(fxi, 4 * nv * nv, quiet_nan<S>()); fill(fui, 2 * nv * nu, quiet_nan<S>());
            if (t == 0) flags[inst] = FLAG_INVALID_STEP;
            __syncthreads();
            continue;
        }
        const S rho = rho_in ? rho_in[inst] : S(0);
        // ---- load and scatter
        fill(L, nv * nv, S(0)); fill(Jb, 6 * m.nb * nv, S(0)); fill(dtw, 6 * m.nb * nv, S(0));
        fill(Ev, nv * nv, S(0)); fill(Eq, nv * nv, S(0)); fill(X, nv * N, S(0));
        __syncthreads();
        scatter_ccs(m.M, M_nnz + (size_t)inst * m.M.nnz, L, nv, 0, S(1));
        scatter_ccs(m.Jb, Jb_nnz + (size_t)inst * m.Jb.nnz, Jb, nv, 0, S(1));
        scatter_ccs(m.dtw_dq, dtw_nnz + (size_t)inst * m.dtw_dq.nnz, dtw, nv, 0, S(1));
        scatter_ccs(m.dqn_dq, Eq_nnz + (size_t)inst * m.dqn_dq.nnz, Eq, nv, 0, S(1));
        scatter_ccs(m.dqn_dv, Ev_nnz + (size_t)inst * m.dqn_dv.nnz, Ev, nv, 0, S(1));
        scatter_ccs(m.dR_dq, dRdq + (size_t)inst * m.dR_dq.nnz, X, N, 0, S(-1));        // rhs1 = [-R_q, -R_v, S^T]
        scatter_ccs(m.dR_dv, dRdv + (size_t)inst * m.dR_dv.nnz, X, N, nv, S(-1));
        scatter_ccs(m.ST, m.ST_vals, X, N, 2 * nv, S(1));
        for (int k = t; k < 6 * m.nb; k += NT) tw[k] = twist[(size_t)inst * 6 * m.nb + k];
        // closed contacts (mode != open) in pair order, their records and impulses
        if (t == 0) {
            int n = 0;
            for (int k = 0; k < NP; ++k) if (mode_pair[(size_t)inst * NP + k] != MODE_OPEN && n < m.cap) list[n++] = k;
            misc[0] = n;
        }
        __syncthreads();
        const int nc = misc[0], r = 3 * nc;
        const S* pos = body_pos + (size_t)inst * 3 * m.nb;
        const S* rot = body_rot + (size_t)inst * 9 * m.nb;
        for (int c = t; c < nc; c += NT) {
            const int k = list[c];
            narrowphase_pair(m, k, pos, rot, S(0), con[c]);
            mode[c] = mode_pair[(size_t)inst * NP + k];
            theta[c] = theta_pair[(size_t)inst * NP + k];
            for (int a = 0; a < 3; ++a) lam[3 * c + a] = lam_pair[(size_t)inst * 3 * NP + 3 * k + a];
        }
        __syncthreads();
        // P_c = [f]x [Ro]x, f = T^T lam_c  (K_geo = sum_c Jang^T P_c Jang)
        for (int e = t; e < 9 * nc; e += NT) {
            const int c = e / 9, i = (e % 9) / 3, j = e % 3;
            const S* T = con[c].T; const S* l = lam + 3 * c;
            S f[3];
            for (int a = 0; a < 3; ++a) f[a] = T[a] * l[0] + T[3 + a] * l[1] + T[6 + a] * l[2];
            const S F[9] = {0, -f[2], f[1], f[2], 0, -f[0], -f[1], f[0], 0};
            const S* ro = con[c].Ro;
            const S R[9] = {0, -ro[2], ro[1], ro[2], 0, -ro[0], -ro[1], ro[0], 0};
            P[e] = F[3 * i] * R[j] + F[3 * i + 1] * R[3 + j] + F[3 * i + 2] * R[6 + j];
        }
        __syncthreads();
        for (int e = t; e < nv * nv; e += NT) {          // rhs1[:, :nv] += K_geo / dt
            const int i = e / nv, j = e - i * nv;
            S K = 0;
            for (int c = 0; c < nc; ++c) {
                const S* Ja = Jb + (6 * con[c].slot + 3) * nv;
                const S* Pc = P + 9 * c;
                for (int a = 0; a < 3; ++a)
                    K += Ja[a * nv + i] * (Pc[3 * a] * Ja[j] + Pc[3 * a + 1] * Ja[nv + j] + Pc[3 * a + 2] * Ja[2 * nv + j]);
            }
            X[i * N + j] += K / m.dt;
        }
        __syncthreads();
        // ---- M factor; X = dt M^-1 rhs1
        const bool spd = chol_factor(L, nv, misc + 1);
        chol_solve_cols(L, nv, X, N, N);
        for (int e = t; e < nv * N; e += NT) X[e] *= m.dt;
        // ---- Jc, Y = M^-1 Jc^T, Vq, the system
        contact_jacobian(m, nc, con, Jb, Jc);
        for (int e = t; e < nv * r; e += NT) { const int j = e / r, i = e - j * r; Y[e] = Jc[i * nv + j]; }
        __syncthreads();
        chol_solve_cols(L, nv, Y, r, r);
        contact_velocity_q(m, nc, con, Jb, dtw, tw, Jc, Vq);
        derivative_rows(m, nc, con, mode, lam, theta, rho, Jc, Y, X, Vq, A, Bm);
        const bool ok = nc == 0 || lu_factor(A, r, piv, p.pivot_tol, misc + 2);
        if (ok && nc) lu_solve_cols(A, piv, r, Bm, N, N);                    // Bm <- dlam (r x N)
        // ---- dv_next = X + Y dlam (in X); dq_next = Ev dv_next + [Eq, 0]
        for (int e = t; e < nv * N; e += NT) {
            const int i = e / N, j = e - i * N;
            S acc = 0;
            for (int k = 0; k < r; ++k) acc += Y[i * r + k] * Bm[k * N + j];
            X[e] += acc;
        }
        __syncthreads();
        const bool good = ok && spd;
        for (int e = t; e < 2 * nv * N; e += NT) {
            const int i = e / N, j = e - i * N;
            S val;
            if (i < nv) {
                S acc = j < nv ? Eq[i * nv + j] : S(0);
                for (int k = 0; k < nv; ++k) acc += Ev[i * nv + k] * X[k * N + j];
                val = acc;
            } else {
                val = X[(i - nv) * N + j];
            }
            if (!good) val = quiet_nan<S>();
            if (j < 2 * nv) fxi[i * 2 * nv + j] = val; else fui[i * nu + j - 2 * nv] = val;
        }
        if (t == 0) flags[inst] = (ok ? 0 : FLAG_SINGULAR) | (spd ? 0 : FLAG_M_NOT_SPD);
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------- launch helpers
// setup(): raise the dynamic shared-memory cap of both kernels for this model (call once per model, before capture).
template <class S, class Solver = PerContactGS<S>> struct Kernels {
    static cudaError_t setup(const Model<S>& m) {
        cudaError_t e = cudaFuncSetAttribute(forward_kernel<S, Solver>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int)forward_shared_bytes<S, Solver>(m));
        if (e) return e;
        return cudaFuncSetAttribute(derivative_kernel<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)derivative_shared_bytes(m));
    }
    static int grid(int B, int max_blocks) { return max_blocks > 0 && B > max_blocks ? max_blocks : (B > 0 ? B : 1); }
    static cudaError_t forward(const Model<S>& m, const ForwardParams<S>& p, int B, const int* active, const S* v, const S* h,
                               const S* lam_warm, const S* body_pos, const S* body_rot, const S* Jb, const S* M, const S* b0,
                               S* v_next, S* W, S* lam, int* mode, S* theta, S* gap, Stats* stats, S* resid,
                               cudaStream_t st, int threads = 128, int max_blocks = 0, const S* rho = nullptr) {
        if (B <= 0) return cudaSuccess;
        forward_kernel<S, Solver><<<grid(B, max_blocks), threads, forward_shared_bytes<S, Solver>(m), st>>>(
            m, p, B, active, v, h, lam_warm, body_pos, body_rot, Jb, M, b0, v_next, W, lam, mode, theta, gap, stats, resid,
            rho);
        return cudaGetLastError();
    }
    static cudaError_t derivative(const Model<S>& m, const DerivativeParams<S>& p, int B, const int* active, const S* rho,
                                  const S* body_pos, const S* body_rot, const S* Jb, const S* M, const S* lam, const int* mode,
                                  const S* theta, const Stats* stats, const S* dRdq, const S* dRdv, const S* twist,
                                  const S* dtw, const S* Eq, const S* Ev, S* fx, S* fu, int* flags,
                                  cudaStream_t st, int threads = 128, int max_blocks = 0) {
        if (B <= 0) return cudaSuccess;
        derivative_kernel<S><<<grid(B, max_blocks), threads, derivative_shared_bytes(m), st>>>(
            m, p, B, active, rho, body_pos, body_rot, Jb, M, lam, mode, theta, stats, dRdq, dRdv, twist, dtw, Eq, Ev, fx, fu, flags);
        return cudaGetLastError();
    }
};

}  // namespace cusadi2_hard_contact

// ======================================================================================================== driver
// HardStep<S>: the eight plans + the two kernels, all device buffers allocated once (max_batch), step() and
// jacobian() on a stream with no allocation and no host synchronisation (CUDA-graph capturable). Needs cusadi2.h
// (Plan / Program) and, at link time, the cusadi2 plan kernel source (cusadi2.write_kernel_source) compiled with
// -DCUSADI2_SCALAR = S. Define CUSADI2_HARD_CONTACT_NO_DRIVER to use the kernels alone.
#ifndef CUSADI2_HARD_CONTACT_NO_DRIVER
#include "cusadi2.h"
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace cusadi2_hard_contact {
namespace detail {

// Minimal JSON reader (objects, arrays, numbers, strings, true / false / null): enough for manifest.json.
struct Json {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    double num = 0; bool b = false; std::string str;
    std::vector<Json> arr; std::vector<std::pair<std::string, Json>> obj;
    const Json& operator[](const std::string& k) const {
        for (const auto& kv : obj) if (kv.first == k) return kv.second;
        throw std::runtime_error("manifest: missing key '" + k + "'");
    }
    const Json& operator[](size_t i) const { if (i >= arr.size()) throw std::runtime_error("manifest: index out of range"); return arr[i]; }
    bool has(const std::string& k) const { for (const auto& kv : obj) if (kv.first == k) return true; return false; }
    size_t size() const { return type == ARR ? arr.size() : obj.size(); }
    int i() const { return (int)num; }
    std::vector<int> ints() const { std::vector<int> v; for (const Json& x : arr) v.push_back((int)x.num); return v; }
    std::vector<double> nums() const { std::vector<double> v; for (const Json& x : arr) v.push_back(x.num); return v; }
    std::vector<double> flat() const {      // nested numeric arrays, row-major
        std::vector<double> v;
        if (type == NUM) { v.push_back(num); return v; }
        for (const Json& x : arr) { auto s = x.flat(); v.insert(v.end(), s.begin(), s.end()); }
        return v;
    }
};
struct JsonParser {
    const char* p; const char* e;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    [[noreturn]] void fail(const char* what) { throw std::runtime_error(std::string("manifest: JSON parse error: ") + what); }
    std::string string() {
        if (*p != '"') fail("expected string");
        ++p; std::string s;
        while (p < e && *p != '"') {
            if (*p == '\\') {
                ++p; if (p >= e) fail("bad escape");
                char c = *p++;
                switch (c) {
                    case 'n': s += '\n'; break; case 't': s += '\t'; break; case 'r': s += '\r'; break;
                    case 'b': s += '\b'; break; case 'f': s += '\f'; break;
                    case 'u': { if (e - p < 4) fail("bad \\u"); unsigned v = std::stoul(std::string(p, p + 4), nullptr, 16); p += 4;
                                if (v < 0x80) s += (char)v; else s += '?'; break; }
                    default: s += c;
                }
            } else s += *p++;
        }
        if (p >= e) fail("unterminated string");
        ++p; return s;
    }
    Json value() {
        ws(); if (p >= e) fail("unexpected end");
        Json j;
        if (*p == '{') {
            j.type = Json::OBJ; ++p; ws();
            if (*p == '}') { ++p; return j; }
            for (;;) {
                ws(); std::string k = string(); ws(); if (*p != ':') fail("expected ':'"); ++p;
                j.obj.emplace_back(k, value()); ws();
                if (*p == ',') { ++p; continue; } if (*p == '}') { ++p; return j; } fail("expected ',' or '}'");
            }
        }
        if (*p == '[') {
            j.type = Json::ARR; ++p; ws();
            if (*p == ']') { ++p; return j; }
            for (;;) {
                j.arr.push_back(value()); ws();
                if (*p == ',') { ++p; continue; } if (*p == ']') { ++p; return j; } fail("expected ',' or ']'");
            }
        }
        if (*p == '"') { j.type = Json::STR; j.str = string(); return j; }
        if (!strncmp(p, "true", 4)) { j.type = Json::BOOL; j.b = true; p += 4; return j; }
        if (!strncmp(p, "false", 5)) { j.type = Json::BOOL; p += 5; return j; }
        if (!strncmp(p, "null", 4)) { p += 4; return j; }
        if (!strncmp(p, "NaN", 3)) { j.type = Json::NUM; j.num = NAN; p += 3; return j; }
        char* end = nullptr; j.num = strtod(p, &end);
        if (end == p) fail("bad value");
        j.type = Json::NUM; p = end; return j;
    }
};
inline Json parse_json_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss; ss << f.rdbuf();
    std::string s = ss.str();
    JsonParser ps{s.data(), s.data() + s.size()};
    return ps.value();
}

template <class T> T* dalloc(size_t n) {
    T* d = nullptr; CUSADI2_CHECK(cudaMalloc(&d, (n ? n : 1) * sizeof(T))); CUSADI2_CHECK(cudaMemset(d, 0, (n ? n : 1) * sizeof(T))); return d;
}
template <class T, class U> T* dupload(const std::vector<U>& h) {
    std::vector<T> t(h.begin(), h.end());
    T* d = dalloc<T>(t.size());
    if (!t.empty()) CUSADI2_CHECK(cudaMemcpy(d, t.data(), t.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
}  // namespace detail

struct HardStepOptions {
    int cap = 0;              // contact-list capacity per instance (0: npair)
    double margin = 0.05;     // candidate filter: gap < margin
    double tol = 1e-13;       // contact solve: relative change tolerance
    int max_iter = 5000;      // contact solve: iteration cap
    int n_scan = 720;         // slipping fallback scan resolution
    double pivot_tol = 1e-12; // derivative: singular pivot test (relative to max |A|)
    int force_scan = 0;       // test knob: solve every slipping sub-problem by the fallback scan
    int threads = 128;        // threads per block of the contact kernels
    int max_blocks = 0;       // grid cap of the contact kernels (0: one block per instance)
    // contact solver: SOLVER_GAUSS_SEIDEL (PerContactGS; tol, max_iter, n_scan, force_scan) or SOLVER_ADMM (NcpADMM;
    // admm_tol, admm_max_iter, admm_mode_tol; its other constants are SolveParams' defaults). Fixed at construction:
    // both forward-kernel instantiations exist, step() launches the chosen one.
    int solver = SOLVER_GAUSS_SEIDEL;
    double admm_tol = 1e-10;      // absolute primal / dual / complementarity tolerance
    int admm_max_iter = 2000;
    double admm_mode_tol = 1e-7;  // mode classification (NcpADMM)
    // forward model: FORWARD_STRICT (the hard-contact step) or FORWARD_RELAXED (RelaxedGS: v_n lam_n = rho on every
    // candidate's normal row, rho per instance from step(..., rho); needs solver = SOLVER_GAUSS_SEIDEL; tol, max_iter,
    // n_scan (the slide-angle grid) as PerContactGS; force_scan unused; rho <= 0: strict solve + FLAG_RELAXED_STRICT_FALLBACK).
    // The margin still filters the candidates: forces at a distance act only on pairs with gap < margin.
    int forward = FORWARD_STRICT;
};

// Manifest-driven driver. Inputs of step / jacobian are caller-owned DEVICE buffers (instance, element):
// q (B x nq), v (B x nv), u (B x nu), h (B; null = 0), lam_warm (B x 3 npair; null = zeros; may be lam()),
// active (B ints; null = all), rho (B; null = 0; read by jacobian, and by step with the relaxed forward model).
// Outputs live in the driver (accessors below) and are overwritten by the next call. jacobian() differentiates the
// LAST step: pass it the same q, v, u (and, relaxed, the same rho).
template <class S> class HardStep {
    static_assert(sizeof(S) == sizeof(cusadi2::Scalar), "HardStep<S>: S must be cusadi2::Scalar (CUSADI2_SCALAR)");
public:
    using K = Kernels<S, PerContactGS<S>>;
    using KA = Kernels<S, NcpADMM<S>>;    // forward kernel with the ADMM solve (the derivative kernel is shared)
    using KR = Kernels<S, RelaxedGS<S>>;  // forward kernel with the relaxed model (HardStepOptions::forward)
    enum PlanId { KIN, MASS, RESID, TWIST, INTEGRATE, RESID_JAC, TWIST_JAC, INTEGRATE_JAC, NPLAN };

    HardStep(const std::string& plan_dir, int max_batch, const HardStepOptions& opt = HardStepOptions())
        : maxB_(max_batch), opt_(opt) {
        using detail::Json;
        const Json man = detail::parse_json_file(plan_dir + "/manifest.json");
        const char* names[NPLAN] = {"kin", "mass", "resid", "twist", "integrate", "resid_jac", "twist_jac", "integrate_jac"};
        nq_ = man["nq"].i(); nv_ = man["nv"].i(); nu_ = man["nu"].i(); nb_ = man["nb"].i(); dt_ = man["dt"].num;
        if (man["dtype"].str != (sizeof(S) == 8 ? "double" : "float"))
            throw std::runtime_error("HardStep: manifest dtype " + man["dtype"].str + " does not match S");
        for (int k = 0; k < NPLAN; ++k) {
            const Json& rec = man["plans"][names[k]];
            plans_[k] = cusadi2::load_plan(rec["path"].str);
            progs_[k].reset(new cusadi2::Program(plans_[k]));
            if (rec["serial"].b) progs_[k]->use_serial();
            progs_[k]->reserve(max_batch);
            for (size_t a = 0; a < rec["inputs"].size(); ++a) in_names_[k].push_back(rec["inputs"][a]["name"].str);
            for (size_t a = 0; a < rec["outputs"].size(); ++a) {
                const Json& oj = rec["outputs"][a];
                OutRec r; r.rows = oj["rows"].i(); r.cols = oj["cols"].i(); r.nnz = oj["nnz"].i();
                r.colptr = oj["colptr"].ints(); r.rowidx = oj["rowidx"].ints();
                const cusadi2::Sparsity& sp = plans_[k].out[a].sp;
                if (sp.rows != r.rows || sp.cols != r.cols || sp.colptr != r.colptr || sp.rowidx != r.rowidx)
                    throw std::runtime_error(std::string("HardStep: manifest pattern != plan file pattern for ") + names[k]);
                outs_[k].push_back(r);
            }
        }
        // scene
        const Json& sc = man["scene"];
        const int npair = (int)sc["pairs"].size();
        std::vector<int> ptype(npair, PAIR_SPHERE_PLANE), pa, pb;
        for (int k = 0; k < npair; ++k) { pa.push_back(sc["pairs"][k][0].i()); pb.push_back(sc["pairs"][k][1].i()); }
        Model<S> m{};
        m.nq = nq_; m.nv = nv_; m.nu = nu_; m.nb = nb_; m.npair = npair; m.cap = opt.cap > 0 ? opt.cap : npair; m.dt = (S)dt_;
        m.Jb = ccs(KIN, 2); m.M = ccs(MASS, 0); m.dR_dq = ccs(RESID_JAC, 0); m.dR_dv = ccs(RESID_JAC, 1);
        m.dtw_dq = ccs(TWIST_JAC, 0); m.dqn_dq = ccs(INTEGRATE_JAC, 0); m.dqn_dv = ccs(INTEGRATE_JAC, 1);
        const Json& stj = man["actuation"]["ST"];
        m.ST = ccs_dev(stj["rows"].i(), stj["cols"].i(), stj["colptr"].ints(), stj["rowidx"].ints());
        m.ST_vals = keep(detail::dupload<S>(stj["values"].nums()));
        m.pair_type = keep(detail::dupload<int>(ptype)); m.pair_a = keep(detail::dupload<int>(pa)); m.pair_b = keep(detail::dupload<int>(pb));
        m.pair_mu = keep(detail::dupload<S>(sc["pair_mu"].nums()));
        m.sphere_slot = keep(detail::dupload<int>(sc["sphere_slot"].ints()));
        m.sphere_pos = keep(detail::dupload<S>(sc["sphere_pos"].flat()));
        m.sphere_radius = keep(detail::dupload<S>(sc["sphere_radius"].nums()));
        m.plane_normal = keep(detail::dupload<S>(sc["plane_normal"].flat()));
        m.plane_offset = keep(detail::dupload<S>(sc["plane_offset"].nums()));
        if (m.Jb.rows != 6 * nb_ || m.Jb.cols != nv_ || m.M.rows != nv_ || m.ST.rows != nv_ || m.ST.cols != nu_)
            throw std::runtime_error("HardStep: manifest sizes inconsistent");
        model_ = m;
        fp_.margin = (S)opt.margin; fp_.solve.tol = (S)opt.tol; fp_.solve.max_iter = opt.max_iter; fp_.solve.n_scan = opt.n_scan; fp_.solve.force_scan = opt.force_scan;
        dp_.pivot_tol = (S)opt.pivot_tol;
        if (opt.solver != SOLVER_GAUSS_SEIDEL && opt.solver != SOLVER_ADMM) throw std::runtime_error("HardStep: unknown solver");
        if (opt.forward != FORWARD_STRICT && opt.forward != FORWARD_RELAXED) throw std::runtime_error("HardStep: unknown forward");
        if (opt.forward == FORWARD_RELAXED && (opt.n_scan < 1 || opt.n_scan > kRelaxedMaxScan))
            throw std::runtime_error("HardStep: the relaxed forward model needs 1 <= n_scan <= kRelaxedMaxScan");
        if (opt.forward == FORWARD_RELAXED && opt.solver != SOLVER_GAUSS_SEIDEL)
            throw std::runtime_error("HardStep: the relaxed forward model is a Gauss-Seidel solve (solver must be SOLVER_GAUSS_SEIDEL)");
        fp_.solve.admm_tol = (S)opt.admm_tol; fp_.solve.admm_max_iter = opt.admm_max_iter; fp_.solve.admm_mode_tol = (S)opt.admm_mode_tol;
        CUSADI2_CHECK(opt.forward == FORWARD_RELAXED ? KR::setup(model_) : opt.solver == SOLVER_ADMM ? KA::setup(model_) : K::setup(model_));
        // buffers
        const size_t B = (size_t)max_batch;
        using detail::dalloc;
        pos_ = buf(B * 3 * nb_); rot_ = buf(B * 9 * nb_); Jbv_ = buf(B * m.Jb.nnz); Mv_ = buf(B * m.M.nnz); b0_ = buf(B * nv_);
        W0_ = buf(B * 6 * nb_); W_ = buf(B * 6 * nb_); vn_ = buf(B * nv_); qn_ = buf(B * nq_);
        lam_ = buf(B * 3 * npair); theta_ = buf(B * npair); gap_ = buf(B * npair); resid_ = buf(B);
        mode_ = ibuf(B * npair); jflags_ = ibuf(B);
        stats_ = dalloc<Stats>(B); owned_.push_back(stats_);
        Rq_ = buf(B * m.dR_dq.nnz); Rv_ = buf(B * m.dR_dv.nnz); tw_ = buf(B * 6 * nb_); dtw_ = buf(B * m.dtw_dq.nnz);
        Eq_ = buf(B * m.dqn_dq.nnz); Ev_ = buf(B * m.dqn_dv.nnz);
        fx_ = buf(B * 4 * nv_ * nv_); fu_ = buf(B * 2 * nv_ * nu_);
        CUSADI2_CHECK(cudaDeviceSynchronize());
    }
    ~HardStep() { for (void* p : owned_) cudaFree(p); }
    HardStep(const HardStep&) = delete;
    HardStep& operator=(const HardStep&) = delete;

    // kin, mass, resid(q, v, v, u, 0) -> forward kernel -> integrate. Returns the first nonzero CUDA error code.
    // rho (B; null = 0): the relaxation of the RELAXED forward model per instance (ignored by the strict forward model).
    int step(int B, const S* q, const S* v, const S* u, const S* h, const S* lam_warm, const int* active, cudaStream_t st,
             const S* rho = nullptr) {
        if (B > maxB_) return (int)cudaErrorInvalidValue;
        int e;
        if ((e = plans_eval_step(B, q, v, u, st))) return e;
        if ((e = (int)forward_only(B, v, h, lam_warm, active, st, rho))) return e;
        return integrate_only(B, q, st);
    }
    // resid_jac, twist, twist_jac, integrate_jac at (q, v, v_next, u, W) of the last step -> derivative kernel.
    int jacobian(int B, const S* q, const S* v, const S* u, const S* rho, const int* active, cudaStream_t st) {
        if (B > maxB_) return (int)cudaErrorInvalidValue;
        int e;
        if ((e = plans_eval_jacobian(B, q, v, u, st))) return e;
        return (int)derivative_only(B, rho, active, st);
    }

    // the pieces (for timing the split between plans and kernels)
    int plans_eval_step(int B, const S* q, const S* v, const S* u, cudaStream_t st) {
        int e;
        if ((e = run(KIN, B, {{"q", q}}, {pos_, rot_, Jbv_}, st))) return e;
        if ((e = run(MASS, B, {{"q", q}}, {Mv_}, st))) return e;
        return run(RESID, B, {{"q", q}, {"v", v}, {"v_next", v}, {"u", u}, {"W", W0_}}, {b0_}, st);
    }
    cudaError_t forward_only(int B, const S* v, const S* h, const S* lam_warm, const int* active, cudaStream_t st,
                             const S* rho = nullptr) {
        if (opt_.forward == FORWARD_RELAXED)
            return KR::forward(model_, fp_, B, active, v, h, lam_warm, pos_, rot_, Jbv_, Mv_, b0_, vn_, W_, lam_, mode_, theta_,
                               gap_, stats_, resid_, st, opt_.threads, opt_.max_blocks, rho);
        if (opt_.solver == SOLVER_ADMM)
            return KA::forward(model_, fp_, B, active, v, h, lam_warm, pos_, rot_, Jbv_, Mv_, b0_, vn_, W_, lam_, mode_, theta_,
                               gap_, stats_, resid_, st, opt_.threads, opt_.max_blocks);
        return K::forward(model_, fp_, B, active, v, h, lam_warm, pos_, rot_, Jbv_, Mv_, b0_, vn_, W_, lam_, mode_, theta_, gap_,
                          stats_, resid_, st, opt_.threads, opt_.max_blocks);
    }
    int integrate_only(int B, const S* q, cudaStream_t st) { return run(INTEGRATE, B, {{"q", q}, {"v_next", vn_}}, {qn_}, st); }
    int plans_eval_jacobian(int B, const S* q, const S* v, const S* u, cudaStream_t st) {
        int e;
        if ((e = run(RESID_JAC, B, {{"q", q}, {"v", v}, {"v_next", vn_}, {"u", u}, {"W", W_}}, {Rq_, Rv_}, st))) return e;
        if ((e = run(TWIST, B, {{"q", q}, {"v_next", vn_}}, {tw_}, st))) return e;
        if ((e = run(TWIST_JAC, B, {{"q", q}, {"v_next", vn_}}, {dtw_}, st))) return e;
        return run(INTEGRATE_JAC, B, {{"q", q}, {"v_next", vn_}}, {Eq_, Ev_}, st);
    }
    cudaError_t derivative_only(int B, const S* rho, const int* active, cudaStream_t st) {
        return K::derivative(model_, dp_, B, active, rho, pos_, rot_, Jbv_, Mv_, lam_, mode_, theta_, stats_, Rq_, Rv_, tw_, dtw_,
                             Eq_, Ev_, fx_, fu_, jflags_, st, opt_.threads, opt_.max_blocks);
    }

    // outputs (device, (instance, element))
    const S* q_next() const { return qn_; }
    const S* v_next() const { return vn_; }
    S* lam() { return lam_; }                         // B x 3 npair, pair order, [t1, t2, n]
    const int* mode() const { return mode_; }         // B x npair
    const S* theta() const { return theta_; }         // B x npair
    const S* gap() const { return gap_; }             // B x npair (every pair)
    const Stats* stats() const { return stats_; }     // B
    const S* resid() const { return resid_; }         // B
    const S* W() const { return W_; }                 // B x 6 nb
    const S* fx() const { return fx_; }               // B x 2nv x 2nv row-major
    const S* fu() const { return fu_; }               // B x 2nv x nu row-major
    const int* jac_flags() const { return jflags_; }  // B
    int nq() const { return nq_; } int nv() const { return nv_; } int nu() const { return nu_; } int nb() const { return nb_; }
    int npair() const { return model_.npair; } int cap() const { return model_.cap; } int max_batch() const { return maxB_; }
    double dt() const { return dt_; }
    const Model<S>& model() const { return model_; }
    size_t forward_smem() const {
        return opt_.forward == FORWARD_RELAXED ? forward_shared_bytes<S, RelaxedGS<S>>(model_)
             : opt_.solver == SOLVER_ADMM ? forward_shared_bytes<S, NcpADMM<S>>(model_) : forward_shared_bytes(model_);
    }
    int solver() const { return opt_.solver; }
    int forward() const { return opt_.forward; }
    size_t derivative_smem() const { return derivative_shared_bytes(model_); }
    int plan_peak_live(int k) const { return plans_[k].peak_live_slots; }

private:
    struct OutRec { int rows, cols, nnz; std::vector<int> colptr, rowidx; };
    int maxB_; HardStepOptions opt_;
    int nq_, nv_, nu_, nb_; double dt_;
    cusadi2::Plan plans_[NPLAN];
    std::unique_ptr<cusadi2::Program> progs_[NPLAN];
    std::vector<std::string> in_names_[NPLAN];
    std::vector<OutRec> outs_[NPLAN];
    Model<S> model_{};
    ForwardParams<S> fp_{}; DerivativeParams<S> dp_{};
    std::vector<void*> owned_;
    S *pos_, *rot_, *Jbv_, *Mv_, *b0_, *W0_, *W_, *vn_, *qn_, *lam_, *theta_, *gap_, *resid_, *Rq_, *Rv_, *tw_, *dtw_, *Eq_, *Ev_, *fx_, *fu_;
    int *mode_, *jflags_;
    Stats* stats_;

    template <class T> T* keep(T* p) { owned_.push_back((void*)p); return p; }
    S* buf(size_t n) { return keep(detail::dalloc<S>(n)); }
    int* ibuf(size_t n) { return keep(detail::dalloc<int>(n)); }
    Ccs ccs_dev(int rows, int cols, const std::vector<int>& colptr, const std::vector<int>& rowidx) {
        Ccs c; c.rows = rows; c.cols = cols; c.nnz = (int)rowidx.size();
        c.colptr = keep(detail::dupload<int>(colptr)); c.rowidx = keep(detail::dupload<int>(rowidx));
        return c;
    }
    Ccs ccs(int plan, int out) { const OutRec& r = outs_[plan][out]; return ccs_dev(r.rows, r.cols, r.colptr, r.rowidx); }
    // one plan launch with the inputs matched by name (the manifest's input order), pointers by value
    int run(int k, int B, std::initializer_list<std::pair<const char*, const S*>> ins, std::initializer_list<S*> outs, cudaStream_t st) {
        const cusadi2::Scalar* hin[CUSADI2_MAX_ARGS];
        cusadi2::Scalar* hout[CUSADI2_MAX_ARGS];
        const std::vector<std::string>& nm = in_names_[k];
        if (nm.size() > CUSADI2_MAX_ARGS || outs.size() > CUSADI2_MAX_ARGS || (int)outs.size() != progs_[k]->n_out())
            return (int)cudaErrorInvalidValue;
        for (size_t a = 0; a < nm.size(); ++a) {
            hin[a] = nullptr;
            for (const auto& kv : ins) if (nm[a] == kv.first) hin[a] = (const cusadi2::Scalar*)kv.second;
            if (!hin[a]) return (int)cudaErrorInvalidValue;
        }
        size_t i = 0;
        for (S* o : outs) hout[i++] = (cusadi2::Scalar*)o;
        return progs_[k]->evaluate_ptrs(hin, hout, B, st);
    }
};

}  // namespace cusadi2_hard_contact
#endif  // CUSADI2_HARD_CONTACT_NO_DRIVER
