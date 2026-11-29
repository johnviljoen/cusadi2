"""The hard-contact CUDA kernels (cusadi2_hard_contact.h, driven through examples/hard_contact/hc_lib.cu with ctypes)
against the NumPy oracle of the whole step (cuddp/tests/oracles/hard_step.py: HardStep.step / HardStep.jacobian) on
the Unitree Go2 (feet FL FR RL RR, dt 0.025), in double precision. Run with -s to see the measured errors.

    cd ~/code/cuddp && uv run pytest ../cusecmpc/cusadi2-hard-contact/tests/test_hard_contact_kernel.py -s -q

- forward: v_next, q_next, impulses, modes, slip angles, gaps over 240 states (standing, in the air, random
  perturbations with open / stick / slide mixes, a ground height h per instance) in ONE batch;
- derivative: fx, fu at rho = 0, 1e-3, 1e-1, 2.0 at the STRICT solution vs HardStep.jacobian;
- batching / determinism: a state alone == the same state in a mixed batch, two runs, the active mask (bitwise);
- the per-contact conditions (contact_solve.own_conditions) on the kernel's impulses;
- the capacity-overflow flag and the singular-system flag;
- CUDA graph capture of step + jacobian == direct launches (bitwise).
The NCP ADMM solver (HardStepOptions.solver = SOLVER_ADMM, test_admm_*): the solve alone vs contact_solve.ncp_admm and
Pinocchio; the whole step and its derivative vs HardStep.step / jacobian with solver="admm"; determinism; agreement with
Gauss-Seidel where no contact slides (and the size of the difference where one does); the non-convergence flag.
The RELAXED forward model (HardStepOptions.forward = FORWARD_RELAXED, test_relaxed_*): the whole step vs
HardStep.step(forward="relaxed", rho) and the derivative kernel at its solution vs HardStep.jacobian(rho), rho 1e-3, 0.1,
2; gate 5 against finite differences of the kernel's own relaxed step; determinism and the rho = 0 fallback; the solve
alone vs contact_solve.relaxed_gs (incl. the problems without a fixed point); timing next to the strict step.
"""
import json
import os
import shutil
import sys

import numpy as np
import pytest

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
mujoco = pytest.importorskip("mujoco")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples", "hard_contact"))
ORACLES = "/home/jovi/code/cuddp/tests/oracles"
sys.path.insert(0, ORACLES)

import hard_contact as hc  # noqa: E402

GO2 = "/home/jovi/code/mpc_guided_rl/mpc_guided_rl/go2/robot_def/go2.xml"
GEOMS = ["FL", "FR", "RL", "RR"]
DT = 0.025
MARGIN = 0.1
RHOS = (0.0, 1e-3, 1e-1, 2.0)
FLAG_OVERFLOW, FLAG_NOT_CONVERGED, FLAG_SLIDE_FALLBACK, FLAG_M_NOT_SPD, FLAG_SINGULAR, FLAG_INVALID_STEP = 1, 2, 4, 8, 16, 32

pytestmark = [
    pytest.mark.skipif(not os.path.exists(GO2), reason="no Go2 xml"),
    pytest.mark.skipif(not os.path.exists(os.path.join(ORACLES, "hard_step.py")), reason="no oracle"),
    pytest.mark.skipif(hc.find_nvcc() is None, reason="nvcc not found"),
]


# ----------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def oracle():
    from hard_step import HardStep
    return HardStep(GO2, GEOMS, DT)


@pytest.fixture(scope="module")
def plan_dir():
    return hc.plans_for(GO2, GEOMS, DT)


@pytest.fixture(scope="module")
def lib_path():
    return hc.build_lib()


@pytest.fixture(scope="module")
def lib(lib_path, plan_dir):
    L = hc.HardStepLib(lib_path, plan_dir, max_batch=512, margin=MARGIN)
    yield L
    L.close()


def make_states(oracle, seed=0):
    """240 states: 20 standing, 20 in the air, 200 random perturbations (half with larger velocities); h per instance."""
    rng = np.random.default_rng(seed)
    qh = np.array([0, 0, 0.27, 1, 0, 0, 0] + [0, 0.9, -1.8] * 4, float)
    qh[2] -= min(c["phi"] for c in oracle.contacts(qh))                  # feet on the ground (h = 0)
    Q, V, U, H, kind = [], [], [], [], []
    for i in range(20):                                                   # standing, at rest, on ground at height h
        h = rng.uniform(-0.3, 0.3)
        q = qh.copy(); q[2] += h
        Q.append(q); V.append(np.zeros(18)); U.append(np.zeros(12) if i % 2 == 0 else 0.5 * rng.normal(size=12)); H.append(h)
        kind.append("standing")
    for i in range(20):                                                   # in the air
        h = rng.uniform(-0.3, 0.3)
        q = oracle.integrate(qh, np.r_[0, 0, 0, 0.1 * rng.normal(size=3), 0.15 * rng.normal(size=12)])
        q[2] += h + rng.uniform(0.15, 0.5)
        Q.append(q); V.append(0.3 * rng.normal(size=18)); U.append(3 * rng.normal(size=12)); H.append(h)
        kind.append("air")
    for i in range(200):                                                  # random perturbations
        h = rng.uniform(-0.3, 0.3)
        q = oracle.integrate(qh, np.r_[0, 0, 0, 0.1 * rng.normal(size=3), 0.15 * rng.normal(size=12)])
        q[2] -= np.median([c["phi"] for c in oracle.contacts(q)])
        q[2] += h + rng.uniform(-0.005, 0.01)
        vs = 0.5 if i % 2 == 0 else 1.2
        Q.append(q); V.append(vs * rng.normal(size=18))
        U.append((i % 3 == 1) * np.array([0, 2.0, -6.0] * 4) + 3 * rng.normal(size=12)); H.append(h)
        kind.append("random")
    return np.array(Q), np.array(V), np.array(U), np.array(H), kind


@pytest.fixture(scope="module")
def states(oracle):
    return make_states(oracle)


@pytest.fixture(scope="module")
def oracle_steps(oracle, states):
    Q, V, U, H, _ = states
    return [oracle.step(Q[b], V[b], U[b], H[b]) for b in range(len(Q))]


@pytest.fixture(scope="module")
def kernel_out(lib, states):
    """One batch: step, then jacobian at each rho (at the same strict solution)."""
    Q, V, U, H, _ = states
    B = len(Q)
    out = {}
    for rho in RHOS:
        o = lib.step_and_jacobian(Q, V, U, h=H, rho=np.full(B, rho))
        out[rho] = o
    return out


def rel(a, b):
    return float(np.abs(a - b).max() / max(1.0, np.abs(b).max()))


def angle_diff(a, b):
    d = np.mod(a - b + np.pi, 2 * np.pi) - np.pi
    return np.abs(d)


# ----------------------------------------------------------------------------------------------- forward
def test_forward_vs_oracle(oracle, states, oracle_steps, kernel_out):
    Q, V, U, H, kind = states
    o = kernel_out[0.0]
    B = len(Q)
    assert (o["flags"] & ~FLAG_SLIDE_FALLBACK == 0).all(), np.unique(o["flags"])
    # the oracle solves over ALL pairs; the kernel over the candidates (gap < margin): equal iff every non-candidate is
    # open in the oracle (checked, not assumed)
    mode_ref = np.array([s["mode"] for s in oracle_steps])
    gap_ref = np.array([s["phi"] for s in oracle_steps])
    assert (mode_ref[gap_ref >= MARGIN] == 0).all()
    np.testing.assert_array_equal(o["n_active"], (gap_ref < MARGIN).sum(1))
    errs = {k: 0.0 for k in ("v_next", "q_next", "lam", "gap", "theta")}
    mode_mismatch = []
    for b in range(B):
        s = oracle_steps[b]
        errs["v_next"] = max(errs["v_next"], rel(o["v_next"][b], s["v_next"]))
        errs["q_next"] = max(errs["q_next"], rel(o["q_next"][b], s["q_next"]))
        errs["lam"] = max(errs["lam"], rel(o["lam"][b], s["lam"]))
        errs["gap"] = max(errs["gap"], rel(o["gap"][b], s["phi"]))
        if not np.array_equal(o["mode"][b], s["mode"]):
            mode_mismatch.append(b)
        sl = (s["mode"] == 2) & (o["mode"][b] == 2)
        if sl.any():
            errs["theta"] = max(errs["theta"], float(angle_diff(o["theta"][b][sl], s["theta"][sl]).max()))
    counts = np.bincount(mode_ref.ravel(), minlength=3)
    iters_k, iters_o = o["iters"], np.array([s["iters"] for s in oracle_steps])
    print(f"\n[forward] {B} states ({kind.count('standing')} standing, {kind.count('air')} air, {kind.count('random')} random), "
          f"h in [{H.min():.2f}, {H.max():.2f}]; contact modes open/stick/slide = {counts.tolist()}; "
          f"states with a slide: {int((mode_ref == 2).any(1).sum())}")
    print("[forward] max rel err: " + "  ".join(f"{k} {v:.2e}" for k, v in errs.items()) + "  (theta: abs, rad)")
    print(f"[forward] mode mismatches: {len(mode_mismatch)}; GS iterations kernel == oracle in {int((iters_k == iters_o).sum())}/{B}; "
          f"fallback scans used: {int(((o['flags'] & FLAG_SLIDE_FALLBACK) != 0).sum())}")
    assert counts.min() >= 50, counts
    assert not mode_mismatch, mode_mismatch
    for k in ("v_next", "q_next", "lam", "gap", "theta"):
        assert errs[k] <= 1e-8, (k, errs[k])


# ----------------------------------------------------------------------------------------------- derivative
def test_derivative_vs_oracle(oracle, states, oracle_steps, kernel_out):
    Q, V, U, H, _ = states
    B = len(Q)
    for rho in RHOS:
        o = kernel_out[rho]
        assert (o["jflags"] == 0).all(), (rho, np.unique(o["jflags"]))
        ex = eu = 0.0
        for b in range(B):
            fx, fu, _ = oracle.jacobian(Q[b], V[b], U[b], oracle_steps[b], rho)
            ex, eu = max(ex, rel(o["fx"][b], fx)), max(eu, rel(o["fu"][b], fu))
        print(f"\n[derivative] rho {rho:g}: max rel err fx {ex:.2e}  fu {eu:.2e}  over {B} states", end="")
        assert ex <= 1e-7 and eu <= 1e-7, (rho, ex, eu)
    print()


# ----------------------------------------------------------------------------------------------- conditions
def test_own_conditions(oracle, oracle_steps, kernel_out):
    """G, g over all four pairs from the oracle (the kernel's non-candidates are open with zero impulse)."""
    from contact_solve import own_conditions
    o = kernel_out[0.0]
    worst = dict(open=0.0, stick=0.0, slide_vn=0.0, slide_cone=0.0, slide_stationarity=0.0)
    for b, s in enumerate(oracle_steps):
        c = own_conditions(s["G"], s["g"], oracle.mu, o["lam"][b], o["mode"][b])
        for k in worst:
            worst[k] = max(worst[k], c[k])
    print("\n[conditions] max over states: " + "  ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    for k in ("open", "stick", "slide_vn", "slide_cone"):
        assert worst[k] < 1e-8, (k, worst[k])
    assert worst["slide_stationarity"] < 1e-5


# ----------------------------------------------------------------------------------------------- batching / determinism
def test_batching_and_determinism(lib, states):
    Q, V, U, H, _ = states
    B = len(Q)
    rho = np.full(B, 1e-1)
    full1 = lib.step_and_jacobian(Q, V, U, h=H, rho=rho)
    full2 = lib.step_and_jacobian(Q, V, U, h=H, rho=rho)
    keys = ("q_next", "v_next", "lam", "mode", "theta", "gap", "stats", "resid", "W", "fx", "fu", "jflags")
    for k in keys:
        assert np.array_equal(full1[k], full2[k], equal_nan=True), k
    picks = [0, 25, 47, 100, 177, 239]
    for b in picks:
        one = lib.step_and_jacobian(Q[b:b + 1], V[b:b + 1], U[b:b + 1], h=H[b:b + 1], rho=rho[b:b + 1])
        for k in keys:
            assert np.array_equal(one[k][0], full1[k][b], equal_nan=True), (b, k)
    # a different mixed batch: the same states in reverse order, interleaved with others
    perm = np.random.default_rng(3).permutation(B)
    mix = lib.step_and_jacobian(Q[perm], V[perm], U[perm], h=H[perm], rho=rho[perm])
    for k in keys:
        assert np.array_equal(mix[k], full1[k][perm], equal_nan=True), k
    # the active mask: inactive instances are skipped by the kernels, active ones are unchanged
    act = (np.arange(B) % 3 != 0).astype(np.int32)
    lib.upload(Q, V, U, H, None, act, rho)
    lib.run(3)
    m = lib.download()
    for k in keys:
        if k in ("q_next",):                      # the integrate plan has no mask: it runs on every instance
            continue
        assert np.array_equal(m[k][act == 1], full1[k][act == 1], equal_nan=True), k
    print(f"\n[batching] two runs, {len(picks)} states alone vs in the batch, a permuted batch and the active mask: bitwise equal")


# ----------------------------------------------------------------------------------------------- graph capture
def test_graph_capture_matches_direct(lib, states):
    Q, V, U, H, _ = states
    B = len(Q)
    rho = np.where(np.arange(B) % 2 == 0, 0.0, 1e-3)
    d = lib.step_and_jacobian(Q, V, U, h=H, rho=rho, graph=False)
    g = lib.step_and_jacobian(Q, V, U, h=H, rho=rho, graph=True)
    g2 = lib.step_and_jacobian(Q, V, U, h=H, rho=rho, graph=True)        # replay of the cached graph
    for k in d:
        assert np.array_equal(d[k], g[k], equal_nan=True), k
        assert np.array_equal(d[k], g2[k], equal_nan=True), k
    print("\n[graph] step + jacobian captured in one CUDA graph == direct launches (bitwise), replayed twice")


# ----------------------------------------------------------------------------------------------- flags
def test_capacity_overflow_flag(lib_path, plan_dir, states, kernel_out):
    Q, V, U, H, _ = states
    B = len(Q)
    L2 = hc.HardStepLib(lib_path, plan_dir, max_batch=B, margin=MARGIN, cap=2)
    try:
        o = L2.step_and_jacobian(Q, V, U, h=H, rho=np.zeros(B))
    finally:
        L2.close()
    ref = kernel_out[0.0]
    over = ref["n_active"] > 2
    assert over.any() and (~over).any()
    assert ((o["flags"] & FLAG_OVERFLOW) != 0).tolist() == over.tolist()
    np.testing.assert_array_equal(o["n_active"], ref["n_active"])            # the true count is reported
    assert np.isnan(o["v_next"][over]).all() and np.isnan(o["lam"][over]).all()
    assert ((o["jflags"][over] & FLAG_INVALID_STEP) != 0).all() and np.isnan(o["fx"][over]).all()
    for k in ("v_next", "lam", "mode", "theta", "gap", "fx", "fu"):         # under capacity: same result as cap = 4
        assert np.array_equal(o[k][~over], ref[k][~over]), k
    print(f"\n[overflow] cap 2: {int(over.sum())}/{B} instances flagged (NaN outputs, derivative INVALID_STEP), "
          f"the other {int((~over).sum())} bitwise equal to cap 4")


def test_singular_flag_with_redundant_contact(lib_path, plan_dir, oracle, states):
    """A scene with pair 0 (FL on the ground) listed twice: two identical contacts. At rho = 0 the system of a state
    with FL closed is singular and must be flagged; the forward step is unaffected (the impulses of the two copies
    sum to the oracle's FL impulse)."""
    Q, V, U, H, kind = states
    tmp = os.path.join(hc.cache_root(), "plans_dup_pair")
    os.makedirs(tmp, exist_ok=True)
    man = json.load(open(os.path.join(plan_dir, "manifest.json")))
    man["scene"]["pairs"] = man["scene"]["pairs"] + [man["scene"]["pairs"][0]]
    man["scene"]["pair_mu"] = man["scene"]["pair_mu"] + [man["scene"]["pair_mu"][0]]
    json.dump(man, open(os.path.join(tmp, "manifest.json"), "w"))
    idx = [i for i, k in enumerate(kind) if k == "standing"][:6] + [i for i, k in enumerate(kind) if k == "air"][:3]
    L2 = hc.HardStepLib(lib_path, tmp, max_batch=len(idx), margin=MARGIN)
    try:
        assert L2.npair == 5
        o = L2.step_and_jacobian(Q[idx], V[idx], U[idx], h=H[idx], rho=np.zeros(len(idx)))
        o2 = L2.step_and_jacobian(Q[idx], V[idx], U[idx], h=H[idx], rho=np.full(len(idx), 1e-1))
    finally:
        L2.close()
    closed0 = (o["mode"][:, 0] != 0) | (o["mode"][:, 4] != 0)
    sing = (o["jflags"] & FLAG_SINGULAR) != 0
    print(f"\n[singular] duplicated FL pair: modes {o['mode'].tolist()}; rho 0 flags {o['jflags'].tolist()}; "
          f"rho 0.1 flags {o2['jflags'].tolist()}")
    assert closed0[:6].all() and not closed0[6:].any()
    assert sing.tolist() == closed0.tolist()
    assert np.isnan(o["fx"][sing]).all()
    for j, b in enumerate(idx):
        s = oracle.step(Q[b], V[b], U[b], H[b])
        assert rel(o["v_next"][j], s["v_next"]) < 1e-8
        lam = o["lam"][j].reshape(5, 3)
        assert rel(lam[0] + lam[4], s["lam"][:3]) < 1e-8


# ----------------------------------------------------------------------------------------------- the solve alone
def random_problems(n=240, seed=0, mu=0.8):
    """test_contact_solve.py's generator: 4 contacts, G = J M^-1 J^T from random J (12 x 18) and SPD M, closing normals."""
    from test_contact_solve import problem
    rng = np.random.default_rng(seed)
    Gs, gs = [], []
    for _ in range(n):
        G, g = problem(rng, tangential=rng.choice([0.0, 0.05, 0.3, 1.0]))
        Gs.append(G); gs.append(g)
    return np.array(Gs), np.array(gs), np.full((n, 4), mu)


@pytest.mark.parametrize("force_scan", [False, True], ids=["bracketing", "forced_scan"])
def test_solve_kernel_vs_per_contact_gs(lib_path, force_scan):
    """The kernel's per-contact Gauss-Seidel (bracketing + bisection, or the fallback scan forced) vs the oracle's
    per_contact_gs (scan + root finder) on the harder random problems of test_contact_solve.py."""
    from contact_solve import own_conditions, per_contact_gs
    G, g, mu = random_problems()
    lam, mode, theta, iters, resid, flags = hc.solve_contacts(lib_path, G, g, mu, force_scan=force_scan)
    e_lam = e_th = 0.0
    mism, it_eq = [], 0
    worst = dict(open=0.0, stick=0.0, slide_vn=0.0, slide_cone=0.0, slide_stationarity=0.0)
    for b in range(len(G)):
        lr, mr, tr, ir = per_contact_gs(G[b], g[b], mu[b], tol=1e-13, max_iter=5000)
        if not np.array_equal(mr, mode[b]):
            mism.append(b)
            continue
        e_lam = max(e_lam, rel(lam[b], lr))
        sl = mr == 2
        if sl.any():
            e_th = max(e_th, float(angle_diff(theta[b][sl], tr[sl]).max()))
        it_eq += int(ir == iters[b])
        c = own_conditions(G[b], g[b], mu[b], lam[b], mode[b])
        for k in worst:
            worst[k] = max(worst[k], c[k])
    nslide = int((mode == 2).sum())
    print(f"\n[solve {'forced scan' if force_scan else 'bracketing'}] {len(G)} problems, {nslide} sliding contacts; "
          f"mode mismatches {len(mism)}; max rel err lam {e_lam:.2e}, theta {e_th:.2e} rad; iterations equal {it_eq}; "
          f"not converged {int(((flags & FLAG_NOT_CONVERGED) != 0).sum())}; fallback used in "
          f"{int(((flags & FLAG_SLIDE_FALLBACK) != 0).sum())}; iterations median {np.median(iters):.0f} max {iters.max()}")
    print("[solve] own conditions: " + "  ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    assert nslide >= 50
    assert not mism, mism
    assert e_lam <= 1e-8 and e_th <= 1e-8
    assert (flags & FLAG_NOT_CONVERGED == 0).all()
    if force_scan:
        assert ((flags & FLAG_SLIDE_FALLBACK) != 0).sum() >= 20
    for k in ("open", "stick", "slide_vn", "slide_cone"):
        assert worst[k] < 1e-8, k
    assert worst["slide_stationarity"] < 1e-5


def test_forward_with_forced_fallback_scan(lib_path, plan_dir, states, oracle_steps):
    """The whole step with every slipping sub-problem solved by the fallback scan still matches the oracle."""
    Q, V, U, H, _ = states
    B = len(Q)
    L2 = hc.HardStepLib(lib_path, plan_dir, max_batch=B, margin=MARGIN, force_scan=True)
    try:
        o = L2.step(Q, V, U, h=H)
    finally:
        L2.close()
    has_slide = np.array([(s["mode"] == 2).any() for s in oracle_steps])
    used = (o["flags"] & FLAG_SLIDE_FALLBACK) != 0
    assert used[has_slide].all()                 # (also set when a contact slid only in an intermediate iteration)
    ev = max(rel(o["v_next"][b], s["v_next"]) for b, s in enumerate(oracle_steps))
    el = max(rel(o["lam"][b], s["lam"]) for b, s in enumerate(oracle_steps))
    assert all(np.array_equal(o["mode"][b], s["mode"]) for b, s in enumerate(oracle_steps))
    print(f"\n[forward forced scan] {int(used.sum())} states used the scan ({int(has_slide.sum())} end with a slide); max rel err v_next {ev:.2e}  lam {el:.2e}")
    assert ev <= 1e-8 and el <= 1e-8


# ----------------------------------------------------------------------------------------------- the NCP ADMM solver
# NcpADMM (HardStepOptions.solver = SOLVER_ADMM) against contact_solve.ncp_admm (its NumPy twin) and Pinocchio's
# ADMMContactSolver; the whole step against HardStep.step(solver="admm"). The ADMM library takes margin = inf so that the
# kernel solves over every pair, as the oracle does (ADMM's iterates depend on the whole G, not only on the closed rows).
ADMM_TOL = 1e-10


@pytest.fixture(scope="module")
def lib_admm(lib_path, plan_dir):
    L = hc.HardStepLib(lib_path, plan_dir, max_batch=512, margin=float("inf"), solver="admm", admm_tol=ADMM_TOL)
    yield L
    L.close()


@pytest.fixture(scope="module")
def oracle_steps_admm(oracle, states):
    Q, V, U, H, _ = states
    return [oracle.step(Q[b], V[b], U[b], H[b], solver="admm", admm_tol=ADMM_TOL) for b in range(len(Q))]


@pytest.fixture(scope="module")
def kernel_out_admm(lib_admm, states):
    Q, V, U, H, _ = states
    B = len(Q)
    return {rho: lib_admm.step_and_jacobian(Q, V, U, h=H, rho=np.full(B, rho)) for rho in RHOS}


def test_admm_solve_kernel_vs_numpy_and_pinocchio(lib_path, oracle, oracle_steps_admm):
    """The solve alone on the random problems and on the Go2 Delassus problems (G, g of the 240 states, all pairs):
    kernel vs ncp_admm at the same tolerance (same algorithm: same impulses, modes, iterations, refactorisations), and
    kernel vs Pinocchio with both at the absolute tolerance 1e-11."""
    from contact_solve import SLIDE, ncp_admm, ncp_residual, pinocchio_admm
    Gr, gr, mur = random_problems()
    Gg = np.array([s["G"] for s in oracle_steps_admm]); gg = np.array([s["g"] for s in oracle_steps_admm])
    mug = np.tile(oracle.mu, (len(Gg), 1))
    for name, G, g, mu in (("random", Gr, gr, mur), ("go2", Gg, gg, mug)):
        B = len(G)
        ref = np.zeros(B, np.int32)
        lam, mode, theta, iters, resid, flags = hc.solve_contacts(lib_path, G, g, mu, solver="admm", admm_tol=ADMM_TOL,
                                                                  refactors=ref)
        assert (flags == 0).all(), np.unique(flags)
        e_np, mism, it_eq, rf_eq, e_th = [], [], 0, 0, 0.0
        for b in range(B):
            r = ncp_admm(G[b], g[b], mu[b], tol=ADMM_TOL, max_iter=2000)
            e_np.append(rel(lam[b], r["lam"]))
            if not np.array_equal(mode[b], r["mode"]):
                mism.append(b)
            sl = (mode[b] == SLIDE) & (r["mode"] == SLIDE)
            if sl.any():
                e_th = max(e_th, float(angle_diff(theta[b][sl], r["theta"][sl]).max()))
            it_eq += int(iters[b] == r["iters"]); rf_eq += int(ref[b] == r["refactors"])
        lam11, mode11, _, it11, _, fl11 = hc.solve_contacts(lib_path, G, g, mu, solver="admm", admm_tol=1e-11,
                                                            admm_max_iter=100000)
        assert (fl11 == 0).all()
        sl11 = (mode11 == SLIDE).any(1)
        e_pin, it_pin, ncp_k = np.zeros(B), np.zeros(B, int), np.zeros(B)
        for b in range(B):
            lp, ok, it_pin[b] = pinocchio_admm(G[b], g[b], mu[b], tol=1e-11)
            assert ok
            e_pin[b] = rel(lam11[b], lp)
            ncp_k[b] = max(ncp_residual(G[b], g[b], mu[b], lam11[b]).values())
        print(f"\n[admm solve {name}] {B} problems, {int((mode == SLIDE).sum())} sliding contacts; kernel vs ncp_admm "
              f"(tol {ADMM_TOL:g}): max rel lam {max(e_np):.2e}, theta {e_th:.2e} rad, mode mismatches {len(mism)}, "
              f"iterations equal {it_eq}/{B}, refactorisations equal {rf_eq}/{B}; iterations median {np.median(iters):.0f} "
              f"p90 {np.quantile(iters, 0.9):.0f} max {iters.max()}, refactorisations median {np.median(ref):.0f} max {ref.max()}")
        for lab, s in (("no sliding", ~sl11), ("sliding", sl11)):
            if s.any():
                print(f"[admm solve {name}] kernel (tol 1e-11) vs Pinocchio (tol 1e-11), {lab} ({int(s.sum())}): rel lam "
                      f"median {np.median(e_pin[s]):.2e} max {e_pin[s].max():.2e}; iterations equal "
                      f"{int((it11[s] == it_pin[s]).sum())}/{int(s.sum())}; kernel NCP residual max {ncp_k[s].max():.2e}")
        assert not mism, mism
        assert max(e_np) <= 1e-10 and e_th <= 1e-10
        assert e_pin.max() <= 1e-9
        assert ncp_k.max() <= 1e-8


def test_admm_forward_vs_oracle(oracle, states, oracle_steps_admm, kernel_out_admm):
    """The whole step with the ADMM solve vs HardStep.step(solver="admm") (ncp_admm substituted); the derivative kernel
    (unchanged: modes, impulses and slip angles of the forward solve, angle held fixed) vs HardStep.jacobian at the ADMM
    solution, rho 0, 1e-3, 1e-1, 2."""
    Q, V, U, H, kind = states
    B = len(Q)
    o = kernel_out_admm[0.0]
    assert (o["flags"] == 0).all(), np.unique(o["flags"])
    errs = {k: 0.0 for k in ("v_next", "q_next", "lam", "theta")}
    mism = []
    for b in range(B):
        s = oracle_steps_admm[b]
        for k in ("v_next", "q_next", "lam"):
            errs[k] = max(errs[k], rel(o[k][b], s[k]))
        if not np.array_equal(o["mode"][b], s["mode"]):
            mism.append(b)
        sl = (s["mode"] == 2) & (o["mode"][b] == 2)
        if sl.any():
            errs["theta"] = max(errs["theta"], float(angle_diff(o["theta"][b][sl], s["theta"][sl]).max()))
    mode_ref = np.array([s["mode"] for s in oracle_steps_admm])
    print(f"\n[admm forward] {B} states; modes open/stick/slide = {np.bincount(mode_ref.ravel(), minlength=3).tolist()}, "
          f"states with a slide {int((mode_ref == 2).any(1).sum())}; max rel err "
          + "  ".join(f"{k} {v:.2e}" for k, v in errs.items()) + f"; mode mismatches {len(mism)}; iterations median "
          f"{np.median(o['iters']):.0f} max {o['iters'].max()}")
    assert not mism, mism
    for k, v in errs.items():
        assert v <= 1e-8, (k, v)
    for rho in RHOS:
        o = kernel_out_admm[rho]
        assert (o["jflags"] == 0).all(), (rho, np.unique(o["jflags"]))
        ex = eu = 0.0
        for b in range(B):
            fx, fu, _ = oracle.jacobian(Q[b], V[b], U[b], oracle_steps_admm[b], rho)
            ex, eu = max(ex, rel(o["fx"][b], fx)), max(eu, rel(o["fu"][b], fu))
        print(f"[admm derivative] rho {rho:g}: max rel err fx {ex:.2e}  fu {eu:.2e}")
        assert ex <= 1e-7 and eu <= 1e-7, (rho, ex, eu)


def test_admm_batching_and_determinism(lib_admm, states, kernel_out_admm):
    """Bitwise: two runs, states alone vs in the batch, a permuted batch."""
    Q, V, U, H, _ = states
    B = len(Q)
    rho = np.full(B, 1e-1)
    full1 = lib_admm.step_and_jacobian(Q, V, U, h=H, rho=rho)
    full2 = lib_admm.step_and_jacobian(Q, V, U, h=H, rho=rho)
    keys = ("q_next", "v_next", "lam", "mode", "theta", "gap", "stats", "resid", "W", "fx", "fu", "jflags")
    for k in keys:
        assert np.array_equal(full1[k], full2[k], equal_nan=True), k
        if k not in ("fx", "fu", "jflags"):           # the forward outputs do not depend on rho
            assert np.array_equal(full1[k], kernel_out_admm[0.0][k], equal_nan=True), k
    picks = [0, 25, 47, 100, 177, 239]
    for b in picks:
        one = lib_admm.step_and_jacobian(Q[b:b + 1], V[b:b + 1], U[b:b + 1], h=H[b:b + 1], rho=rho[b:b + 1])
        for k in keys:
            assert np.array_equal(one[k][0], full1[k][b], equal_nan=True), (b, k)
    perm = np.random.default_rng(5).permutation(B)
    mix = lib_admm.step_and_jacobian(Q[perm], V[perm], U[perm], h=H[perm], rho=rho[perm])
    for k in keys:
        assert np.array_equal(mix[k], full1[k][perm], equal_nan=True), k
    print(f"\n[admm batching] two runs, {len(picks)} states alone vs in the batch, a permuted batch: bitwise equal")


def test_admm_vs_gauss_seidel_without_sliding(states, kernel_out, kernel_out_admm):
    """Where no contact slides in either solution the two solvers solve the same problem (DESIGN_NOTES split gates):
    same modes, impulses and next state. Where a contact slides, the difference (the MODEL difference) is reported."""
    Q = states[0]
    gs, ad = kernel_out[0.0], kernel_out_admm[0.0]
    no_slide = ~((gs["mode"] == 2).any(1) | (ad["mode"] == 2).any(1))
    same_mode = np.array([np.array_equal(gs["mode"][b], ad["mode"][b]) for b in range(len(Q))])
    e = lambda k, sel: [rel(ad[k][b], gs[k][b]) for b in np.flatnonzero(sel)]   # noqa: E731
    el, ev = e("lam", no_slide), e("v_next", no_slide)
    sl = ~no_slide
    print(f"\n[admm vs gs] {int(no_slide.sum())} states without a sliding contact: modes equal in "
          f"{int(same_mode[no_slide].sum())}; |lam| rel median {np.median(el):.2e} max {max(el):.2e}; v_next rel median "
          f"{np.median(ev):.2e} max {max(ev):.2e}")
    ls, vs = e("lam", sl), e("v_next", sl)
    print(f"[admm vs gs] {int(sl.sum())} states with a sliding contact (either solver; MODEL difference, reported): |lam| rel "
          f"median {np.median(ls):.2e} p90 {np.quantile(ls, 0.9):.2e} max {max(ls):.2e}; v_next rel median "
          f"{np.median(vs):.2e} max {max(vs):.2e}")
    assert no_slide.sum() >= 50
    assert same_mode[no_slide].all()
    assert max(el) <= 1e-7 and max(ev) <= 1e-7


def test_admm_not_converged_flag(lib_path, plan_dir, states, kernel_out_admm):
    """An iteration cap below what the solves need: FLAG_NOT_CONVERGED where the full solve needed more iterations, the
    last iterate returned (impulses finite and inside the friction cone), never a silent result."""
    Q, V, U, H, _ = states
    B = len(Q)
    L2 = hc.HardStepLib(lib_path, plan_dir, max_batch=B, margin=float("inf"), solver="admm", admm_tol=ADMM_TOL,
                        admm_max_iter=20)
    try:
        o = L2.step(Q, V, U, h=H)
    finally:
        L2.close()
    full = kernel_out_admm[0.0]
    need = full["iters"] > 20
    flagged = (o["flags"] & FLAG_NOT_CONVERGED) != 0
    lam = o["lam"].reshape(B, -1, 3)
    cone = np.hypot(lam[..., 0], lam[..., 1]) - 0.8 * lam[..., 2]
    print(f"\n[admm cap 20] {int(flagged.sum())}/{B} flagged NOT_CONVERGED ({int(need.sum())} need > 20 iterations); "
          f"max cone violation of the returned impulses {cone.max():.1e}")
    assert need.any() and (~need).any()
    assert flagged.tolist() == need.tolist()
    assert (o["iters"][flagged] == 20).all()
    assert np.isfinite(o["lam"]).all() and np.isfinite(o["v_next"]).all()
    assert cone.max() <= 1e-12
    for k in ("lam", "v_next", "mode", "theta"):
        assert np.array_equal(o[k][~need], full[k][~need]), k


# ----------------------------------------------------------------------------------------------- the RELAXED forward model
# HardStepOptions.forward = FORWARD_RELAXED (RelaxedGS: v_n lam_n = rho on every candidate's normal row, no open mode;
# Coulomb per contact given lam_n with the per-contact sliding rule) against HardStep.step(forward="relaxed", rho) (the
# oracle's relaxed_gs). margin = inf: every pair is a candidate (forces at a distance), as in the oracle and in cuddp.
RELAXED_RHOS = (1e-3, 1e-1, 2.0)
FLAG_RELAXED_AMBIGUOUS, FLAG_RELAXED_STRICT_FALLBACK, FLAG_RELAXED_SLIDE_CHOICE, FLAG_RELAXED_NO_DISSIPATIVE = 128, 256, 512, 1024


@pytest.fixture(scope="module")
def lib_relaxed(lib_path, plan_dir):
    L = hc.HardStepLib(lib_path, plan_dir, max_batch=512, margin=float("inf"), forward="relaxed")
    yield L
    L.close()


@pytest.fixture(scope="module")
def oracle_steps_relaxed(oracle, states):
    Q, V, U, H, _ = states
    return {rho: [oracle.step(Q[b], V[b], U[b], H[b], forward="relaxed", rho=rho) for b in range(len(Q))]
            for rho in RELAXED_RHOS}


@pytest.fixture(scope="module")
def kernel_out_relaxed(lib_relaxed, states):
    Q, V, U, H, _ = states
    B = len(Q)
    return {rho: lib_relaxed.step_and_jacobian(Q, V, U, h=H, rho=np.full(B, rho)) for rho in RELAXED_RHOS}


def test_relaxed_forward_vs_oracle(oracle, states, oracle_steps_relaxed, kernel_out_relaxed):
    """The whole relaxed step: v_next, q_next, impulses, modes, slip angles vs the oracle on the 240 states, rho 1e-3, 0.1,
    2; no open mode; v_n lam_n = rho on every pair (force at a distance: the 20 'air' states have lam_n = rho / v_n > 0)."""
    Q, V, U, H, kind = states
    B = len(Q)
    air = np.array([k == "air" for k in kind])
    for rho in RELAXED_RHOS:
        o, ref = kernel_out_relaxed[rho], oracle_steps_relaxed[rho]
        errs = {k: 0.0 for k in ("v_next", "q_next", "lam", "theta")}
        mism = []
        prod = 0.0
        for b in range(B):
            s = ref[b]
            for k in ("v_next", "q_next", "lam"):
                errs[k] = max(errs[k], rel(o[k][b], s[k]))
            if not np.array_equal(o["mode"][b], s["mode"]):
                mism.append(b)
            sl = (s["mode"] == 2) & (o["mode"][b] == 2)
            if sl.any():
                errs["theta"] = max(errs["theta"], float(angle_diff(o["theta"][b][sl], s["theta"][sl]).max()))
            vn = (s["G"] @ o["lam"][b] + s["g"])[2::3]
            prod = max(prod, float(np.abs(vn * o["lam"][b][2::3] - rho).max() / rho))
        modes = np.bincount(o["mode"].ravel(), minlength=3)
        lam_n_air = o["lam"][air][:, 2::3]
        fl = o["flags"]
        print(f"\n[relaxed forward rho {rho:g}] {B} states; kernel modes open/stick/slide {modes.tolist()}, states with a "
              f"slide {int((o['mode'] == 2).any(1).sum())}; max rel err " + "  ".join(f"{k} {v:.2e}" for k, v in errs.items())
              + f"; mode mismatches {len(mism)}; max |v_n lam_n - rho| / rho {prod:.1e}; air states lam_n min "
              f"{lam_n_air.min():.2e} max {lam_n_air.max():.2e}; iterations median {np.median(o['iters']):.0f} max "
              f"{o['iters'].max()}; flags: not converged {int(((fl & FLAG_NOT_CONVERGED) != 0).sum())}, two normal roots "
              f"{int(((fl & FLAG_RELAXED_AMBIGUOUS) != 0).sum())}, several dissipative slide roots "
              f"{int(((fl & FLAG_RELAXED_SLIDE_CHOICE) != 0).sum())}, none {int(((fl & FLAG_RELAXED_NO_DISSIPATIVE) != 0).sum())}",
              end="")
        assert modes[0] == 0
        assert (fl & (FLAG_NOT_CONVERGED | FLAG_OVERFLOW | FLAG_M_NOT_SPD | FLAG_RELAXED_STRICT_FALLBACK) == 0).all()
        assert not mism, mism
        for k, v in errs.items():
            assert v <= 1e-8, (rho, k, v)
        assert prod <= 1e-8 and (lam_n_air > 0).all()
    print()


def test_relaxed_derivative_vs_oracle(oracle, states, oracle_steps_relaxed, kernel_out_relaxed):
    """fx / fu of the derivative kernel (unchanged) after a relaxed step, same rho, vs HardStep.jacobian(rho) at the
    oracle's relaxed solution."""
    Q, V, U, H, _ = states
    B = len(Q)
    for rho in RELAXED_RHOS:
        o = kernel_out_relaxed[rho]
        assert (o["jflags"] == 0).all(), (rho, np.unique(o["jflags"]))
        ex = eu = 0.0
        for b in range(B):
            fx, fu, _ = oracle.jacobian(Q[b], V[b], U[b], oracle_steps_relaxed[rho][b], rho)
            ex, eu = max(ex, rel(o["fx"][b], fx)), max(eu, rel(o["fu"][b], fu))
        print(f"\n[relaxed derivative] rho {rho:g}: max rel err fx {ex:.2e}  fu {eu:.2e}  over {B} states", end="")
        assert ex <= 1e-7 and eu <= 1e-7, (rho, ex, eu)
    print()


def kernel_fd(L, oracle, q, v, u, h, rho, lam0, eps=1e-6):
    """Central differences of the KERNEL's relaxed step at one state: the 2 (2 nv + nu) perturbed states in one batch
    (warm-started from lam0, the base solution); returns J (2 nv, 2 nv + nu) and whether every perturbed step kept the
    modes of the base step."""
    nv, nu = oracle.nv, oracle.nu
    base = L.step(q[None], v[None], u[None], h=np.array([h]), rho=np.array([rho]), lam_warm=lam0[None])
    rows = []
    for j in range(2 * nv + nu):
        for sgn in (1.0, -1.0):
            dq, dv, du = np.zeros(nv), np.zeros(nv), np.zeros(nu)
            (dq if j < nv else dv if j < 2 * nv else du)[j % nv if j < 2 * nv else j - 2 * nv] = sgn * eps
            rows.append((oracle.integrate(q, dq), v + dv, u + du))
    n = len(rows)
    o = L.step(np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]),
               h=np.full(n, h), rho=np.full(n, rho), lam_warm=np.repeat(lam0[None], n, 0))
    same = bool((o["mode"] == base["mode"][0]).all())
    cols = [np.r_[oracle.difference(base["q_next"][0], o["q_next"][i]), o["v_next"][i] - base["v_next"][0]] for i in range(n)]
    J = np.stack([(cols[2 * j] - cols[2 * j + 1]) / (2 * eps) for j in range(2 * nv + nu)], axis=1)
    return J[:, :2 * nv], J[:, 2 * nv:], same, base


def test_relaxed_gate5_kernel_fd(lib_relaxed, oracle, states, kernel_out_relaxed):
    """GATE 5 at the kernel level: the derivative kernel at the relaxed solution vs central differences (eps 1e-6) of the
    kernel's own relaxed step, on a subset: states where no contact slides (gated, 1e-6, as the oracle gate) and states
    where one slides (the true step re-solves the slip angle, the Jacobian holds it: errors REPORTED, plus the
    oracle's frozen-mode differences at the kernel's solution, gated 1e-6)."""
    Q, V, U, H, kind = states
    lines, worst_ns, worst_fr = [], 0.0, 0.0
    for rho in RELAXED_RHOS:
        o = kernel_out_relaxed[rho]
        slides = (o["mode"] == 2).any(1)
        pick = list(np.flatnonzero(~slides)[:3]) + list(np.flatnonzero(slides)[:3])
        for b in pick:
            fx, fu, same, base = kernel_fd(lib_relaxed, oracle, Q[b], V[b], U[b], H[b], rho, o["lam"][b])
            ex, eu = rel(o["fx"][b], fx), rel(o["fu"][b], fu)
            msg = f"rho {rho:g} state {b} ({kind[b]}, modes {o['mode'][b].tolist()}, modes kept {same}): vs kernel FD fx {ex:.1e} fu {eu:.1e}"
            if not slides[b]:
                assert same
                worst_ns = max(worst_ns, ex, eu)
            else:
                gx, gu, (q0, v0, l0) = oracle.fd_frozen(Q[b], V[b], U[b], o["mode"][b], o["theta"][b], H[b], rho=rho,
                                                     lam0=o["lam"][b])
                fr = max(rel(o["fx"][b], gx), rel(o["fu"][b], gu))
                worst_fr = max(worst_fr, fr)
                msg += f"; vs oracle frozen-mode FD {fr:.1e} (frozen-step impulse vs kernel {rel(l0, o['lam'][b]):.1e})"
            lines.append(msg)
    print("\n[relaxed gate 5 kernel]\n  " + "\n  ".join(lines))
    print(f"[relaxed gate 5 kernel] no slide: max {worst_ns:.1e}; slide vs frozen-mode FD: max {worst_fr:.1e}")
    assert worst_ns <= 1e-6 and worst_fr <= 1e-6


def test_relaxed_determinism_and_fallback(lib_relaxed, lib_path, plan_dir, states, kernel_out_relaxed):
    """Bitwise: two runs, states alone vs in the batch, a permuted batch, a CUDA graph; rho = 0 slots of the relaxed
    library give exactly the strict step (margin inf) and FLAG_RELAXED_STRICT_FALLBACK."""
    Q, V, U, H, _ = states
    B = len(Q)
    rho = np.where(np.arange(B) % 3 == 0, 2.0, np.where(np.arange(B) % 3 == 1, 1e-1, 1e-3))
    keys = ("q_next", "v_next", "lam", "mode", "theta", "gap", "stats", "resid", "W", "fx", "fu", "jflags")
    full1 = lib_relaxed.step_and_jacobian(Q, V, U, h=H, rho=rho)
    full2 = lib_relaxed.step_and_jacobian(Q, V, U, h=H, rho=rho)
    gr = lib_relaxed.step_and_jacobian(Q, V, U, h=H, rho=rho, graph=True)
    for k in keys:
        assert np.array_equal(full1[k], full2[k], equal_nan=True), k
        assert np.array_equal(full1[k], gr[k], equal_nan=True), k
    sel = np.arange(B) % 3 == 0
    for k in keys:
        assert np.array_equal(full1[k][sel], kernel_out_relaxed[2.0][k][sel], equal_nan=True), k
    for b in [0, 25, 47, 100, 177, 239]:
        one = lib_relaxed.step_and_jacobian(Q[b:b + 1], V[b:b + 1], U[b:b + 1], h=H[b:b + 1], rho=rho[b:b + 1])
        for k in keys:
            assert np.array_equal(one[k][0], full1[k][b], equal_nan=True), (b, k)
    perm = np.random.default_rng(11).permutation(B)
    mix = lib_relaxed.step_and_jacobian(Q[perm], V[perm], U[perm], h=H[perm], rho=rho[perm])
    for k in keys:
        assert np.array_equal(mix[k], full1[k][perm], equal_nan=True), k
    # rho = 0: the strict solve
    L0 = hc.HardStepLib(lib_path, plan_dir, max_batch=B, margin=float("inf"))
    try:
        st = L0.step_and_jacobian(Q, V, U, h=H, rho=np.zeros(B))
    finally:
        L0.close()
    z = lib_relaxed.step_and_jacobian(Q, V, U, h=H, rho=np.zeros(B))
    assert (z["flags"] & FLAG_RELAXED_STRICT_FALLBACK != 0).all()
    for k in keys:
        a, b2 = z[k], st[k]
        if k == "stats":
            a, b2 = a.copy(), b2.copy()
            a[:, 2] &= ~FLAG_RELAXED_STRICT_FALLBACK
        assert np.array_equal(a, b2, equal_nan=True), k
    print("\n[relaxed determinism] two runs, a CUDA graph, 6 states alone, a permuted batch (mixed rho): bitwise equal; "
          "rho = 0: the strict step bitwise, flagged STRICT_FALLBACK")


def test_relaxed_solve_kernel_vs_oracle(lib_path):
    """RelaxedGS alone vs the oracle's relaxed_gs on the random problems (strong coupling, some normals opening), rho 1e-3,
    0.1, 2, both capped at 300 sweeps: same modes / impulses where both converge, and non-convergence flagged exactly
    where the oracle does not converge either (none with the tangential slide rule; problem 12 cycled under the
    earlier energy rule)."""
    from contact_solve import relaxed_gs
    G, g, mu = random_problems(n=120)
    for rho in RELAXED_RHOS:
        lam, mode, theta, iters, resid, flags = hc.solve_contacts(lib_path, G, g, mu, solver="relaxed", rho=rho, max_iter=300)
        nc_k = (flags & FLAG_NOT_CONVERGED) != 0
        e_lam, e_th, mism, nc_o, amb_o = 0.0, 0.0, [], [], 0
        for b in range(len(G)):
            lr, mr, tr, ir, ar, _ = relaxed_gs(G[b], g[b], mu[b], rho, tol=1e-13, max_iter=300)
            amb_o += int(ar.sum())
            if ir >= 300:
                nc_o.append(b)
                continue
            if not np.array_equal(mr, mode[b]):
                mism.append(b)
                continue
            e_lam = max(e_lam, rel(lam[b], lr))
            sl = mr == 2
            if sl.any():
                e_th = max(e_th, float(angle_diff(theta[b][sl], tr[sl]).max()))
        print(f"\n[relaxed solve rho {rho:g}] {len(G)} problems; kernel modes stick/slide {int((mode == 1).sum())}/"
              f"{int((mode == 2).sum())}; not converged (300 sweeps) kernel {np.flatnonzero(nc_k).tolist()} oracle {nc_o}; "
              f"mode mismatches {len(mism)}; max rel err lam {e_lam:.2e} theta {e_th:.2e} rad; ambiguous root: kernel "
              f"{int(((flags & FLAG_RELAXED_AMBIGUOUS) != 0).sum())} problems, oracle {amb_o} contacts; iterations median "
              f"{np.median(iters):.0f}", end="")
        assert (mode != 0).all()
        assert np.flatnonzero(nc_k).tolist() == nc_o
        assert not mism, mism
        assert e_lam <= 1e-8 and e_th <= 1e-8
    print()


def test_relaxed_timing(lib_path, plan_dir, states):
    """Iterations and step / jacobian time (ms, medians of hc_time) of the relaxed forward model next to the strict one,
    batch 21 / 672 / 4096 (the 240 states tiled), margin inf. Reported, not gated (needs an idle GPU)."""
    Q, V, U, H, _ = states
    rows = []
    for B in (21, 672, 4096):
        idx = np.arange(B) % len(Q)
        for fwd, rho in (("strict", 0.0), ("relaxed", 1e-3), ("relaxed", 1e-1), ("relaxed", 2.0)):
            L = hc.HardStepLib(lib_path, plan_dir, max_batch=B, margin=float("inf"), forward=fwd)
            try:
                o = L.step_and_jacobian(Q[idx], V[idx], U[idx], h=H[idx], rho=np.full(B, rho))
                t = L.time(n=20)
            finally:
                L.close()
            rows.append(f"B {B:5d} {fwd:8s} rho {rho:<6g} iterations median {np.median(o['iters']):4.0f} max {o['iters'].max():4d} | "
                        f"step {t['step_total']:7.3f} (forward kernel {t['forward_kernel']:7.3f}) jacobian {t['jac_total']:6.3f} ms")
            assert np.isfinite(o["v_next"]).all()
    print("\n[relaxed timing]\n  " + "\n  ".join(rows))
