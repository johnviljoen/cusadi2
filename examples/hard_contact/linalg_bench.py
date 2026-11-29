"""Own batched linear algebra (cusadi2_hard_contact.h device functions) vs padded cuBLAS / cuSOLVER batched routines,
on the actual linear-algebra inputs of the Go2 hard-contact step (240 states of tests/test_hard_contact_kernel.py).

    cd ~/code/cuddp && [LINALG_BENCH_DIR=<dir>] uv run python ../cusecmpc/cusadi2-hard-contact/examples/hard_contact/linalg_bench.py [n_rep]

(binary and data files go to $LINALG_BENCH_DIR, default <tmp>/cusadi2_linalg_bench; the existing harness's own build cache
is used for the forward / derivative kernels that produce the modes.)

1. Inputs (host): the forward GS kernel (HardStepLib, margin 0.1, rho 0) gives per state the candidate pairs (gap < margin),
   the closed pairs (mode != open), lam, theta, v_next; the oracle's CasADi functions (cuddp/tests/oracles/hard_step.py)
   give M, b0, the contact Jacobians and resid_jac / twist / twist_jac at that solution. From these, exactly as
   forward_kernel / derivative_kernel do: Jf (candidate rows), phi, and the derivative system A (3nc x 3nc over the CLOSED
   contacts) and Bm (3nc x N, N = 2 nv + nu = 48). Sanity: X + Y A^-1 Bm == the kernel's dv_next rows of fx / fu.
2. linalg_bench.cu (built here with the wheel nvcc, linked to the wheel cuBLAS / cuSOLVER) times both routes and dumps
   their results; agreement is checked here (own vs library vs NumPy).
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tests"))
sys.path.insert(0, "/home/jovi/code/cuddp/tests/oracles")

import hard_contact as hc  # noqa: E402
from test_hard_contact_kernel import DT, GEOMS, GO2, MARGIN, make_states  # noqa: E402

NV, NU, CAP = 18, 12, 4
R, N = 3 * CAP, 2 * NV + NU


def skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def make_inputs(out_dir):
    from hard_step import HardStep
    oracle = HardStep(GO2, GEOMS, DT)
    Q, V, U, H, _ = make_states(oracle)
    S = len(Q)
    lib = hc.HardStepLib(hc.build_lib(), hc.plans_for(GO2, GEOMS, DT), max_batch=S, margin=MARGIN)
    o = lib.step_and_jacobian(Q, V, U, h=H, rho=np.zeros(S))
    lib.close()
    assert (o["jflags"] == 0).all() and (o["flags"] & ~4 == 0).all()
    d = {k: np.zeros(s) for k, s in dict(M=(S, NV, NV), b0=(S, NV), v=(S, NV), Jf=(S, R, NV), phi=(S, CAP),
                                         A=(S, R, R), Bm=(S, R, N)).items()}
    ncf, ncd = np.zeros(S, np.int32), np.zeros(S, np.int32)
    ext = dict(X=np.zeros((S, NV, N)), Y=[], Jd=[])
    sanity = 0.0
    for b in range(S):
        q, v, u, h = Q[b], V[b], U[b], H[b]
        M = oracle._call("mass", q)[0]
        b0 = oracle._call("resid", q, v, v, u, np.zeros(6 * oracle.nb))[0].ravel()
        cons = oracle.contacts(q, h)
        cand = [k for k in range(CAP) if o["gap"][b, k] < MARGIN]
        closed = [k for k in range(CAP) if o["mode"][b, k] != 0]
        d["M"][b], d["b0"][b], d["v"][b] = M, b0, v
        ncf[b] = len(cand)
        for c, k in enumerate(cand):
            d["Jf"][b, 3 * c:3 * c + 3] = cons[k]["Jc"]
            d["phi"][b, c] = cons[k]["phi"]
        # derivative system over the closed contacts (derivative_kernel / derivative_rows, rho = 0)
        nc = ncd[b] = len(closed)
        r = 3 * nc
        lam_all, vn = o["lam"][b], o["v_next"][b]
        cc = [cons[k] for k in closed]
        lam = np.concatenate([lam_all[3 * k:3 * k + 3] for k in closed]) if nc else np.zeros(0)
        W = oracle.wrench(cc, lam)
        Rq, Rv = oracle._call("resid_jac", q, v, vn, u, W)
        tw = oracle._call("twist", q, vn)[0].reshape(oracle.nb, 6)
        dtw = oracle._call("twist_jac", q, vn)[0].reshape(oracle.nb, 6, NV)
        Eq, Ev = oracle._call("integrate_jac", q, vn)
        Kgeo = np.zeros((NV, NV))
        Vq = np.zeros((r, NV))
        for c, k in enumerate(cc):
            f = k["T"].T @ lam[3 * c:3 * c + 3]
            Kgeo += k["Jang"].T @ skew(f) @ skew(k["Ro"]) @ k["Jang"]
            Vq[3 * c:3 * c + 3] = k["T"] @ (dtw[k["b"], :3] - skew(k["a"]) @ dtw[k["b"], 3:]
                                            - skew(tw[k["b"], 3:]) @ skew(k["Ro"]) @ k["Jang"])
            Vq[3 * c + 2] += k["Jc"][2] / DT
        rhs1 = np.concatenate([-(Rq - Kgeo / DT), -Rv, oracle.ST], axis=1)
        X = DT * np.linalg.solve(M, rhs1)
        Jd = np.concatenate([k["Jc"] for k in cc]) if nc else np.zeros((0, NV))
        Y = np.linalg.solve(M, Jd.T)
        A, Bm = np.zeros((r, r)), np.zeros((r, N))
        for i in range(r):
            c, a = divmod(i, 3)
            k = closed[c]
            if a < 2 and o["mode"][b, k] == 2:
                th = o["theta"][b, k]
                A[i, i] = 1.0
                A[i, 3 * c + 2] -= oracle.mu[k] * (np.cos(th) if a == 0 else np.sin(th))
            else:
                A[i] = Jd[i] @ Y
                Bm[i] = -(Jd[i] @ X)
                Bm[i, :NV] -= Vq[i]
        d["A"][b, :r, :r], d["Bm"][b, :r] = A, Bm
        if nc:
            dvn = X + Y @ np.linalg.solve(A, Bm)
        else:
            dvn = X
        ker = np.concatenate([o["fx"][b, NV:], o["fu"][b, NV:]], axis=1)
        sanity = max(sanity, float(np.abs(dvn - ker).max() / max(1.0, np.abs(ker).max())))
    os.makedirs(out_dir, exist_ok=True)
    for k, a in d.items():
        a.astype(np.float64).tofile(os.path.join(out_dir, k + ".bin"))
    ncf.tofile(os.path.join(out_dir, "ncf.bin"))
    ncd.tofile(os.path.join(out_dir, "ncd.bin"))
    print(f"inputs: {S} states; candidate contacts per state {np.bincount(ncf, minlength=5).tolist()} (count of 0..4); "
          f"closed contacts {np.bincount(ncd, minlength=5).tolist()}; modes open/stick/slide over all pairs "
          f"{np.bincount(o['mode'].ravel(), minlength=3).tolist()}")
    print(f"sanity: host X + Y A^-1 Bm vs the derivative kernel's dv_next rows of [fx fu]: max rel diff {sanity:.2e}")
    return d, ncf, ncd


def work_dir():
    """Build output and data files: $LINALG_BENCH_DIR, default <tmp>/cusadi2_linalg_bench."""
    d = os.environ.get("LINALG_BENCH_DIR", os.path.join(tempfile.gettempdir(), "cusadi2_linalg_bench"))
    os.makedirs(d, exist_ok=True)
    return d


def build():
    nvcc = hc.find_nvcc()
    root = os.path.dirname(os.path.dirname(nvcc))
    exe = os.path.join(work_dir(), "linalg_bench")
    src = os.path.join(HERE, "linalg_bench.cu")
    cmd = [nvcc, "-std=c++17", "-O3", f"-arch={hc._arch()}", f"-I{hc.INCLUDE}", f"-I{root}/include", src, "-o", exe,
           f"-L{root}/lib", "-l:libcublas.so.13", "-l:libcusolver.so.12", f"-Xlinker=-rpath,{root}/lib"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("nvcc failed:\n" + r.stdout + r.stderr)
    return exe


def rel(a, b):
    return float(np.abs(a - b).max() / max(1.0, np.abs(b).max())) if a.size else 0.0


def check(out_dir, d, ncf, ncd):
    """Own vs library vs NumPy on the 240 base states (first 240 instances of the B = 4096 run = the base states)."""
    S = len(ncf)
    ld = lambda name, shape: np.fromfile(os.path.join(out_dir, name + ".bin"))[:S * int(np.prod(shape))].reshape(S, *shape)  # noqa: E731
    oY, oG, og, ovf, oL = ld("own_Y", (NV * R,)), ld("own_G", (R * R,)), ld("own_g", (R,)), ld("own_vf", (NV,)), ld("own_L", (NV, NV))
    lR, lC, lg, lL = ld("lib_R", (R + 1, NV)), ld("lib_C", (R + 1, R)), ld("lib_g", (R,)), ld("lib_L", (NV, NV))
    oD, lA, lB = ld("own_D", (R * N,)), ld("lib_A", (R, R)), ld("lib_B", (N, R))
    err = {k: 0.0 for k in ("L own-lib", "Y own-lib", "G own-lib", "g own-lib", "vfree own-lib", "dlam own-lib",
                            "Y own-numpy", "G own-numpy", "g own-numpy", "dlam own-numpy", "Y lib-numpy", "G lib-numpy",
                            "dlam lib-numpy", "lib padding rows of dlam (max abs)")}
    up = lambda a, b, k: err.__setitem__(k, max(err[k], rel(a, b)))  # noqa: E731
    for b in range(S):
        r, rd = 3 * ncf[b], 3 * ncd[b]
        M, J = d["M"][b], d["Jf"][b, :r]
        Yn = np.linalg.solve(M, J.T)
        Gn = J @ Yn
        vf = d["v"][b] - DT * np.linalg.solve(M, d["b0"][b])
        gn = J @ vf
        gn[2::3] += d["phi"][b, :r // 3] / DT
        Y_own = oY[b, :NV * r].reshape(NV, r)
        G_own = oG[b, :r * r].reshape(r, r)
        Y_lib = lR[b, :r].T                                        # column-major 18 x 13: column k = row k here
        G_lib = lC[b, :r, :r].T
        up(np.tril(oL[b]), np.tril(lL[b].T), "L own-lib")
        up(Y_own, Y_lib, "Y own-lib"); up(G_own, G_lib, "G own-lib")
        up(og[b, :r], lg[b, :r], "g own-lib"); up(ovf[b], lR[b, R], "vfree own-lib")
        up(Y_own, Yn, "Y own-numpy"); up(G_own, Gn, "G own-numpy"); up(og[b, :r], gn, "g own-numpy")
        up(Y_lib, Yn, "Y lib-numpy"); up(G_lib, Gn, "G lib-numpy")
        if rd:
            Dn = np.linalg.solve(d["A"][b, :rd, :rd], d["Bm"][b, :rd])
            D_own = oD[b, :rd * N].reshape(rd, N)
            D_lib = lB[b].T[:rd]                                   # column-major 12 x 48
            up(D_own, D_lib, "dlam own-lib"); up(D_own, Dn, "dlam own-numpy"); up(D_lib, Dn, "dlam lib-numpy")
            err["lib padding rows of dlam (max abs)"] = max(err["lib padding rows of dlam (max abs)"],
                                                            float(np.abs(lB[b].T[rd:]).max()) if rd < R else 0.0)
    print("agreement over the 240 base states (max |a - b| / max(1, max |b|) per state, max over states):")
    for k, v in err.items():
        print(f"  {k:36s} {v:.2e}")
    return err


def main(n_rep=300, out_dir=None):
    out_dir = out_dir or os.path.join(work_dir(), "data")
    d, ncf, ncd = make_inputs(out_dir)
    exe = build()
    r = subprocess.run([exe, out_dir, str(n_rep)], capture_output=True, text=True)
    print(r.stdout, end="")
    if r.returncode != 0:
        print(r.stderr)
        raise SystemExit(r.returncode)
    check(out_dir, d, ncf, ncd)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300, sys.argv[2] if len(sys.argv) > 2 else None)
