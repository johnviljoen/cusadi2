"""Timing of the hard-contact step and Jacobian on the Go2 (no pass condition; prints tables), for both contact solvers.

    cd ~/code/cuddp && uv run python ../cusecmpc/cusadi2-hard-contact/examples/hard_contact/bench.py [n_rep]

States: the 240 states of tests/test_hard_contact_kernel.py (standing, air, random perturbations, h per instance),
tiled to the batch size. Per solver (Gauss-Seidel, NCP ADMM; same states, same candidate margin) and batch size:
CUDA-event medians over n_rep repetitions of the step split into (kin + mass + resid plans | forward kernel | integrate
plan), the jacobian split into (resid_jac + twist + twist_jac + integrate_jac plans | derivative kernel), and both as one
CUDA graph replay. The same on two subsets: the states where no contact slides in either solver's solution and the rest
("slide"), each tiled to the batch size. Also: shared memory per block, iteration counts (from the forward kernel's
stats), non-convergence counts, and ADMM's Cholesky refactorisations (from the solve alone on the oracle's G, g of the
same candidate pairs; the forward kernel does not report them; its iteration counts are printed for comparison).
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tests"))
sys.path.insert(0, "/home/jovi/code/cuddp/tests/oracles")

import hard_contact as hc  # noqa: E402
from test_hard_contact_kernel import DT, FLAG_NOT_CONVERGED, GEOMS, GO2, MARGIN, make_states  # noqa: E402

BATCHES = (21, 672, 4096)


def gpu_state():
    q = lambda *a: subprocess.check_output(["nvidia-smi", *a]).decode().strip()   # noqa: E731
    return (q("--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader") + " | compute apps: "
            + (q("--query-compute-apps=pid,name,used_memory", "--format=csv,noheader") or "none"))


def stats(a):
    return f"median {np.median(a):.0f} p90 {np.quantile(a, 0.9):.0f} max {a.max()}"


def refactorisations(lib_path, oracle_steps, gaps, mu, admm_tol):
    """ADMM solve alone on the oracle's G, g restricted to each state's candidate pairs (gap < MARGIN), grouped by count."""
    nc_all = (gaps < MARGIN).sum(1)
    ref, its = np.zeros(len(gaps), np.int32), np.zeros(len(gaps), np.int32)
    for nc in range(1, gaps.shape[1] + 1):
        idx = np.flatnonzero(nc_all == nc)
        if not len(idx):
            continue
        G, g, m = [], [], []
        for b in idx:
            pairs = np.flatnonzero(gaps[b] < MARGIN)
            rows = np.concatenate([[3 * k, 3 * k + 1, 3 * k + 2] for k in pairs])
            G.append(oracle_steps[b]["G"][np.ix_(rows, rows)]); g.append(oracle_steps[b]["g"][rows]); m.append(mu[pairs])
        r = np.zeros(len(idx), np.int32)
        out = hc.solve_contacts(lib_path, np.array(G), np.array(g), np.array(m), solver="admm", admm_tol=admm_tol, refactors=r)
        ref[idx], its[idx] = r, out[3]
    return ref, its


def main(n_rep=50):
    from hard_step import HardStep
    oracle = HardStep(GO2, GEOMS, DT)
    Q, V, U, H, _ = make_states(oracle)
    lib_path, plan_dir = hc.build_lib(), hc.plans_for(GO2, GEOMS, DT)
    libs = {s: hc.HardStepLib(lib_path, plan_dir, max_batch=4096, margin=MARGIN, solver=s) for s in ("gauss_seidel", "admm")}
    first = {s: L.step(Q, V, U, h=H) for s, L in libs.items()}
    slide = (first["gauss_seidel"]["mode"] == 2).any(1) | (first["admm"]["mode"] == 2).any(1)
    subsets = {"all": np.arange(len(Q)), "no slide": np.flatnonzero(~slide), "slide": np.flatnonzero(slide)}
    print(f"GPU before timing: {gpu_state()}")
    print(f"states: {len(Q)} ({len(subsets['no slide'])} without a sliding contact in either solution, "
          f"{len(subsets['slide'])} with one); candidate margin {MARGIN}")
    for s, L in libs.items():
        print(f"shared memory per block ({s}): forward kernel {L.smem_forward} B, derivative kernel {L.smem_derivative} B, "
              f"largest plan {L.plan_smem_max} B")
    print(f"{'solver':>12} {'states':>8} {'B':>5} | {'step: plans':>11} {'fwd kern':>9} {'integ':>7} {'total':>7} {'graph':>7} | "
          f"{'jac: plans':>10} {'deriv kern':>10} {'total':>7} {'graph':>7}   (ms, medians of {n_rep})")
    for sub, idx0 in subsets.items():
        for B in BATCHES:
            idx = idx0[np.arange(B) % len(idx0)]
            for s, L in libs.items():
                L.upload(Q[idx], V[idx], U[idx], H[idx], None, None, np.zeros(B))
                L.run(3)
                t = L.time(n_rep)
                print(f"{s:>12} {sub:>8} {B:5d} | {t['step_plans']:11.4f} {t['forward_kernel']:9.4f} {t['integrate_plan']:7.4f} "
                      f"{t['step_total']:7.4f} {t['step_graph']:7.4f} | {t['jac_plans']:10.4f} {t['derivative_kernel']:10.4f} "
                      f"{t['jac_total']:7.4f} {t['jac_graph']:7.4f}")
    print(f"GPU after timing: {gpu_state()}")
    oracle_steps = [oracle.step(Q[b], V[b], U[b], H[b], solver="admm") for b in range(len(Q))]     # G, g only
    ref, its_alone = refactorisations(lib_path, oracle_steps, first["admm"]["gap"], oracle.mu, 1e-10)
    for s in libs:
        o = first[s]
        for sub, idx in subsets.items():
            nconv = int(((o["flags"][idx] & FLAG_NOT_CONVERGED) != 0).sum())
            print(f"{s:>12} {sub:>8}: iterations {stats(o['iters'][idx])}; not converged {nconv}"
                  + (f"; refactorisations {stats(ref[idx])}" if s == "admm" else ""))
    print(f"admm: solve-alone iterations == forward-kernel iterations in {int((its_alone == first['admm']['iters']).sum())}/{len(Q)}")
    for L in libs.values():
        L.close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
