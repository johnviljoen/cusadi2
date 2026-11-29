"""Build and drive the hard-contact test harness (hc_lib.cu, cusadi2_hard_contact.h) from Python with ctypes.

    from hard_contact import build_lib, plans_for, HardStepLib
    plan_dir = plans_for(xml, ["FL", "FR", "RL", "RR"], dt=0.025)      # contact.compile_plans, cached by content
    hs = HardStepLib(build_lib(), plan_dir, max_batch=256)
    out = hs.step(q, v, u, h=h)                                         # host arrays (B, n)
    fx, fu, flags = hs.jacobian(rho)                                    # of the last step

A test harness, not the product interface. The library is compiled with the nvcc of the cuda13 wheels (or $NVCC)
into a cache directory keyed by the source hash ($CUSADI2_HC_BUILD, default <tmp>/cusadi2_hard_contact_build).
"""
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
INCLUDE = os.path.join(REPO, "cusadi2")


def find_nvcc():
    if os.environ.get("NVCC"):
        return os.environ["NVCC"]
    if shutil.which("nvcc"):
        return shutil.which("nvcc")
    from importlib.util import find_spec
    spec = find_spec("nvidia.cu13")
    if spec is not None and spec.submodule_search_locations:
        p = os.path.join(list(spec.submodule_search_locations)[0], "bin", "nvcc")
        if os.path.exists(p):
            return p
    p = os.path.join(sys.prefix, "bin", "nvcc")
    return p if os.path.exists(p) else None


def _arch():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]).decode().split()[0]
    return "sm_" + out.replace(".", "")


def cache_root():
    return os.environ.get("CUSADI2_HC_BUILD", os.path.join(tempfile.gettempdir(), "cusadi2_hard_contact_build"))


def build_lib(dtype="double", verbose=False):
    """Compile libhc_<dtype>.so (hc_lib.cu + cusadi2 plan kernel); returns its path (cached by source hash)."""
    import cusadi2
    nvcc = find_nvcc()
    if nvcc is None:
        raise RuntimeError("nvcc not found (set $NVCC or install nvidia-cuda-nvcc)")
    root = cache_root()
    os.makedirs(root, exist_ok=True)
    kern_tmp = os.path.join(root, f"kernel_{dtype}.cu.tmp{os.getpid()}")
    cusadi2.write_kernel_source(kern_tmp, dtype=dtype)
    h = hashlib.sha256()
    for f in (os.path.join(HERE, "hc_lib.cu"), os.path.join(INCLUDE, "cusadi2_hard_contact.h"),
              os.path.join(INCLUDE, "cusadi2.h"), kern_tmp):
        h.update(open(f, "rb").read())
    arch = _arch()
    h.update((dtype + arch + nvcc).encode())
    d = os.path.join(root, h.hexdigest()[:16])
    lib = os.path.join(d, f"libhc_{dtype}.so")
    if os.path.exists(lib):
        os.remove(kern_tmp)
        return lib
    os.makedirs(d, exist_ok=True)
    kern = os.path.join(d, f"kernel_{dtype}.cu")
    os.replace(kern_tmp, kern)
    cmd = [nvcc, "-std=c++17", "-O3", f"-arch={arch}", "-Xcompiler", "-fPIC", "-shared", f"-DCUSADI2_SCALAR={dtype}",
           f"-I{INCLUDE}", os.path.join(HERE, "hc_lib.cu"), kern, "-o", lib + ".tmp"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("nvcc failed:\n" + r.stdout + r.stderr)
    if verbose:
        print(r.stdout + r.stderr)
    os.replace(lib + ".tmp", lib)
    return lib


def plans_for(xml, geoms, dt, dtype="double", out_dir=None):
    """contact.compile_plans for (xml, geoms, dt) into a cache dir keyed by the inputs; returns the plan directory."""
    import mujoco
    from cusadi2.jax import contact, rbd
    key = hashlib.sha256(json.dumps([open(xml, "rb").read().hex(), list(geoms), float(dt), dtype]).encode()).hexdigest()[:16]
    d = out_dir or os.path.join(cache_root(), "plans_" + key)
    if os.path.exists(os.path.join(d, "manifest.json")):
        return d
    m = mujoco.MjModel.from_xml_path(xml)
    model = rbd.RigidBodyModel.from_mujoco(m)
    scene = contact.Scene.from_mujoco(m, geoms=list(geoms))
    contact.compile_plans(model, scene, contact.actuation_matrix(m), dt, d, dtype=dtype)
    return d


_P = ctypes.POINTER
_D = _P(ctypes.c_double)
_I = _P(ctypes.c_int)
SOLVERS = {"gauss_seidel": 0, "admm": 1}           # HardStepOptions::solver
FORWARDS = {"strict": 0, "relaxed": 1}             # HardStepOptions::forward


def _ptr(a, kind=_D):
    return None if a is None else a.ctypes.data_as(kind)


class HardStepLib:
    """ctypes wrapper of hc_lib.cu. Arrays are host numpy, (B, n), float64 / int32."""

    def __init__(self, lib_path, plan_dir, max_batch, cap=0, margin=0.05, tol=1e-13, max_iter=5000, n_scan=720,
                 pivot_tol=1e-12, threads=128, force_scan=False, solver="gauss_seidel", admm_tol=1e-10, admm_max_iter=2000,
                 forward="strict"):
        L = ctypes.CDLL(lib_path)
        L.hc_create.restype = ctypes.c_void_p
        L.hc_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                                ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                                ctypes.c_int, ctypes.c_int]
        L.hc_upload.argtypes = [ctypes.c_void_p, ctypes.c_int, _D, _D, _D, _D, _D, _I, _D]
        L.hc_run.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.hc_download.argtypes = [ctypes.c_void_p, ctypes.c_int, _D, _D, _D, _I, _D, _D, _I, _D, _D, _D, _D, _I]
        L.hc_time.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, _D]
        L.hc_info.argtypes = [ctypes.c_void_p, _P(ctypes.c_longlong)]
        L.hc_destroy.argtypes = [ctypes.c_void_p]
        self.L = L
        self.h = L.hc_create(plan_dir.encode(), max_batch, cap, margin, tol, max_iter, n_scan, pivot_tol, threads,
                              int(force_scan), SOLVERS[solver], admm_tol, admm_max_iter, FORWARDS[forward])
        if not self.h:
            raise RuntimeError("hc_create failed")
        info = np.zeros(11, np.int64)
        L.hc_info(self.h, info.ctypes.data_as(_P(ctypes.c_longlong)))
        (self.nq, self.nv, self.nu, self.nb, self.npair, self.cap, self.smem_forward, self.smem_derivative,
         self.plan_smem_max, self.solver_id, self.forward_id) = (int(x) for x in info[:11])
        self.max_batch = max_batch
        self.B = 0

    def close(self):
        if self.h:
            self.L.hc_destroy(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def upload(self, q, v, u, h=None, lam_warm=None, active=None, rho=None):
        c = lambda a, t=np.float64: None if a is None else np.ascontiguousarray(a, t)
        q, v, u, h, lam_warm, rho = c(q), c(v), c(u), c(h), c(lam_warm), c(rho)
        active = c(active, np.int32)
        self.B = B = q.shape[0]
        assert q.shape == (B, self.nq) and v.shape == (B, self.nv) and u.shape == (B, self.nu)
        e = self.L.hc_upload(self.h, B, _ptr(q), _ptr(v), _ptr(u), _ptr(h), _ptr(lam_warm), _ptr(active, _I), _ptr(rho))
        if e:
            raise RuntimeError(f"hc_upload: {e}")

    def run(self, what, graph=False):
        e = self.L.hc_run(self.h, self.B, what, int(graph))
        if e:
            raise RuntimeError(f"hc_run: {e}")

    def download(self):
        B, nv, nu, npair = self.B, self.nv, self.nu, self.npair
        o = dict(q_next=np.zeros((B, self.nq)), v_next=np.zeros((B, nv)), lam=np.zeros((B, 3 * npair)),
                 mode=np.zeros((B, npair), np.int32), theta=np.zeros((B, npair)), gap=np.zeros((B, npair)),
                 stats=np.zeros((B, 4), np.int32), resid=np.zeros(B), W=np.zeros((B, 6 * self.nb)),
                 fx=np.zeros((B, 2 * nv, 2 * nv)), fu=np.zeros((B, 2 * nv, nu)), jflags=np.zeros(B, np.int32))
        e = self.L.hc_download(self.h, B, *[_ptr(o[k], _I if o[k].dtype == np.int32 else _D) for k in
                                            ("q_next", "v_next", "lam", "mode", "theta", "gap", "stats", "resid", "W", "fx", "fu",
                                             "jflags")])
        if e:
            raise RuntimeError(f"hc_download: {e}")
        o["n_active"], o["iters"], o["flags"], o["n_closed"] = (o["stats"][:, i] for i in range(4))
        return o

    def step(self, q, v, u, h=None, lam_warm=None, active=None, graph=False, rho=None):
        """rho (B,): the relaxed forward model's relaxation (forward="relaxed"; the strict step ignores it)."""
        self.upload(q, v, u, h, lam_warm, active, rho)
        self.run(1, graph)
        return self.download()

    def step_and_jacobian(self, q, v, u, h=None, rho=None, lam_warm=None, active=None, graph=False):
        self.upload(q, v, u, h, lam_warm, active, rho)
        self.run(3, graph)
        return self.download()

    def time(self, n=50):
        out = np.zeros(10)
        e = self.L.hc_time(self.h, self.B, n, out.ctypes.data_as(_D))
        if e:
            raise RuntimeError(f"hc_time: {e}")
        keys = ("step_plans", "forward_kernel", "integrate_plan", "step_total", "step_graph", "jac_plans", "derivative_kernel",
                "jac_total", "jac_graph")
        return dict(zip(keys, out[:9]))


def solve_contacts(lib_path, G, g, mu, lam0=None, tol=1e-13, max_iter=5000, n_scan=720, force_scan=False,
                   solver="gauss_seidel", admm_tol=1e-10, admm_max_iter=2000, refactors=None, rho=0.0):
    """The kernel's contact solve alone (hc_solve) on B problems: G (B, 3nc, 3nc), g (B, 3nc), mu (B, nc).
    Returns lam, mode, theta, iters, resid, flags. refactors: optional int32 (B,) array, filled with ADMM's number of
    Cholesky factorisations per problem. solver "relaxed": RelaxedGS with this rho (the same for every problem)."""
    L = ctypes.CDLL(lib_path)
    L.hc_solve.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, _D, _D, _D, _D,
                           _D, _I, _D, _I, _D, _I, ctypes.c_int, ctypes.c_double, ctypes.c_int, _I, ctypes.c_double]
    G, g, mu = (np.ascontiguousarray(a, np.float64) for a in (G, g, mu))
    B, nc = mu.shape
    lam0 = None if lam0 is None else np.ascontiguousarray(lam0, np.float64)
    lam, theta, resid = np.zeros((B, 3 * nc)), np.zeros((B, nc)), np.zeros(B)
    mode, iters, flags = np.zeros((B, nc), np.int32), np.zeros(B, np.int32), np.zeros(B, np.int32)
    e = L.hc_solve(B, nc, tol, max_iter, n_scan, int(force_scan), _ptr(G), _ptr(g), _ptr(mu), _ptr(lam0), _ptr(lam),
                   _ptr(mode, _I), _ptr(theta), _ptr(iters, _I), _ptr(resid), _ptr(flags, _I), dict(SOLVERS, relaxed=2)[solver],
                   admm_tol, admm_max_iter, _ptr(refactors, _I), float(rho))
    if e:
        raise RuntimeError(f"hc_solve: {e}")
    return lam, mode, theta, iters, resid, flags
