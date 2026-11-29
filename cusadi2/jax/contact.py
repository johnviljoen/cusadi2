"""Build-time side of the hard-contact step: the collision scene read from MuJoCo and the
smooth functions of Interface v0 as JAX callables, CasADi Functions and cusadi2 plan files.

    import mujoco
    from cusadi2.jax import rbd, contact
    m = mujoco.MjModel.from_xml_path("go2.xml")
    model = rbd.RigidBodyModel.from_mujoco(m)
    scene = contact.Scene.from_mujoco(m, geoms=["FL", "FR", "RL", "RR"])
    ST = contact.actuation_matrix(m)                         # (nv, nu): generalized force = ST @ u
    fns = contact.smooth_functions(model, scene, ST, dt)      # kin, mass, resid, twist, integrate (JAX)
    manifest = contact.compile_plans(model, scene, ST, dt, "plans/", dtype="double")

This module is generic over the model; nothing in it knows a robot. It has no kernel and no FFI:
the contact kernel consumes the plan files and the manifest.

Conventions (MuJoCo's, as `rbd`):
- State x = (q (nq), v (nv)), MuJoCo qpos / qvel (free joint: world linear, body angular velocity).
- Tangent space of q: q (+) d = rbd.integrate_position(q, d, 1) (mj_integratePos), its inverse
  rbd.difference (mj_differentiatePos). Every Jacobian "w.r.t. q" is w.r.t. d at d = 0; the one of
  `integrate` is also expressed in the tangent space at q_next: d(difference(q_next, .)).
- Collision bodies (nb): the MuJoCo bodies carrying the scene's spheres, ascending body id.
  Body b's frame is MjData.xpos / xmat of that body.
- W (nb, 6): one wrench per collision body, world axes, [force; torque about the body ORIGIN]
  (MuJoCo's xfrc_applied is about xipos: torque_origin = torque_com + (xipos - xpos) x force).
  In the step it is an impulse: R includes -(1 / dt) sum_b Jb_b^T W_b.
- Jb (nb, 6, nv): rbd.body_jacobian rows [linear velocity of the body origin; angular], world axes.
- Actuation: torque motors only, generalized force S^T u with S^T = actuation_matrix(m).

The five smooth functions (all inputs flat 1-D except W):
1. kin(q) -> body_pos (nb, 3), body_rot (nb, 3, 3), Jb (nb, 6, nv)
2. mass(q) -> M (nv, nv)                     CRBA incl. armature (mj_fullM), tree sparsity
3. resid(q, v, v_next, u, W) -> R (nv)       ID(q, v, (v_next - v) / dt) - S^T u - (1/dt) sum Jb^T W
4. twist(q, v_next) -> (nb, 6)               Jb(q) v_next
5. integrate(q, v_next) -> q_next (nq)       integrate_position(q, v_next, dt)

Plan outputs are CasADi matrices stored in CCS order (cusadi2's layout): see `casadi_functions`.

implicit_damping (option of smooth_functions / casadi_functions / compile_plans, default False): the joint damping
D (MuJoCo dof_damping) acts at v_next instead of v, as MuJoCo's Euler integrator treats it:
    mass  -> M + dt D                  resid -> ID(q, v, (v_next - v) / dt) + D (v_next - v) - S^T u - ...
so dR/dv_next = (M + dt D) / dt stays "mass / dt" and the kernel needs no change. With D explicit (the default) a
light, unloaded link is unstable once d dt / m_ii > 2 (the Go2's calf at dt = 0.025: 3.5).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import casadi as ca
import jax.numpy as jnp
import numpy as np

from cusadi2.jax.rbd import RigidBodyModel, _np_quat_to_mat

MANIFEST_VERSION = 1
PLAN_NAMES = ("kin", "mass", "resid", "twist", "integrate", "resid_jac", "twist_jac", "integrate_jac")


# ----------------------------------------------------------------------------- actuation
def actuation_matrix(m) -> np.ndarray:
    """S^T (nv, nu): generalized force of the actuators = S^T @ ctrl. Only torque motors (MuJoCo
    <motor> / <general> with no dynamics, a fixed gain and no bias) on slide / hinge joints:
    column a has gear * gain at the joint's dof. Anything else raises NotImplementedError."""
    import mujoco
    ST = np.zeros((m.nv, m.nu))
    for a in range(m.nu):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or f"#{a}"
        if int(m.actuator_trntype[a]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            raise NotImplementedError(f"actuator {name}: only joint transmissions are supported")
        if (int(m.actuator_dyntype[a]) != int(mujoco.mjtDyn.mjDYN_NONE)
                or int(m.actuator_gaintype[a]) != int(mujoco.mjtGain.mjGAIN_FIXED)
                or int(m.actuator_biastype[a]) != int(mujoco.mjtBias.mjBIAS_NONE)):
            raise NotImplementedError(f"actuator {name}: only torque motors (no dynamics, fixed gain, no bias) "
                                      "are supported; position / velocity servos are not")
        if m.actuator_forcelimited[a]:
            raise NotImplementedError(f"actuator {name}: forcerange (a clamp) is not supported; bound ctrl instead")
        j = int(m.actuator_trnid[a, 0])
        if int(m.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_HINGE)):
            raise NotImplementedError(f"actuator {name}: only slide / hinge joints are supported")
        ST[m.jnt_dofadr[j], a] += float(m.actuator_gear[a, 0]) * float(m.actuator_gainprm[a, 0])
    return ST


def actuator_ctrlrange(m) -> List[Optional[List[float]]]:
    """Per actuator [lo, hi] if ctrllimited, else None (JSON-ready; for compile_plans)."""
    return [[float(x) for x in m.actuator_ctrlrange[a]] if m.actuator_ctrllimited[a] else None for a in range(m.nu)]


# ----------------------------------------------------------------------------- scene
@dataclass(frozen=True)
class Scene:
    """Collision geometry for hard contact. First version: sphere geoms on moving bodies against
    plane geoms on the world body. Arrays are numpy; `to_dict` gives the JSON form.

    Spheres (ns): `sphere_body` MuJoCo body id, `sphere_slot` its collision-body index (into
    `bodies`), `sphere_pos` (ns, 3) centre in the body frame, `sphere_radius`, `sphere_friction`
    (ns, 3) MuJoCo [slide, spin, roll].
    Planes (np): `plane_normal` (np, 3) unit, world axes; `plane_offset` (np,): the plane is
    n . x = offset + h, h the per-instance runtime ground shift along n (the ground height for a
    horizontal plane), 0 in the model. `plane_geom` = -1 marks the implicit ground (see from_mujoco).
    Pairs (npair, 2) (sphere index, plane index) with `pair_mu` the sliding friction coefficient
    (MuJoCo's combination: the higher-priority geom's, else the max of the two). Sphere-plane
    narrowphase: centre c = p_b + R_b o, gap = n . c - r - (offset + h), contact point c - r n,
    arm (contact point - body origin) = R_b o - r n."""
    bodies: np.ndarray
    body_names: Tuple[str, ...]
    sphere_names: Tuple[str, ...]
    sphere_geom: np.ndarray
    sphere_body: np.ndarray
    sphere_slot: np.ndarray
    sphere_pos: np.ndarray
    sphere_radius: np.ndarray
    sphere_friction: np.ndarray
    plane_names: Tuple[str, ...]
    plane_geom: np.ndarray
    plane_normal: np.ndarray
    plane_offset: np.ndarray
    plane_friction: np.ndarray
    pairs: np.ndarray
    pair_mu: np.ndarray
    skipped: Tuple[Tuple[str, str], ...] = field(default=())

    @property
    def nb(self) -> int:
        return len(self.bodies)

    @classmethod
    def from_mujoco(cls, m, geoms: Optional[Sequence[str]] = None, planes: Optional[Sequence[str]] = None,
                    skip_unsupported: bool = False, ground_friction: Optional[float] = None) -> "Scene":
        """Read the scene from an MjModel.

        geoms: names of the geoms on moving bodies to include. None: every colliding geom
        (contype or conaffinity nonzero) on a moving body; any of them that is not a sphere raises
        NotImplementedError unless `skip_unsupported` (then they are listed in `skipped`). A named
        geom that is not a sphere on a moving body always raises.
        planes: names of plane geoms on the world body. None: every colliding plane on the world
        body; if the model has none, an implicit ground plane z = 0 (normal +z) is added with
        friction `ground_friction` (None: each pair takes the sphere's friction). Pairs follow
        MuJoCo's contype / conaffinity filter (the implicit ground pairs with every sphere);
        explicit <pair> / <exclude> elements are not read."""
        import mujoco
        T = mujoco.mjtGeom

        def gname(g):
            return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom#{g}"

        def gid(name):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            if g < 0:
                raise KeyError(f"Scene.from_mujoco: no geom named {name!r}")
            return g

        def colliding(g):
            return m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0

        def tname(g):
            return mujoco.mjtGeom(int(m.geom_type[g])).name.replace("mjGEOM_", "").lower()

        if geoms is None:
            cand, explicit = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0 and colliding(g)], False
        else:
            cand, explicit = [gid(n) for n in geoms], True
        spheres, skipped = [], []
        for g in cand:
            if m.geom_bodyid[g] != 0 and int(m.geom_type[g]) == int(T.mjGEOM_SPHERE):
                spheres.append(g)
                continue
            where = "the world body" if m.geom_bodyid[g] == 0 else "a moving body"
            msg = f"geom {gname(g)!r} ({tname(g)} on {where})"
            if explicit or not skip_unsupported:
                raise NotImplementedError(
                    f"Scene: {msg} is not supported: only spheres on moving bodies collide with planes on the world "
                    "body in this version" + ("" if explicit else "; pass geoms=[names] or skip_unsupported=True"))
            skipped.append((gname(g), tname(g)))
        if planes is None:
            pl = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and int(m.geom_type[g]) == int(T.mjGEOM_PLANE) and colliding(g)]
        else:
            pl = [gid(n) for n in planes]
            for g in pl:
                if m.geom_bodyid[g] != 0 or int(m.geom_type[g]) != int(T.mjGEOM_PLANE):
                    raise NotImplementedError(f"Scene: geom {gname(g)!r} ({tname(g)}) is not a plane on the world body")
        bodies = np.array(sorted({int(m.geom_bodyid[g]) for g in spheres}), int)
        sphere_body = np.array([int(m.geom_bodyid[g]) for g in spheres], int)
        normals, offsets, pfric, pnames = [], [], [], []
        for g in pl:
            n = _np_quat_to_mat(m.geom_quat[g])[:, 2]          # world body: geom frame is in world coordinates
            normals.append(n)
            offsets.append(float(n @ m.geom_pos[g]))
            pfric.append(np.array(m.geom_friction[g], float))
            pnames.append(gname(g))
        implicit = not pl
        if implicit:
            normals, offsets, pnames = [np.array([0.0, 0.0, 1.0])], [0.0], ["ground (implicit)"]
            pfric = [np.array([ground_friction or 0.0, 0.0, 0.0])]
        pairs, mu = [], []
        for si, g in enumerate(spheres):
            for pi in range(len(normals)):
                if not implicit:
                    p = pl[pi]
                    if not (m.geom_contype[g] & m.geom_conaffinity[p] or m.geom_contype[p] & m.geom_conaffinity[g]):
                        continue
                    pr_s, pr_p = int(m.geom_priority[g]), int(m.geom_priority[p])
                    f = (m.geom_friction[g, 0] if pr_s > pr_p else m.geom_friction[p, 0] if pr_p > pr_s
                         else max(m.geom_friction[g, 0], m.geom_friction[p, 0]))
                else:
                    f = m.geom_friction[g, 0] if ground_friction is None else max(m.geom_friction[g, 0], ground_friction)
                pairs.append((si, pi))
                mu.append(float(f))
        return cls(
            bodies=bodies,
            body_names=tuple(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or f"body#{b}" for b in bodies),
            sphere_names=tuple(gname(g) for g in spheres), sphere_geom=np.array(spheres, int),
            sphere_body=sphere_body, sphere_slot=np.searchsorted(bodies, sphere_body).astype(int),
            sphere_pos=np.array([m.geom_pos[g] for g in spheres], float).reshape(-1, 3),
            sphere_radius=np.array([m.geom_size[g, 0] for g in spheres], float),
            sphere_friction=np.array([m.geom_friction[g] for g in spheres], float).reshape(-1, 3),
            plane_names=tuple(pnames), plane_geom=np.array([-1] if implicit else pl, int),
            plane_normal=np.array(normals, float).reshape(-1, 3), plane_offset=np.array(offsets, float),
            plane_friction=np.array(pfric, float).reshape(-1, 3),
            pairs=np.array(pairs, int).reshape(-1, 2), pair_mu=np.array(mu, float), skipped=tuple(skipped))

    def to_dict(self) -> dict:
        out = {}
        for k, v in self.__dict__.items():
            out[k] = v.tolist() if isinstance(v, np.ndarray) else [list(x) if isinstance(x, tuple) else x for x in v]
        out["nb"] = self.nb
        return out


# ----------------------------------------------------------------------------- smooth functions (JAX)
def smooth_functions(model: RigidBodyModel, scene: Scene, ST: np.ndarray, dt: float,
                     implicit_damping: bool = False) -> Dict[str, callable]:
    """The five smooth functions of Interface v0 as plain JAX callables (see the module docstring)."""
    bodies, dt = np.asarray(scene.bodies, int), float(dt)
    rows, cols = np.nonzero(ST)
    vals = ST[rows, cols]
    D = np.asarray(model.damping, float) if implicit_damping else None

    def kin(q):
        xpos, xmat = model.forward_kinematics(q)
        return xpos[bodies], xmat[bodies], model.body_jacobian(q)[bodies]

    def mass(q):
        M = model.mass_matrix(q)
        return M if D is None else M + jnp.diag(jnp.asarray(dt * D))

    def resid(q, v, v_next, u, W):
        Su = jnp.zeros(model.nv).at[rows].add(vals * jnp.asarray(u)[cols])
        R = model.inverse_dynamics_wrench(q, v, (v_next - v) / dt, jnp.asarray(W) / dt, bodies) - Su
        return R if D is None else R + jnp.asarray(D) * (jnp.asarray(v_next) - jnp.asarray(v))

    def twist(q, v_next):
        return model.body_twist(q, v_next, bodies)

    def integrate(q, v_next):
        return model.integrate_position(q, v_next, dt)

    return dict(kin=kin, mass=mass, resid=resid, twist=twist, integrate=integrate)


# ----------------------------------------------------------------------------- CasADi Functions
def _trace(f, args):
    """args: [(name, shape)] -> (dict name -> flat SX symbol, list of flat row-major SX outputs)."""
    from cusadi2.jax.interpret import trace_to_sx
    syms, ys, _, _ = trace_to_sx(f, [s for _, s in args], names=[n for n, _ in args])
    return dict(zip([n for n, _ in args], syms)), ys


def casadi_functions(model: RigidBodyModel, scene: Scene, ST: np.ndarray, dt: float,
                     implicit_damping: bool = False) -> Dict[str, ca.Function]:
    """The eight CasADi Functions the plans are built from, keyed by plan name. Every plan of a
    function takes that function's inputs (flat vectors; W row-major (nb * 6)), so the value and
    the Jacobian plan read the same buffers. Outputs (dense = every entry stored; sparse = exact
    structural pattern):

      kin        body_pos (3 nb, 1) dense [b, xyz]; body_rot (9 nb, 1) dense [b, i, j];
                 Jb (6 nb, nv) sparse, row 6 b + r
      mass       M (nv, nv) sparse (both triangles)
      resid      R (nv, 1) dense
      twist      twist (6 nb, 1) dense, row 6 b + r
      integrate  q_next (nq, 1) dense
      resid_jac      dR_dq (nv, nv) [q tangent], dR_dv (nv, nv)
      twist_jac      dtwist_dq (6 nb, nv) [q tangent]
      integrate_jac  dqnext_dq (nv, nv), dqnext_dv (nv, nv) [tangent at q to tangent at q_next]

    Known blocks not planned (`known_blocks`): dR/dv_next = M / dt, dR/du = -S^T,
    dR/dW = -Jb^T / dt (W column 6 b + r <-> Jb row 6 b + r), dtwist/dv_next = Jb."""
    from cusadi2.derivatives import jacobian
    fns = smooth_functions(model, scene, ST, dt, implicit_damping)
    nq, nv, nu, nb = model.nq, model.nv, ST.shape[1], scene.nb
    shp = dict(q=(nq,), v=(nv,), v_next=(nv,), u=(nu,), W=(nb, 6), d=(nv,), dv=(nv,))
    ins = dict(kin=["q"], mass=["q"], resid=["q", "v", "v_next", "u", "W"], twist=["q", "v_next"],
               integrate=["q", "v_next"])
    out = {}

    def mat(y, rows, cols):                                  # flat row-major SX -> (rows, cols)
        return ca.reshape(y, cols, rows).T

    s, (p, R, J) = _trace(fns["kin"], [(n, shp[n]) for n in ins["kin"]])
    out["kin"] = ca.Function("kin", [s["q"]], [ca.densify(p), ca.densify(R), ca.sparsify(mat(J, 6 * nb, nv))],
                             ["q"], ["body_pos", "body_rot", "Jb"])
    s, (M,) = _trace(fns["mass"], [("q", shp["q"])])
    out["mass"] = ca.Function("mass", [s["q"]], [ca.sparsify(mat(M, nv, nv))], ["q"], ["M"])
    for name, oname in (("resid", "R"), ("twist", "twist"), ("integrate", "q_next")):
        s, (y,) = _trace(fns[name], [(n, shp[n]) for n in ins[name]])
        out[name] = ca.Function(name, [s[n] for n in ins[name]], [ca.densify(y)], ins[name], [oname])

    def tangent_jac(name, wrt, onames):
        """d/d(q tangent, others) of fns[name] at d = 0, by substitution."""
        f = fns[name]

        def g(q, d, *rest):
            return f(model.integrate_position(q, d, 1.0), *rest)
        args = [("q", shp["q"]), ("d", shp["d"])] + [(n, shp[n]) for n in ins[name][1:]]
        s, (y,) = _trace(g, args)
        outs = []
        for w in wrt:
            Jw = jacobian(y, s["d" if w == "q" else w])
            outs.append(ca.sparsify(ca.substitute(Jw, s["d"], ca.DM.zeros(nv))))
        return ca.Function(name + "_jac", [s[n] for n in ins[name]], outs, ins[name], onames)

    out["resid_jac"] = tangent_jac("resid", ["q", "v"], ["dR_dq", "dR_dv"])
    out["twist_jac"] = tangent_jac("twist", ["q"], ["dtwist_dq"])

    def g(q, v_next, d, dv):                                 # tangent at q_next of integrate(q (+) d, v_next + dv)
        q1 = fns["integrate"](q, v_next)
        return model.difference(q1, fns["integrate"](model.integrate_position(q, d, 1.0), v_next + dv))
    s, (y,) = _trace(g, [("q", shp["q"]), ("v_next", shp["v"]), ("d", shp["d"]), ("dv", shp["dv"])])
    z = ca.DM.zeros(2 * nv)
    outs = [ca.sparsify(ca.substitute(jacobian(y, s[w]), ca.vertcat(s["d"], s["dv"]), z)) for w in ("d", "dv")]
    out["integrate_jac"] = ca.Function("integrate_jac", [s["q"], s["v_next"]], outs, ["q", "v_next"],
                                       ["dqnext_dq", "dqnext_dv"])
    return out


# ----------------------------------------------------------------------------- sparsity / known blocks
def ccs(sp: ca.Sparsity, values=None) -> dict:
    """CCS index arrays of a CasADi sparsity (JSON-ready): rows, cols, nnz, colptr (cols + 1),
    rowidx (nnz); nonzero e of column c is at colptr[c] <= e < colptr[c + 1], row rowidx[e]."""
    d = dict(rows=int(sp.size1()), cols=int(sp.size2()), nnz=int(sp.nnz()),
             colptr=[int(x) for x in sp.colind()], rowidx=[int(x) for x in sp.row()])
    if values is not None:
        d["values"] = [float(x) for x in values]
    return d


def known_blocks(ST: np.ndarray) -> dict:
    """The Jacobian blocks the plans do not compute. `dR_du` is constant (CCS with values); the
    others are expressed by other plans' outputs (`expr`, with the pattern they share)."""
    S = ca.DM(-ST)
    S = ca.sparsify(S)
    return dict(
        dR_du=dict(ccs(S.sparsity(), S.nonzeros()), expr="-S^T (constant)"),
        dR_dvnext=dict(expr="mass.M / dt", pattern="mass.M"),
        dR_dW=dict(expr="-transpose(kin.Jb) / dt; W column 6 b + r <-> Jb row 6 b + r", pattern="transpose(kin.Jb)"),
        dtwist_dvnext=dict(expr="kin.Jb", pattern="kin.Jb"),
    )


# ----------------------------------------------------------------------------- plans
def _dtype_name(dtype) -> str:
    if dtype in ("double", "float"):
        return dtype
    return {np.dtype(np.float64): "double", np.dtype(np.float32): "float"}[np.dtype(dtype)]


def compile_plans(model: RigidBodyModel, scene: Scene, ST: np.ndarray, dt: float, out_dir: str,
                  dtype="double", ctrlrange=None, max_live: Optional[int] = None,
                  implicit_damping: bool = False) -> dict:
    """Write the eight plan files (`<out_dir>/<plan>.plan`) and `<out_dir>/manifest.json`; return the
    manifest (JSON-serialisable dict). Each plan: CSE, then the level plan windowed to `max_live`
    slots (default: the device's per-block shared memory for `dtype`, cusadi2.device_max_live);
    if no window fits, the plan is marked `serial` (thread-per-instance program). `ctrlrange`:
    optional per-actuator [lo, hi] or None, copied into the manifest.

    Manifest: version, dtype, dt, nq, nv, nu, nb, max_live, conventions (strings), scene
    (Scene.to_dict), actuation {ST: CCS of S^T with values, ctrlrange}, known_blocks, and plans
    {name: {path, inputs [{name, rows, cols, nnz}], outputs [{name, rows, cols, nnz, colptr,
    rowidx}], n_instructions (as traced), n_instructions_cse, peak_live_slots, n_levels,
    max_level_width, serial, output_order (the order the nonzeros are computed in; the buffer
    layout is CCS either way), build_s}}. A kernel reads nonzero e of output k of instance i at
    out_k[i * nnz_k + e]."""
    import cusadi2
    from cusadi2.order import plan_in_order
    from cusadi2.plan import cse_function
    dname = _dtype_name(dtype)
    max_live = int(max_live or cusadi2.device_max_live(dname))
    os.makedirs(out_dir, exist_ok=True)
    fns = casadi_functions(model, scene, ST, dt, implicit_damping)
    plans = {}
    for name in PLAN_NAMES:
        fn = fns[name]
        t0 = time.perf_counter()
        f = cse_function(fn)
        path = os.path.join(os.path.abspath(out_dir), name + ".plan")
        try:
            fo, lp, order = plan_in_order(f, "auto", max_live)
            cusadi2.write_plan(fo, path, max_live=max_live, plan=lp, cse=False)
            serial = False
        except ValueError:
            cusadi2.write_plan(f, path, cse=False)
            serial, order = True, None
        p = cusadi2.read_plan(path)
        plans[name] = dict(
            path=path,
            inputs=[dict(name=fn.name_in(i), rows=int(fn.size1_in(i)), cols=int(fn.size2_in(i)), nnz=int(fn.nnz_in(i)))
                    for i in range(fn.n_in())],
            outputs=[dict(name=fn.name_out(k), **ccs(fn.sparsity_out(k))) for k in range(fn.n_out())],
            n_instructions=int(fn.n_instructions()), n_instructions_cse=int(f.n_instructions()),
            peak_live_slots=int(p["peak_live_slots"]), n_levels=len(p["level_widths"]),
            max_level_width=int(max(p["level_widths"])) if p["level_widths"] else 0,
            serial=serial, output_order=order, build_s=time.perf_counter() - t0)
    S = ca.sparsify(ca.DM(ST))
    manifest = dict(
        version=MANIFEST_VERSION, dtype=dname, dt=float(dt), nq=model.nq, nv=model.nv, nu=int(ST.shape[1]),
        nb=scene.nb, max_live=max_live, implicit_damping=bool(implicit_damping),
        conventions=dict(
            state="q (nq) MuJoCo qpos, v (nv) MuJoCo qvel (free joint: world linear, body angular)",
            tangent="q (+) d = mj_integratePos(q, d, 1); Jacobians w.r.t. q are w.r.t. d at d = 0; integrate_jac "
                    "maps to the tangent at q_next (mj_differentiatePos)",
            W="(nb, 6) row-major, world axes, [force; torque about the body origin] per collision body; enters "
              "resid as -(1/dt) sum_b Jb_b^T W_b",
            Jb="(6 nb, nv), row 6 b + r: rows [linear velocity of the body origin; angular velocity], world axes",
            body_rot="row-major 3x3 per body, body frame -> world", buffers="per plan output: CCS nonzero order; "
            "instance i at out[i * nnz + e]"),
        scene=scene.to_dict(),
        actuation=dict(ST=ccs(S.sparsity(), S.nonzeros()), ctrlrange=ctrlrange),
        known_blocks=known_blocks(ST), plans=plans)
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest
