"""cusadi2.jax.contact and the rbd additions it uses (mass_matrix, difference, body_twist,
generalized_force, inverse_dynamics_wrench) against CPU MuJoCo in double precision, the
tangent-space Jacobians against JAX autodiff and central finite differences, the plans on the
GPU against the JAX functions, and the manifest. Models: the Unitree Go2 (four foot spheres,
implicit ground; skipped if the file is absent) and a feature model (free, ball, slide, hinge,
two joints on one body, jointless body, a second tree rooted on the world, a tilted floor plane,
priorities and a contype filter). Run with -s to see the measured errors."""
import json
import os

import numpy as np
import pytest

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
jax = pytest.importorskip("jax")
mujoco = pytest.importorskip("mujoco")
jax.config.update("jax_enable_x64", True)
import casadi as ca  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from cusadi2.jax import contact, rbd  # noqa: E402
from cusadi2.jax import trace_to_sx  # noqa: E402

GO2 = "/home/jovi/code/mpc_guided_rl/mpc_guided_rl/go2/robot_def/go2.xml"
DT = 0.025
FEATURES = """
<mujoco>
  <option gravity="0.1 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1" pos="0.1 0 -0.4" quat="0.995004 0.0998334 0 0"
          friction="0.9 0.01 0.001"/>
    <body name="base" pos="0 0 1" quat="0.9 0.1 0.2 0" gravcomp="0.5">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="2"/>
      <body name="composite" pos="0.2 0 0" quat="0.8 0 0.6 0">
        <joint name="s1" type="slide" axis="0 1 0" ref="0.1" stiffness="3" springref="0.2" damping="0.5"/>
        <joint name="h1" type="hinge" axis="1 0 1" pos="0.05 0 0" ref="0.3" armature="0.02" damping="0.1"/>
        <geom name="shin" type="capsule" size="0.03 0.1" mass="0.7" pos="0 0 -0.1" quat="0.7 0.7 0 0"/>
        <geom name="knee" type="sphere" size="0.03" mass="0.1" pos="0.01 0.02 -0.2" friction="0.5 0.01 0.001"
              priority="1"/>
        <body name="ball" pos="0 0 -0.3">
          <joint type="ball" pos="0.02 0 0" armature="0.01" damping="0.3"/>
          <geom name="ballgeom" type="sphere" size="0.05" mass="0.4" pos="0 0.03 0"/>
          <body name="welded" pos="0.1 0 0" quat="0 1 0 0">
            <geom type="box" size="0.02 0.02 0.02" mass="0.3"/>
            <body name="leaf" pos="0 0 -0.1" gravcomp="1">
              <joint name="h2" type="hinge" axis="0 0 1"/>
              <geom type="cylinder" size="0.02 0.05" mass="0.2" quat="0.7 0.7 0 0"/>
              <geom name="toe" type="sphere" size="0.02" mass="0.05" pos="0.03 0 -0.05" friction="1.2 0.01 0.001"/>
              <geom name="heel" type="sphere" size="0.015" mass="0.05" pos="-0.03 0 -0.05" contype="2" conaffinity="2"/>
            </body>
          </body>
        </body>
      </body>
      <body name="arm2" pos="-0.2 0 0">
        <joint name="h3" type="hinge" axis="0 1 0" damping="0.2"/>
        <geom type="capsule" size="0.02 0.1" mass="0.5"/>
      </body>
    </body>
    <body name="fixed_arm" pos="1 0 0">
      <joint name="h4" type="hinge" axis="0 0 1"/>
      <geom type="box" size="0.05 0.05 0.05" mass="1"/>
      <body name="tip" pos="0.1 0 0">
        <joint name="s2" type="slide" axis="1 0 0" damping="0.1"/>
        <geom name="tipgeom" type="sphere" size="0.03" mass="0.2"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="s1" gear="2"/>
    <motor joint="h1" gear="0.5" ctrllimited="true" ctrlrange="-1 1"/>
    <motor joint="h2"/>
    <motor joint="s2" gear="3"/>
  </actuator>
</mujoco>
"""
FEATURE_SPHERES = ["knee", "ballgeom", "toe", "heel", "tipgeom"]


def _cases():
    out = [pytest.param("features", id="features")]
    out.append(pytest.param("go2", id="go2", marks=pytest.mark.skipif(not os.path.exists(GO2), reason="no Go2 xml")))
    return out


_CACHE = {}


def setup(name):
    """(MjModel, rbd model, scene, S^T, JAX functions)."""
    if name not in _CACHE:
        if name == "go2":
            m = mujoco.MjModel.from_xml_path(GO2)
            scene = contact.Scene.from_mujoco(m, geoms=["FL", "FR", "RL", "RR"])
        else:
            m = mujoco.MjModel.from_xml_string(FEATURES)
            scene = contact.Scene.from_mujoco(m, geoms=FEATURE_SPHERES)
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT | mujoco.mjtDisableBit.mjDSBL_ACTUATION
        model = rbd.RigidBodyModel.from_mujoco(m)
        ST = contact.actuation_matrix(m)
        _CACHE[name] = (m, model, scene, ST, contact.smooth_functions(model, scene, ST, DT))
    return _CACHE[name]


def random_state(m, nb, rng, scale=0.5):
    q = np.asarray(m.qpos0) + scale * rng.standard_normal(m.nq)
    mujoco.mj_normalizeQuat(m, q)
    return dict(q=q, v=rng.standard_normal(m.nv), v_next=rng.standard_normal(m.nv),
                u=rng.standard_normal(m.nu), W=rng.standard_normal((nb, 6)))


def check(label, got, ref, tol):
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    err = float(np.max(np.abs(got - ref))) if ref.size else 0.0
    scale = float(np.max(np.abs(ref))) if ref.size else 0.0
    print(f"[err] {label:48s} max_abs {err:.2e}  ref_max {scale:.2e}")
    assert err <= tol * max(1.0, scale), (label, err, scale)


def mj_data(m, q, v=None):
    d = mujoco.MjData(m)
    d.qpos[:] = q
    if v is not None:
        d.qvel[:] = v
    mujoco.mj_forward(m, d)
    return d


def mj_wrench_qfrc(m, d, W, bodies):
    """sum over bodies of mj_applyFT of force W[:3] at the body origin plus torque W[3:]."""
    qfrc = np.zeros(m.nv)
    for b, w in zip(bodies, W):
        mujoco.mj_applyFT(m, d, np.array(w[:3]), np.array(w[3:]), np.array(d.xpos[b]), int(b), qfrc)
    return qfrc


# ----------------------------------------------------------------------------- rbd additions
@pytest.mark.parametrize("name", _cases())
def test_mass_matrix_matches_mj_fullM_with_tree_pattern(name):
    m, model, *_ = setup(name)
    rng = np.random.default_rng(0)
    f = jax.jit(model.mass_matrix)
    numerical = np.zeros((m.nv, m.nv), bool)
    for _ in range(5):
        q = random_state(m, 1, rng)["q"]
        d = mj_data(m, q)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        check(f"{name} mass_matrix vs mj_fullM", f(q), M, 1e-12)
        numerical |= np.abs(M) > 1e-14
    (qs,), (y,), _, _ = trace_to_sx(model.mass_matrix, [(m.nq,)], names=["q"])
    sp = ca.sparsify(y).sparsity()
    structural = np.zeros(m.nv * m.nv, bool)
    structural[np.asarray(sp.get_triplet()[0])] = True
    tree = np.zeros((m.nv, m.nv), bool)
    for i in range(m.nv):
        j = i
        while j >= 0:
            tree[i, j] = tree[j, i] = True
            j = int(m.dof_parentid[j])
    structural = structural.reshape(m.nv, m.nv)
    # inside the tree pattern, and covering every numerical nonzero (CasADi may drop more: e.g. a
    # hinge through its subtree's centre of mass has an exactly zero coupling with the base translation)
    assert not np.any(structural & ~tree) and not np.any(numerical & ~structural)
    print(f"[info] {name} M structural nnz {structural.sum()}, tree pattern {tree.sum()}, "
          f"numerical {numerical.sum()}, of {m.nv * m.nv}")


@pytest.mark.parametrize("name", _cases())
def test_difference_matches_mj_differentiatePos_and_is_smooth_at_zero(name):
    m, model, *_ = setup(name)
    rng = np.random.default_rng(1)
    diff, integ = jax.jit(model.difference), jax.jit(model.integrate_position)
    for _ in range(5):
        q0, q1 = random_state(m, 1, rng)["q"], random_state(m, 1, rng)["q"]
        ref = np.zeros(m.nv)
        mujoco.mj_differentiatePos(m, ref, 1.0, q0, q1)
        dq = diff(q0, q1)
        check(f"{name} difference vs mj_differentiatePos", dq, ref, 1e-12)
        check(f"{name} integrate(q0, difference(q0, q1)) == q1", integ(q0, dq, 1.0), q1, 1e-12)
        d = 0.3 * rng.standard_normal(m.nv)
        check(f"{name} difference(q0, integrate(q0, d)) == d", diff(q0, integ(q0, d, 1.0)), d, 1e-12)
        for d in (np.zeros(m.nv), 1e-7 * rng.standard_normal(m.nv)):
            J = np.asarray(jax.jacfwd(lambda x: model.difference(q0, model.integrate_position(q0, x, 1.0)))(jnp.asarray(d)))
            assert np.all(np.isfinite(J))
            check(f"{name} d difference(q0, q0 (+) d) / dd near 0", J, np.eye(m.nv), 1e-6)
    # series / exact branches of quat_log agree at the switch (s^2 = 1e-8)
    for s in (np.sqrt(0.999e-8), np.sqrt(1.001e-8)):
        assert abs(float(rbd.quat_log(jnp.array([np.sqrt(1 - s * s), s, 0, 0]))[0]) - 2 * np.arcsin(s)) < 1e-18


@pytest.mark.parametrize("name", _cases())
def test_wrench_mapping_matches_mujoco(name):
    """sum_b Jb_b^T W_b == mj_applyFT (force at xpos + torque), and == MuJoCo's xfrc_applied
    after moving the torque to xipos (checked through forward dynamics: ID with the wrench at
    MuJoCo's qacc is zero)."""
    m, model, *_ = setup(name)
    rng = np.random.default_rng(2)
    bodies = np.arange(1, m.nbody)
    for _ in range(3):
        s = random_state(m, len(bodies), rng)
        d = mj_data(m, s["q"], s["v"])
        W = s["W"]
        Jb = np.asarray(model.body_jacobian(s["q"]))
        gf = np.asarray(model.generalized_force(s["q"], W, bodies))
        check(f"{name} generalized_force == sum Jb^T W", gf, sum(Jb[b].T @ w for b, w in zip(bodies, W)), 1e-12)
        check(f"{name} generalized_force vs mj_applyFT", gf, mj_wrench_qfrc(m, d, W, bodies), 1e-12)
        xfrc = np.zeros((m.nbody, 6))
        for b, w in zip(bodies, W):
            xfrc[b, :3] = w[:3]
            xfrc[b, 3:] = w[3:] - np.cross(d.xipos[b] - d.xpos[b], w[:3])     # torque about xipos
        d.xfrc_applied[:] = xfrc
        mujoco.mj_forward(m, d)
        res = np.asarray(model.inverse_dynamics_wrench(s["q"], s["v"], d.qacc, W, bodies))
        check(f"{name} ID_wrench(qacc of xfrc_applied) == 0", res, np.zeros(m.nv),
              1e-11 * max(1.0, float(np.abs(gf).max())))
    # omitted wrench: the existing inverse dynamics, bit for bit
    s = random_state(m, len(bodies), rng)
    a = model.inverse_dynamics_wrench(s["q"], s["v"], s["v_next"], np.zeros((len(bodies), 6)), bodies)
    np.testing.assert_allclose(a, model.inverse_dynamics(s["q"], s["v"], s["v_next"]), rtol=0, atol=1e-13)


@pytest.mark.parametrize("name", _cases())
def test_body_twist_matches_mj_objectVelocity(name):
    m, model, *_ = setup(name)
    rng = np.random.default_rng(3)
    for _ in range(3):
        s = random_state(m, 1, rng)
        d = mj_data(m, s["q"], s["v"])
        tw = np.asarray(model.body_twist(s["q"], s["v"]))
        ref = np.zeros((m.nbody, 6))
        res = np.zeros(6)
        for b in range(1, m.nbody):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, b, res, 0)
            ref[b] = np.concatenate([res[3:], res[:3]])
        check(f"{name} body_twist vs mj_objectVelocity(XBODY)", tw, ref, 1e-12)


# ----------------------------------------------------------------------------- scene and actuation
def test_scene_selection_and_errors():
    m = mujoco.MjModel.from_xml_string(FEATURES)
    with pytest.raises(NotImplementedError, match="box on a moving body"):
        contact.Scene.from_mujoco(m)                                  # boxes / capsules collide too
    with pytest.raises(NotImplementedError, match="'shin' \\(capsule on a moving body\\)"):
        contact.Scene.from_mujoco(m, geoms=["knee", "shin"])
    with pytest.raises(NotImplementedError, match="'floor' \\(plane on the world body\\)"):
        contact.Scene.from_mujoco(m, geoms=["knee", "floor"])
    with pytest.raises(NotImplementedError, match="not a plane"):
        contact.Scene.from_mujoco(m, geoms=["knee"], planes=["toe"])
    sc = contact.Scene.from_mujoco(m, skip_unsupported=True)
    assert set(sc.sphere_names) == set(FEATURE_SPHERES) and len(sc.skipped) == 6
    sc = contact.Scene.from_mujoco(m, geoms=FEATURE_SPHERES)
    body = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("composite", "ball", "leaf", "tip")}
    assert list(sc.bodies) == sorted(body.values()) and sc.nb == 4
    assert list(sc.sphere_slot) == [0, 1, 2, 2, 3]                   # toe and heel share the leaf body
    assert sc.plane_names == ("floor",)
    np.testing.assert_allclose(sc.plane_normal[0], [0, -np.sin(0.2), np.cos(0.2)], atol=1e-6)
    # heel (contype 2) does not pair with the floor; knee has priority 1 -> its friction 0.5
    assert [tuple(p) for p in sc.pairs] == [(0, 0), (1, 0), (2, 0), (4, 0)]
    np.testing.assert_allclose(sc.pair_mu, [0.5, 1.0, 1.2, 1.0])
    json.dumps(sc.to_dict())
    if os.path.exists(GO2):
        g = mujoco.MjModel.from_xml_path(GO2)
        with pytest.raises(NotImplementedError):
            contact.Scene.from_mujoco(g)
        sc = contact.Scene.from_mujoco(g, geoms=["FL", "FR", "RL", "RR"])
        assert sc.body_names == ("FL_calf", "FR_calf", "RL_calf", "RR_calf")
        assert sc.plane_names == ("ground (implicit)",) and list(sc.pair_mu) == [0.8] * 4
        np.testing.assert_allclose(sc.sphere_radius, 0.022)
        assert contact.Scene.from_mujoco(g, geoms=["FL"], ground_friction=1.0).pair_mu[0] == 1.0


def test_sphere_plane_gap_matches_mj_geomDistance():
    m, model, sc, ST, fns = setup("features")
    rng = np.random.default_rng(4)
    for _ in range(3):
        q = random_state(m, sc.nb, rng)["q"]
        d = mj_data(m, q)
        pos, rot, _ = [np.asarray(x) for x in fns["kin"](q)]
        for (si, pi) in sc.pairs:
            k = sc.sphere_slot[si]
            c = pos[k] + rot[k] @ sc.sphere_pos[si]
            check("features sphere centre vs geom_xpos", c, d.geom_xpos[sc.sphere_geom[si]], 1e-12)
            gap = sc.plane_normal[pi] @ c - sc.sphere_radius[si] - sc.plane_offset[pi]
            fromto = np.zeros(6)
            ref = mujoco.mj_geomDistance(m, d, int(sc.sphere_geom[si]), int(sc.plane_geom[pi]), 10.0, fromto)
            check("features sphere-plane gap vs mj_geomDistance", gap, ref, 1e-12)


def test_actuation_matrix():
    m = mujoco.MjModel.from_xml_string(FEATURES)
    ST = contact.actuation_matrix(m)
    d = mujoco.MjData(m)
    d.ctrl[:] = np.random.default_rng(5).uniform(-1, 1, m.nu)
    mujoco.mj_forward(m, d)
    check("features S^T u vs qfrc_actuator", ST @ d.ctrl, d.qfrc_actuator, 1e-14)
    bad = FEATURES.replace('<motor joint="h2"/>', '<position joint="h2" kp="10"/>')
    with pytest.raises(NotImplementedError, match="torque motors"):
        contact.actuation_matrix(mujoco.MjModel.from_xml_string(bad))
    assert contact.actuator_ctrlrange(m) == [None, [-1.0, 1.0], None, None]


# ----------------------------------------------------------------------------- smooth functions
@pytest.mark.parametrize("name", _cases())
def test_smooth_functions_match_mujoco(name):
    m, model, sc, ST, fns = setup(name)
    rng = np.random.default_rng(6)
    b = sc.bodies
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(5):
        s = random_state(m, sc.nb, rng)
        d = mj_data(m, s["q"], s["v"])
        pos, rot, Jb = [np.asarray(x) for x in jax.jit(fns["kin"])(s["q"])]
        check(f"{name} kin body_pos vs xpos", pos, d.xpos[b], 1e-12)
        check(f"{name} kin body_rot vs xmat", rot, d.xmat[b].reshape(-1, 3, 3), 1e-12)
        for k, bk in enumerate(b):
            mujoco.mj_jacBody(m, d, jacp, jacr, int(bk))
            check(f"{name} kin Jb vs mj_jacBody", Jb[k], np.vstack([jacp, jacr]), 1e-12)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        check(f"{name} mass vs mj_fullM", jax.jit(fns["mass"])(s["q"]), M, 1e-12)
        R_ref = (M @ (s["v_next"] - s["v"]) / DT + d.qfrc_bias - d.qfrc_passive - ST @ s["u"]
                 - mj_wrench_qfrc(m, d, s["W"], b) / DT)
        R = jax.jit(fns["resid"])(s["q"], s["v"], s["v_next"], s["u"], s["W"])
        check(f"{name} resid vs MuJoCo", R, R_ref, 1e-11)
        d2 = mj_data(m, s["q"], s["v_next"])
        res, tw_ref = np.zeros(6), []
        for bk in b:
            mujoco.mj_objectVelocity(m, d2, mujoco.mjtObj.mjOBJ_XBODY, int(bk), res, 0)
            tw_ref.append(np.concatenate([res[3:], res[:3]]))
        check(f"{name} twist vs mj_objectVelocity", jax.jit(fns["twist"])(s["q"], s["v_next"]), tw_ref, 1e-12)
        q1 = s["q"].copy()
        mujoco.mj_integratePos(m, q1, s["v_next"], DT)
        check(f"{name} integrate vs mj_integratePos", jax.jit(fns["integrate"])(s["q"], s["v_next"]), q1, 1e-12)


@pytest.mark.parametrize("name", _cases())
def test_implicit_damping_matches_mujoco_euler(name):
    """implicit_damping=True: mass = M + dt D, and the step residual vanishes at MuJoCo's Euler velocity update
    (which integrates dof damping implicitly: (M + h D) qacc = qfrc_smooth), constraints and actuation off."""
    m, model, sc, ST, _ = setup(name)
    fns = contact.smooth_functions(model, sc, ST, DT, implicit_damping=True)
    rng = np.random.default_rng(9)
    m2 = mujoco.MjModel.from_xml_path(GO2) if name == "go2" else mujoco.MjModel.from_xml_string(FEATURES)
    m2.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT | mujoco.mjtDisableBit.mjDSBL_ACTUATION
    m2.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    m2.opt.timestep = DT
    assert np.any(m2.dof_damping > 0)
    for _ in range(3):
        s = random_state(m2, sc.nb, rng)
        d = mj_data(m2, s["q"], s["v"])
        M = np.zeros((m2.nv, m2.nv))
        mujoco.mj_fullM(m2, d, M)
        check(f"{name} implicit mass vs M + dt D", jax.jit(fns["mass"])(s["q"]), M + DT * np.diag(m2.dof_damping), 1e-12)
        mujoco.mj_step(m2, d)
        R = jax.jit(fns["resid"])(s["q"], s["v"], np.array(d.qvel), np.zeros(m2.nu), np.zeros((sc.nb, 6)))
        check(f"{name} implicit resid at MuJoCo Euler v_next", R, np.zeros(m2.nv), 1e-9)


# ----------------------------------------------------------------------------- Jacobians
def _plus(m, q, d):
    q = np.array(q, float)
    mujoco.mj_integratePos(m, q, d, 1.0)
    return q


def jac_refs(model, fns, s):
    """Dense reference of every Jacobian-plan output by JAX autodiff of the function composed with
    integrate (input tangent) and difference (output tangent of integrate)."""
    q, v, vn, u, W = (jnp.asarray(s[k]) for k in ("q", "v", "v_next", "u", "W"))
    z = jnp.zeros(model.nv)
    qp = lambda d: model.integrate_position(q, d, 1.0)  # noqa: E731
    qn = fns["integrate"](q, vn)
    return dict(
        resid_jac=[jax.jacfwd(lambda d: fns["resid"](qp(d), v, vn, u, W))(z), jax.jacfwd(lambda x: fns["resid"](q, x, vn, u, W))(v)],
        twist_jac=[jax.jacfwd(lambda d: fns["twist"](qp(d), vn).reshape(-1))(z)],
        integrate_jac=[jax.jacfwd(lambda d: model.difference(qn, fns["integrate"](qp(d), vn)))(z),
                       jax.jacfwd(lambda x: model.difference(qn, fns["integrate"](q, vn + x)))(z)])


def fd_refs(m, fns, s, eps=1e-6):
    """Central finite differences with MuJoCo's mj_integratePos / mj_differentiatePos."""
    nv = m.nv
    out = {k: [] for k in ("dR_dq", "dR_dv", "dtw_dq", "dqn_dq", "dqn_dv")}
    qn0 = np.asarray(fns["integrate"](s["q"], s["v_next"]))

    def tangent_at_qn(q1):
        r = np.zeros(nv)
        mujoco.mj_differentiatePos(m, r, 1.0, qn0, np.asarray(q1))
        return r
    for i in range(nv):
        e = np.zeros(nv)
        e[i] = eps
        qp, qm = _plus(m, s["q"], e), _plus(m, s["q"], -e)
        R = lambda q, v: np.asarray(fns["resid"](q, v, s["v_next"], s["u"], s["W"]))  # noqa: E731
        out["dR_dq"].append((R(qp, s["v"]) - R(qm, s["v"])) / (2 * eps))
        out["dR_dv"].append((R(s["q"], s["v"] + e) - R(s["q"], s["v"] - e)) / (2 * eps))
        tw = lambda q: np.asarray(fns["twist"](q, s["v_next"])).reshape(-1)  # noqa: E731
        out["dtw_dq"].append((tw(qp) - tw(qm)) / (2 * eps))
        out["dqn_dq"].append((tangent_at_qn(fns["integrate"](qp, s["v_next"]))
                              - tangent_at_qn(fns["integrate"](qm, s["v_next"]))) / (2 * eps))
        out["dqn_dv"].append((tangent_at_qn(fns["integrate"](s["q"], s["v_next"] + e))
                              - tangent_at_qn(fns["integrate"](s["q"], s["v_next"] - e))) / (2 * eps))
    o = {k: np.stack(v, axis=1) for k, v in out.items()}
    return dict(resid_jac=[o["dR_dq"], o["dR_dv"]], twist_jac=[o["dtw_dq"]], integrate_jac=[o["dqn_dq"], o["dqn_dv"]])


@pytest.mark.parametrize("name", _cases())
def test_tangent_jacobians_vs_autodiff_and_fd(name):
    m, model, sc, ST, fns = setup(name)
    cf = contact.casadi_functions(model, sc, ST, DT)
    rng = np.random.default_rng(7)
    for it in range(3):
        s = random_state(m, sc.nb, rng)
        ad = jac_refs(model, fns, s)
        fd = fd_refs(m, fns, s) if it < 2 else None
        for p in ("resid_jac", "twist_jac", "integrate_jac"):
            f = cf[p]
            got = f(*[s[n].reshape(-1) for n in f.name_in()])
            got = [got] if f.n_out() == 1 else list(got)
            for k, g in enumerate(got):
                g = np.asarray(ca.DM(g).full())
                check(f"{name} {p}.{f.name_out(k)} (CasADi) vs jax autodiff", g, np.asarray(ad[p][k]), 1e-11)
                if fd is not None:
                    check(f"{name} {p}.{f.name_out(k)} (CasADi) vs central FD", g, fd[p][k], 1e-6)
        # the blocks the plans leave out
        q, v, vn, u, W = (jnp.asarray(s[k]) for k in ("q", "v", "v_next", "u", "W"))
        _, _, Jb = fns["kin"](q)
        Jm = np.asarray(Jb).reshape(6 * sc.nb, m.nv)
        check(f"{name} dR/dv_next == M / dt", jax.jacfwd(lambda x: fns["resid"](q, v, x, u, W))(vn),
              np.asarray(fns["mass"](q)) / DT, 1e-12)
        check(f"{name} dR/du == -S^T", jax.jacfwd(lambda x: fns["resid"](q, v, vn, x, W))(u), -ST, 1e-13)
        check(f"{name} dR/dW == -Jb^T / dt", np.asarray(jax.jacfwd(lambda x: fns["resid"](q, v, vn, u, x))(W)).reshape(m.nv, -1),
              -Jm.T / DT, 1e-12)
        check(f"{name} dtwist/dv_next == Jb", np.asarray(jax.jacfwd(lambda x: fns["twist"](q, x))(vn)).reshape(-1, m.nv), Jm, 1e-13)
    blk = contact.known_blocks(ST)["dR_du"]
    D = np.zeros((blk["rows"], blk["cols"]))
    for c in range(blk["cols"]):
        for e in range(blk["colptr"][c], blk["colptr"][c + 1]):
            D[blk["rowidx"][e], c] = blk["values"][e]
    np.testing.assert_array_equal(D, -ST)


# ----------------------------------------------------------------------------- plans on the GPU and the manifest
def ccs_values(A, out):
    A = np.asarray(A, float).reshape(out["rows"], out["cols"])
    cols = np.repeat(np.arange(out["cols"]), np.diff(out["colptr"]))
    return A[np.asarray(out["rowidx"], int), cols]


@pytest.mark.parametrize("name", _cases())
def test_plans_on_gpu_and_manifest(name, tmp_path):
    from cusadi2.jax.primitive import cusadi2_eval, ext_for
    m, model, sc, ST, fns = setup(name)
    man = contact.compile_plans(model, sc, ST, DT, str(tmp_path), dtype="double", ctrlrange=contact.actuator_ctrlrange(m))
    assert json.load(open(tmp_path / "manifest.json")) == json.loads(json.dumps(man))
    assert (man["nq"], man["nv"], man["nu"], man["nb"], man["dt"]) == (m.nq, m.nv, m.nu, sc.nb, DT)
    sizes = dict(q=m.nq, v=m.nv, v_next=m.nv, u=m.nu, W=6 * sc.nb)
    expect_out = dict(kin=[(3 * sc.nb, 1), (9 * sc.nb, 1), (6 * sc.nb, m.nv)], mass=[(m.nv, m.nv)], resid=[(m.nv, 1)],
                      twist=[(6 * sc.nb, 1)], integrate=[(m.nq, 1)], resid_jac=[(m.nv, m.nv)] * 2,
                      twist_jac=[(6 * sc.nb, m.nv)], integrate_jac=[(m.nv, m.nv)] * 2)
    for p, rec in man["plans"].items():
        assert os.path.exists(rec["path"])
        assert all(i["nnz"] == sizes[i["name"]] for i in rec["inputs"])
        assert [(o["rows"], o["cols"]) for o in rec["outputs"]] == expect_out[p]
        assert all(len(o["rowidx"]) == o["nnz"] == o["colptr"][-1] for o in rec["outputs"])
        assert rec["serial"] or rec["peak_live_slots"] <= man["max_live"]
        print(f"[plan] {name} {p:14s} instr {rec['n_instructions']:6d} cse {rec['n_instructions_cse']:6d} "
              f"levels {rec['n_levels']:4d} peak_live {rec['peak_live_slots']:5d} serial {rec['serial']} "
              f"nnz_out {[o['nnz'] for o in rec['outputs']]} build {rec['build_s']:.1f}s")
    # GPU evaluation of every plan against the JAX functions (CCS order)
    B = 16
    rng = np.random.default_rng(8)
    states = [random_state(m, sc.nb, rng) for _ in range(B)]
    ext = ext_for(np.float64)
    refs = []
    for s in states:
        pos, rot, Jb = fns["kin"](s["q"])
        r = dict(kin=[pos, rot, np.asarray(Jb).reshape(6 * sc.nb, m.nv)], mass=[fns["mass"](s["q"])],
                 resid=[fns["resid"](s["q"], s["v"], s["v_next"], s["u"], s["W"])],
                 twist=[fns["twist"](s["q"], s["v_next"])], integrate=[fns["integrate"](s["q"], s["v_next"])])
        r.update(jac_refs(model, fns, s))
        refs.append(r)
    for pid, (p, rec) in enumerate(man["plans"].items(), start=900_001):
        ext.install_plan(pid, open(rec["path"], "rb").read(), 0, rec["serial"])
        try:
            xs = [jnp.asarray(np.stack([states[b][i["name"]].reshape(-1) for b in range(B)])) for i in rec["inputs"]]
            outs = cusadi2_eval(xs, plan_id=pid, batch=B, dtype=np.float64,
                                nnz_out=tuple(o["nnz"] for o in rec["outputs"]))
            for k, o in enumerate(rec["outputs"]):
                got = np.asarray(outs[k])
                ref = np.stack([ccs_values(refs[b][p][k], o) for b in range(B)])
                check(f"{name} GPU {p}.{o['name']} vs JAX", got, ref, 1e-11)
        finally:
            ext.free_plan(pid)
