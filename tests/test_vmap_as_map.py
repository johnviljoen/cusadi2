"""cusadi2.jax.vmap_as_map: jax.vmap traced as lax.map (a stage map) while tracing for to_mx.

It hooks a private JAX internal (jax._src.interpreters.batching.batch), so the first tests guard the
contract: when a JAX release changes it, they fail here, by name, instead of later as a TypeError in a
user's trace or as a silently unstaged problem."""
import inspect
import sys
import threading

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.extend.core import jaxpr_as_fun

import cusadi2.jax  # noqa: F401  (registers the module)
from cusadi2.staging import StagingError

vam = sys.modules["cusadi2.jax.to_mx"]
jax.config.update("jax_enable_x64", True)


def prims(closed):
    """Top-level primitives, looking through jit as to_mx does."""
    out = []
    for e in closed.jaxpr.eqns:
        out += prims(e.params["jaxpr"]) if e.primitive.name in ("jit", "pjit") else [e.primitive.name]
    return out


def traced(fun, *args):
    with vam.vmap_as_map():
        return jax.make_jaxpr(fun)(*args)


def check(fun, *args, scan=True):
    """fun traced under vmap_as_map has a top-level scan iff `scan`, and evaluates like plain JAX."""
    closed = traced(fun, *args)
    assert ("scan" in prims(closed)) == scan, prims(closed)
    got = jaxpr_as_fun(closed)(*args)
    want = jax.tree_util.tree_leaves(fun(*args))
    assert len(got) == len(want)
    for g, w in zip(got, want):
        np.testing.assert_allclose(np.asarray(g), np.asarray(w), rtol=1e-12, atol=1e-12)
    return closed


A = jnp.arange(12.0).reshape(3, 4) / 7.0
B = jnp.arange(4.0) / 3.0


# ----------------------------------------------------------------------------- the JAX contract
def test_batch_signature_contract():
    """batch(fun, axis_data, in_dims, out_dim_dests, ...): the four leading parameters vmap_as_map reads."""
    from jax._src.interpreters import batching
    names = list(inspect.signature(batching.batch).parameters)[:4]
    assert names == ["fun", "axis_data", "in_dims", "out_dim_dests"], names


def test_vmap_routes_through_batch():
    """jax.vmap still applies itself through batching.batch from vmap_f, with no axis name by default."""
    from jax._src import core
    from jax._src.interpreters import batching
    seen = []
    orig = batching.batch

    def spy(fun, axis_data, *a, **k):
        seen.append((sys._getframe(1).f_code.co_name, axis_data))
        return orig(fun, axis_data, *a, **k)
    batching.batch = spy
    try:
        jax.vmap(jnp.sin)(B)
    finally:
        batching.batch = orig
    assert len(seen) == 1 and seen[0][0] == "vmap_f"
    assert seen[0][1].name is core.no_axis_name and seen[0][1].size == 4


def test_probe_passes_and_patch_is_restored():
    from jax._src.interpreters import batching
    orig = batching.batch
    vam._PROBED.clear()
    with vam.vmap_as_map():
        assert batching.batch is vam._batch
        with vam.vmap_as_map():                  # nested contexts
            assert batching.batch is vam._batch
        assert batching.batch is vam._batch
    assert batching.batch is orig and vam._PROBED.get(jax.__version__)
    with pytest.raises(ValueError):
        with vam.vmap_as_map():
            raise ValueError
    assert batching.batch is orig


# ----------------------------------------------------------------------------- semantics
def test_in_axes_out_axes_kwargs_pytrees():
    check(lambda a, b: jax.vmap(lambda r, s: jnp.sin(r) * s)(a, b[:3]), A, B)
    check(lambda a: jax.vmap(lambda c: c ** 2, in_axes=1, out_axes=1)(a), A)
    check(lambda a: jax.vmap(lambda c: c ** 2, in_axes=-1, out_axes=-1)(a), A)
    check(lambda a, b: jax.vmap(lambda r, s: r * s, in_axes=(0, None))(a, b), A, B)
    check(lambda a: jax.vmap(lambda t: (t["u"] + 1, t["v"].sum()), in_axes=({"u": 0, "v": 1},),
                             out_axes=(1, 0))({"u": a, "v": a.T}), A)
    check(lambda a: jax.vmap(lambda r, *, s: r * s)(a, s=a), A)      # keyword args map on axis 0
    check(lambda a: jax.jit(jax.vmap(jnp.cos))(a), A)                # inside jit


def test_vmap_built_before_the_trace():
    vf = jax.vmap(lambda r: jnp.exp(r) - r)
    check(lambda a: vf(a), A)


def test_nested_vmap_is_one_map():
    closed = check(lambda a: jax.vmap(lambda r: jax.vmap(jnp.tanh)(r) * r)(a), A)
    scans = [e for e in closed.jaxpr.eqns if e.primitive.name == "scan"]
    assert len(scans) == 1
    assert "scan" not in [e.primitive.name for e in scans[0].params["jaxpr"].jaxpr.eqns]


def test_jacobians_stay_batched():
    """jacfwd / jacrev / hessian use vmap internally: those are not stage maps."""
    f = lambda v: jnp.sin(v) * v.sum()
    check(lambda b: jax.jacfwd(f)(b), B, scan=False)
    check(lambda b: jax.jacrev(f)(b), B, scan=False)
    check(lambda b: jax.hessian(lambda v: jnp.sum(jnp.sin(v) ** 2))(b), B, scan=False)
    check(lambda a: jax.vmap(jax.jacfwd(f))(a), A)                  # a user vmap of a jacobian: a map


def test_fallbacks_keep_jax_batching():
    """What a lax.map cannot express stays a batched vmap: correct values, no map."""
    check(lambda a: jax.vmap(lambda r: r - lax.pmean(r, "i"), axis_name="i")(a), A, scan=False)
    check(lambda: jax.vmap(lambda: jnp.ones(2), in_axes=(), axis_size=3)(), scan=False)


def test_unmapped_outputs():
    check(lambda b: jax.vmap(lambda s: 2.0 * s, out_axes=None, sum_match=True)(b), B)
    with pytest.raises(StagingError, match="out_axes=None"):
        traced(lambda b: jax.vmap(lambda s: (s, jnp.ones(2)), out_axes=(0, None))(b), B)


def test_other_threads_are_not_affected():
    """The patch is process-wide while active, the interception per thread."""
    inside, other = threading.Event(), {}

    def worker():
        inside.wait()
        other["jaxpr"] = jax.make_jaxpr(jax.vmap(jnp.sin))(B)
    t = threading.Thread(target=worker)
    t.start()
    with vam.vmap_as_map():
        inside.set()
        t.join()
    assert "scan" not in prims(other["jaxpr"])
