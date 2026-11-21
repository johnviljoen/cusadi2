"""JAX -> CasADi MX, keeping the stage structure JAX states: the front end of `cusadi2.staging`.

    g = cusadi2.jax.to_mx(fun, x, p)        # fun(x, p) -> tuple of arrays; x, p example pytrees
    g.x, g.p, g.outs                        # MX symbols and the outputs (each flattened, row-major)

Every top-level `lax.map` (a carry-free `scan`) or `jax.vmap` (traced as a lax.map, `vmap_as_map`)
becomes `F.map(n)` with F the body as an SX `casadi.Function` (traced by `cusadi2.jax.interpret`).
The map inputs are nonzero gathers of the x leaves where they are plain slices / gathers of x (else
an SX helper Function call); the rest of the top level (the glue) is one SX Function call on x, p and
the map outputs. Nothing about stages is decided here: `cusadi2.staging.derive` reads them off the graph,
exactly as for a hand-written CasADi graph. Without any map the graph is a single glue call (a flat
problem).

Layout: an x or p leaf of JAX shape (L, *rest) is an MX symbol (prod(rest), L), column k = horizon
index k (the same flat order as JAX's row-major array); a 1-d x leaf (L,) is (1, L), a 0-d / 1-d p leaf
of size n is (n, 1). A p leaf that a map reads row by row ((L, k), k >= 1, write a per-stage scalar as
(L, 1)) becomes a per-stage parameter in cusadi2.staging.
"""
from __future__ import annotations

import contextlib
import sys
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import casadi as ca
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.extend.core import Literal

from ..staging import StagingError
from .interpret import RULES, _arr, _bind_constants, _is_sym, eval_jaxpr, recording, sx_inputs, to_sx_vector


def _names(arr) -> List[str]:
    return [e.name() if isinstance(e, ca.SX) and e.is_symbolic() else None for e in np.asarray(arr).reshape(-1)]


# ----------------------------------------------------------------------------- vmap -> lax.map
# jax.vmap has no public hook, and its batched trace leaves no trace of the map in the jaxpr (only
# batched primitives), so the map is caught where vmap_f applies it: jax._src.interpreters.batching.batch,
# which vmap_f looks up at call time (a vmap built before the trace is caught too). The contract used:
# batch(fun, axis_data, in_dims, out_dim_dests, ...) returns an object whose call_wrapped(*args_flat)
# gives (outs_flat, out_dims). Everything else (extra arguments such as sum_match / transform_stack)
# is forwarded untouched, and every case a lax.map cannot express exactly falls back to JAX's own
# batching (correct values, just no stage map). `_probe` checks the contract once per process and
# fails loudly if a JAX release breaks it.
_PATCH_LOCK = threading.Lock()
_PATCH = {"count": 0, "orig": None}
_LOCAL = threading.local()          # per thread: .active (open contexts), .depth (map bodies entered)
_PROBED: Dict[str, bool] = {}


def _from_user_vmap() -> bool:
    """True when batch() was called by jax.vmap's vmap_f, other than for the vmaps jax._src.api builds
    itself (jacfwd, jacrev, hessian): those stay batched (a jacobian is not a stage map). False for
    other callers of batching.batch (hijax)."""
    f = sys._getframe(2)                        # _from_user_vmap <- _batch <- vmap_f
    if f is None or f.f_code.co_name != "vmap_f" or f.f_globals.get("__name__") != "jax._src.api":
        return False
    f = f.f_back
    while f is not None and f.f_globals.get("__name__") in ("jax._src.traceback_util", "functools"):
        f = f.f_back                            # api_boundary's wrapper
    return f is None or f.f_globals.get("__name__") != "jax._src.api"


class _AsMap:
    """Stands in for batch(...)'s result: call_wrapped runs fun under lax.map over the mapped axes."""

    def __init__(self, fun, in_dims, out_dim_dests, sum_match):
        self.fun, self.in_dims, self.out_dim_dests, self.sum_match = fun, in_dims, out_dim_dests, sum_match

    def call_wrapped(self, *args):
        dims = self.in_dims() if callable(self.in_dims) else self.in_dims
        mapped = [jnp.moveaxis(a, d, 0) for a, d in zip(args, dims) if d is not None]

        def body(xs):
            it = iter(xs)
            full = [next(it) if d is not None else a for a, d in zip(args, dims)]
            _LOCAL.depth += 1
            try:
                return list(self.fun.call_wrapped(*full))
            finally:
                _LOCAL.depth -= 1
        outs = lax.map(body, mapped)
        dests = self.out_dim_dests() if callable(self.out_dim_dests) else self.out_dim_dests
        res = []
        for o, d in zip(outs, dests):
            if d is None:
                if not self.sum_match:
                    raise StagingError("vmap_as_map: out_axes=None (an unmapped output) is only supported "
                                       "with sum_match=True; return it mapped, or compute it outside the vmap")
                res.append(jnp.sum(o, axis=0))
            elif isinstance(d, int):
                res.append(jnp.moveaxis(o, 0, d))
            else:
                raise StagingError(f"vmap_as_map: unsupported out_axes entry {d!r}")
        return res, list(dests)


def _no_axis_name(name) -> bool:
    from jax._src import core
    return name is None or name is getattr(core, "no_axis_name", None)


def _batch(fun, axis_data, in_dims, out_dim_dests, *args, **kwargs):
    orig = _PATCH["orig"]
    if not getattr(_LOCAL, "active", 0) or _LOCAL.depth > 0 or not _from_user_vmap():
        return orig(fun, axis_data, in_dims, out_dim_dests, *args, **kwargs)
    dims = in_dims() if callable(in_dims) else in_dims
    plain = all(d is None or (isinstance(d, int) and not isinstance(d, bool)) for d in dims)
    if (not plain or all(d is None for d in dims)            # ragged / spec axes; axis_size only
            or not _no_axis_name(getattr(axis_data, "name", None))  # axis_name: collectives need batching
            or getattr(axis_data, "spmd_name", None)):
        return orig(fun, axis_data, in_dims, out_dim_dests, *args, **kwargs)
    sum_match = kwargs.get("sum_match", args[0] if args else False)
    return _AsMap(fun, dims, out_dim_dests, sum_match)


def _probe():
    """Fail loudly when this JAX no longer routes a user jax.vmap through batching.batch as assumed."""
    if _PROBED.get(jax.__version__):
        return
    jaxpr = jax.make_jaxpr(jax.vmap(lambda a, b: a * b, in_axes=(1, None)))(jnp.zeros((3, 2)), 1.0)
    if not any(e.primitive.name == "scan" for e in jaxpr.jaxpr.eqns):
        raise RuntimeError(
            f"cusadi2.jax.vmap_as_map: jax {jax.__version__} no longer routes jax.vmap through "
            "jax._src.interpreters.batching.batch, so a vmap would not become a stage map. Pin jax to the "
            "last version that works and update cusadi2/jax/to_mx.py (see tests/test_vmap_as_map.py).")
    _PROBED[jax.__version__] = True


@contextlib.contextmanager
def vmap_as_map():
    """While tracing (in this thread): every jax.vmap called from user code is traced as lax.map over
    its mapped arguments, so the body stays one sub-jaxpr (a stage map) instead of batched primitives.
    Kept as JAX's own batching: vmaps nested in a map body, the vmaps inside jacfwd / jacrev / hessian,
    and vmaps a lax.map cannot express (axis_name / spmd_axis_name, only axis_size, non-integer
    in_axes). out_axes=None is supported only with sum_match=True."""
    from jax._src.interpreters import batching
    with _PATCH_LOCK:
        if _PATCH["count"] == 0:
            _PATCH["orig"] = batching.batch
            batching.batch = _batch
        _PATCH["count"] += 1
    prev = (getattr(_LOCAL, "active", 0), getattr(_LOCAL, "depth", 0))
    _LOCAL.active, _LOCAL.depth = prev[0] + 1, 0
    try:
        _probe()
        yield
    finally:
        _LOCAL.active, _LOCAL.depth = prev
        with _PATCH_LOCK:
            _PATCH["count"] -= 1
            if _PATCH["count"] == 0:
                batching.batch = _PATCH["orig"]
                _PATCH["orig"] = None


# ----------------------------------------------------------------------------- translator
class _Translator:
    def __init__(self, x_syms, p_sym, x_mx, p_mx):
        self.where: Dict[str, tuple] = {}            # SX symbol name -> (MX leaf vector, index)
        for s, m in zip(x_syms + [p_sym], x_mx + [p_mx]):
            for i in range(s.numel()):
                self.where[s[i].name()] = (m, i)
        self.x_syms, self.p_sym = x_syms, p_sym
        self.x_mx, self.p_mx = x_mx, p_mx
        self.maps: List[dict] = []                   # dict(F, n, ins (MX), ph (SX sym), out sizes)

    def to_mx(self, arr) -> ca.MX:
        """Object / numeric array (row-major) -> MX column: a nonzero gather when every element is an
        element of one x leaf or p, a constant when numeric, else a call of an SX helper Function."""
        flat = np.asarray(arr).reshape(-1)
        if not _is_sym(np.asarray(arr)):
            return ca.MX(ca.DM(np.asarray(flat, np.float64)))
        nms = _names(flat)
        if all(nm is not None and nm in self.where for nm in nms):
            leaves = {id(self.where[nm][0]) for nm in nms}
            if len(leaves) == 1:
                leaf = self.where[nms[0]][0]
                return leaf.nz[[self.where[nm][1] for nm in nms]]
        args = self.x_syms + [self.p_sym]
        h = ca.Function(f"in{len(self.maps)}", args, [to_sx_vector(flat)])
        return h.call(self.x_mx + [self.p_mx])[0]

    def scan(self, ins, eqn):
        p = eqn.params
        if "num_consts" in p:
            nc, nk = p["num_consts"], p["num_carry"]
            consts, carry, xs = list(ins[:nc]), list(ins[nc:nc + nk]), list(ins[nc + nk:])
        else:
            consts, carry, xs = [list(t) for t in p["ft_in"].update(ins).unpack()]
        if carry:
            raise StagingError("a scan with a carry is sequential, not a stage map; use lax.map / vmap")
        if p["reverse"]:
            raise StagingError("reverse scan")
        n, m = p["length"], len(self.maps)
        # the body as an SX Function of (consts..., one iteration of xs...), all flat (row-major)
        syms, arrs = [], []
        for j, a in enumerate(consts):
            s, ar = sx_inputs(f"c{j}", np.shape(a)); syms.append(s); arrs.append(ar)
        for j, a in enumerate(xs):
            s, ar = sx_inputs(f"x{j}", np.shape(a)[1:]); syms.append(s); arrs.append(ar)
        outs = eval_jaxpr(p["jaxpr"], arrs)
        F = ca.Function(f"stage{m}", syms, [to_sx_vector(o) for o in outs])
        # map inputs: consts whole (repeated), xs as (size, n): column t = iteration t
        mx_in = [self.to_mx(a) for a in consts]
        mx_in += [ca.reshape(self.to_mx(a), int(np.prod(np.shape(a)[1:], dtype=np.int64)), n) for a in xs]
        y = F.map(n)(*mx_in)
        y = list(y) if isinstance(y, (list, tuple)) else [y]
        results, ph = [], []
        for k, o in enumerate(outs):
            s, ar = sx_inputs(f"ph{m}_{k}", (n,) + np.shape(o))
            results.append(ar); ph.append(s)
        self.maps.append(dict(F=F, n=n, ph=ph, y=[ca.vec(v) for v in y]))
        return results

    def run(self, closed, args):
        jaxpr, env = closed.jaxpr, {}

        def read(v):
            return np.asarray(v.val) if isinstance(v, Literal) else env[v]
        for v, c in zip(jaxpr.constvars, closed.consts):
            env[v] = np.asarray(c)
        for v, a in zip(jaxpr.invars, args):
            env[v] = np.asarray(a)
        for eqn in jaxpr.eqns:
            name, ins = eqn.primitive.name, [read(v) for v in eqn.invars]
            if name == "scan":
                out = self.scan(ins, eqn)
            elif name in ("pjit", "jit"):
                out = self.run(eqn.params["jaxpr"], ins)
            elif name in RULES:
                out = RULES[name](ins, eqn)
            elif not any(_is_sym(a) for a in ins):
                out = _bind_constants(eqn, ins)
            else:
                raise StagingError(f"primitive {name!r} has no SX rule")
            out = out if isinstance(out, (list, tuple)) else [out]
            for v, o in zip(eqn.outvars, out):
                env[v] = _arr(o)
        return [read(v) for v in jaxpr.outvars]


@dataclass
class MXGraph:
    x: List[ca.MX]            # one MX symbol per x leaf
    p: List[ca.MX]            # one MX symbol per p leaf, shaped like the x leaves
    outs: List[ca.MX]         # fun's outputs, each flattened (row-major) to a column
    x_names: List[str]        # the leaves' tree paths
    x_tree: Any
    p_tree: Any
    x_shapes: List[tuple]     # JAX shapes of the x leaves
    p_shapes: List[tuple]
    n_maps: int
    g: Optional[ca.MX] = None     # lookups (cusadi2.loads): the values read, an input of the graph
    idx: Optional[ca.MX] = None   # and their positions in the global p vector (concatenated leaves)


def trace(fun, x, p):
    """The jaxpr of fun(x, p) as to_mx sees it (vmap traced as lax.map, outputs raveled), and a stable
    text of it (the jaxpr printed, plus every constant's bytes) to key caches on: one trace serves
    both the key and the translation. Returns (closed jaxpr, key text)."""
    x_leaves, x_tree = jax.tree_util.tree_flatten(x)
    p_leaves, p_tree = jax.tree_util.tree_flatten(p)

    def flat_fn(*leaves):
        xx = jax.tree_util.tree_unflatten(x_tree, leaves[:len(x_leaves)])
        pp = jax.tree_util.tree_unflatten(p_tree, leaves[len(x_leaves):])
        out = fun(xx, pp)
        out = tuple(out) if isinstance(out, (tuple, list)) else (out,)
        return tuple(jnp.ravel(o) for o in out)
    avals = [jax.ShapeDtypeStruct(np.shape(l), np.float64) for l in x_leaves + p_leaves]
    with vmap_as_map():
        closed = jax.make_jaxpr(flat_fn)(*avals)
    parts = [str(closed.jaxpr), str(x_tree), str(p_tree)]
    for c in closed.consts:
        a = np.asarray(c)
        parts.append(f"{a.dtype}{a.shape}:" + a.tobytes().hex())
    return closed, "\n".join(parts)


def leaf_names(tree, kind: str, taken=()) -> List[str]:
    """Symbol names for the leaves of a pytree: the tree path ("s" for x.s, "q" for x["q"]). A leaf
    of a list / tuple, the root leaf, or a name already in `taken` (p's names are taken after x's:
    the staging layout needs them distinct) is prefixed with `kind`: "x0", "p1", "pq"."""
    out, used = [], set(taken)
    for i, (k, _) in enumerate(jax.tree_util.tree_flatten_with_path(tree)[0]):
        nm = jax.tree_util.keystr(k).strip(".[]'")
        if not nm or nm[0].isdigit() or nm in used:
            nm = f"{kind}{nm or i}"
        while nm in used:
            nm += "_"
        used.add(nm)
        out.append(nm)
    return out


def to_mx(fun, x, p, traced=None) -> MXGraph:
    """Trace fun(x, p) -> array or tuple of arrays (x, p: example pytrees; only shapes are used) into a
    CasADi MX graph; see the module docstring. `traced`: the closed jaxpr from `trace(fun, x, p)`
    (skips tracing again)."""
    x_leaves, x_tree = jax.tree_util.tree_flatten(x)
    x_names = leaf_names(x, "x")
    p_leaves, p_tree = jax.tree_util.tree_flatten(p)
    p_size = int(sum(np.size(l) for l in p_leaves))
    closed = trace(fun, x, p)[0] if traced is None else traced

    x_syms, x_arrs = zip(*[sx_inputs(f"X{i}", np.shape(l)) for i, l in enumerate(x_leaves)]) if x_leaves else ((), ())
    p_sym, p_arr = sx_inputs("P", (p_size,))

    def mx_shape(l, horizon_1d):
        s = np.shape(l)
        if len(s) >= 2:
            return int(np.prod(s[1:], dtype=np.int64)), s[0]
        if len(s) == 1 and horizon_1d:
            return 1, s[0]                    # an x leaf (L,): one scalar per horizon index
        return int(np.size(l)), 1
    X = [ca.MX.sym(nm, *mx_shape(l, True)) for nm, l in zip(x_names, x_leaves)]
    p_names = leaf_names(p, "p", x_names)
    Pl = [ca.MX.sym(nm, *mx_shape(l, False)) for nm, l in zip(p_names, p_leaves)]   # one per p leaf
    Pm = ca.vertcat(*[ca.vec(v) for v in Pl]) if Pl else ca.MX(0, 1)
    T = _Translator(list(x_syms), p_sym, [ca.vec(v) for v in X], Pm)
    p_parts, at = [], 0
    for l in p_leaves:
        k = int(np.size(l))
        p_parts.append(p_arr[at:at + k].reshape(np.shape(l)))
        at += k
    with recording(p_sym) as rec:            # lookups into p (gather / dynamic_slice at traced positions)
        outs = T.run(closed, list(x_arrs) + p_parts)
    ph = [s for m in T.maps for s in m["ph"]]
    ys = [y for m in T.maps for y in m["y"]]
    shapes = dict(x_shapes=[tuple(np.shape(l)) for l in x_leaves], p_shapes=[tuple(np.shape(l)) for l in p_leaves])
    if not rec.ghosts:
        glue = ca.Function("glue", list(x_syms) + [p_sym] + ph, [to_sx_vector(o) for o in outs])
        mx_outs = glue.call([ca.vec(v) for v in X] + [Pm] + ys)
        return MXGraph(x=X, p=Pl, outs=list(mx_outs), x_names=x_names, x_tree=x_tree, p_tree=p_tree,
                       n_maps=len(T.maps), **shapes)
    # each value read is an input g_j of the glue, its position in p an extra output (cusadi2.loads)
    G = ca.vertcat(*rec.ghosts)
    glue = ca.Function("glue", list(x_syms) + [p_sym] + ph + [G], [to_sx_vector(o) for o in outs] + [ca.vertcat(*rec.index)])
    Gm = ca.MX.sym("G", G.numel())
    mx_outs = glue.call([ca.vec(v) for v in X] + [Pm] + ys + [Gm])
    return MXGraph(x=X, p=Pl, outs=list(mx_outs[:-1]), x_names=x_names, x_tree=x_tree, p_tree=p_tree,
                   n_maps=len(T.maps), g=Gm, idx=mx_outs[-1], **shapes)
