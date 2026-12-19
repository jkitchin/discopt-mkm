"""Differentiable JAX simulation path: compile a mechanism + reactor to pure JAX.

Every other reactor solver in this package (:func:`~discopt.mkm.solve_steady_state`,
:func:`~discopt.mkm.solve_transient`, :func:`~discopt.mkm.solve_pfr`) assembles a
collocation or feasibility NLP and solves it. That suits design and optimization.
Parameter estimation, Fisher information and profile likelihood need something
else: the reactor as a *differentiable function* from parameters to responses.
This module provides that function, written in pure JAX so it composes with
``jax.jacfwd`` / ``jax.jacrev`` / ``jax.jit``::

    import discopt.mkm as mk

    sim = mk.compile_jax(model, mk.JaxPFR(feed={"CO": 1.0, "O2": 0.5}, basis="molar_flow",
                                          pressure=1.0),
                         parameters=["Ea_1", "Ea_2"])
    out = sim(sim.theta0, W=[0.5, 1.0, 2.0])     # dict of arrays
    J = jax.jacfwd(sim.predictor("flow:CO2", W=[0.5, 1.0, 2.0]))(sim.theta0)

Building blocks
---------------
- :func:`compile_mechanism` -> :class:`JaxMechanism`: rates of progress
  ``rates(lnkf, theta, activities)`` and the surface pseudo-steady state
  ``steady_state(lnkf, activities)``, differentiated implicitly (no unrolled
  Newton tape).
- :func:`compile_jax` -> :class:`JaxSimulation`: a mechanism plus a reactor
  (:class:`~discopt.mkm.DifferentialReactor`, :class:`~discopt.mkm.CSTR`,
  :class:`JaxPFR`, :class:`~discopt.mkm.Batch`) as one callable
  ``sim(theta, **design)``.
- :func:`fit_least_squares`, :func:`fisher_information`,
  :func:`profile_likelihood`: weighted least squares, FIM / covariance and
  profiles on top of any ``predict(theta) -> array``, with exact JAX Jacobians.

Numerics
--------
Every nonlinear solve is a damped Newton iteration (with pseudo-transient
continuation for the steady states) inside ``lax.while_loop``, wrapped in a
``jax.custom_jvp`` whose tangent is the implicit-function derivative
``dx/dp = -(dF/dx)^-1 dF/dp``. Surface coverages are solved in log coordinates,
so they stay positive and tiny coverages are resolved. If the steady-state
solve fails from its start (e.g. a strongly bound product nearly saturates the
surface), it is restarted from the end of an implicit-Euler transient from a
bare surface. Net rates and gas production at a surface pseudo-steady state
are corrected onto the adsorbate balances, weighted by each step's roundoff error, so a fast,
nearly equilibrated step does not report the roundoff of ``rf - rr`` as a rate
(and does not mask the gas change it carries in an integration step's
tolerance). Reactors that evolve
(PFR along catalyst mass, batch in time) are integrated with the 3-stage
Radau IIA method (order 5, L-stable, stiffly accurate) on a fixed mesh, the
surface treated as an index-1 DAE. Each step is warm-started from the previous
one, which keeps the surface root on the branch connected to the inlet: a
poisoned zero-turnover root that exists at some parameter sets is not jumped
to. Derivatives are exact for the discretization.

A solve that fails to converge returns ``NaN`` rather than a wrong number.

Scope
-----
Temperature is fixed at compile time (compile once per temperature). Lateral
interactions, coverage-dependent enthalpies and quasi-equilibrated steps are not
supported on this path (the NLP solvers handle them).
"""

from __future__ import annotations

import functools
import math
import warnings
from dataclasses import dataclass, field
from collections.abc import Callable

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import numpy as np

from discopt.mkm import numeric
from discopt.mkm.model import MicrokineticModel
from discopt.mkm.reaction import Reaction
from discopt.mkm.reactors import CSTR, Batch, DifferentialReactor
from discopt.mkm.species import Adsorbate, GasSpecies, Site

jax.config.update("jax_enable_x64", True)

__all__ = [
    "JaxPFR",
    "JaxMechanism",
    "JaxSimulation",
    "JaxFitResult",
    "compile_mechanism",
    "compile_jax",
    "fit_least_squares",
    "fisher_information",
    "profile_likelihood",
]

_ZMIN = -700.0  # log-coverage floor (exp(-700) ~ 1e-304)
# absolute tolerance of an integration step, relative to the total feed (gas
# rows) or to a full monolayer (coverage rows)
_ATOL = 1e-10
# a failed integration step is redone adaptively: up to _ATTEMPTS tries, from a
# step _SPLIT times smaller (or the last adaptive step, if smaller), shrinking by
# _SPLIT on failure and doubling on success (see _DAE.integrate). A steep front
# can need steps 1e-9 of a substep and back up again (issue 34).
_SPLIT = 16
_ATTEMPTS = 256
# the surface residual of an integration step is normalized by at least the
# fluxes a gas amount of this fraction of the absolute tolerance would carry
# (see _PFRSystem.scale_activities)
_SCALE_FLOOR = 1e-4
# an accepted PFR step must leave the surface at a pseudo-steady state: its
# residual, normalized by the end state's own one-way fluxes, below this
_SURFACE_TOL = 1e-6


# ---------------------------------------------------------------------------
# differentiable root finder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SolveOpts:
    """Static (hashable) options for :func:`_root`."""

    mask: tuple  # 1.0 on rows that get a pseudo-transient term, 0.0 otherwise
    lo: tuple
    hi: tuple
    max_iter: int = 200
    tol: float = 1e-11  # stop iterating below this residual
    accept: float = 1e-8  # report converged below this residual (else NaN)
    max_step: float = 5.0
    dt0: float = 1.0
    polish: int = 3
    grow: float = 2.0  # accept a step whose residual grows by at most this factor
    # polish by damped Newton under the natural monotonicity test (see
    # _polish_natural) rather than plain Newton steps kept while they help
    natural: bool = False


def _norm(r):
    n = jnp.max(jnp.abs(r)) if r.shape[0] else jnp.asarray(0.0)
    return jnp.where(jnp.isfinite(n), n, jnp.inf)


def _iterate(fun, x0, args, opts: _SolveOpts):
    """Damped Newton with pseudo-transient continuation; returns ``(x, rnorm)``."""
    mask = jnp.asarray(opts.mask, dtype=jnp.float64)
    lo = jnp.asarray(opts.lo, dtype=jnp.float64)
    hi = jnp.asarray(opts.hi, dtype=jnp.float64)
    grow_ok = opts.grow

    def F(x):
        return fun(x, args)

    x0 = jnp.clip(x0, lo, hi)
    r0 = F(x0)

    def cond(s):
        _, _, nr, _, _, k = s
        return (nr > opts.tol) & (k < opts.max_iter)

    def body(s):
        x, r, nr, dt, lam, k = s
        J = jax.jacfwd(F)(x)
        A = jnp.diag(mask / dt) - J
        dx = jnp.linalg.solve(A, r)
        big = jnp.max(jnp.abs(dx))
        fac = jnp.minimum(1.0, opts.max_step / jnp.maximum(big, 1e-300)) * lam
        xt = jnp.clip(x + fac * dx, lo, hi)
        rt = F(xt)
        nt = _norm(rt)
        ok = jnp.isfinite(nt) & jnp.all(jnp.isfinite(xt)) & (nt < grow_ok * nr)
        ratio = jnp.clip(nr / jnp.maximum(nt, 1e-300), 0.2, 10.0)
        x = jnp.where(ok, xt, x)
        r = jnp.where(ok, rt, r)
        nr = jnp.where(ok, nt, nr)
        dt = jnp.where(ok, jnp.minimum(dt * ratio, 1e15), dt * 0.1)
        lam = jnp.where(ok, jnp.minimum(1.0, 2.0 * lam), 0.5 * lam)
        return x, r, nr, dt, lam, k + 1

    s0 = (x0, r0, _norm(r0), jnp.asarray(opts.dt0), jnp.asarray(1.0), 0)
    x, _, nr, _, _, _ = jax.lax.while_loop(cond, body, s0)

    if opts.natural:
        return _polish_natural(F, x, nr, opts, lo, hi)

    # polish: plain Newton steps, kept only while they reduce the residual. A
    # residual normalized by one-way fluxes must reach roundoff, not just
    # ``tol``: a near-equilibrium net rate can be 1e-12 of the fluxes.
    def polish(carry, _):
        x, nr = carry
        J = jax.jacfwd(F)(x)
        xt = jnp.clip(x - jnp.linalg.solve(J, F(x)), lo, hi)
        nt = _norm(F(xt))
        better = jnp.all(jnp.isfinite(xt)) & (nt < nr)
        return (jnp.where(better, xt, x), jnp.where(better, nt, nr)), None

    (x, nr), _ = jax.lax.scan(polish, (x, nr), None, length=opts.polish)
    return x, nr


def _polish_natural(F, x, nr, opts: _SolveOpts, lo, hi):
    """Up to ``opts.polish`` damped Newton steps from ``x``; the best iterate.

    A residual normalized by one-way fluxes must reach roundoff, not just
    ``tol``: a near-equilibrium net rate can be 1e-12 of the fluxes, and a
    slow mode held by a fast, nearly equilibrated step (issue 37) shows up
    in the residual only ~1e-7 of the fast flux, so a loosely converged
    state can carry a large relative error in small coverages. The rows are
    normalized by fluxes that saturate, so the residual's max-norm is a poor
    merit function for Newton: it rejects good steps there. A step is kept
    instead by the natural monotonicity test (Deuflhard), which is invariant
    to how the rows are scaled: the next Newton correction, computed with
    the current Jacobian, must shrink. The iterate with the smallest residual
    is returned, so polishing never makes a solve worse.
    """
    tiny = 1e-14

    def cond(s):
        _, _, _, k, go = s
        return go & (k < opts.polish)

    def body(s):
        x, bx, bn, k, _ = s
        lu = jax.scipy.linalg.lu_factor(jax.jacfwd(F)(x))
        dx = -jax.scipy.linalg.lu_solve(lu, F(x))
        ndx = jnp.max(jnp.abs(dx))
        ok_dx = jnp.isfinite(ndx)
        lam0 = jnp.minimum(1.0, opts.max_step / jnp.maximum(ndx, 1e-300))

        def trial(lam):
            xt = jnp.clip(x + lam * dx, lo, hi)
            dbar = -jax.scipy.linalg.lu_solve(lu, F(xt))
            nb = jnp.max(jnp.abs(dbar))
            return xt, jnp.isfinite(nb) & (nb <= (1.0 - 0.25 * lam) * ndx)

        def ls_cond(c):
            lam, _, ok = c
            return ~ok & (lam > 1e-9)

        def ls_body(c):
            lam, _, _ = c
            lam = 0.5 * lam
            xt, ok = trial(lam)
            return lam, xt, ok

        xt0, ok0 = trial(lam0)
        _, xt, ok = jax.lax.while_loop(ls_cond, ls_body, (lam0, xt0, ok0))
        ok = ok & ok_dx & jnp.all(jnp.isfinite(xt))
        x = jnp.where(ok, xt, x)
        nt = _norm(F(x))
        better = ok & (nt < bn)
        bx = jnp.where(better, x, bx)
        bn = jnp.where(better, nt, bn)
        go = ok & (ndx > tiny * (1.0 + jnp.max(jnp.abs(jnp.where(jnp.isfinite(x), x, 0.0)))))
        return x, bx, bn, k + 1, go

    _, x, nr, _, _ = jax.lax.while_loop(cond, body, (x, x, nr, 0, jnp.all(jnp.isfinite(x))))
    return x, nr


@functools.partial(jax.custom_jvp, nondiff_argnums=(0, 3, 4))
def _root(fun, x0, args, opts: _SolveOpts, restart=None):
    """Solve ``fun(x, args) = 0`` from ``x0``; NaN where it fails to converge.

    Differentiable in ``args`` by the implicit-function theorem (the guess
    ``x0`` carries no derivative). ``restart(args) -> x`` (optional) gives a
    second starting point, tried only when the solve from ``x0`` fails.
    """
    x0 = jax.lax.stop_gradient(x0)
    if restart is None:
        x, nr = _iterate(fun, x0, args, opts)
    else:
        # two tries through one traced solve: from x0, then (only if that
        # failed) from restart(args)
        def attempt(c, k):
            x, nr = c
            failed = ~(nr < opts.accept)
            start = jax.lax.cond(failed & (k > 0), lambda: restart(args), lambda: x0)
            return jax.lax.cond(failed, lambda: _iterate(fun, start, args, opts), lambda: (x, nr)), None

        (x, nr), _ = jax.lax.scan(attempt, (x0, jnp.asarray(jnp.inf)), jnp.arange(2))
    return jnp.where(nr < opts.accept, x, jnp.nan)


@_root.defjvp
def _root_jvp(fun, opts, restart, primals, tangents):
    x0, args = primals
    _, dargs = tangents
    x = _root(fun, x0, args, opts, restart)
    J = jax.jacfwd(lambda xx: fun(xx, args))(x)
    _, dF = jax.jvp(lambda a: fun(x, a), (args,), (dargs,))
    return x, -jnp.linalg.solve(J, dF)


# ---------------------------------------------------------------------------
# compiled mechanism
# ---------------------------------------------------------------------------


def _check_supported(mkm: MicrokineticModel):
    if any(r.equilibrated for r in mkm.reactions):
        raise NotImplementedError(
            "the JAX simulation path does not support equilibrated (quasi-equilibrium) "
            "steps; give them kinetics (A/Ea or kf/Keq) or use solve_steady_state"
        )
    if getattr(mkm, "_interactions", None):
        raise NotImplementedError("the JAX simulation path does not support lateral interactions")
    if any(callable(sp.H) for sp in mkm.species):
        raise NotImplementedError("the JAX simulation path does not support coverage-dependent enthalpies")


def _resolve(mkm, key, kinds):
    """A species object from an object or a name, restricted to ``kinds``."""
    sp = mkm._by_name.get(key) if isinstance(key, str) else key
    if sp is None or not isinstance(sp, kinds):
        raise KeyError(f"unknown species {key!r}")
    return sp


class JaxMechanism:
    """A mechanism compiled to pure JAX functions at a fixed temperature.

    Arrays follow model order: ``gas_names`` for gas activities,
    ``adsorbate_names`` for coverages, ``site_names`` for free sites,
    ``reaction_names`` for rates. ``lnkf`` / ``lnK`` are natural logs of the
    forward rate constants and equilibrium constants (``kr = kf / K``); the
    nominal values (from the model's kinetics and thermodynamics) are ``lnkf0``
    and ``lnK0``.
    """

    def __init__(self, mkm: MicrokineticModel, T: float | None = None):
        _check_supported(mkm)
        self.model = mkm
        self.T = float(mkm.T if T is None else T)
        self.R = float(mkm.R)
        self.gas = list(mkm.gas_species)
        self.ads = list(mkm.adsorbates)
        self.sites = list(mkm.sites)
        self.reactions = list(mkm.reactions)
        self.gas_names = [g.name for g in self.gas]
        self.adsorbate_names = [a.name for a in self.ads]
        self.site_names = [s.name for s in self.sites]
        self.reaction_names = [r.name for r in self.reactions]
        ng, na, ns = len(self.gas), len(self.ads), len(self.sites)
        self.ng, self.na, self.ns, self.nr = ng, na, ns, len(self.reactions)

        # activity layout: [gas (ng), adsorbates (na), free sites (ns)]
        pos = {}
        for i, g in enumerate(self.gas):
            pos[g] = i
        for i, a in enumerate(self.ads):
            pos[a] = ng + i
        for i, s in enumerate(self.sites):
            pos[s] = ng + na + i
        self._pos = pos

        def side(stoich):
            return tuple((pos[s], float(c)) for s, c in stoich.items())

        self._reac = [side(r.reactants) for r in self.reactions]
        self._prod = [side(r.products) for r in self.reactions]
        S = np.zeros((ng + na + ns, self.nr))
        for j, r in enumerate(self.reactions):
            for s, nu in r.net_stoich().items():
                S[pos[s], j] = nu
        self._S = jnp.asarray(S)
        self._absS = jnp.asarray(np.abs(S))
        # reaction orders of each activity on the forward / reverse side
        Rf, Rr = np.zeros_like(S), np.zeros_like(S)
        for j in range(self.nr):
            for i, c in self._reac[j]:
                Rf[i, j] += abs(c)
            for i, c in self._prod[j]:
                Rr[i, j] += abs(c)
        self._reac_order, self._prod_order = jnp.asarray(Rf), jnp.asarray(Rr)
        # site membership: B[s, :] sums adsorbates on site s plus its free site
        B = np.zeros((ns, na + ns))
        for i, a in enumerate(self.ads):
            B[self.sites.index(a.site), i] = 1.0
        for i in range(ns):
            B[i, na + i] = 1.0
        self._B_np = B
        self._B = jnp.asarray(B)

        kf, kr = numeric.rate_constants(mkm, self.T, None)
        self.reversible = np.array([not r.irreversible for r in self.reactions])
        lnkf = np.array([math.log(kf[r]) for r in self.reactions])
        lnK = np.array([
            math.log(kf[r]) - math.log(kr[r]) if not r.irreversible else 0.0 for r in self.reactions
        ])
        self.lnkf0 = jnp.asarray(lnkf)
        self.lnK0 = jnp.asarray(lnK)
        self._rev = jnp.asarray(self.reversible.astype(float))

    # -- index helpers ----------------------------------------------------
    def gas_index(self, key) -> int:
        return self.gas.index(_resolve(self.model, key, GasSpecies))

    def adsorbate_index(self, key) -> int:
        return self.ads.index(_resolve(self.model, key, Adsorbate))

    def site_index(self, key) -> int:
        return self.sites.index(_resolve(self.model, key, Site))

    def reaction_index(self, key) -> int:
        if isinstance(key, (int, np.integer)):
            return int(key)
        if isinstance(key, Reaction):
            return self.reactions.index(key)
        for j, r in enumerate(self.reactions):
            if r.name == key or r.equation() == key:
                return j
        raise KeyError(f"unknown reaction {key!r}")

    def gas_vector(self, values) -> jnp.ndarray:
        """``{gas: value}`` (objects or names) or an array -> array in gas order."""
        if isinstance(values, dict):
            out = [0.0] * self.ng
            vals = list(values.items())
            for k, v in vals:
                out[self.gas_index(k)] = v
            return jnp.asarray(jnp.stack([jnp.asarray(v, dtype=jnp.float64) for v in out]))
        v = jnp.asarray(values, dtype=jnp.float64)
        if v.shape != (self.ng,):
            raise ValueError(f"expected {self.ng} gas values ({self.gas_names}), got shape {v.shape}")
        return v

    def coverage_vector(self, values) -> jnp.ndarray:
        """``{adsorbate: coverage}`` or an array -> array in adsorbate order."""
        if isinstance(values, dict):
            out = [0.0] * self.na
            for k, v in values.items():
                out[self.adsorbate_index(k)] = v
            return jnp.stack([jnp.asarray(v, dtype=jnp.float64) for v in out]) if out else jnp.zeros(0)
        return jnp.asarray(values, dtype=jnp.float64)

    # -- kinetics ---------------------------------------------------------
    def free_sites(self, theta):
        """Free-site coverages from the site balance."""
        return 1.0 - self._B[:, : self.na] @ theta

    def _one_way(self, lnkf, lnK, act):
        kf = jnp.exp(lnkf)
        kr = self._rev * jnp.exp(lnkf - jnp.where(self._rev > 0, lnK, 0.0))
        rf, rr = [], []
        for j in range(self.nr):
            pf = kf[j]
            for i, c in self._reac[j]:
                pf = pf * act[i] ** c
            pr = kr[j]
            for i, c in self._prod[j]:
                pr = pr * act[i] ** c
            rf.append(pf)
            rr.append(pr)
        return jnp.stack(rf), jnp.stack(rr)

    def _act(self, gas, theta, free):
        return jnp.concatenate([jnp.asarray(gas, dtype=jnp.float64), theta, free])

    def one_way_rates(self, lnkf, theta, activities, lnK=None):
        """Forward and reverse rates ``(rf, rr)`` per reaction."""
        lnK = self.lnK0 if lnK is None else lnK
        return self._one_way(lnkf, lnK, self._act(activities, theta, self.free_sites(theta)))

    def rates(self, lnkf, theta, activities, lnK=None):
        """Net rates of progress ``r_j = rf_j - rr_j`` (free sites from the site balance)."""
        rf, rr = self.one_way_rates(lnkf, theta, activities, lnK)
        return rf - rr

    def production(self, lnkf, theta, activities, lnK=None):
        """Net production rates ``(gas (ng,), adsorbates (na,))`` per site."""
        p = self._S @ self.rates(lnkf, theta, activities, lnK)
        return p[: self.ng], p[self.ng : self.ng + self.na]

    # -- rates at a surface pseudo-steady state -----------------------------
    # A fast, nearly equilibrated step has a net rate that is a tiny difference
    # of huge one-way rates, so ``rf - rr`` carries a roundoff error that can
    # exceed the turnover itself. At a surface steady state the adsorbate
    # balances ``S_ads r = 0`` hold, so that error can be removed: the net
    # rates are corrected by the smallest change, weighted by each step's
    # expected roundoff error, that satisfies the balances. The correction
    # lands on the steps that carry the error and leaves accurate ones as
    # computed. Equivalently, gas production is ``M r`` with
    # ``M = S_gas - L S_ads`` and the noisy columns of ``M`` eliminated. In
    # exact arithmetic at a steady state both are the plain ``S r``; the
    # weights carry no derivative (the term they would add is ``~ S_ads r = 0``).
    def _noise(self, rf, rr, act):
        """Expected roundoff error of each net rate, from the relative error of
        the activities it uses. A free site comes from the site balance
        ``1 - sum(theta)``, so on a nearly saturated surface it is known only to
        ``eps / theta_free``; an adsorbate, stored as a log coverage, to
        ``eps * (1 + |ln theta|)``."""
        eps = float(np.finfo(np.float64).eps)
        ng, na = self.ng, self.na
        a = jnp.maximum(act, 1e-300)
        rel = jnp.concatenate([
            jnp.full(ng, eps),
            eps * (1.0 + jnp.abs(jnp.log(a[ng : ng + na]))),
            jnp.minimum(eps / a[ng + na :], 1.0),
        ])
        return eps * (rf + rr) + (rel @ self._reac_order) * rf + (rel @ self._prod_order) * rr

    def _reduction(self, rf, rr, act):
        """Normalized noise weights ``w`` and ``pinv(S_ads diag(w))`` (no derivatives)."""
        w = jax.lax.stop_gradient(self._noise(rf, rr, act))
        w = w / (jnp.max(w, initial=0.0) + 1e-300)
        Sa = self._S[self.ng : self.ng + self.na]
        return w, jax.lax.stop_gradient(jnp.linalg.pinv(Sa * w[None, :]))

    def _balanced_rates(self, rf, rr, act):
        """Net rates corrected onto the adsorbate balances (see above)."""
        r = rf - rr
        if self.na == 0:
            return r
        w, Ap = self._reduction(rf, rr, act)
        Sa = self._S[self.ng : self.ng + self.na]
        return r - w * (Ap @ (Sa @ r))

    def _gas_production(self, rf, rr, act):
        """Gas production with noisy steps eliminated, and its one-way flux scale.

        Returns ``(M r, |M| (rf + rr))``: the scale counts only the steps that
        still move gas once the surface balances are used, so a fast
        adsorption at equilibrium does not mask the net change it carries.
        """
        Sg = self._S[: self.ng]
        if self.na == 0:
            return Sg @ (rf - rr), self._absS[: self.ng] @ (rf + rr)
        w, Ap = self._reduction(rf, rr, act)
        Sa = self._S[self.ng : self.ng + self.na]
        M = Sg - ((Sg * w[None, :]) @ Ap) @ Sa
        return M @ (rf - rr), jnp.abs(M) @ (rf + rr)

    # -- surface pseudo-steady state --------------------------------------
    def _surface_fluxes(self, z, lnkf, lnK, gas):
        """Net and gross (one-way) production of each adsorbate at log coverages ``z``."""
        na = self.na
        act = jnp.concatenate([gas, jnp.exp(z)])
        rf, rr = self._one_way(lnkf, lnK, act)
        net = self._S[self.ng : self.ng + na] @ (rf - rr)
        gross = self._absS[self.ng : self.ng + na] @ (rf + rr)
        return net, gross

    def _surface_scale(self, z, lnkf, lnK, gas):
        """Per-adsorbate flux scale (non-differentiated) for normalizing the residual."""
        _, gross = self._surface_fluxes(z, lnkf, lnK, gas)
        floor = 1e-13 * jnp.max(gross, initial=0.0) + 1e-300
        return jax.lax.stop_gradient(gross + floor)

    def _surface_residual(self, z, lnkf, lnK, gas, scale=None):
        """Surface residual in log coverages ``z`` (adsorbates + free).

        Adsorbate rows are net production divided by ``scale`` (default: the
        one-way flux at ``z`` itself, which bounds the row in [-1, 1] and suits
        pseudo-transient continuation; integration steps pass the flux at the
        step start, so Newton sees the rate function itself). Site rows are the
        site balances.
        """
        net, gross = self._surface_fluxes(z, lnkf, lnK, gas)
        if scale is None:
            scale = gross + jax.lax.stop_gradient(1e-13 * jnp.max(gross, initial=0.0)) + 1e-300
        return jnp.concatenate([net / scale, 1.0 - self._B @ jnp.exp(z)])

    def _ss_opts(self, max_iter=300):
        n = self.na + self.ns
        return _SolveOpts(
            mask=tuple([1.0] * self.na + [0.0] * self.ns),
            lo=tuple([_ZMIN] * n),
            hi=tuple([0.0] * n),
            max_iter=max_iter,
            polish=min(30, max_iter),  # damped Newton after continuation (issue 37)
            natural=True,
        )

    def default_guess(self):
        """Log-coverage start: each site shared equally by its free site and adsorbates."""
        counts = self._B_np.sum(axis=1)
        per = np.concatenate([[1.0 / counts[self.sites.index(a.site)] for a in self.ads], 1.0 / counts])
        return jnp.asarray(np.log(per))

    def _guess_z(self, guess):
        if guess is None:
            return self.default_guess()
        theta = self.coverage_vector(guess)
        theta = jnp.clip(theta, 1e-12, 1.0)
        free = jnp.clip(self.free_sites(theta), 1e-12, 1.0)
        return jnp.log(jnp.concatenate([theta, free]))

    def _steady_state_z(self, lnkf, lnK, gas, z0, max_iter=300):
        return _root(_ss_fun(self), z0, (lnkf, lnK, gas), self._ss_opts(max_iter),
                     _ss_restart(self, max_iter))

    def _transient_start(self, lnkf, lnK, gas, max_steps: int = 300):
        """Log coverages reached by integrating the surface from a bare start.

        The fallback start of the steady-state solve. From a uniform guess,
        Newton (even with pseudo-transient continuation on the normalized
        residual) can stall when the steady surface is nearly saturated by one
        species, e.g. a product that binds strongly and is absent from the gas.
        Following the physical transient instead, by implicit (backward) Euler
        steps of growing size from a nearly bare surface, reaches the steady
        state connected to the clean surface. It stops once the steady residual
        is small (or after ``max_steps`` steps); Newton then converges from
        there.
        """
        na, ns = self.na, self.ns
        n = na + ns
        args = (lnkf, lnK, gas)
        opts = _SolveOpts(mask=tuple([0.0] * n), lo=tuple([_ZMIN] * n), hi=tuple([0.0] * n),
                          max_iter=40, tol=1e-12, accept=1e-9, polish=1, grow=1e3)
        fun = _be_fun(self)
        theta = jnp.full(na, 1e-12)
        z = jnp.log(jnp.concatenate([theta, jnp.clip(self.free_sites(theta), 1e-300, 1.0)]))
        _, gross = self._surface_fluxes(z, lnkf, lnK, gas)
        dt = 1e-3 / (jnp.max(gross, initial=0.0) + 1e-300)

        def steady_res(z):
            return _norm(self._surface_residual(z, lnkf, lnK, gas))

        def cond(s):
            _, _, k, res = s
            return (k < max_steps) & (res > 1e-6)

        def body(s):
            z, dt, k, res = s
            th_old = jnp.exp(z[:na])
            _, gross = self._surface_fluxes(z, lnkf, lnK, gas)
            scale = th_old + dt * gross + 1e-300
            zt, nr = _iterate(fun, z, (args, th_old, dt, scale), opts)
            ok = nr < opts.accept
            z = jnp.where(ok, zt, z)
            dt = jnp.where(ok, dt * 4.0, dt * 0.25)
            return z, dt, k + 1, jnp.where(ok, steady_res(z), res)

        z, _, _, _ = jax.lax.while_loop(cond, body, (z, dt, 0, steady_res(z)))
        return z

    def steady_state(self, lnkf, activities, guess=None, lnK=None, max_iter: int = 300):
        """Adsorbate coverages at the surface pseudo-steady state (shape ``(na,)``).

        Differentiable in ``lnkf``, ``lnK`` and ``activities`` (implicit
        function theorem). ``guess`` (``{adsorbate: coverage}`` or an array)
        seeds the solve; it selects the branch when several roots exist. NaN
        if the solve does not converge.
        """
        lnK = self.lnK0 if lnK is None else lnK
        gas = self.gas_vector(activities)
        z = self._steady_state_z(lnkf, lnK, gas, self._guess_z(guess), max_iter)
        return jnp.exp(z[: self.na])


def _cached(owner, key, make):
    """One stable function object per ``(owner, key)``.

    The residual is a static (hashed) argument of :func:`_root`, so reusing the
    same object avoids retracing on every call.
    """
    cache = owner.__dict__.setdefault("_fun_cache", {})
    if key not in cache:
        cache[key] = make()
    return cache[key]


def _ss_fun(mech: JaxMechanism):
    def make():
        def f(z, args):
            lnkf, lnK, gas = args
            return mech._surface_residual(z, lnkf, lnK, gas)
        return f
    return _cached(mech, "steady_state", make)


def _ss_restart(mech: JaxMechanism, max_steps: int):
    """Fallback start of the steady-state solve (see :meth:`JaxMechanism._transient_start`)."""
    def make():
        def restart(args):
            lnkf, lnK, gas = args
            return mech._transient_start(lnkf, lnK, gas, max_steps)
        return restart
    return _cached(mech, ("steady_state_restart", max_steps), make)


def _be_fun(mech: JaxMechanism):
    """Residual of one implicit Euler step of the surface in log coverages.

    Adsorbate rows ``(theta - theta_old - dt * net) / scale`` with ``scale``
    fixed at the step start; site rows are the site balances.
    """
    def make():
        def f(z, a):
            (lnkf, lnK, gas), th_old, dt, scale = a
            na = mech.na
            net, _ = mech._surface_fluxes(z, lnkf, lnK, gas)
            th = jnp.exp(z[:na])
            return jnp.concatenate([(th - th_old - dt * net) / scale, 1.0 - mech._B @ jnp.exp(z)])
        return f
    return _cached(mech, "backward_euler", make)


def compile_mechanism(model: MicrokineticModel, T: float | None = None) -> JaxMechanism:
    """Compile ``model`` to a :class:`JaxMechanism` at temperature ``T`` (default ``model.T``)."""
    return JaxMechanism(model, T)


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------

_PARAM_KINDS = ("Ea", "lnA", "log10A", "lnkf", "lnKeq")


class _ParameterMap:
    """Map a parameter vector ``theta`` to ``(lnkf, lnK)``.

    Each entry is ``(kind, reaction)``: ``Ea`` (forward barrier; the reverse
    follows from the fixed equilibrium constant), ``lnA`` / ``log10A``
    (pre-exponential), ``lnkf`` (forward rate constant), ``lnKeq`` (equilibrium
    constant; the forward rate constant is held).
    """

    def __init__(self, mech: JaxMechanism, parameters):
        self.mech = mech
        self.entries = []
        self.names = []
        theta0 = []
        for p in parameters or []:
            kind, j, name = self._parse(p)
            rxn = mech.reactions[j]
            if kind in ("Ea", "lnA", "log10A") and rxn.explicit_rate:
                raise ValueError(f"{kind} is not defined for explicit-rate (kf/Keq) step {rxn.name!r}; use lnkf")
            if kind == "lnKeq" and rxn.irreversible:
                raise ValueError(f"lnKeq is not defined for irreversible step {rxn.name!r}")
            if kind == "Ea":
                nominal = rxn.Ea
            elif kind == "lnA":
                nominal = math.log(rxn.A)
            elif kind == "log10A":
                nominal = math.log10(rxn.A)
            elif kind == "lnkf":
                nominal = float(mech.lnkf0[j])
            else:
                nominal = float(mech.lnK0[j])
            self.entries.append((kind, j, float(nominal)))
            self.names.append(name)
            theta0.append(nominal)
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"duplicate parameters: {self.names}")
        # On one step, lnkf replaces the forward rate constant outright, so it
        # cannot be combined with Ea/lnA/log10A (which shift it); lnA and log10A
        # are the same quantity.
        by_step: dict = {}
        for kind, j, _ in self.entries:
            by_step.setdefault(j, set()).add(kind)
        for j, kinds in by_step.items():
            fwd = kinds & {"Ea", "lnA", "log10A", "lnkf"}
            if ("lnkf" in fwd and len(fwd) > 1) or {"lnA", "log10A"} <= fwd:
                raise ValueError(
                    f"conflicting parameters on step {j} ({mech.reactions[j].name!r}): {sorted(fwd)}; "
                    "lnkf sets the forward rate constant outright and lnA/log10A are the same "
                    "quantity, so use lnkf alone, or Ea with one of lnA/log10A"
                )
        self.theta0 = jnp.asarray(np.array(theta0, dtype=float))

    def _parse(self, p):
        if isinstance(p, str):
            kind, _, ref = p.rpartition("_")
            if kind not in _PARAM_KINDS or not ref.isdigit():
                raise ValueError(
                    f"parameter {p!r}: use '<kind>_<step index>' with kind in {_PARAM_KINDS}, "
                    "or a (kind, reaction) tuple"
                )
            return kind, int(ref), p
        kind, ref = p
        if kind not in _PARAM_KINDS:
            raise ValueError(f"parameter kind {kind!r} not in {_PARAM_KINDS}")
        j = self.mech.reaction_index(ref)
        return kind, j, f"{kind}_{j}"

    def __call__(self, theta):
        mech = self.mech
        lnkf, lnK = mech.lnkf0, mech.lnK0
        theta = jnp.asarray(theta, dtype=jnp.float64).reshape(-1)
        if theta.shape[0] != len(self.entries):
            raise ValueError(f"expected {len(self.entries)} parameters {self.names}, got {theta.shape[0]}")
        RT = mech.R * mech.T
        for i, (kind, j, nom) in enumerate(self.entries):
            v = theta[i]
            if kind == "Ea":
                lnkf = lnkf.at[j].add(-(v - nom) / RT)
            elif kind == "lnA":
                lnkf = lnkf.at[j].add(v - nom)
            elif kind == "log10A":
                lnkf = lnkf.at[j].add(math.log(10.0) * (v - nom))
            elif kind == "lnkf":
                lnkf = lnkf.at[j].set(v)
            else:  # lnKeq
                lnK = lnK.at[j].set(v)
        return lnkf, lnK


# ---------------------------------------------------------------------------
# reactors
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class JaxPFR:
    """Isothermal, isobaric plug-flow / packed-bed reactor for :func:`compile_jax` only.

    (For an NLP plug-flow solve use :func:`~discopt.mkm.solve_pfr`; the names
    and the default basis follow it.) The surface is at a local pseudo-steady
    state; the gas evolves along the axial coordinate ``W`` (catalyst mass, or
    a length). Outputs are returned at the positions ``W`` passed to the
    simulation (``solve_pfr``'s ``length`` is the last of them).

    ``basis="concentration"`` (default) tracks concentrations at constant
    superficial velocity; activities are the concentrations::

        dC_i/dW = (cat_density / velocity) * sum_j nu_ij r_j

    ``basis="molar_flow"`` tracks molar flows ``F_i`` with variable total
    moles; activities are partial pressures ``pressure * F_i / (sum F + inert)``::

        dF_i/dW = cat_density * sum_j nu_ij r_j

    Parameters
    ----------
    feed : dict
        Inlet concentrations (``concentration``) or molar flows (``molar_flow``),
        ``{gas: value}`` keyed by species objects or names.
    basis : {"concentration", "molar_flow"}
    pressure : float
        Total pressure (``molar_flow`` basis only, required there), in the
        units of the model's gas activities.
    inert : float
        Inert (non-reacting, not in the model) molar flow added to the total
        (``molar_flow`` basis only).
    cat_density : float
        Active sites per unit ``W``.
    velocity : float
        Superficial velocity (``concentration`` basis only).

    The dataclass is frozen: a simulation reads these settings when it is
    compiled, so build a new reactor (and simulation) to change them. It
    compares and hashes by identity (``feed`` is a dict), like the other
    reactor classes.
    """

    feed: dict
    basis: str = "concentration"
    pressure: float | None = None
    inert: float = 0.0
    cat_density: float = 1.0
    velocity: float = 1.0

    def __post_init__(self):
        if self.basis not in ("molar_flow", "concentration"):
            raise ValueError(f"JaxPFR basis must be 'concentration' or 'molar_flow', got {self.basis!r}")
        if self.basis == "molar_flow":
            if self.pressure is None or not float(self.pressure) > 0.0:
                raise ValueError("JaxPFR basis='molar_flow' needs a positive total pressure 'pressure'")
        elif self.pressure is not None or self.inert:
            raise ValueError("JaxPFR 'pressure' and 'inert' are only used with basis='molar_flow'")
        object.__setattr__(self, "feed", dict(self.feed))


def _reactor_settings(reactor) -> dict:
    """Snapshot of a reactor's settings, taken once by :func:`compile_jax`.

    A compiled (and jitted) simulation must not depend on later mutation of
    the reactor object, so every setting is read here.
    """
    if isinstance(reactor, JaxPFR):
        return {"feed": dict(reactor.feed), "basis": reactor.basis,
                "pressure": None if reactor.pressure is None else float(reactor.pressure),
                "inert": float(reactor.inert), "cat_density": float(reactor.cat_density),
                "velocity": float(reactor.velocity)}
    if isinstance(reactor, CSTR):
        basis = getattr(reactor, "basis", "concentration")
        pressure = getattr(reactor, "pressure", None)
        tau = getattr(reactor, "tau", None)
        return {"inlet": dict(reactor.inlet), "basis": basis, "cat": float(reactor.cat),
                "tau": None if tau is None else float(tau),
                "pressure": None if pressure is None else float(pressure)}
    if isinstance(reactor, Batch):
        return {"initial": dict(reactor.initial), "cat": float(reactor.cat)}
    if isinstance(reactor, DifferentialReactor):
        return {"pressures": dict(reactor.pressures)}
    raise TypeError(
        f"compile_jax supports DifferentialReactor, CSTR, JaxPFR and Batch, not {type(reactor).__name__}"
    )


def _named_keys(value):
    """A species-keyed design dict with names for keys (species objects are not
    sortable pytree keys); anything else unchanged."""
    if isinstance(value, dict):
        return {getattr(k, "name", k): v for k, v in value.items()}
    return value


def _check_grid(points, name):
    """Validate a concrete output grid (traced grids are left to the caller)."""
    if isinstance(points, jax.core.Tracer):
        return
    a = np.atleast_1d(np.asarray(points, dtype=float))
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError(f"{name} must be finite and >= 0 (measured from the inlet / t = 0), got {a}")
    if np.any(np.diff(a) < 0):
        raise ValueError(f"{name} must be sorted in increasing order, got {a}")


def _warn_unresolved(failed, substeps):
    """Host-side warning for an integration interval the adaptive steps did not cover."""
    if np.any(np.asarray(failed)):
        warnings.warn(
            f"compile_jax: an integration step could not be resolved (a steep front?); the "
            f"outputs from there on are NaN. Retry with more substeps (now {int(substeps)}) "
            f"or a finer output grid.", RuntimeWarning)


# Radau IIA, 3 stages (order 5, stiffly accurate)
_S6 = math.sqrt(6.0)
_RADAU_A = np.array([
    [(88 - 7 * _S6) / 360, (296 - 169 * _S6) / 1800, (-2 + 3 * _S6) / 225],
    [(296 + 169 * _S6) / 1800, (88 + 7 * _S6) / 360, (-2 - 3 * _S6) / 225],
    [(16 - _S6) / 36, (16 + _S6) / 36, 1 / 9],
])


class _DAE:
    """A semi-explicit index-1 DAE ``y_d' = f(x)``, ``0 = g(x)`` with ``x = [y_d, x_a]``.

    Subclasses provide ``f_gross(x, p) -> (f, gross)`` (``gross`` is a positive
    flux scale per differential row), ``g(x, p)`` (normalized algebraic residual),
    ``nd`` and bounds ``lo``/``hi`` for all of ``x``.
    """

    nd: int
    n: int
    lo: tuple
    hi: tuple

    def step_residual(self, X, args):
        p, xk, h, ref = args
        s = 3
        Xs = X.reshape(s, self.n)
        fs, _ = jax.vmap(lambda xx: self.f_gross(xx, p))(Xs)
        _, gk = self.f_gross(xk, p)
        scale = jax.lax.stop_gradient(jnp.abs(xk[: self.nd]) + jnp.abs(h) * gk + ref)
        A = jnp.asarray(_RADAU_A)
        dif = (Xs[:, : self.nd] - xk[: self.nd] - h * (A @ fs)) / scale
        gs = self.g_scale(xk, p, ref)
        alg = jax.vmap(lambda xx: self.g(xx, p, gs))(Xs)
        return jnp.concatenate([dif, alg], axis=1).reshape(-1)

    def step_opts(self):
        return _SolveOpts(mask=tuple([0.0] * (3 * self.n)), lo=self.lo * 3, hi=self.hi * 3,
                          max_iter=40, max_step=50.0, grow=1e3)

    def integrate(self, x0, p, points, substeps, ref):
        """States at ``points`` (sorted, measured from 0) starting from ``x0`` at 0.

        ``ref`` is the absolute-tolerance scale of each differential row.
        """
        fun = self._step_fun()
        opts = self.step_opts()

        def radau(x, h):
            return _root(fun, jnp.tile(x, 3), (p, x, h, ref), opts)[-self.n :]

        # A step whose Newton solve fails, or lands on a non-physical root of the
        # stage equations (a large step from a far-from-steady start, or across
        # a sharp front such as a reactant running out), is redone adaptively:
        # up to ``_ATTEMPTS`` tries, each shrinking the step by ``_SPLIT`` on
        # failure and doubling it on success; NaN (and a warning) if the
        # interval is not covered. The first try is ``h / _SPLIT``, or the
        # step the previous adaptive pass ended with if smaller: a steep front
        # (issue 34) can need steps 1e-9 of ``h`` across several substeps, and
        # restarting each substep at ``h / _SPLIT`` spends the budget on
        # shrinking again. A fixed-length ``lax.scan`` (with a ``lax.cond`` that
        # skips the tries left once done) keeps this reverse-differentiable and
        # traces the Radau solve only once; the outer ``lax.cond`` runs it only
        # where it is needed.
        def adaptive(x, H, h0):
            tiny = 1e-12 * jnp.abs(H)

            def attempt(c, _):
                xx, done, hc = c

                def go():
                    h = jnp.minimum(hc, H - done)
                    y = radau(xx, h)
                    ok = self.physical(y, p, ref)
                    return (jnp.where(ok, y, xx), jnp.where(ok, done + h, done),
                            jnp.where(ok, 2.0 * hc, hc / _SPLIT))

                return jax.lax.cond(H - done > tiny, go, lambda: (xx, done, hc)), None

            (xx, done, hc), _ = jax.lax.scan(attempt, (x, jnp.zeros_like(H), h0), None,
                                             length=_ATTEMPTS)
            failed = H - done > tiny
            jax.debug.callback(_warn_unresolved, failed, substeps)
            return jnp.where(failed, jnp.nan, xx), hc

        def step(c, h):
            x, hs = c

            def advance():
                y = radau(x, h)
                h0 = jax.lax.stop_gradient(jnp.minimum(hs, h / _SPLIT))
                return jax.lax.cond(self.physical(y, p, ref), lambda: (y, jnp.asarray(jnp.inf)),
                                    lambda: adaptive(x, h, h0))

            # a state that is already NaN anywhere (a failed inlet steady
            # state, or an interval left unresolved) becomes NaN everywhere:
            # skip the step instead of spending the adaptive budget on it
            # (issue 37)
            return jax.lax.cond(jnp.all(jnp.isfinite(x)), advance,
                                lambda: (jnp.full_like(x, jnp.nan), hs))

        def one(c, h):
            return step(c, h), None

        def interval(c, bounds):
            a, b = bounds
            h = (b - a) / substeps
            c, _ = jax.lax.scan(one, c, jnp.full((substeps,), h))
            return c, c[0]

        pts = jnp.asarray(points, dtype=jnp.float64)
        starts = jnp.concatenate([jnp.zeros(1), pts[:-1]])
        _, xs = jax.lax.scan(interval, (x0, jnp.asarray(jnp.inf)), (starts, pts))
        return xs

    def _step_fun(self):
        return _cached(self, "step", lambda: self.step_residual)


class _PFRSystem(_DAE):
    """x = [gas (ng), log surface coverages (na + ns)]."""

    def __init__(self, mech: JaxMechanism, settings: dict):
        self.mech, self.settings = mech, settings
        self.nd = mech.ng
        self.n = mech.ng + mech.na + mech.ns
        nz = mech.na + mech.ns
        self.lo = tuple([-np.inf] * mech.ng + [_ZMIN] * nz)
        self.hi = tuple([np.inf] * mech.ng + [0.0] * nz)
        self.molar = settings["basis"] == "molar_flow"
        self.coef = settings["cat_density"] if self.molar else settings["cat_density"] / settings["velocity"]

    def activities(self, y, p):
        """Gas activities, with amounts clamped at 0.

        Past complete conversion a reactant's amount sits at 0 up to the
        integration tolerance, and may be a roundoff below it; a negative
        activity has no surface root (its adsorption runs backwards at any
        coverage), so it is clamped.
        """
        _, _, P, inert = p
        y = jnp.maximum(y, 0.0)
        if self.molar:
            tot = jnp.sum(y) + inert
            return P * y / tot
        return y

    def f_gross(self, x, p):
        m = self.mech
        lnkf, lnK, _, _ = p
        y, z = x[: m.ng], x[m.ng :]
        act = jnp.concatenate([self.activities(y, p), jnp.exp(z)])
        rf, rr = m._one_way(lnkf, lnK, act)
        prod, gross = m._gas_production(rf, rr, act)
        return self.coef * prod, self.coef * gross

    def scale_activities(self, y, p, ref):
        """Gas activities for the surface residual's flux scale: each at least
        the activity of an amount ``_SCALE_FLOOR * ref`` (``ref`` is the step's
        absolute tolerance).

        Past complete conversion a reactant's amount is below its tolerance
        (or 0), and so are the fluxes of the adsorbates it feeds. Normalized by
        those vanishing fluxes, an adsorbate row reacts to changes in the gas
        amount far below the tolerance (by ~1/flux), and the Radau Jacobian is
        too ill-conditioned for Newton to converge at any but tiny steps
        (issue 34). The surface is resolved only as finely as the gas is: an
        adsorbate balance is normalized by at least the flux a (small fraction
        of a) tolerance-sized amount would carry.
        """
        _, _, P, inert = p
        if self.molar:
            floor = _SCALE_FLOOR * P * ref / (jnp.sum(jnp.maximum(y, 0.0)) + inert)
        else:
            floor = _SCALE_FLOOR * ref
        return jnp.maximum(self.activities(y, p), floor)

    def g_scale(self, x, p, ref):
        m = self.mech
        lnkf, lnK, _, _ = p
        return m._surface_scale(x[m.ng :], lnkf, lnK, self.scale_activities(x[: m.ng], p, ref))

    def physical(self, x, p, ref):
        """Finite, gas amounts not negative beyond the step tolerance
        (coverages are bounded by the log coordinates), and the surface at its
        pseudo-steady state.

        A step that overshoots a reactant's complete conversion is split: past
        that point its activity is clamped at 0, so an overshoot would otherwise
        persist downstream.

        The stage equations normalize the surface residual by the fluxes at the
        step start, so near a sharp front (a reactant running out) Newton can
        land on a dead surface, e.g. one fully covered by an adsorbate whose
        fluxes are all orders of magnitude below that scale: a spurious root
        that no later step can leave (issue 31). The residual normalized by the
        end state's own fluxes rejects it (it is O(1) there, roundoff at a
        genuine root). As in the steps, a flux is resolved only down to what a
        tolerance-sized gas amount carries (:meth:`scale_activities`).
        """
        m = self.mech
        lnkf, lnK, _, _ = p
        y, z = x[: m.ng], x[m.ng :]
        z = jnp.where(jnp.isfinite(z), z, 0.0)
        scale = m._surface_scale(z, lnkf, lnK, self.scale_activities(y, p, ref))
        res = m._surface_residual(z, lnkf, lnK, self.activities(y, p), scale)
        return (jnp.all(jnp.isfinite(x)) & jnp.all(y > -ref)
                & (_norm(jax.lax.stop_gradient(res)) < _SURFACE_TOL))

    def g(self, x, p, scale):
        m = self.mech
        lnkf, lnK, _, _ = p
        y, z = x[: m.ng], x[m.ng :]
        return m._surface_residual(z, lnkf, lnK, self.activities(y, p), scale)


class _BatchSystem(_DAE):
    """x = [gas concentrations (ng), adsorbate coverages (na), free sites (ns)] (linear)."""

    def __init__(self, mech: JaxMechanism, settings: dict):
        self.mech, self.settings = mech, settings
        self.nd = mech.ng + mech.na
        self.n = mech.ng + mech.na + mech.ns
        self.lo = tuple([-np.inf] * self.n)
        self.hi = tuple([np.inf] * self.n)

    def f_gross(self, x, p):
        m = self.mech
        lnkf, lnK = p
        rf, rr = m._one_way(lnkf, lnK, x)
        cat = jnp.concatenate([jnp.full(m.ng, self.settings["cat"]), jnp.ones(m.na)])
        f = cat * (m._S[: m.ng + m.na] @ (rf - rr))
        gross = cat * (m._absS[: m.ng + m.na] @ (rf + rr))
        return f, gross

    def g_scale(self, x, p, ref):
        return None

    def physical(self, x, p, ref):
        """Finite, gas not negative and coverages in [0, 1], beyond tolerance."""
        m = self.mech
        tol = 1e3 * ref
        cov = x[m.ng :]
        return (jnp.all(jnp.isfinite(x)) & jnp.all(x[: m.ng] > -tol[: m.ng])
                & jnp.all(cov > -1e-7) & jnp.all(cov < 1.0 + 1e-7))

    def g(self, x, p, scale):
        m = self.mech
        return 1.0 - m._B @ x[m.ng :]


# ---------------------------------------------------------------------------
# the simulation object
# ---------------------------------------------------------------------------


@dataclass
class JaxSimulation:
    """A mechanism + reactor compiled to a differentiable JAX function.

    Call ``sim(theta, **design)`` for a dict of response arrays. ``theta`` is the
    parameter vector in :attr:`parameter_names` order (default :attr:`theta0`,
    the model's nominal values). Design inputs, all optional overrides of the
    reactor's own settings unless noted:

    - :class:`~discopt.mkm.DifferentialReactor`: ``pressures``.
      Returns ``coverage``, ``free``, ``rates``, ``production`` (net gas
      production per site, i.e. turnover frequencies).
    - :class:`~discopt.mkm.CSTR`: ``inlet``, and ``tau`` (concentration basis)
      or ``pressure`` (``basis="molar_flow"``, where the reactor supports it).
      Returns ``concentration`` (or ``flow`` and ``mole_fraction``) plus the
      differential-reactor keys.
    - :class:`JaxPFR`: ``W`` (required: positions along the axial coordinate,
      sorted, >= 0), ``feed``, ``pressure``. Returns ``W``, ``concentration``
      or, on the molar-flow basis, ``flow`` and ``mole_fraction``, plus
      ``coverage`` and ``free``, each with one row per ``W``.
    - :class:`~discopt.mkm.Batch`: ``t`` (required, output times, sorted),
      ``initial``, ``theta0`` (initial coverages, default a clean surface).
      Returns ``t``, ``concentration``, ``coverage``, ``free``. Use a
      log-spaced ``t`` (or more ``substeps``) to resolve fast surface
      transients.

    Gas inputs may be ``{species: value}`` dicts (objects or names) or arrays
    in :attr:`gas_names` order; arrays may be traced, so design inputs are
    differentiable too.

    The reactor's settings are read once, by :func:`compile_jax`
    (:attr:`settings`); changing the reactor object afterwards does not affect
    this simulation. ``guess`` seeds every surface solve that starts from
    scratch: the differential steady state, the CSTR start and the PFR inlet.
    """

    mechanism: JaxMechanism
    reactor: object
    parameters: _ParameterMap
    substeps: int = 8
    guess: object = None
    settings: dict = field(default_factory=dict, repr=False)
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def parameter_names(self) -> list:
        return list(self.parameters.names)

    @property
    def theta0(self):
        return self.parameters.theta0

    @property
    def gas_names(self):
        return self.mechanism.gas_names

    @property
    def adsorbate_names(self):
        return self.mechanism.adsorbate_names

    def rate_constants(self, theta=None):
        """``(lnkf, lnK)`` at ``theta``."""
        return self.parameters(self.theta0 if theta is None else theta)

    def __call__(self, theta=None, **design):
        # One compiled program per simulation, owned by it. Run eagerly, every
        # scan / while_loop / cond inside would be compiled on its own into
        # JAX's global caches with this mechanism's arrays baked in, and those
        # programs (each holding memory mappings) outlived the simulation:
        # about 55 simulations in one process exhausted the kernel's mapping
        # limit and XLA aborted when it could not start a thread.
        for name in ("W", "t"):
            if design.get(name) is not None:
                _check_grid(design[name], name)
                design[name] = jnp.atleast_1d(jnp.asarray(design[name], dtype=jnp.float64))
        design = {k: _named_keys(v) for k, v in design.items()}
        fn = self._cache.get("call")
        if fn is None:
            fn = self._cache["call"] = jax.jit(self._evaluate)
        return fn(self.theta0 if theta is None else theta, design)

    def _evaluate(self, theta, design):
        lnkf, lnK = self.rate_constants(theta)
        r = self.reactor
        if isinstance(r, DifferentialReactor):
            return self._differential(lnkf, lnK, **design)
        if isinstance(r, CSTR):
            return self._cstr(lnkf, lnK, **design)
        if isinstance(r, JaxPFR):
            return self._pfr(lnkf, lnK, **design)
        if isinstance(r, Batch):
            return self._batch(lnkf, lnK, **design)
        raise TypeError(f"unsupported reactor {type(r).__name__}")

    # -- reactors ------------------------------------------------------------
    def _surface_outputs(self, lnkf, lnK, gas, theta):
        m = self.mechanism
        act = m._act(gas, theta, m.free_sites(theta))
        rf, rr = m._one_way(lnkf, lnK, act)
        rates = m._balanced_rates(rf, rr, act)
        prod = m._S[: m.ng] @ rates
        return {"coverage": theta, "free": m.free_sites(theta), "rates": rates, "production": prod}

    def _differential(self, lnkf, lnK, pressures=None):
        m = self.mechanism
        gas = m.gas_vector(self.settings["pressures"] if pressures is None else pressures)
        z = m._steady_state_z(lnkf, lnK, gas, m._guess_z(self.guess))
        return self._surface_outputs(lnkf, lnK, gas, jnp.exp(z[: m.na]))

    def _cstr(self, lnkf, lnK, inlet=None, tau=None, pressure=None):
        m = self.mechanism
        st = self.settings
        molar = st["basis"] == "molar_flow"
        cin = m.gas_vector(st["inlet"] if inlet is None else inlet)
        if molar:
            if tau is not None:
                raise ValueError("a molar-flow CSTR takes no tau (the scale is the inlet flows and cat_density)")
            P = jnp.asarray(st["pressure"] if pressure is None else pressure, dtype=jnp.float64)
            act_in = P * cin / jnp.sum(cin)
            spec = P
        else:
            if st["basis"] != "concentration":
                raise ValueError(f"unsupported CSTR basis {st['basis']!r}")
            if pressure is not None:
                raise ValueError("CSTR 'pressure' is only used with basis='molar_flow'")
            spec = jnp.asarray(st["tau"] if tau is None else tau, dtype=jnp.float64)
            act_in = cin
        z0 = m._steady_state_z(lnkf, lnK, act_in, m._guess_z(self.guess))
        x0 = jnp.concatenate([cin, z0])
        opts = _SolveOpts(
            mask=tuple([1.0] * (m.ng + m.na) + [0.0] * m.ns),
            lo=tuple([0.0] * m.ng + [_ZMIN] * (m.na + m.ns)),
            hi=tuple([np.inf] * m.ng + [0.0] * (m.na + m.ns)),
            max_iter=400,
        )
        x = _root(_cstr_fun(m, st["cat"], molar), x0, (lnkf, lnK, cin, spec), opts)
        y = x[: m.ng]
        act = spec * y / jnp.sum(y) if molar else y
        out = self._surface_outputs(lnkf, lnK, act, jnp.exp(x[m.ng : m.ng + m.na]))
        if molar:
            out["flow"] = y
            out["mole_fraction"] = y / jnp.sum(y)
        else:
            out["concentration"] = y
        return out

    def _pfr(self, lnkf, lnK, W=None, feed=None, pressure=None):
        if W is None:
            raise ValueError("a PFR simulation needs W (positions along the axial coordinate)")
        _check_grid(W, "W")
        m = self.mechanism
        st = self.settings
        if pressure is not None and st["basis"] != "molar_flow":
            raise ValueError("JaxPFR 'pressure' is only used with basis='molar_flow'")
        F0 = m.gas_vector(st["feed"] if feed is None else feed)
        P = jnp.asarray(1.0 if st["pressure"] is None else st["pressure"], dtype=jnp.float64)
        if pressure is not None:
            P = jnp.asarray(pressure, dtype=jnp.float64)
        inert = jnp.asarray(st["inert"], dtype=jnp.float64)
        sysm = self._system("pfr")
        p = (lnkf, lnK, P, inert)
        z0 = m._steady_state_z(lnkf, lnK, sysm.activities(F0, p), m._guess_z(self.guess))
        x0 = jnp.concatenate([F0, z0])
        ref = jax.lax.stop_gradient(jnp.full(m.ng, _ATOL * (jnp.sum(jnp.abs(F0)) + inert) + 1e-300))
        W = jnp.atleast_1d(jnp.asarray(W, dtype=jnp.float64))
        xs = sysm.integrate(x0, p, W, self.substeps, ref)
        y = xs[:, : m.ng]
        cov = jnp.exp(xs[:, m.ng :])
        out = {"W": W, "coverage": cov[:, : m.na], "free": cov[:, m.na :]}
        if sysm.molar:
            out["flow"] = y
            out["mole_fraction"] = y / (jnp.sum(y, axis=1, keepdims=True) + inert)
        else:
            out["concentration"] = y
        return out

    def _batch(self, lnkf, lnK, t=None, initial=None, theta0=None):
        if t is None:
            raise ValueError("a batch simulation needs output times t")
        _check_grid(t, "t")
        m = self.mechanism
        c0 = m.gas_vector(self.settings["initial"] if initial is None else initial)
        th0 = jnp.zeros(m.na) if theta0 is None else m.coverage_vector(theta0)
        x0 = jnp.concatenate([c0, th0, m.free_sites(th0)])
        ref = jax.lax.stop_gradient(jnp.concatenate([
            jnp.full(m.ng, _ATOL * jnp.sum(jnp.abs(c0)) + 1e-300), jnp.full(m.na, _ATOL)]))
        t = jnp.atleast_1d(jnp.asarray(t, dtype=jnp.float64))
        xs = self._system("batch").integrate(x0, (lnkf, lnK), t, self.substeps, ref)
        return {
            "t": t,
            "concentration": xs[:, : m.ng],
            "coverage": xs[:, m.ng : m.ng + m.na],
            "free": xs[:, m.ng + m.na :],
        }

    def _system(self, kind):
        s = self._cache.get(kind)
        if s is None:
            s = _PFRSystem(self.mechanism, self.settings) if kind == "pfr" else _BatchSystem(
                self.mechanism, self.settings)
            self._cache[kind] = s
        return s

    # -- responses -----------------------------------------------------------
    def select(self, out: dict, response):
        """Pick one response from ``sim(...)`` output.

        ``response`` is ``"<key>:<species>"`` (``"flow:CO2"``, ``"coverage:CO*"``,
        ``"production:CO2"``, ``"rates:<step index>"``), a bare key, or a callable
        ``out -> array``.
        """
        if callable(response):
            return response(out)
        key, _, name = response.partition(":")
        if key not in out:
            raise KeyError(f"no response {key!r}; available: {sorted(out)}")
        arr = out[key]
        if not name:
            return arr
        m = self.mechanism
        if key == "coverage":
            idx = m.adsorbate_index(name)
        elif key == "free":
            idx = m.site_index(name)
        elif key == "rates":
            idx = m.reaction_index(int(name) if name.isdigit() else name)
        else:
            idx = m.gas_index(name)
        return arr[..., idx]

    def predictor(self, responses, **design) -> Callable:
        """A function ``theta -> 1-D array`` of the chosen responses at fixed design.

        ``responses`` is one response or a list (see :meth:`select`); the result
        concatenates them, each flattened. Pass it to :func:`fit_least_squares`,
        :func:`fisher_information`, ``jax.jacfwd`` or ``jax.jit``.
        """
        resp = [responses] if isinstance(responses, str) or callable(responses) else list(responses)

        def predict(theta):
            out = self(theta, **design)
            return jnp.concatenate([jnp.ravel(self.select(out, r)) for r in resp])

        return predict


def _cstr_fun(mech: JaxMechanism, cat: float, molar: bool):
    """CSTR residual. ``spec`` is ``tau`` (concentration basis) or the total
    pressure (molar-flow basis, unknowns are the outlet molar flows)."""
    def make():
        def f(x, args):
            lnkf, lnK, cin, spec = args
            m = mech
            y, z = x[: m.ng], x[m.ng :]
            act = spec * y / jnp.sum(y) if molar else y
            full = jnp.concatenate([act, jnp.exp(z)])
            rf, rr = m._one_way(lnkf, lnK, full)
            prod, gross = m._gas_production(rf, rr, full)
            prod, gross = cat * prod, cat * gross
            if molar:
                scale = jax.lax.stop_gradient(jnp.sum(cin) + gross + 1e-300)
                gas_res = (cin - y + prod) / scale
            else:
                scale = jax.lax.stop_gradient(jnp.sum(cin) / spec + gross + 1e-300)
                gas_res = ((cin - y) / spec + prod) / scale
            return jnp.concatenate([gas_res, m._surface_residual(z, lnkf, lnK, act)])
        return f
    return _cached(mech, ("cstr", cat, molar), make)


def compile_jax(
    model: MicrokineticModel,
    reactor,
    parameters=None,
    *,
    T: float | None = None,
    substeps: int = 8,
    guess=None,
) -> JaxSimulation:
    """Compile a mechanism and a reactor to a differentiable :class:`JaxSimulation`.

    Parameters
    ----------
    model : MicrokineticModel
    reactor : DifferentialReactor, CSTR, JaxPFR or Batch
        Its settings are read now; later changes to the object are not seen.
    parameters : list, optional
        The differentiable parameters, as ``"<kind>_<step index>"`` strings
        (``"Ea_2"``, ``"lnA_0"``, ``"log10A_1"``, ``"lnkf_3"``, ``"lnKeq_3"``)
        or ``(kind, reaction)`` tuples where ``reaction`` is a
        :class:`~discopt.mkm.Reaction`, its name or its index. ``Ea``/``lnA``
        change the forward rate constant at a fixed equilibrium constant, so
        thermodynamic consistency is kept.
    T : float, optional
        Temperature (default ``model.T``); fixed for this compilation.
    substeps : int
        Radau steps per output interval (PFR, batch).
    guess : dict or array, optional
        Starting coverages for every surface solve that starts from scratch: the
        differential steady state, the CSTR start and the PFR inlet. It selects
        the branch when several roots exist.
    """
    settings = _reactor_settings(reactor)
    mech = compile_mechanism(model, T)
    return JaxSimulation(mech, reactor, _ParameterMap(mech, parameters), int(substeps), guess, settings)


# ---------------------------------------------------------------------------
# estimation on top of a predictor
# ---------------------------------------------------------------------------


@dataclass
class JaxFitResult:
    """Weighted least-squares fit (see :func:`fit_least_squares`).

    ``covariance`` is ``FIM^-1`` when ``absolute_sigma`` (the given sigma are
    the true measurement standard deviations), otherwise it is scaled by the
    residual variance ``objective / (n_obs - n_free)``. ``n_failed`` counts
    objective / Jacobian evaluations that returned non-finite values (a failed
    solve), which the optimizer saw as a large residual and a zero gradient.
    """

    names: list
    x: np.ndarray
    covariance: np.ndarray
    fim: np.ndarray
    objective: float
    residuals: np.ndarray
    jacobian: np.ndarray
    n_obs: int
    n_free: int
    success: bool
    message: str
    confidence: float = 0.95
    absolute_sigma: bool = True
    n_failed: int = 0

    @property
    def parameters(self) -> dict:
        return dict(zip(self.names, map(float, self.x)))

    @property
    def standard_errors(self) -> dict:
        return dict(zip(self.names, map(float, np.sqrt(np.clip(np.diag(self.covariance), 0, None)))))

    @property
    def confidence_intervals(self) -> dict:
        """Wald intervals at :attr:`confidence`.

        Normal quantiles when ``absolute_sigma`` (sigma known); Student t with
        ``n_obs - n_free`` degrees of freedom when the covariance was scaled by
        the residual variance (sigma known only up to a factor).
        """
        from scipy import stats

        p = 0.5 + self.confidence / 2.0
        if self.absolute_sigma:
            q = stats.norm.ppf(p)
        else:
            q = stats.t.ppf(p, max(self.n_obs - self.n_free, 1))
        se = self.standard_errors
        return {k: (float(v) - q * se[k], float(v) + q * se[k]) for k, v in zip(self.names, self.x)}


def _as_vec(v, n, name):
    a = np.broadcast_to(np.asarray(v, dtype=float), (n,)) if np.ndim(v) == 0 else np.asarray(v, dtype=float)
    if a.shape != (n,):
        raise ValueError(f"{name} has shape {a.shape}; expected ({n},)")
    return a


def _param_index(index, names):
    if isinstance(index, str):
        if names is None:
            raise ValueError(f"parameter {index!r} given by name: pass names= (e.g. sim.parameter_names)")
        if index not in names:
            raise ValueError(f"unknown parameter {index!r}; names are {list(names)}")
        return list(names).index(index)
    return int(index)


def fisher_information(predict: Callable, theta, sigma) -> np.ndarray:
    """``FIM = J^T diag(1/sigma^2) J`` with ``J = d predict / d theta`` (exact, ``jax.jacfwd``)."""
    J = np.asarray(jax.jacfwd(predict)(jnp.asarray(theta, dtype=jnp.float64)))
    w = 1.0 / _as_vec(sigma, J.shape[0], "sigma") ** 2
    return J.T @ (w[:, None] * J)


def _residual_fns(predict, free: tuple, jit: bool):
    """Weighted residual ``(u, base, y, w) -> r`` and its Jacobian, compiled once
    per ``(predict, free set)`` so repeated fits (a profile) do not recompile.

    The cache lives on ``predict`` itself, so it is freed with it (no global
    cache keeping simulations and their compiled code alive).
    """
    cache = getattr(predict, "__dict__", None)
    store = None if cache is None else cache.setdefault("_jax_sim_residuals", {})
    key = (free, jit)
    if store is not None and key in store:
        return store[key]
    free_j = jnp.asarray(free, dtype=int)

    def res(u, base, y, w):
        return (predict(base.at[free_j].set(u)) - y) * w

    jres = jax.jacfwd(res)
    fns = (jax.jit(res), jax.jit(jres)) if jit else (res, jres)
    if store is not None:
        store[key] = fns
    return fns


def fit_least_squares(
    predict: Callable,
    data,
    sigma,
    theta0,
    *,
    bounds=None,
    names=None,
    fixed: dict | None = None,
    confidence: float = 0.95,
    absolute_sigma: bool = True,
    jit: bool = True,
    **least_squares_kwargs,
) -> JaxFitResult:
    """Fit ``theta`` minimizing ``sum(((data - predict(theta)) / sigma)^2)``.

    Uses :func:`scipy.optimize.least_squares` with the exact JAX Jacobian, and
    returns the FIM, covariance and Wald confidence intervals. ``objective``
    is the weighted sum of squares (the deviance under Gaussian noise).

    ``absolute_sigma=True`` (default): ``sigma`` are the true measurement
    standard deviations, the covariance is ``FIM^-1`` and the intervals use
    normal quantiles. ``False``: ``sigma`` are relative weights, the covariance
    is scaled by ``objective / (n_obs - n_free)`` and the intervals use Student t.

    ``fixed`` maps parameter indices (or names, with ``names``) to values held
    during the fit (their covariance rows are zero).
    """
    from scipy.optimize import least_squares

    theta0 = np.asarray(theta0, dtype=float).copy()
    npar = theta0.shape[0]
    names = list(names) if names is not None else [f"theta_{i}" for i in range(npar)]
    fixed = dict(fixed or {})
    fixed_idx = {_param_index(k, names): float(v) for k, v in fixed.items()}
    free = np.array([i for i in range(npar) if i not in fixed_idx], dtype=int)
    for i, v in fixed_idx.items():
        theta0[i] = v
    y = np.asarray(data, dtype=float).ravel()
    w = 1.0 / _as_vec(sigma, y.shape[0], "sigma")

    res_j, jres_j = _residual_fns(predict, tuple(int(i) for i in free), bool(jit))
    base, yj, wj = jnp.asarray(theta0), jnp.asarray(y), jnp.asarray(w)
    failed = [0]

    def res(u):
        return np.asarray(res_j(jnp.asarray(u), base, yj, wj))

    def jres(u):
        return np.asarray(jres_j(jnp.asarray(u), base, yj, wj))

    def fun(u):
        r = res(u)
        ok = np.isfinite(r)
        if not ok.all():
            failed[0] += 1
        return np.where(ok, r, 1e10)

    def jac(u):
        J = jres(u)
        ok = np.isfinite(J)
        if not ok.all():
            failed[0] += 1
        return np.where(ok, J, 0.0)

    if bounds is not None:
        lb, ub = bounds
        lb = _as_vec(lb, npar, "lower bounds")[free]
        ub = _as_vec(ub, npar, "upper bounds")[free]
        b = (lb, ub)
    else:
        b = (-np.inf, np.inf)
    if free.size:
        sol = least_squares(fun, theta0[free], jac=jac, bounds=b, **least_squares_kwargs)
        u, ok, msg = sol.x, bool(sol.success), str(sol.message)
    else:
        u, ok, msg = theta0[free], True, "no free parameters"

    x = theta0.copy()
    x[free] = u
    r = res(u)
    J = jres(u).reshape(r.shape[0], free.size)
    obj = float(r @ r)
    fim_free = J.T @ J
    cov_free = np.linalg.pinv(fim_free)
    nfree = int(free.size)
    if not absolute_sigma:
        cov_free = cov_free * obj / max(y.shape[0] - nfree, 1)
    cov = np.zeros((npar, npar))
    fim = np.zeros((npar, npar))
    fim[np.ix_(free, free)] = fim_free
    cov[np.ix_(free, free)] = cov_free
    Jfull = np.zeros((J.shape[0], npar))
    Jfull[:, free] = J / w[:, None]
    return JaxFitResult(
        names=names,
        x=x,
        covariance=cov,
        fim=fim,
        objective=obj,
        residuals=r,
        jacobian=Jfull,
        n_obs=int(y.shape[0]),
        n_free=nfree,
        success=ok and bool(np.all(np.isfinite(r))),
        message=msg,
        confidence=confidence,
        absolute_sigma=bool(absolute_sigma),
        n_failed=failed[0],
    )


def profile_likelihood(
    predict: Callable,
    data,
    sigma,
    theta_hat,
    index,
    values,
    *,
    bounds=None,
    names=None,
    objective_hat: float | None = None,
    **least_squares_kwargs,
) -> dict:
    """Profile of the weighted SSE over parameter ``index`` (int, or name with ``names``).

    At each value the parameter is fixed and the others re-fit, warm-started
    from the previous point. Returns ``{"values", "objective", "delta",
    "theta", "objective_hat"}`` with ``delta = objective - objective_hat``;
    compare ``delta`` with ``chi2.ppf(0.95, 1) = 3.84`` for a 95%
    likelihood-ratio interval.

    ``objective_hat`` is the best-fit objective (e.g. ``fit.objective``). If
    omitted, the model is re-fit from ``theta_hat`` to get it. Either way the
    baseline is the smallest objective seen, so ``delta >= 0`` and it does not
    depend on the grid containing the optimum.
    """
    idx = _param_index(index, names)
    names = list(names) if names is not None else None
    theta = np.asarray(theta_hat, dtype=float).copy()
    if objective_hat is None:
        objective_hat = fit_least_squares(predict, data, sigma, theta, bounds=bounds, names=names,
                                          **least_squares_kwargs).objective
    objs, thetas = [], []
    for v in np.asarray(values, dtype=float):
        r = fit_least_squares(predict, data, sigma, theta, bounds=bounds, names=names,
                              fixed={idx: v}, **least_squares_kwargs)
        objs.append(r.objective)
        thetas.append(r.x)
        theta = r.x.copy()
    objs = np.asarray(objs)
    base = min(float(objective_hat), float(np.min(objs)))
    return {"values": np.asarray(values, dtype=float), "objective": objs,
            "delta": objs - base, "theta": np.asarray(thetas), "objective_hat": base}
