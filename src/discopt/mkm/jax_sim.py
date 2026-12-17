"""Differentiable JAX simulation path: compile a mechanism + reactor to pure JAX.

Every other reactor solver in this package (:func:`~discopt.mkm.solve_steady_state`,
:func:`~discopt.mkm.solve_transient`, :func:`~discopt.mkm.solve_pfr`) assembles a
collocation or feasibility NLP and solves it. That suits design and optimization.
Parameter estimation, Fisher information and profile likelihood need something
else: the reactor as a *differentiable function* from parameters to responses.
This module provides that function, written in pure JAX so it composes with
``jax.jacfwd`` / ``jax.jacrev`` / ``jax.jit``::

    import discopt.mkm as mk

    sim = mk.compile_jax(model, mk.PFR(feed={"CO": 1.0, "O2": 0.5}, P=1.0),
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
  :class:`PFR`, :class:`~discopt.mkm.Batch`) as one callable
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
so they stay positive and tiny coverages are resolved. Reactors that evolve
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
from dataclasses import dataclass, field
from functools import partial
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from discopt.mkm import numeric
from discopt.mkm.model import MicrokineticModel
from discopt.mkm.reaction import Reaction
from discopt.mkm.reactors import CSTR, Batch, DifferentialReactor
from discopt.mkm.species import Adsorbate, GasSpecies, Site

jax.config.update("jax_enable_x64", True)

__all__ = [
    "PFR",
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


@partial(jax.custom_jvp, nondiff_argnums=(0, 3))
def _root(fun, x0, args, opts: _SolveOpts):
    """Solve ``fun(x, args) = 0`` from ``x0``; NaN where it fails to converge.

    Differentiable in ``args`` by the implicit-function theorem (the guess
    ``x0`` carries no derivative).
    """
    x, nr = _iterate(fun, jax.lax.stop_gradient(x0), args, opts)
    return jnp.where(nr < opts.accept, x, jnp.nan)


@_root.defjvp
def _root_jvp(fun, opts, primals, tangents):
    x0, args = primals
    _, dargs = tangents
    x = _root(fun, x0, args, opts)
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
            out = np.zeros(self.na)
            for k, v in values.items():
                out[self.adsorbate_index(k)] = float(v)
            return jnp.asarray(out)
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
        return _root(_ss_fun(self), z0, (lnkf, lnK, gas), self._ss_opts(max_iter))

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


@dataclass
class PFR:
    """Isothermal, isobaric packed-bed / plug-flow reactor for :func:`compile_jax`.

    The surface is at a local pseudo-steady state; the gas evolves along the
    catalyst amount ``W``.

    ``basis="molar_flow"`` (default) tracks molar flows ``F_i`` with variable
    total moles; gas activities are partial pressures ``P * F_i / (sum F + inert)``::

        dF_i/dW = cat_density * sum_j nu_ij r_j

    ``basis="concentration"`` tracks concentrations at constant velocity
    (the convention of :func:`~discopt.mkm.solve_pfr`, with ``W`` the axial
    position); activities are the concentrations::

        dC_i/dW = (cat_density / velocity) * sum_j nu_ij r_j

    Parameters
    ----------
    feed : dict
        Inlet molar flows (``molar_flow``) or concentrations (``concentration``),
        ``{gas: value}`` keyed by species objects or names.
    basis : {"molar_flow", "concentration"}
    P : float
        Total pressure (``molar_flow`` basis), in the units of the model's gas activities.
    inert : float
        Inert (non-reacting, not in the model) molar flow added to the total (``molar_flow``).
    cat_density : float
        Active sites per unit ``W``.
    velocity : float
        Superficial velocity (``concentration`` basis).
    """

    feed: dict
    basis: str = "molar_flow"
    P: float = 1.0
    inert: float = 0.0
    cat_density: float = 1.0
    velocity: float = 1.0

    def __post_init__(self):
        if self.basis not in ("molar_flow", "concentration"):
            raise ValueError(f"PFR basis must be 'molar_flow' or 'concentration', got {self.basis!r}")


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
        gs = self.g_scale(xk, p)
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

        def substeps16(x, h):
            def sub(xx, hh):
                y = radau(xx, hh)
                return jnp.where(self.physical(y, ref), y, jnp.nan), None
            return jax.lax.scan(sub, x, jnp.full((16,), h / 16))[0]

        # A step whose Newton solve fails, or lands on a non-physical root of the
        # stage equations (possible for a large step from a far-from-steady
        # start), is redone as 16 smaller steps; NaN if that fails too.
        # ``lax.cond`` keeps this reverse-differentiable and runs the fallback
        # only when needed.
        def step(x, h):
            y = radau(x, h)
            return jax.lax.cond(self.physical(y, ref), lambda: y, lambda: substeps16(x, h))

        def one(x, h):
            return step(x, h), None

        def interval(x, bounds):
            a, b = bounds
            h = (b - a) / substeps
            x, _ = jax.lax.scan(one, x, jnp.full((substeps,), h))
            return x, x

        pts = jnp.asarray(points, dtype=jnp.float64)
        starts = jnp.concatenate([jnp.zeros(1), pts[:-1]])
        _, xs = jax.lax.scan(interval, x0, (starts, pts))
        return xs

    def _step_fun(self):
        return _cached(self, "step", lambda: self.step_residual)


class _PFRSystem(_DAE):
    """x = [gas (ng), log surface coverages (na + ns)]."""

    def __init__(self, mech: JaxMechanism, reactor: PFR):
        self.mech, self.reactor = mech, reactor
        self.nd = mech.ng
        self.n = mech.ng + mech.na + mech.ns
        nz = mech.na + mech.ns
        self.lo = tuple([-np.inf] * mech.ng + [_ZMIN] * nz)
        self.hi = tuple([np.inf] * mech.ng + [0.0] * nz)
        self.molar = reactor.basis == "molar_flow"

    def activities(self, y, p):
        _, _, P, inert = p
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
        coef = self.reactor.cat_density if self.molar else self.reactor.cat_density / self.reactor.velocity
        f = coef * (m._S[: m.ng] @ (rf - rr))
        gross = coef * (m._absS[: m.ng] @ (rf + rr))
        return f, gross

    def g_scale(self, x, p):
        m = self.mech
        lnkf, lnK, _, _ = p
        return m._surface_scale(x[m.ng :], lnkf, lnK, self.activities(x[: m.ng], p))

    def physical(self, x, ref):
        """Finite, and gas amounts not negative beyond tolerance (coverages are
        bounded by the log coordinates)."""
        y = x[: self.mech.ng]
        return jnp.all(jnp.isfinite(x)) & jnp.all(y > -1e3 * ref)

    def g(self, x, p, scale):
        m = self.mech
        lnkf, lnK, _, _ = p
        y, z = x[: m.ng], x[m.ng :]
        return m._surface_residual(z, lnkf, lnK, self.activities(y, p), scale)


class _BatchSystem(_DAE):
    """x = [gas concentrations (ng), adsorbate coverages (na), free sites (ns)] (linear)."""

    def __init__(self, mech: JaxMechanism, reactor: Batch):
        self.mech, self.reactor = mech, reactor
        self.nd = mech.ng + mech.na
        self.n = mech.ng + mech.na + mech.ns
        self.lo = tuple([-np.inf] * self.n)
        self.hi = tuple([np.inf] * self.n)

    def f_gross(self, x, p):
        m = self.mech
        lnkf, lnK = p
        rf, rr = m._one_way(lnkf, lnK, x)
        cat = jnp.concatenate([jnp.full(m.ng, self.reactor.cat), jnp.ones(m.na)])
        f = cat * (m._S[: m.ng + m.na] @ (rf - rr))
        gross = cat * (m._absS[: m.ng + m.na] @ (rf + rr))
        return f, gross

    def g_scale(self, x, p):
        return None

    def physical(self, x, ref):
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
    - :class:`~discopt.mkm.CSTR`: ``inlet``, ``tau``. Returns
      ``concentration`` plus the differential-reactor keys.
    - :class:`PFR`: ``W`` (required, catalyst amounts / positions, sorted),
      ``feed``, ``P``. Returns ``W``, ``flow`` (molar-flow basis) or
      ``concentration``, ``mole_fraction`` (molar flow), ``coverage``,
      ``free``, each with one row per ``W``.
    - :class:`~discopt.mkm.Batch`: ``t`` (required, output times, sorted),
      ``initial``, ``theta0`` (initial coverages, default a clean surface).
      Returns ``t``, ``concentration``, ``coverage``, ``free``. Use a
      log-spaced ``t`` (or more ``substeps``) to resolve fast surface
      transients.

    Gas inputs may be ``{species: value}`` dicts (objects or names) or arrays
    in :attr:`gas_names` order; arrays may be traced, so design inputs are
    differentiable too.
    """

    mechanism: JaxMechanism
    reactor: object
    parameters: _ParameterMap
    substeps: int = 8
    guess: object = None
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
        lnkf, lnK = self.rate_constants(theta)
        r = self.reactor
        if isinstance(r, DifferentialReactor):
            return self._differential(lnkf, lnK, **design)
        if isinstance(r, CSTR):
            return self._cstr(lnkf, lnK, **design)
        if isinstance(r, PFR):
            return self._pfr(lnkf, lnK, **design)
        if isinstance(r, Batch):
            return self._batch(lnkf, lnK, **design)
        raise TypeError(f"unsupported reactor {type(r).__name__}")

    # -- reactors ------------------------------------------------------------
    def _surface_outputs(self, lnkf, lnK, gas, theta):
        m = self.mechanism
        rates = m.rates(lnkf, theta, gas, lnK)
        prod = (m._S @ rates)[: m.ng]
        return {"coverage": theta, "free": m.free_sites(theta), "rates": rates, "production": prod}

    def _differential(self, lnkf, lnK, pressures=None):
        m = self.mechanism
        gas = m.gas_vector(self.reactor.pressures if pressures is None else pressures)
        z = m._steady_state_z(lnkf, lnK, gas, m._guess_z(self.guess))
        return self._surface_outputs(lnkf, lnK, gas, jnp.exp(z[: m.na]))

    def _cstr(self, lnkf, lnK, inlet=None, tau=None):
        m = self.mechanism
        r = self.reactor
        cin = m.gas_vector(r.inlet if inlet is None else inlet)
        tau = jnp.asarray(r.tau if tau is None else tau, dtype=jnp.float64)
        cat = r.cat
        z0 = m._steady_state_z(lnkf, lnK, cin, m._guess_z(self.guess))
        x0 = jnp.concatenate([cin, z0])
        opts = _SolveOpts(
            mask=tuple([1.0] * (m.ng + m.na) + [0.0] * m.ns),
            lo=tuple([0.0] * m.ng + [_ZMIN] * (m.na + m.ns)),
            hi=tuple([np.inf] * m.ng + [0.0] * (m.na + m.ns)),
            max_iter=400,
        )
        x = _root(_cstr_fun(m, cat), x0, (lnkf, lnK, cin, tau), opts)
        out = self._surface_outputs(lnkf, lnK, x[: m.ng], jnp.exp(x[m.ng : m.ng + m.na]))
        out["concentration"] = x[: m.ng]
        return out

    def _pfr(self, lnkf, lnK, W=None, feed=None, P=None):
        if W is None:
            raise ValueError("a PFR simulation needs W (catalyst amounts / positions)")
        m = self.mechanism
        r = self.reactor
        F0 = m.gas_vector(r.feed if feed is None else feed)
        P = jnp.asarray(r.P if P is None else P, dtype=jnp.float64)
        inert = jnp.asarray(r.inert, dtype=jnp.float64)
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
        m = self.mechanism
        r = self.reactor
        c0 = m.gas_vector(r.initial if initial is None else initial)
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
            s = _PFRSystem(self.mechanism, self.reactor) if kind == "pfr" else _BatchSystem(
                self.mechanism, self.reactor)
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
        if key in ("coverage",):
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


def _cstr_fun(mech: JaxMechanism, cat: float):
    def make():
        def f(x, args):
            lnkf, lnK, cin, tau = args
            m = mech
            c, z = x[: m.ng], x[m.ng :]
            act = jnp.concatenate([c, jnp.exp(z)])
            rf, rr = m._one_way(lnkf, lnK, act)
            prod = cat * (m._S[: m.ng] @ (rf - rr))
            gross = cat * (m._absS[: m.ng] @ (rf + rr))
            scale = jax.lax.stop_gradient(jnp.sum(cin) / tau + gross + 1e-300)
            gas_res = ((cin - c) / tau + prod) / scale
            return jnp.concatenate([gas_res, m._surface_residual(z, lnkf, lnK, c)])
        return f
    return _cached(mech, ("cstr", cat), make)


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
    reactor : DifferentialReactor, CSTR, PFR or Batch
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
        Starting coverages for the surface steady state (selects the branch when
        several roots exist).
    """
    mech = compile_mechanism(model, T)
    if not isinstance(reactor, (DifferentialReactor, CSTR, PFR, Batch)):
        raise TypeError(
            f"compile_jax supports DifferentialReactor, CSTR, PFR and Batch, not {type(reactor).__name__}"
        )
    return JaxSimulation(mech, reactor, _ParameterMap(mech, parameters), int(substeps), guess)


# ---------------------------------------------------------------------------
# estimation on top of a predictor
# ---------------------------------------------------------------------------


@dataclass
class JaxFitResult:
    """Weighted least-squares fit (see :func:`fit_least_squares`)."""

    names: list
    x: np.ndarray
    covariance: np.ndarray
    fim: np.ndarray
    objective: float
    residuals: np.ndarray
    jacobian: np.ndarray
    n_obs: int
    success: bool
    message: str
    confidence: float = 0.95

    @property
    def parameters(self) -> dict:
        return dict(zip(self.names, map(float, self.x)))

    @property
    def standard_errors(self) -> dict:
        return dict(zip(self.names, map(float, np.sqrt(np.clip(np.diag(self.covariance), 0, None)))))

    @property
    def confidence_intervals(self) -> dict:
        """Wald intervals at :attr:`confidence` (Student t with ``n_obs - n_par`` dof)."""
        from scipy import stats

        dof = max(self.n_obs - len(self.x), 1)
        q = stats.t.ppf(0.5 + self.confidence / 2.0, dof)
        se = self.standard_errors
        return {k: (float(v) - q * se[k], float(v) + q * se[k]) for k, v in zip(self.names, self.x)}


def _as_vec(v, n, name):
    a = np.broadcast_to(np.asarray(v, dtype=float), (n,)) if np.ndim(v) == 0 else np.asarray(v, dtype=float)
    if a.shape != (n,):
        raise ValueError(f"{name} has shape {a.shape}; expected ({n},)")
    return a


def fisher_information(predict: Callable, theta, sigma) -> np.ndarray:
    """``FIM = J^T diag(1/sigma^2) J`` with ``J = d predict / d theta`` (exact, ``jax.jacfwd``)."""
    J = np.asarray(jax.jacfwd(predict)(jnp.asarray(theta, dtype=jnp.float64)))
    w = 1.0 / _as_vec(sigma, J.shape[0], "sigma") ** 2
    return J.T @ (w[:, None] * J)


@functools.lru_cache(maxsize=64)
def _residual_fns(predict, free: tuple, jit: bool):
    """Weighted residual ``(u, base, y, w) -> r`` and its Jacobian, compiled once
    per ``(predict, free set)`` so repeated fits (a profile) do not recompile."""
    free_j = jnp.asarray(free, dtype=int)

    def res(u, base, y, w):
        return (predict(base.at[free_j].set(u)) - y) * w

    jres = jax.jacfwd(res)
    return (jax.jit(res), jax.jit(jres)) if jit else (res, jres)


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
    jit: bool = True,
    **least_squares_kwargs,
) -> JaxFitResult:
    """Fit ``theta`` minimizing ``sum(((data - predict(theta)) / sigma)^2)``.

    Uses :func:`scipy.optimize.least_squares` with the exact JAX Jacobian, and
    returns the FIM, covariance ``FIM^-1`` and Wald confidence intervals.
    ``objective`` is the weighted sum of squares (the deviance under Gaussian
    noise). ``fixed`` maps parameter indices (or names, with ``names``) to
    values held during the fit (their covariance rows are zero).
    """
    from scipy.optimize import least_squares

    theta0 = np.asarray(theta0, dtype=float).copy()
    npar = theta0.shape[0]
    names = list(names) if names is not None else [f"theta_{i}" for i in range(npar)]
    fixed = dict(fixed or {})
    fixed_idx = {(names.index(k) if isinstance(k, str) else int(k)): float(v) for k, v in fixed.items()}
    free = np.array([i for i in range(npar) if i not in fixed_idx], dtype=int)
    for i, v in fixed_idx.items():
        theta0[i] = v
    y = np.asarray(data, dtype=float).ravel()
    w = 1.0 / _as_vec(sigma, y.shape[0], "sigma")

    res_j, jres_j = _residual_fns(predict, tuple(int(i) for i in free), bool(jit))
    base, yj, wj = jnp.asarray(theta0), jnp.asarray(y), jnp.asarray(w)

    def res(u):
        return res_j(u, base, yj, wj)

    def jres(u):
        return jres_j(u, base, yj, wj)

    def fun(u):
        r = np.asarray(res(jnp.asarray(u)))
        return np.where(np.isfinite(r), r, 1e10)

    def jac(u):
        J = np.asarray(jres(jnp.asarray(u)))
        return np.where(np.isfinite(J), J, 0.0)

    if bounds is not None:
        lb, ub = bounds
        lb = _as_vec(lb, npar, "lower bounds")[free]
        ub = _as_vec(ub, npar, "upper bounds")[free]
        b = (lb, ub)
    else:
        b = (-np.inf, np.inf)
    sol = least_squares(fun, theta0[free], jac=jac, bounds=b, **least_squares_kwargs)

    x = theta0.copy()
    x[free] = sol.x
    J = np.asarray(jres(jnp.asarray(sol.x)))
    r = np.asarray(res(jnp.asarray(sol.x)))
    fim_free = J.T @ J
    cov = np.zeros((npar, npar))
    fim = np.zeros((npar, npar))
    fim[np.ix_(free, free)] = fim_free
    cov[np.ix_(free, free)] = np.linalg.pinv(fim_free)
    Jfull = np.zeros((J.shape[0], npar))
    Jfull[:, free] = J / w[:, None]
    return JaxFitResult(
        names=names,
        x=x,
        covariance=cov,
        fim=fim,
        objective=float(r @ r),
        residuals=r,
        jacobian=Jfull,
        n_obs=int(y.shape[0]),
        success=bool(sol.success) and bool(np.all(np.isfinite(r))),
        message=str(sol.message),
        confidence=confidence,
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
    **least_squares_kwargs,
) -> dict:
    """Profile of the weighted SSE over parameter ``index`` (int or name).

    At each value the parameter is fixed and the others re-fit, warm-started
    from the previous point. Returns ``{"values", "objective", "delta",
    "theta"}`` where ``delta = objective - min(objective)``; compare ``delta``
    with ``chi2.ppf(0.95, 1) = 3.84`` for a 95% likelihood-ratio interval.
    """
    names = list(names) if names is not None else None
    idx = names.index(index) if isinstance(index, str) else int(index)
    theta = np.asarray(theta_hat, dtype=float).copy()
    objs, thetas = [], []
    for v in np.asarray(values, dtype=float):
        r = fit_least_squares(predict, data, sigma, theta, bounds=bounds, names=names,
                              fixed={idx: v}, **least_squares_kwargs)
        objs.append(r.objective)
        thetas.append(r.x)
        theta = r.x.copy()
    objs = np.asarray(objs)
    return {"values": np.asarray(values, dtype=float), "objective": objs,
            "delta": objs - objs.min(), "theta": np.asarray(thetas)}
