"""Plug-flow reactor: a spatial DAE solved with orthogonal collocation.

A steady-state PFR is a boundary-value problem in the axial coordinate ``z``:
the gas concentrations evolve along the reactor while the surface coverages sit
at a local quasi-steady state. We map this onto :mod:`discopt.dae` with ``z`` as
the continuous set, the gas concentrations as spatial *states*, and the
coverages (plus free-site coverage) as *algebraic* variables pinned by the
surface steady-state and site-balance equations at every collocation point::

    u dC_i/dz = cat_density * sum_j nu_ij r_j        (gas, states)
    0          = sum_j nu_aj r_j                      (each adsorbate, algebraic)
    1          = theta_free + sum theta_ads           (each site, algebraic)

That default (``basis="concentration"``) assumes a constant superficial
velocity, which is exact only when the reaction leaves the total gas moles
unchanged or the gas is dilute. ``basis="molar_flow"`` instead carries the gas
molar flows ``F_i`` along the catalyst amount ``W`` at fixed total pressure,
with the gas activities taken as partial pressures ``P F_i / sum_k F_k``::

    dF_i/dW = cat_density * sum_j nu_ij r_j(theta, p_k = P F_k / sum F)

An optional adiabatic energy balance carries temperature as an additional
spatial state (see ``energy``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

import discopt.modeling as dm
from discopt.dae import ContinuousSet, DAEBuilder

from discopt.mkm.assemble import site_balance_residual
from discopt.mkm.energy import EnergyBalance, heat_release_rate, mixture_heat_capacity
from discopt.mkm.kinetics import net_rate
from discopt.mkm.model import MicrokineticModel, _safe
from discopt.mkm.transient import _aligned_grid, _aligned_state, solve_feasibility


@dataclass
class PFRSolution:
    mkm: MicrokineticModel
    dm_model: dm.Model
    cs: ContinuousSet
    dae: DAEBuilder
    result: object
    _name_g: dict
    _name_a: dict
    _feed: dict
    _has_energy: bool
    basis: str = "concentration"
    pressure: float | None = None

    @property
    def status(self) -> str:
        return self.result.status

    def positions(self):
        """1D axial grid, aligned point-for-point with the profile accessors."""
        return _aligned_grid(self.dae)

    def _gas_state(self, gas):
        return np.asarray(
            _aligned_state(self.dae, self.result.x[self.dae.get_state(self._name_g[gas]).name])
        ).reshape(-1)

    def concentration(self, gas):
        """Axial concentration profile of a gas species (1D, aligned with
        :meth:`positions`). Concentration basis only; use :meth:`flow` or
        :meth:`partial_pressure` for ``basis="molar_flow"``."""
        if self.basis != "concentration":
            raise ValueError(
                "a molar-flow PFR carries molar flows, not concentrations; "
                "use flow(), mole_fraction() or partial_pressure()")
        return self._gas_state(gas)

    def flow(self, gas):
        """Axial molar-flow profile of a gas species (``basis="molar_flow"``)."""
        if self.basis != "molar_flow":
            raise ValueError("flow() needs basis='molar_flow'; use concentration()")
        return self._gas_state(gas)

    def mole_fraction(self, gas):
        """Axial gas-phase mole fraction of ``gas`` (either basis)."""
        total = sum(self._gas_state(g) for g in self._name_g)
        return self._gas_state(gas) / total

    def partial_pressure(self, gas):
        """Axial partial pressure ``P y_i`` (``basis="molar_flow"``): the gas
        activity the rate laws see."""
        if self.basis != "molar_flow":
            raise ValueError("partial_pressure() needs basis='molar_flow'")
        return self.pressure * self.mole_fraction(gas)

    def outlet(self, gas) -> float:
        """Outlet value of the gas state: concentration, or molar flow for
        ``basis="molar_flow"``."""
        return float(self._gas_state(gas)[-1])

    def conversion(self, gas) -> float:
        """Fractional conversion ``(in - out) / in`` of the gas state. On the
        molar-flow basis this is the true conversion of the molar flow; on the
        concentration basis it equals it only at constant total moles."""
        cin = float(self._feed.get(gas, 0.0))
        return (cin - self.outlet(gas)) / cin if cin > 0 else 0.0

    def coverage(self, adsorbate):
        """Axial coverage profile (1D, aligned with :meth:`positions`)."""
        return _aligned_state(self.dae, self.result.x[self.dae.get_state(self._name_a[adsorbate]).name])

    def temperature(self):
        """Axial temperature profile (1D, aligned with :meth:`positions`)."""
        if not self._has_energy:
            raise ValueError("isothermal PFR has no temperature profile")
        return _aligned_state(self.dae, self.result.x[self.dae.get_state("T").name])

    def outlet_temperature(self) -> float:
        return float(np.asarray(self.temperature()).reshape(-1)[-1])


def solve_pfr(
    mkm: MicrokineticModel,
    feed: dict,
    length: float,
    velocity: float | None = None,
    cat_density: float = 1.0,
    nfe: int = 40,
    ncp: int = 3,
    scheme: str = "radau",
    energy: EnergyBalance | None = None,
    nlp_solver: str = "pounce",
    solver_options: dict | None = None,
    basis: str = "concentration",
    pressure: float | None = None,
    warn_moles: bool = True,
) -> PFRSolution:
    """Solve a steady-state plug-flow reactor.

    Parameters
    ----------
    feed : dict
        Inlet gas concentrations ``{gas_species: C_in}`` (concentration basis),
        or inlet molar flows ``{gas_species: F_in}`` (molar-flow basis).
    length : float
        Reactor length; on the molar-flow basis, the extent of the axial
        coordinate (catalyst mass ``W``, or a length).
    velocity : float
        Superficial velocity ``u`` (concentration basis only).
    cat_density : float
        Active-site amount per reactor volume coupling surface rate to the gas;
        on the molar-flow basis, sites per unit of the axial coordinate (per
        catalyst mass ``W``, or per length).
    energy : EnergyBalance, optional
        If given, carries temperature as a spatial state with an adiabatic
        energy balance (otherwise isothermal at ``mkm.T``). On the molar-flow
        basis ``energy.Q`` is the heat input per unit of the axial coordinate.
    basis : {"concentration", "molar_flow"}
        ``"concentration"`` (default): states are concentrations at constant
        superficial velocity, ``u dC_i/dz = cat_density * sum_j nu_ij r_j``,
        exact only when the total gas moles do not change or the gas is dilute
        (a warning is issued when the modelled gas moles change along the
        solved reactor, see ``warn_moles``). ``"molar_flow"``: states
        are the molar flows ``F_i`` and the rate laws see the partial
        pressures ``P F_i / sum_k F_k``, so the change in total moles (and
        velocity) is accounted for.
    pressure : float
        Total pressure ``P`` (molar-flow basis only, required there), in the
        units of the mechanism's gas activities (pass ``1.0`` for a
        mole-fraction activity convention).
    warn_moles : bool
        Concentration basis only: warn when the total concentration of the
        modelled gas species changes by more than 1% along the reactor. Pass
        ``False`` for a dilute feed in an unmodelled inert carrier, where the
        velocity barely changes and the constant-velocity form is fine.
    """
    if basis not in ("concentration", "molar_flow"):
        raise ValueError(f"basis must be 'concentration' or 'molar_flow', not {basis!r}")
    feed = mkm.species_keyed(feed, "gas", "solve_pfr feed")
    molar = basis == "molar_flow"
    if molar:
        if pressure is None or not float(pressure) > 0.0:
            raise ValueError("basis='molar_flow' needs a positive total pressure 'pressure'")
        if velocity is not None:
            raise ValueError(
                "basis='molar_flow' does not take 'velocity': the gas velocity follows "
                "from the molar flows; set the scale with 'feed' (molar flows) and 'cat_density'")
        if not sum(float(v) for v in feed.values()) > 0.0:
            raise ValueError("basis='molar_flow' needs a positive total inlet molar flow")
        pressure = float(pressure)
        flow_eps = 1e-12 * sum(float(v) for v in feed.values())
    else:
        if velocity is None:
            raise ValueError("basis='concentration' needs the superficial 'velocity'")
        if pressure is not None:
            raise ValueError("'pressure' is only used with basis='molar_flow'")
    if any(r.equilibrated for r in mkm.reactions):
        raise ValueError("equilibrated (quasi-equilibrium) steps are only supported in steady-state solves")
    m = dm.Model(f"{mkm.name}_pfr")
    T_param = mkm.wire_parameters(m)
    cs = ContinuousSet("z", bounds=(0.0, length), nfe=nfe, ncp=ncp, scheme=scheme)
    dae = DAEBuilder(m, cs)

    prefix = "F" if molar else "C"
    gas_ub = max(1e6, 1e3 * max((abs(float(v)) for v in feed.values()), default=0.0))
    for g in mkm.gas_species:
        dae.add_state(f"{prefix}_{_safe(g.name)}", bounds=(0.0, gas_ub), initial=float(feed.get(g, 0.0)))
    if energy is not None:
        dae.add_state("T", bounds=(1.0, 1e5), initial=float(energy.T_in))
    for a in mkm.adsorbates:
        dae.add_algebraic(f"th_{_safe(a.name)}", bounds=(0.0, 1.0))
    for s in mkm.sites:
        dae.add_algebraic(f"fr_{_safe(s.name)}", bounds=(0.0, 1.0))

    name_g = {g: f"{prefix}_{_safe(g.name)}" for g in mkm.gas_species}
    name_a = {a: f"th_{_safe(a.name)}" for a in mkm.adsorbates}
    name_s = {s: f"fr_{_safe(s.name)}" for s in mkm.sites}

    def build(states, alg):
        conc = {g: states[name_g[g]] for g in mkm.gas_species}
        if molar:
            # gas activities are partial pressures P * F_i / sum_k F_k
            # a tiny offset keeps a trial point with zero total flow finite (0/eps,
            # not 0/0); at 1e-12 of the inlet flow it does not move the solution.
            total = dm.sum(list(conc.values())) + flow_eps
            conc = {g: pressure * f / total for g, f in conc.items()}
        theta = {a: alg[name_a[a]] for a in mkm.adsorbates}
        free = {s: alg[name_s[s]] for s in mkm.sites}
        T_expr = states["T"] if energy is not None else T_param
        return conc, theta, free, T_expr

    def ode(z, s, a, c):
        conc, theta, free, T_expr = build(s, a)
        # concentration basis: d/dz of C_i with flux u C_i; molar-flow basis:
        # d/dW of F_i. ``scale`` turns the catalytic source into that derivative.
        scale = cat_density if molar else cat_density / velocity
        d = {}
        for g in mkm.gas_species:
            d[name_g[g]] = scale * net_rate(
                g, mkm.reactions, conc, theta, free, T_expr, mkm.R, mkm.Tref
            )
        if energy is not None:
            q = heat_release_rate(mkm, conc, theta, free, T_expr, cat_density)
            if molar:
                # heat-capacity flow sum_i F_i Cp_i
                flows = {g: s[name_g[g]] for g in mkm.gas_species}
                d["T"] = (q + energy.Q) / mixture_heat_capacity(mkm, flows, T_expr)
            else:
                cp_mix = mixture_heat_capacity(mkm, conc, T_expr)
                d["T"] = (q + energy.Q) / (velocity * cp_mix)
        return d

    def alg(z, s, a, c):
        conc, theta, free, T_expr = build(s, a)
        res = {
            name_a[ad]: net_rate(ad, mkm.reactions, conc, theta, free, T_expr, mkm.R, mkm.Tref)
            for ad in mkm.adsorbates
        }
        for st in mkm.sites:
            res[name_s[st]] = site_balance_residual(mkm, st, theta, free)
        return res

    dae.set_ode(ode)
    dae.set_algebraic(alg)
    dae.discretize()
    m.minimize(0.0)

    # physical warm start: inlet gas, inlet temperature, inlet-composition
    # coverages (discopt's default start would clip a ~500 K state to ~10).
    from discopt.mkm import numeric

    T0 = float(energy.T_in) if energy is not None else mkm.T
    seed = {a: 0.5 / max(len(mkm.adsorbates), 1) for a in mkm.adsorbates}
    if molar:
        F_tot = sum(float(feed.get(g, 0.0)) for g in mkm.gas_species)
        inlet_act = {g: pressure * float(feed.get(g, 0.0)) / F_tot for g in mkm.gas_species}
    else:
        inlet_act = feed
    theta_g, free_g = numeric.steady_state_numeric(mkm, inlet_act, T0, theta0=seed)
    fills = {dae.get_state(name_g[g]).name: float(feed.get(g, 0.0)) for g in mkm.gas_species}
    if energy is not None:
        fills[dae.get_state("T").name] = T0
    for a in mkm.adsorbates:
        fills[dae.get_state(name_a[a]).name] = float(max(theta_g[a], 1e-9))
    for s in mkm.sites:
        fills[dae.get_state(name_s[s]).name] = float(max(free_g[s], 1e-9))

    result = solve_feasibility(m, nlp_solver=nlp_solver, solver_options=solver_options, fills=fills)
    sol = PFRSolution(mkm, m, cs, dae, result, name_g, name_a, dict(feed), energy is not None,
                      basis=basis, pressure=pressure)
    if not molar and warn_moles:
        _warn_if_moles_change(sol, mkm)
    return sol


def _warn_if_moles_change(sol: PFRSolution, mkm: MicrokineticModel, rtol: float = 1e-2) -> None:
    """Warn when the constant-velocity model was used but the total modelled gas
    concentration changed along the solved reactor (net gas stoichiometry is
    nonzero), which can bias outlet compositions unless the feed is dilute."""
    if sol.status != "optimal":
        return
    total = sum(sol._gas_state(g) for g in mkm.gas_species)
    c_in = sum(float(sol._feed.get(g, 0.0)) for g in mkm.gas_species)
    c_out = float(total[-1])
    if c_in > 0.0 and abs(c_out - c_in) > rtol * c_in:
        warnings.warn(
            f"solve_pfr(basis='concentration') assumes a constant superficial velocity, "
            f"but the total modelled gas concentration changed by "
            f"{100 * (c_out - c_in) / c_in:+.2g}% along the reactor (the reaction changes "
            "the number of gas moles). This may bias the results unless the feed is dilute "
            "in an unmodelled carrier gas. Use basis='molar_flow' with a total 'pressure' "
            "for a variable-moles, fixed-pressure reactor, or pass warn_moles=False if the "
            "feed is dilute.",
            stacklevel=3,
        )
