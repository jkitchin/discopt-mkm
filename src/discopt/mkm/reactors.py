"""Reactor models that supply gas-phase treatment and mole balances.

Each reactor is reactor-agnostic about the surface chemistry: it only decides
how the gas-phase concentrations enter the model.

Conventions
-----------
Rates of progress are on a *per active site* basis. Hence an adsorbate coverage
evolves as ``dtheta_i/dt = sum_j nu_ij r_j`` directly, while a gas concentration
gains ``cat_density * sum_j nu_ij r_j`` from the catalyst plus any flow term,
where ``cat_density`` is the active-site amount per reactor volume. Units are the
caller's responsibility (see the package README).
"""

from __future__ import annotations

import re

import discopt.modeling as dm

from discopt.mkm.kinetics import net_rate
from discopt.mkm.model import MicrokineticModel


def _safe(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]", "_", name)


class FlowActivities(dict):
    """Gas activities ``{gas: P F_i / sum F}`` of a molar-flow reactor, carrying
    the molar-flow variables they were built from in :attr:`flows`.

    Keeping the flows on the dict that the model build passes around (rather
    than on the reactor object) pairs each model's activities with that same
    model's flow variables, even if one reactor object is used to build several
    models at once.
    """

    def __init__(self, activities: dict, flows: dict):
        super().__init__(activities)
        self.flows = flows


def _gas_ub(concentrations) -> float:
    """Adaptive upper bound for a free gas-concentration variable.

    A hard ``1e6`` cap silently clips legitimately large concentration scales
    (e.g. a Pa-unit or high-pressure model whose feed already exceeds it). Scale
    the bound off the reactor's supplied concentrations so it can never bind below
    a physically supplied value, keeping ``1e6`` as a floor for the usual O(1) case.
    """
    supplied = [abs(float(v)) for v in concentrations]
    return max(1e6, 1e3 * max(supplied, default=0.0))


def require_reactor(reactor, fn: str, mkm: MicrokineticModel | None = None) -> None:
    """Reject a non-:class:`Reactor` (e.g. a :class:`~discopt.mkm.JaxPFR`) with a clear message.

    With ``mkm``, also :meth:`Reactor.bind` it: species-keyed settings given by
    name are resolved, and unknown species refused.
    """
    if isinstance(reactor, Reactor):
        if mkm is not None:
            reactor.bind(mkm)
        return
    name = type(reactor).__name__
    hint = (" JaxPFR is only for compile_jax; for an NLP plug-flow solve use solve_pfr."
            if name == "JaxPFR" else "")
    raise TypeError(f"{fn} needs a Reactor (DifferentialReactor, CSTR, Batch, ...), got {name}.{hint}")


class Reactor:
    """Base reactor. Subclasses define gas treatment for steady/transient solves."""

    dynamic_gas = False
    # Whether a (nontrivial) steady state exists for this reactor. A closed batch
    # reactor has none, so :func:`~discopt.mkm.steady_state.solve_steady_state`
    # rejects it (see :class:`Batch`).
    supports_steady_state = True
    # (attribute, kind) of every species-keyed setting; see `bind`.
    _species_fields: tuple = ()

    def bind(self, mkm: MicrokineticModel) -> "Reactor":
        """Key this reactor's species settings by ``mkm``'s species objects.

        Settings may be given by species name (``{"CO": 1.0}``) or object. Every
        solve looks them up by object, so this runs at each solver entry point;
        it is idempotent, and an unknown species is a ``KeyError``.
        """
        for attr, kind in self._species_fields:
            keyed = mkm.species_keyed(getattr(self, attr), kind, f"{type(self).__name__}.{attr}")
            setattr(self, attr, keyed)
        return self

    def create_gas(self, m, mkm: MicrokineticModel) -> dict:
        """Create and return the gas concentration expressions ``{gas: expr}``."""
        raise NotImplementedError

    def nominal_gas(self, mkm: MicrokineticModel) -> dict:
        """Nominal gas activities ``{gas_species: value}`` for warm starts.

        Reactor-specific: the fixed pressures (differential), the inlet feed
        (CSTR), or the bulk activities (mass-transfer / RDE). Empty by default.
        Used to seed the numeric warm start for the log-coordinate solve so it is
        not computed at an all-zero gas composition.
        """
        return {}

    def gas_residuals(self, conc, theta, free_cov, T_param, mkm: MicrokineticModel, extents=None,
                      rate_cache=None) -> list:
        """Steady-state gas balance residual expressions (each constrained ``== 0``).

        ``rate_cache`` (optional) is the shared ``{reaction: rate_of_progress}``
        map from the model build; see :func:`discopt.mkm.kinetics.net_rate`.
        """
        return []

    # transient hooks (defaults: gas is constant) ------------------------
    def initial_concentration(self, g) -> float:
        return 0.0

    def gas_rhs(self, g, conc, theta, free_cov, T_param, mkm: MicrokineticModel):
        """``dC_g/dt`` contribution for a dynamic gas state."""
        return 0.0


class DifferentialReactor(Reactor):
    """Gas held at fixed partial pressures / concentrations.

    This is the canonical setting for steady-state coverage solves and Campbell
    degree of rate control: the gas conditions are fixed (but exposed as
    differentiable parameters), and only the surface coverages are unknowns.

    Parameters
    ----------
    pressures : dict
        Mapping ``{gas_species: value}`` of fixed gas concentration / partial
        pressure. Missing species default to 0.
    """

    dynamic_gas = False

    _species_fields = (("pressures", "gas"),)

    def __init__(self, pressures: dict):
        self.pressures = dict(pressures)
        self._params: dict = {}

    def create_gas(self, m, mkm: MicrokineticModel) -> dict:
        self._params = {
            g: m.parameter(f"P_{_safe(g.name)}", float(self.pressures.get(g, 0.0)))
            for g in mkm.gas_species
        }
        return self._params

    def nominal_gas(self, mkm: MicrokineticModel) -> dict:
        return dict(self.pressures)

    def initial_concentration(self, g) -> float:
        return float(self.pressures.get(g, 0.0))


class CSTR(Reactor):
    """Continuous stirred-tank reactor with inflow/outflow and a catalyst.

    Steady-state gas balance per species (default ``basis="concentration"``)::

        (C_in - C) / tau + cat_density * sum_j nu_ij r_j = 0

    This assumes the outlet volumetric flow equals the inlet one, exact only
    when the reaction leaves the total gas moles unchanged or the gas is dilute.
    Unlike :func:`~discopt.mkm.pfr.solve_pfr`, no warning is issued when that
    assumption is violated; check the total gas concentration yourself, or use
    the molar-flow basis.
    With ``basis="molar_flow"`` the unknowns are the outlet molar flows ``F_i``
    at a fixed total ``pressure``, and the rate laws see the partial pressures
    ``P F_i / sum_k F_k``::

        F_in,i - F_i + cat_density * sum_j nu_ij r_j = 0

    Parameters
    ----------
    inlet : dict
        Inlet concentrations ``{gas_species: value}``, or inlet molar flows for
        ``basis="molar_flow"``.
    tau : float
        Residence time (concentration basis only).
    cat_density : float
        Active-site amount per reactor volume coupling surface rate to the gas
        balance; on the molar-flow basis, the total active-site amount in the
        reactor. Default 1.
    basis : {"concentration", "molar_flow"}
        Gas balance form, see above.
    pressure : float
        Total pressure (molar-flow basis only, required there), in the units of
        the mechanism's gas activities.
    """

    dynamic_gas = True

    _species_fields = (("inlet", "gas"),)

    def __init__(self, inlet: dict, tau: float | None = None, cat_density: float = 1.0,
                 basis: str = "concentration", pressure: float | None = None):
        if basis not in ("concentration", "molar_flow"):
            raise ValueError(f"basis must be 'concentration' or 'molar_flow', not {basis!r}")
        self.inlet = dict(inlet)
        self.cat = float(cat_density)
        self.basis = basis
        if basis == "molar_flow":
            if pressure is None or not float(pressure) > 0.0:
                raise ValueError("CSTR basis='molar_flow' needs a positive total pressure 'pressure'")
            if tau is not None:
                raise ValueError(
                    "CSTR basis='molar_flow' does not take 'tau'; the scale is set by the "
                    "inlet molar flows and the site amount 'cat_density'")
            if not sum(float(v) for v in self.inlet.values()) > 0.0:
                raise ValueError("CSTR basis='molar_flow' needs a positive total inlet molar flow")
            self.pressure = float(pressure)
            self.tau = None
        else:
            if pressure is not None:
                raise ValueError("CSTR 'pressure' is only used with basis='molar_flow'")
            self.pressure = None
            self.tau = 1.0 if tau is None else float(tau)

    @property
    def molar_flow(self) -> bool:
        return self.basis == "molar_flow"

    def _inlet_activities(self, mkm: MicrokineticModel) -> dict:
        total = sum(float(self.inlet.get(g, 0.0)) for g in mkm.gas_species)
        return {g: self.pressure * float(self.inlet.get(g, 0.0)) / total for g in mkm.gas_species}

    def create_gas(self, m, mkm: MicrokineticModel) -> dict:
        ub = _gas_ub(self.inlet.values())
        if not self.molar_flow:
            return {g: m.continuous(f"C_{_safe(g.name)}", lb=0.0, ub=ub) for g in mkm.gas_species}
        # outlet molar flows are the unknowns; the rate laws see partial pressures.
        flows = {g: m.continuous(f"F_{_safe(g.name)}", lb=0.0, ub=ub) for g in mkm.gas_species}
        # a tiny offset keeps a trial point with zero total flow finite (0/eps,
        # not 0/0); at 1e-12 of the inlet flow it does not move the solution.
        eps = 1e-12 * sum(float(v) for v in self.inlet.values())
        total = dm.sum(list(flows.values())) + eps
        # keep this dict as is through the model build: gas_residuals and the
        # solution read the flow variables from its .flows (a copy would drop them).
        return FlowActivities({g: self.pressure * f / total for g, f in flows.items()}, flows)

    def nominal_gas(self, mkm: MicrokineticModel) -> dict:
        return self._inlet_activities(mkm) if self.molar_flow else dict(self.inlet)

    def gas_residuals(self, conc, theta, free_cov, T_param, mkm: MicrokineticModel, extents=None,
                      rate_cache=None) -> list:
        if self.molar_flow and not isinstance(conc, FlowActivities):
            raise TypeError(
                "molar-flow CSTR gas_residuals needs the FlowActivities dict returned by "
                "create_gas (it carries the molar-flow variables in .flows); it got a "
                f"plain {type(conc).__name__}. Pass create_gas's result through unchanged "
                "(do not copy it with dict(conc) or {**conc}).")
        res = []
        for g in mkm.gas_species:
            Cin = float(self.inlet.get(g, 0.0))
            rxn_term = self.cat * net_rate(
                g, mkm.reactions, conc, theta, free_cov, T_param, mkm.R, mkm.Tref, extents,
                rate_cache=rate_cache,
            )
            if self.molar_flow:
                res.append(Cin - conc.flows[g] + rxn_term)
            else:
                res.append((Cin - conc[g]) / self.tau + rxn_term)
        return res

    def initial_concentration(self, g) -> float:
        self.reject_transient()
        return float(self.inlet.get(g, 0.0))

    def gas_rhs(self, g, conc, theta, free_cov, T_param, mkm: MicrokineticModel):
        self.reject_transient()
        Cin = float(self.inlet.get(g, 0.0))
        rxn_term = self.cat * net_rate(
            g, mkm.reactions, conc, theta, free_cov, T_param, mkm.R, mkm.Tref
        )
        return (Cin - conc[g]) / self.tau + rxn_term

    def reject_transient(self):
        """Raise if this reactor cannot be integrated in time (molar-flow basis)."""
        if self.molar_flow:
            raise NotImplementedError(
                "CSTR basis='molar_flow' is steady-state only; a transient solve needs "
                "the gas holdup, use basis='concentration' for solve_transient")


def levich_coefficient(D: float, omega: float, kinematic_viscosity: float = 1.0e-2) -> float:
    """Levich mass-transfer coefficient of a rotating disk electrode,
    ``k_m = 0.62 D^(2/3) nu^(-1/6) omega^(1/2)``.

    ``D`` diffusivity, ``nu`` kinematic viscosity, ``omega`` angular rotation rate
    (rad/s). Units are the caller's responsibility; with CGS (cm^2/s, cm^2/s,
    rad/s) ``k_m`` is in cm/s and the limiting current is ``n F k_m C_bulk``.
    """
    return 0.620 * D ** (2.0 / 3.0) * kinematic_viscosity ** (-1.0 / 6.0) * omega ** 0.5


class MassTransferReactor(Reactor):
    """Solution species coupled to a well-mixed bulk through a finite mass-transfer
    coefficient (a stagnant Nernst diffusion layer).

    Transport-limited species' *surface* activities are unknowns set by balancing
    the diffusion flux against consumption; every other species is held at its
    bulk value (a fixed parameter). Per transport-limited species ``i`` the
    steady-state balance is::

        k_m,i (C_bulk,i - C_surf,i) + cat_density * sum_j nu_ij r_j = 0

    so at large reaction rate ``C_surf -> 0`` and the current saturates at the
    mass-transport limit ``j_lim,i = n F k_m,i C_bulk,i``. Combined with the
    surface (Butler-Volmer) kinetics this is the Koutecky-Levich mixed-control
    picture ``1/j = 1/j_kinetic + 1/j_lim``. Works for surface mechanisms and for
    adsorbate-free *outer-sphere* electron transfers.

    Parameters
    ----------
    bulk : dict
        Bulk activities ``{species: C_bulk}`` (missing species default to 0).
    mass_transfer : dict
        ``{species: k_m}`` for the transport-limited species. Species absent here
        are held fixed at their bulk value.
    cat_density : float
        Surface-rate-to-flux scale (1.0 for an outer-sphere reaction whose rate is
        already a flux; the active-site density for an adsorbed mechanism).
    """

    dynamic_gas = True

    _species_fields = (("bulk", "gas"), ("km", "gas"))

    def __init__(self, bulk: dict, mass_transfer: dict, cat_density: float = 1.0):
        self.bulk = dict(bulk)
        self.km = dict(mass_transfer)
        self.cat = float(cat_density)

    def create_gas(self, m, mkm: MicrokineticModel) -> dict:
        ub = _gas_ub(self.bulk.values())
        out = {}
        for g in mkm.gas_species:
            if g in self.km:
                out[g] = m.continuous(f"Cs_{_safe(g.name)}", lb=0.0, ub=ub)
            else:
                out[g] = m.parameter(f"Cb_{_safe(g.name)}", float(self.bulk.get(g, 0.0)))
        return out

    def nominal_gas(self, mkm: MicrokineticModel) -> dict:
        return dict(self.bulk)

    def gas_residuals(self, conc, theta, free_cov, T_param, mkm: MicrokineticModel, extents=None,
                      rate_cache=None) -> list:
        res = []
        for g in mkm.gas_species:
            if g in self.km:
                Cb = float(self.bulk.get(g, 0.0))
                rxn_term = self.cat * net_rate(
                    g, mkm.reactions, conc, theta, free_cov, T_param, mkm.R, mkm.Tref, extents,
                    rate_cache=rate_cache,
                )
                res.append(float(self.km[g]) * (Cb - conc[g]) + rxn_term)
        return res

    def initial_concentration(self, g) -> float:
        return float(self.bulk.get(g, 0.0))

    def gas_rhs(self, g, conc, theta, free_cov, T_param, mkm: MicrokineticModel):
        if g not in self.km:
            return 0.0
        Cb = float(self.bulk.get(g, 0.0))
        rxn_term = self.cat * net_rate(g, mkm.reactions, conc, theta, free_cov, T_param, mkm.R, mkm.Tref)
        return float(self.km[g]) * (Cb - conc[g]) + rxn_term


class RotatingDiskElectrode(MassTransferReactor):
    """A rotating disk electrode: a :class:`MassTransferReactor` whose mass-transfer
    coefficients are the Levich values ``k_m = 0.62 D^(2/3) nu^(-1/6) omega^(1/2)``.

    Parameters
    ----------
    bulk : dict
        Bulk activities ``{species: C_bulk}``.
    omega : float
        Angular rotation rate (rad/s).
    diffusivities : dict
        ``{species: D}`` for the transport-limited species (those coupled to the
        bulk through the rotating diffusion layer).
    kinematic_viscosity : float
        ``nu`` of the electrolyte (default 1e-2, water in CGS).
    cat_density : float
        See :class:`MassTransferReactor`.
    """

    _species_fields = (("bulk", "gas"), ("km", "gas"), ("diffusivities", "gas"))

    def __init__(self, bulk: dict, omega: float, diffusivities: dict,
                 kinematic_viscosity: float = 1.0e-2, cat_density: float = 1.0):
        self.omega = float(omega)
        self.diffusivities = dict(diffusivities)
        self.kinematic_viscosity = float(kinematic_viscosity)
        km = {g: levich_coefficient(float(D), self.omega, kinematic_viscosity)
              for g, D in diffusivities.items()}
        super().__init__(bulk, km, cat_density)

    def limiting_current(self, species, n_electrons: float = 1.0, F: float = 1.0) -> float:
        """Levich limiting current ``n F k_m C_bulk`` for a transport-limited species."""
        if isinstance(species, str):
            species = next((g for g in self.km if getattr(g, "name", g) == species), species)
        return float(n_electrons * F * self.km[species] * self.bulk.get(species, 0.0))


class Batch(Reactor):
    """Closed, fixed-volume batch reactor (transient only).

    Gas concentrations evolve by reaction alone::

        dC_g/dt = cat_density * sum_j nu_ij r_j

    A closed batch reactor has no nontrivial steady state (the only steady state
    is complete equilibrium / consumption), so
    :func:`~discopt.mkm.steady_state.solve_steady_state` rejects it; integrate it
    in time with :func:`~discopt.mkm.transient.solve_transient` instead.
    """

    dynamic_gas = True
    supports_steady_state = False

    _species_fields = (("initial", "gas"),)

    def __init__(self, initial: dict, cat_density: float = 1.0):
        self.initial = dict(initial)
        self.cat = float(cat_density)

    def create_gas(self, m, mkm: MicrokineticModel) -> dict:
        # only reached by the transient builder; batch has no steady-state solve.
        ub = _gas_ub(self.initial.values())
        return {g: m.continuous(f"C_{_safe(g.name)}", lb=0.0, ub=ub) for g in mkm.gas_species}

    def initial_concentration(self, g) -> float:
        return float(self.initial.get(g, 0.0))

    def gas_rhs(self, g, conc, theta, free_cov, T_param, mkm: MicrokineticModel):
        return self.cat * net_rate(
            g, mkm.reactions, conc, theta, free_cov, T_param, mkm.R, mkm.Tref
        )
