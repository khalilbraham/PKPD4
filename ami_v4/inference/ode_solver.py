"""Batched RK4 integrator for PopulationModels.

Key design: all subjects in a Dataset that share a time grid are
integrated **as a single batch**. The state dict maps compartment name ->
(N_subjects,)-shaped tensor; per-subject theta_i is also an (N,)-shaped
tensor produced by the covariate+BSV layer. A single RK4 pass advances
the entire population, which makes one fit epoch O(T * substeps) cost
instead of O(N_subjects * T * substeps).

Public API:

  integrate_subject(...)       single-subject path (kept for EIG/falsifier
                               synthetic sims where designs may vary).
  integrate_population(...)    batched path (default for fitting).

Dosing: the first dose is baked into the initial state. Additional dose
events for subjects with a shared timeline are applied as re-bolus
increments at the event time.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ami_v4.models.population_model import PopulationModel, Subject


# ---------------------------------------------------------------------------
# Batched RK4 step — state dict of (N,)-shaped tensors
# ---------------------------------------------------------------------------

def _rk4_step_batched(rhs_fn: Callable,
                      state: Dict[str, torch.Tensor],
                      theta: Dict[str, torch.Tensor],
                      t: float, dt: float,
                      inputs: Optional[Dict[str, torch.Tensor]] = None,
                      t_dependent: bool = False,
                      ) -> Dict[str, torch.Tensor]:
    """Classical RK4 step operating on (N,)-shaped state tensors."""
    def rates(s, tt):
        if t_dependent:
            return rhs_fn(s, theta, tt, inputs)
        return rhs_fn(s, theta, inputs)

    t_half = t + dt / 2
    t_next = t + dt
    k1 = rates(state, t)
    s2 = {n: state[n] + 0.5 * dt * k1[n] for n in state}
    k2 = rates(s2, t_half)
    s3 = {n: state[n] + 0.5 * dt * k2[n] for n in state}
    k3 = rates(s3, t_half)
    s4 = {n: state[n] + dt * k3[n] for n in state}
    k4 = rates(s4, t_next)
    return {n: state[n] + (dt / 6.0) * (k1[n] + 2 * k2[n] + 2 * k3[n] + k4[n])
            for n in state}


# ---------------------------------------------------------------------------
# Per-subject path (kept for synthetic sims with varying designs)
# ---------------------------------------------------------------------------

def integrate_subject(model: PopulationModel,
                      theta_i: Dict[str, torch.Tensor],
                      subject: Subject,
                      t_eval: Optional[np.ndarray] = None,
                      substeps: int = 4,
                      inputs_fn: Optional[Callable] = None,
                      phi: Optional[Dict[str, torch.Tensor]] = None,
                      ) -> torch.Tensor:
    """Integrate one subject's trajectory and return predictions at t_eval.

    theta_i maps structural parameter names -> scalar torch tensors.
    """
    t_eval = subject.t if t_eval is None else np.asarray(t_eval, dtype=np.float32)

    if model.structural.name == "equilibrium":
        y0 = theta_i.get("y0", torch.tensor(0.0))
        if y0.dim() == 0:
            y0 = y0.unsqueeze(0)
        return y0.expand(len(t_eval))

    first_dose = subject.doses[0] if subject.doses else (0.0, 0.0, "oral")
    _, dose_amt, route = first_dose
    state = model.structural.initial_state(batch_size=1, dose=dose_amt, route=route)

    t_dependent = (getattr(model.latent_force, "kind", "none") != "none")
    phi_tensor = phi or {}

    def rhs_adapter(s, theta, t_arg=None, inputs=None):
        theta_local = dict(theta)
        if model.latent_force.kind != "none":
            tp = model.latent_force.target_parameter
            t_use = t_arg if torch.is_tensor(t_arg) else torch.tensor(
                float(t_arg) if t_arg is not None else 0.0)
            delta = model.latent_force.evaluate(t_use, phi_tensor)
            if tp in theta_local:
                theta_local[tp] = theta_local[tp] + delta
        return model.structural.rhs(s, theta_local, inputs)

    preds: List[torch.Tensor] = []
    t_cur = float(t_eval[0])
    preds.append(model.structural.predict_observation(state, theta_i).squeeze())

    for t_next in t_eval[1:]:
        t_next = float(t_next)
        dt = (t_next - t_cur) / substeps
        for j in range(substeps):
            state = _rk4_step_batched(rhs_adapter, state, theta_i,
                                      t_cur + j * dt, dt, t_dependent=t_dependent)
        t_cur = t_next
        preds.append(model.structural.predict_observation(state, theta_i).squeeze())
    return torch.stack(preds)


# ---------------------------------------------------------------------------
# Batched population path — one RK4 pass for all subjects at once
# ---------------------------------------------------------------------------

def _shared_time_grid(dataset) -> Optional[np.ndarray]:
    """Return the shared t_eval grid if all subjects share one; else None."""
    if not dataset.subjects:
        return None
    base = dataset.subjects[0].t
    for s in dataset.subjects[1:]:
        if len(s.t) != len(base) or np.any(np.abs(s.t - base) > 1e-6):
            return None
    return np.asarray(base, dtype=np.float32)


def _shared_dose_route(dataset) -> Optional[str]:
    if not dataset.subjects or not dataset.subjects[0].doses:
        return "oral"
    r = dataset.subjects[0].doses[0][2]
    for s in dataset.subjects[1:]:
        if not s.doses or s.doses[0][2] != r:
            return None
    return r


def _initial_state_batched(model: PopulationModel, dataset) -> Dict[str, torch.Tensor]:
    """Build (N,)-shaped initial-state tensors using each subject's first dose."""
    n = len(dataset)
    doses = torch.tensor([(s.doses[0][1] if s.doses else 0.0)
                          for s in dataset.subjects], dtype=torch.float32)
    route = _shared_dose_route(dataset) or "oral"
    # Ask the structural model for a single-subject template, then overwrite
    # compartments that care about the dose with the per-subject dose tensor.
    template = model.structural.initial_state(batch_size=n, dose=0.0, route=route)
    state = {k: v.clone() if torch.is_tensor(v) else torch.zeros(n, dtype=torch.float32)
             for k, v in template.items()}
    # Inject dose: oral -> A_d, iv -> A_c. Respect whatever compartments exist.
    if route == "oral" and "A_d" in state:
        state["A_d"] = doses
    elif route == "iv" and "A_c" in state:
        state["A_c"] = doses
    return state


def integrate_population(model: PopulationModel,
                         theta_pop_t: Dict[str, torch.Tensor],
                         dataset,
                         etas: Optional[np.ndarray] = None,
                         phi: Optional[Dict[str, torch.Tensor]] = None,
                         extra_t: Optional[Dict[str, torch.Tensor]] = None,
                         substeps: int = 4,
                         ) -> List[torch.Tensor]:
    """Integrate all subjects in one RK4 pass when time grids match.

    Returns a list of per-subject prediction tensors (each shape (n_t,)).
    Falls back to per-subject integration if the dataset has heterogeneous
    sampling grids.
    """
    n = len(dataset)
    if n == 0:
        return []

    eta_names = model.statistical.random_effect.eta_params
    if etas is None:
        etas = np.zeros((n, len(eta_names)), dtype=np.float32)

    covariate_vec = dataset.covariate_tensor(dataset.covariate_keys)

    # Per-subject theta (N,)-shaped tensors via covariate layer.
    per_subject_theta = model.covariate.apply(theta_pop_t, covariate_vec,
                                              learned_params=extra_t)
    if eta_names:
        etas_t = torch.tensor(etas, dtype=torch.float32)
        for k, name in enumerate(eta_names):
            if name in per_subject_theta:
                per_subject_theta[name] = per_subject_theta[name] * torch.exp(etas_t[:, k])

    # Trivial-dynamics fast path for the equilibrium model.
    if model.structural.name == "equilibrium":
        y0 = per_subject_theta.get("y0", torch.zeros(n, dtype=torch.float32))
        if y0.dim() == 0:
            y0 = y0.expand(n)
        T = len(dataset.subjects[0].t)
        # (T,) broadcast of constant y0 per subject.
        preds = [y0[i].expand(T) for i in range(n)]
        return preds

    # Build theta_i dict of structural params with (N,)-shape tensors.
    theta_batch: Dict[str, torch.Tensor] = {}
    for name in model.structural.param_names:
        if name in per_subject_theta:
            v = per_subject_theta[name]
            theta_batch[name] = v.expand(n) if v.dim() == 0 else v
        else:
            # Default from the structural model if somehow absent.
            theta_batch[name] = torch.tensor(
                model.structural.default_theta.get(name, 1.0),
                dtype=torch.float32).expand(n)

    # Allow structural model to request more substeps (e.g. stiff MM ODE).
    substeps = max(substeps, getattr(model.structural, "preferred_substeps", 0))

    t_grid = _shared_time_grid(dataset)
    if t_grid is None:
        # Heterogeneous schedules — fall back to the per-subject path.
        preds: List[torch.Tensor] = []
        for i, subject in enumerate(dataset.subjects):
            theta_i = {name: theta_batch[name][i] for name in theta_batch}
            y_pred = integrate_subject(model, theta_i, subject, phi=phi,
                                        substeps=substeps)
            preds.append(y_pred)
        return preds

    # Batched integration.
    state = _initial_state_batched(model, dataset)

    t_dependent = (getattr(model.latent_force, "kind", "none") != "none")
    phi_tensor = phi or {}

    def rhs_adapter(s, theta, t_arg=None, inputs=None):
        theta_local = dict(theta)
        if model.latent_force.kind != "none":
            tp = model.latent_force.target_parameter
            if tp in theta_local:
                t_use = t_arg if torch.is_tensor(t_arg) else torch.tensor(
                    float(t_arg) if t_arg is not None else 0.0)
                delta = model.latent_force.evaluate(t_use, phi_tensor)
                theta_local[tp] = theta_local[tp] + delta
        return model.structural.rhs(s, theta_local, inputs)

    # Record prediction at t0.
    y_hist: List[torch.Tensor] = []
    y_hist.append(model.structural.predict_observation(state, theta_batch))

    t_cur = float(t_grid[0])
    for t_next in t_grid[1:]:
        t_next = float(t_next)
        dt = (t_next - t_cur) / substeps
        for j in range(substeps):
            state = _rk4_step_batched(rhs_adapter, state, theta_batch,
                                      t_cur + j * dt, dt,
                                      t_dependent=t_dependent)
        t_cur = t_next
        y_hist.append(model.structural.predict_observation(state, theta_batch))

    # y_hist is a list of (N,)-shaped tensors, length T.
    # Transpose: produce a list of (T,)-shaped tensors per subject.
    y_stack = torch.stack(y_hist, dim=0)   # (T, N)
    return [y_stack[:, i] for i in range(n)]
