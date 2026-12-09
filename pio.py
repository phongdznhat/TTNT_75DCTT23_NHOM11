"""
Pigeon-Inspired Optimization (PIO) - Haibin Duan & Peixin Qiao (2014).
Minimizes an objective function over a continuous D-dimensional search space.
"""

import math
import numpy as np
from typing import Callable, Tuple, List


def pio_optimize(
    obj_func: Callable[[np.ndarray], float],
    dim: int,
    bounds: Tuple[float, float],
    pop_size: int = 50,
    nc1: int = 350,
    nc2: int = 150,
    r_factor: float = 0.02,
    seed: int = None,
) -> Tuple[np.ndarray, float, List[float]]:
    """Run Pigeon-Inspired Optimization (PIO).

    Args:
        obj_func: Objective function to minimize.
        dim: Number of dimensions.
        bounds: (lower_bound, upper_bound) for all dimensions.
        pop_size: Initial number of pigeons in the flock (Np).
        nc1: Maximum iterations for Map and Compass operator (Phase 1).
        nc2: Maximum iterations for Landmark operator (Phase 2).
        r_factor: Map and compass factor R (controls exponential velocity decay).
        seed: Optional random seed for reproducibility.

    Returns:
        best_pos: Best position (gbest) found.
        best_cost: Objective value of best_pos.
        convergence: List of best cost at each iteration (length nc1 + nc2).
    """
    rng = np.random.default_rng(seed)
    lb, ub = bounds

    # Initialize positions and velocities
    positions = rng.uniform(lb, ub, size=(pop_size, dim))
    velocities = np.zeros((pop_size, dim))
    costs = np.array([obj_func(p) for p in positions])

    best_idx = int(np.argmin(costs))
    best_pos = positions[best_idx].copy()
    best_cost = float(costs[best_idx])
    convergence = []

    # ---------------------------------------------------------
    # Phase 1: Map and Compass Operator (Global Exploration)
    # ---------------------------------------------------------
    for t in range(1, nc1 + 1):
        decay = math.exp(-r_factor * t)
        for i in range(pop_size):
            rand_vec = rng.random(dim)
            velocities[i] = velocities[i] * decay + rand_vec * (best_pos - positions[i])
            positions[i] = np.clip(positions[i] + velocities[i], lb, ub)
            costs[i] = obj_func(positions[i])

            if costs[i] < best_cost:
                best_cost = float(costs[i])
                best_pos = positions[i].copy()

        convergence.append(best_cost)

    # ---------------------------------------------------------
    # Phase 2: Landmark Operator (Local Exploitation)
    # ---------------------------------------------------------
    n_p = pop_size
    for _ in range(nc2):
        # Sort flock by cost ascending and halve population (min 2 pigeons)
        order = np.argsort(costs[:n_p])
        positions[:n_p] = positions[:n_p][order]
        costs[:n_p] = costs[:n_p][order]

        n_p = max(2, math.ceil(n_p / 2))

        # Compute fitness weights (higher weight for lower cost)
        active_costs = costs[:n_p]
        min_c = np.min(active_costs)
        shifted_costs = active_costs - min_c
        fitness_weights = 1.0 / (shifted_costs + 1e-12)

        # Weighted centroid X_c of top N_p pigeons
        x_center = np.sum(
            positions[:n_p] * fitness_weights[:, np.newaxis], axis=0
        ) / np.sum(fitness_weights)

        for i in range(n_p):
            rand_vec = rng.random(dim)
            positions[i] = np.clip(
                positions[i] + rand_vec * (x_center - positions[i]), lb, ub
            )
            costs[i] = obj_func(positions[i])

            if costs[i] < best_cost:
                best_cost = float(costs[i])
                best_pos = positions[i].copy()

        convergence.append(best_cost)

    return best_pos, best_cost, convergence
