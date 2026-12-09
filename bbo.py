"""
Biogeography-Based Optimization (BBO) - Dan Simon (2008).
Minimizes an objective function over a continuous D-dimensional search space.
"""

import numpy as np
from typing import Callable, Tuple, List


def bbo_optimize(
    obj_func: Callable[[np.ndarray], float],
    dim: int,
    bounds: Tuple[float, float],
    pop_size: int = 50,
    max_iter: int = 500,
    i_max: float = 1.0,
    e_max: float = 1.0,
    m_max: float = 0.01,
    n_elite: int = 2,
    seed: int = None,
) -> Tuple[np.ndarray, float, List[float]]:
    """Run Biogeography-Based Optimization (BBO).

    Args:
        obj_func: Objective function to minimize.
        dim: Number of decision variables (SIVs per habitat).
        bounds: (lower_bound, upper_bound) for all dimensions.
        pop_size: Number of habitats (islands) in the population.
        max_iter: Maximum number of generations.
        i_max: Maximum immigration rate (I).
        e_max: Maximum emigration rate (E).
        m_max: Maximum mutation probability.
        n_elite: Number of elite habitats preserved each generation.
        seed: Optional random seed for reproducibility.

    Returns:
        best_pos: Best habitat (SIV vector) found.
        best_cost: Objective value (inverse HSI) of best_pos.
        convergence: List of best cost at each iteration.
    """
    rng = np.random.default_rng(seed)
    lb, ub = bounds

    # Initialize habitats uniformly within bounds
    habitats = rng.uniform(lb, ub, size=(pop_size, dim))
    costs = np.array([obj_func(h) for h in habitats])

    # Sort habitats from best (lowest cost / highest HSI) to worst
    order = np.argsort(costs)
    habitats = habitats[order]
    costs = costs[order]

    # Precompute species counts k = n, n-1, ..., 1 (best habitat has highest species count)
    # Using linear immigration/emigration model:
    # For rank r in 0..pop_size-1 (0 is best): species count k = pop_size - r
    ranks = np.arange(pop_size)
    k_species = pop_size - ranks
    lambda_rates = i_max * (1.0 - k_species / pop_size)  # Low for good habitats
    mu_rates = e_max * (k_species / pop_size)            # High for good habitats

    # Species probability steady-state approximation (symmetric when I = E)
    # Used for mutation rate calculation
    prob_species = np.zeros(pop_size)
    for k in range(pop_size):
        # Binomial-like steady-state probability proportional to C(n, k)
        # Compute in log-space for numerical stability
        log_comb = (
            np.sum(np.log(np.arange(1, pop_size + 1)))
            - np.sum(np.log(np.arange(1, k + 1)))
            - np.sum(np.log(np.arange(1, pop_size - k + 1)))
        )
        prob_species[k] = np.exp(log_comb - pop_size * np.log(2.0))
    prob_max = np.max(prob_species)
    # Map species count to rank
    mut_rates = m_max * (1.0 - prob_species[k_species - 1] / (prob_max + 1e-12))

    best_pos = habitats[0].copy()
    best_cost = float(costs[0])
    convergence = []

    for _ in range(max_iter):
        elite_habitats = habitats[:n_elite].copy()
        elite_costs = costs[:n_elite].copy()

        new_habitats = habitats.copy()

        # Migration + Mutation for non-elite habitats
        mu_sum = np.sum(mu_rates)
        mu_probs = mu_rates / mu_sum if mu_sum > 0 else np.ones(pop_size) / pop_size

        for i in range(n_elite, pop_size):
            # Migration: probabilistically immigrate SIVs based on lambda_i
            for j in range(dim):
                if rng.random() < lambda_rates[i]:
                    # Roulette-wheel selection of emigrating habitat based on mu
                    emigrant_idx = rng.choice(pop_size, p=mu_probs)
                    new_habitats[i, j] = habitats[emigrant_idx, j]

            # Mutation: probabilistically mutate SIVs based on mut_rates[i]
            for j in range(dim):
                if rng.random() < mut_rates[i]:
                    new_habitats[i, j] = rng.uniform(lb, ub)

        # Clip to search bounds
        new_habitats = np.clip(new_habitats, lb, ub)

        # Evaluate new habitats
        new_costs = np.array([obj_func(h) for h in new_habitats])

        # Elitism: preserve best habitats from previous generation
        combined_habitats = np.vstack([elite_habitats, new_habitats[n_elite:]])
        combined_costs = np.concatenate([elite_costs, new_costs[n_elite:]])

        # Sort population by cost (ascending)
        order = np.argsort(combined_costs)
        habitats = combined_habitats[order]
        costs = combined_costs[order]

        if costs[0] < best_cost:
            best_cost = float(costs[0])
            best_pos = habitats[0].copy()

        convergence.append(best_cost)

    return best_pos, best_cost, convergence
