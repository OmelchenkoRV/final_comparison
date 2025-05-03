# app/services/bruteforce.py

import numpy as np
from typing import List, Tuple
from app.services.mopso import MOPSO


def find_best_solution(
    price: List[float],
    support_cost: List[float],
    daily_orders: List[List[float]],
    n_days: int,
    num_providers: int
) -> List[Tuple[float, float]]:
    """
    Brute-force Pareto front using the exact same objective computations as MOPSO.
    Returns a list of (IT_company_profit, provider_profit) nondominated solutions.

    Warning: exponential in k*m, use only for small instances.
    """
    # Problem dimensions
    k = len(price)
    m = num_providers

    # Instantiate a MOPSO object to reuse its objective calculator
    # We set num_particles and max_iter to zero to skip PSO itself
    mopso = MOPSO(
        price=price,
        support_cost=support_cost,
        daily_orders=daily_orders,
        n_days=n_days,
        num_providers=num_providers,
        num_particles=0,
        max_iter=0,
        bounds=(0.0, 1.0)
    )

    # Collect all objective pairs
    all_objs: List[Tuple[float, float]] = []
    total = 1 << (k * m)
    for mask in range(total):
        # Decode mask into binary allocation matrix
        position = np.zeros((k, m), dtype=float)
        for idx in range(k * m):
            if (mask >> idx) & 1:
                i = idx // m
                j = idx % m
                position[i, j] = 1.0
        # Evaluate objectives
        it_profit, prov_profit = mopso.evaluate_objectives(position)
        all_objs.append((it_profit, prov_profit))

    # Pareto filter: keep nondominated points
    pareto: List[Tuple[float, float]] = []
    for p in all_objs:
        dominated = False
        for q in all_objs:
            if (q[0] >= p[0] and q[1] >= p[1]) and (q[0] > p[0] or q[1] > p[1]):
                dominated = True
                break
        if not dominated:
            pareto.append(p)

    return pareto
