# app/services/compare.py

import matplotlib.pyplot as plt
from typing import List, Tuple, Union

from app.services.mopso import MOPSO
from app.services.pymoo_nsga2 import run_nsga2
from app.services.bruteforce import find_best_solution  # your brute‑force routine


def compare_algorithms(
    prices: List[float],
    support_costs: List[float],
    daily_orders: List[List[float]],
    n_days: int,
    num_providers: int = 5,
    nsga2_pop: int = 100,
    nsga2_gen: int = 200,
) -> plt.Figure:
    """
    Run MOPSO, NSGA‑II (via pymoo) and brute‑force on exactly the same data,
    then plot their Pareto fronts for direct comparison.
    """

    # 1) MOPSO
    mopso = MOPSO(
        price=prices,
        support_cost=support_costs,
        daily_orders=daily_orders,
        n_days=n_days,
        num_providers=num_providers,
        num_particles=500,
        max_iter=20
    )
    archive = mopso.optimize()
    mopso_front: List[Tuple[float, float]] = [
        (p.current_objectives[0], p.current_objectives[1]) for p in archive
    ]

    # 2) NSGA‑II via pymoo
    res = run_nsga2(
        price=prices,
        support_cost=support_costs,
        daily_orders=daily_orders,
        n_days=n_days,
        num_providers=num_providers,
        pop_size=nsga2_pop,
        n_gen=nsga2_gen
    )
    # pymoo returns minimization objectives, so negate them back
    nsga2_front: List[Tuple[float, float]] = [
        (-f[0], -f[1]) for f in res.F
    ]

    # 3) Brute‑force “ground truth”
    pareto_ground_truth = find_best_solution(
        prices, support_costs, daily_orders, n_days, num_providers
    )
    print("🔍 [compare] raw bf:", pareto_ground_truth)
    if isinstance(pareto_ground_truth, tuple):
        bf_front = [pareto_ground_truth]
    else:
        bf_front = pareto_ground_truth
    print("🔍 [compare] normalized bf_front:", bf_front)

    # 4) Plot
    fig, ax = plt.subplots(figsize=(8, 6))

    def safe_scatter(
            front: List[Tuple[float, float]],
            label: str,
            **scatter_kwargs
    ):
        """Plot only valid (float, float) pairs, warn and drop invalid ones."""
        if not front:
            print(f"⚠️ Warning: Pareto front for '{label}' is empty, skipping.")
            return

        # filter
        valid = []
        dropped = 0
        for pair in front:
            if (
                    isinstance(pair, (list, tuple))
                    and len(pair) == 2
                    and isinstance(pair[0], (int, float))
                    and isinstance(pair[1], (int, float))
            ):
                valid.append(pair)
            else:
                dropped += 1

        if dropped:
            print(f"⚠️ Warning: dropped {dropped} invalid point(s) from '{label}' front.")

        if not valid:
            print(f"⚠️ Warning: no valid Pareto points remain for '{label}', skipping.")
            return

        xs, ys = zip(*valid)
        ax.scatter(xs, ys, label=label, **scatter_kwargs)

    safe_scatter(mopso_front, label="MOPSO", c='C0', marker='o', alpha=0.7)
    safe_scatter(nsga2_front, label="NSGA‑II", c='C1', marker='s', alpha=0.7)
    safe_scatter(bf_front, label="Brute‑Force", c='k', marker='X', s=100)

    ax.set_xlabel("IT‑company profit")
    ax.set_ylabel("Provider profit")
    ax.set_title("Pareto‐fronts: MOPSO vs NSGA‑II vs Brute‑Force")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()

    return fig