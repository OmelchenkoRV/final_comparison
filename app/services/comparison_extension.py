import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple, Dict
import pandas as pd
from app.services.mopso import MOPSO
from app.services.bruteforce import find_best_solution
from app.services.pymoo_nsga2 import run_nsga2


def calculate_mse(front1: List[Tuple[float, float]], front2: List[Tuple[float, float]]) -> float:
    """
    Calculate Mean Square Error between two fronts.
    For each point in front1, find the closest point in front2 and calculate squared distance.
    """
    if not front1 or not front2:
        return float('inf')

    squared_errors = []

    for p1 in front1:
        # Find closest point in front2
        min_dist = float('inf')
        for p2 in front2:
            dist = (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2
            min_dist = min(min_dist, dist)
        squared_errors.append(min_dist)

    return np.mean(squared_errors)


def compare_algorithms_extended(
        prices: List[float],
        support_costs: List[float],
        daily_orders: List[List[float]],
        n_days: int,
        provider_range: Tuple[int] = [2, 3],
        nsga2_pop: int = 200,
        nsga2_gen: int = 300,
        mopso_particles: int = 500,
        mopso_iter: int = 20,
        plot_individual: bool = True,
        seed: int = 42
) -> Tuple[plt.Figure, Dict]:
    """
    Run MOPSO, NSGA-II and brute-force with different numbers of providers.
    Calculate MSE between each algorithm and brute force.
    Return plots and statistics.
    """
    # Setup DataFrame to collect results
    results = {
        'num_providers': [],
        'algorithm': [],
        'max_it_profit': [],
        'max_provider_profit': [],
        'mse_to_brute_force': [],
        'pareto_front_size': []
    }

    # For each number of providers
    for num_providers in provider_range:
        print(f"\n=== Comparing with {num_providers} providers ===")

        # Set the random seed
        np.random.seed(seed)

        # 1) Run MOPSO
        mopso = MOPSO(
            price=prices,
            support_cost=support_costs,
            daily_orders=daily_orders,
            n_days=n_days,
            num_providers=num_providers,
            num_particles=mopso_particles,
            max_iter=mopso_iter
        )
        archive = mopso.optimize()
        mopso_front = [(p.current_objectives[0], p.current_objectives[1]) for p in archive]

        # 2) Run NSGA-II with multiple providers allowed
        # This version doesn't enforce one provider per service
        res = run_nsga2(
            price=prices,
            support_cost=support_costs,
            daily_orders=daily_orders,
            n_days=n_days,
            num_providers=num_providers,
            pop_size=nsga2_pop,
            n_gen=nsga2_gen,
            seed=seed
        )
        # NSGA-II returns minimization objectives, so negate them
        nsga2_front = [(-f[0], -f[1]) for f in res.F]

        # 3) Run brute force (only for small problem instances)
        if len(prices) * num_providers <= 20:  # Limit for brute force
            bf_front = find_best_solution(
                prices, support_costs, daily_orders, n_days, num_providers
            )
            if isinstance(bf_front, tuple):
                bf_front = [bf_front]
        else:
            print(f"Problem too large for brute force with {num_providers} providers!")
            bf_front = []

        # Calculate MSE to brute force (if available)
        mopso_mse = calculate_mse(mopso_front, bf_front) if bf_front else float('inf')
        nsga2_mse = calculate_mse(nsga2_front, bf_front) if bf_front else float('inf')

        # Find maximum profits for each algorithm
        mopso_max_it = max([p[0] for p in mopso_front]) if mopso_front else 0
        mopso_max_prov = max([p[1] for p in mopso_front]) if mopso_front else 0

        nsga2_max_it = max([p[0] for p in nsga2_front]) if nsga2_front else 0
        nsga2_max_prov = max([p[1] for p in nsga2_front]) if nsga2_front else 0

        bf_max_it = max([p[0] for p in bf_front]) if bf_front else 0
        bf_max_prov = max([p[1] for p in bf_front]) if bf_front else 0

        # Record results
        results['num_providers'].append(num_providers)
        results['algorithm'].append('MOPSO')
        results['max_it_profit'].append(mopso_max_it)
        results['max_provider_profit'].append(mopso_max_prov)
        results['mse_to_brute_force'].append(mopso_mse)
        results['pareto_front_size'].append(len(mopso_front))

        results['num_providers'].append(num_providers)
        results['algorithm'].append('NSGA-II')
        results['max_it_profit'].append(nsga2_max_it)
        results['max_provider_profit'].append(nsga2_max_prov)
        results['mse_to_brute_force'].append(nsga2_mse)
        results['pareto_front_size'].append(len(nsga2_front))

        if bf_front:
            results['num_providers'].append(num_providers)
            results['algorithm'].append('Brute Force')
            results['max_it_profit'].append(bf_max_it)
            results['max_provider_profit'].append(bf_max_prov)
            results['mse_to_brute_force'].append(0.0)  # MSE to itself is 0
            results['pareto_front_size'].append(len(bf_front))

        # Plot individual comparison if requested
        if plot_individual:
            fig, ax = plt.subplots(figsize=(10, 6))

            if mopso_front:
                xs, ys = zip(*mopso_front)
                ax.scatter(xs, ys, label="MOPSO", c='C0', marker='o', alpha=0.7)

            if nsga2_front:
                xs, ys = zip(*nsga2_front)
                ax.scatter(xs, ys, label="NSGA-II", c='C1', marker='s', alpha=0.7)

            if bf_front:
                xs, ys = zip(*bf_front)
                ax.scatter(xs, ys, label="Brute Force", c='k', marker='X', s=100)

            ax.set_xlabel("IT-company profit")
            ax.set_ylabel("Provider profit")
            ax.set_title(f"Pareto-fronts with {num_providers} providers")
            ax.legend()
            ax.grid(True)
            plt.savefig(f"comparison_{num_providers}_providers.png")
            plt.close()

    # Create DataFrame from results
    df = pd.DataFrame(results)

    # Plot summary results
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))

    # 1) Max IT profit by number of providers
    pivot_it = df.pivot(index='num_providers', columns='algorithm', values='max_it_profit')
    pivot_it.plot(kind='bar', ax=axs[0, 0])
    axs[0, 0].set_title('Maximum IT Profit')
    axs[0, 0].set_xlabel('Number of Providers')
    axs[0, 0].set_ylabel('Profit')

    # 2) Max Provider profit by number of providers
    pivot_prov = df.pivot(index='num_providers', columns='algorithm', values='max_provider_profit')
    pivot_prov.plot(kind='bar', ax=axs[0, 1])
    axs[0, 1].set_title('Maximum Provider Profit')
    axs[0, 1].set_xlabel('Number of Providers')
    axs[0, 1].set_ylabel('Profit')

    # 3) MSE to brute force
    mse_df = df[df['algorithm'] != 'Brute Force']
    pivot_mse = mse_df.pivot(index='num_providers', columns='algorithm', values='mse_to_brute_force')
    pivot_mse.plot(kind='bar', ax=axs[1, 0])
    axs[1, 0].set_title('MSE to Brute Force')
    axs[1, 0].set_xlabel('Number of Providers')
    axs[1, 0].set_ylabel('Mean Square Error')
    axs[1, 0].set_yscale('log')  # Log scale for better visualization

    # 4) Pareto front size
    pivot_size = df.pivot(index='num_providers', columns='algorithm', values='pareto_front_size')
    pivot_size.plot(kind='bar', ax=axs[1, 1])
    axs[1, 1].set_title('Pareto Front Size')
    axs[1, 1].set_xlabel('Number of Providers')
    axs[1, 1].set_ylabel('Number of Solutions')

    fig.tight_layout()

    # Add a title to the whole figure
    fig.suptitle('Algorithm Comparison across Different Numbers of Providers', fontsize=16)
    fig.subplots_adjust(top=0.92)

    return fig, df


# Example usage (to be called from main.py)
def run_extended_comparison(calc_req, provider_range=[2, 3, 4, 5]):
    fig, results_df = compare_algorithms_extended(
        prices=calc_req.price,
        support_costs=calc_req.support_cost,
        daily_orders=calc_req.daily_orders,
        n_days=calc_req.n_days,
        provider_range=provider_range,
        nsga2_pop=200,
        nsga2_gen=300,
        mopso_particles=500,
        mopso_iter=20
    )

    # Save results
    fig.savefig("algorithm_comparison_summary.png")
    results_df.to_csv("comparison_results.csv", index=False)

    # Display the results
    plt.show()

    return results_df