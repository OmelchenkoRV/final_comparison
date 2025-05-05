"""
Module for comparing optimization algorithms (MOPSO, NSGA-II, and brute force).
Provides enhanced comparison functionality with detailed metrics and visualizations.
"""

# Standard library imports
import os
import time
from typing import Dict, List, Tuple, Any

# Third-party imports
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Local application imports
from app.config.constants import PROVIDER_RANGE
from app.services.mopso import MOPSO
from app.services.bruteforce_avx512_wrapper import find_best_solution_avx512 as find_best_solution
from app.services.pymoo_nsga2 import run_nsga2
from app.utils.pareto_utils import (
    calculate_mse,
    save_pareto_front_details,
    create_profit_scaling_plots,
    create_detailed_comparison_plots,
    output_dir
)


def compare_algorithms_enhanced(
        prices: List[float],
        support_costs: List[float],
        daily_orders: List[List[float]],
        n_days: int,
        provider_range: List[int] = None,
        nsga2_pop: int = 100,
        nsga2_gen: int = 100,
        mopso_particles: int = 500,
        mopso_iter: int = 10,
        plot_individual: bool = True,
        use_different_seeds: bool = True,
        log_progress: bool = True
) -> Tuple[plt.Figure, Dict]:
    """
    Enhanced algorithm comparison with detailed metrics and visualizations.

    Features:
    1. Uses different random seeds for each algorithm
    2. Saves detailed Pareto front points
    3. Logs progress of optimization
    4. Ensures independent evolution

    Args:
        prices: List of service prices
        support_costs: List of support costs
        daily_orders: Daily orders for each service
        n_days: Number of days
        provider_range: Range of providers to test
        nsga2_pop: Population size for NSGA-II
        nsga2_gen: Number of generations for NSGA-II
        mopso_particles: Number of particles for MOPSO
        mopso_iter: Number of iterations for MOPSO
        plot_individual: Whether to create individual plots
        use_different_seeds: Whether to use different seeds for each algorithm
        log_progress: Whether to log progress

    Returns:
        Tuple of (summary figure, results dataframe)
    """
    # If provider_range not specified, use the configuration default
    if provider_range is None:
        provider_range = PROVIDER_RANGE

    print(f"Current working directory: {os.getcwd()}")
    print(f"Output directory: {output_dir}")
    print(f"Using provider range: {provider_range}")

    # Setup DataFrame to collect results
    results = {
        'num_providers': [],
        'algorithm': [],
        'max_it_profit': [],
        'max_provider_profit': [],
        'mse_to_brute_force': [],
        'pareto_front_size': [],
        'seed_used': [],
        'runtime_seconds': []
    }

    # For each number of providers
    for num_providers in provider_range:
        print(f"\n{'=' * 50}")
        print(f"=== Comparing with {num_providers} providers ===")
        print(f"{'=' * 50}")

        # Store all fronts for this provider count
        all_fronts = {}

        # Process brute force
        all_fronts, results = _run_brute_force(
            num_providers, prices, support_costs, daily_orders,
            n_days, all_fronts, results, log_progress
        )

        # Process MOPSO
        all_fronts, results = _run_mopso(
            num_providers, prices, support_costs, daily_orders,
            n_days, mopso_particles, mopso_iter,
            use_different_seeds, log_progress, all_fronts,
            results, all_fronts.get('Brute Force', [])
        )

        # Process NSGA-II
        all_fronts, results = _run_nsga2(
            num_providers, prices, support_costs, daily_orders,
            n_days, nsga2_pop, nsga2_gen,
            use_different_seeds, log_progress, all_fronts,
            results, all_fronts.get('Brute Force', [])
        )

        # Save detailed Pareto front details
        pareto_front_filename = f"pareto_front_details_{num_providers}_providers.csv"
        save_pareto_front_details(all_fronts, pareto_front_filename)

        # Plot individual comparison if requested
        if plot_individual:
            _create_individual_plot(
                all_fronts, results, num_providers, output_dir
            )

    # Create DataFrame from results
    df = pd.DataFrame(results)

    # Save results file
    _save_results_dataframe(df, use_different_seeds, output_dir)

    # Create summary plots
    fig = _create_summary_plots(df, use_different_seeds, output_dir)

    return fig, df


def _run_brute_force(num_providers, prices, support_costs, daily_orders,
                     n_days, all_fronts, results, log_progress):
    """Run brute force algorithm and update results."""
    bf_start_time = time.time()
    bf_front = []

    if len(prices) * num_providers <= 29:  # Limit for brute force
        if log_progress:
            print(f"\n[Brute Force] Starting brute force search...")

        bf_front = find_best_solution(
            prices, support_costs, daily_orders, n_days, num_providers
        )
        if isinstance(bf_front, tuple):
            bf_front = [bf_front]

        all_fronts['Brute Force'] = bf_front
        bf_runtime = time.time() - bf_start_time

        # Record brute force results if we found solutions
        if bf_front:
            bf_max_it = max([p[0] for p in bf_front])
            bf_max_prov = max([p[1] for p in bf_front])

            results['num_providers'].append(num_providers)
            results['algorithm'].append('Brute Force')
            results['max_it_profit'].append(bf_max_it)
            results['max_provider_profit'].append(bf_max_prov)
            results['mse_to_brute_force'].append(0.0)  # MSE to itself is 0
            results['pareto_front_size'].append(len(bf_front))
            results['seed_used'].append(42)  # Default seed for BF
            results['runtime_seconds'].append(bf_runtime)

            if log_progress:
                print(f"[Brute Force] Found {len(bf_front)} Pareto optimal solutions")
                print(f"[Brute Force] Max IT profit: {bf_max_it:.4f}")
                print(f"[Brute Force] Max Provider profit: {bf_max_prov:.4f}")
                print(f"[Brute Force] Runtime: {bf_runtime:.2f} seconds")
        elif log_progress:
            print(f"[Brute Force] No valid solutions found")
    elif log_progress:
        print(f"Problem too large for brute force with {num_providers} providers!")

    return all_fronts, results