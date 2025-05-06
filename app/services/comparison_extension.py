"""
Module for comparing optimization algorithms (MOPSO, NSGA-II, and brute force).
Provides enhanced comparison functionality with detailed metrics and visualizations.
"""

# Standard library imports
import os
import time
from typing import Any, Dict, List, Optional, Tuple

# Third-party imports
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Local application imports
from app.config.constants import PROVIDER_RANGE
from app.services.bruteforce_avx512_wrapper import (
    find_best_solution_avx512 as find_best_solution,
)
from app.services.mopso import MOPSO
from app.services.pymoo_nsga2 import run_nsga2

# Import helper functions from pareto_utils
from app.utils.pareto_utils import (
    calculate_mse,
    create_detailed_comparison_plots,
    create_profit_scaling_plots,
)
from app.utils.pareto_utils import output_dir as results_output_dir
from app.utils.pareto_utils import save_pareto_front_details


def _run_brute_force(
    num_providers,
    prices,
    support_costs,
    daily_orders,
    n_days,
    *,
    all_fronts,
    results,
    log_progress=True,
):
    """
    Run brute force algorithm and update results.

    Args:
        num_providers: Number of providers to test
        prices: List of service prices
        support_costs: List of support costs
        daily_orders: Daily orders for each service
        n_days: Number of days
        all_fronts: Dictionary to store Pareto fronts
        results: Dictionary to store results
        log_progress: Whether to log progress

    Returns:
        Tuple of (updated all_fronts, updated results)
    """
    bf_start_time = time.time()
    bf_front = []

    if len(prices) * num_providers <= 29:  # Limit for brute force
        if log_progress:
            print("\n[Brute Force] Starting brute force search...")

        bf_front = find_best_solution(
            prices, support_costs, daily_orders, n_days, num_providers
        )
        if isinstance(bf_front, tuple):
            bf_front = [bf_front]

        all_fronts["Brute Force"] = bf_front
        bf_runtime = time.time() - bf_start_time

        # Record brute force results if we found solutions
        if bf_front:
            bf_max_it = max(p[0] for p in bf_front)
            bf_max_prov = max(p[1] for p in bf_front)

            results["num_providers"].append(num_providers)
            results["algorithm"].append("Brute Force")
            results["max_it_profit"].append(bf_max_it)
            results["max_provider_profit"].append(bf_max_prov)
            results["mse_to_brute_force"].append(0.0)  # MSE to itself is 0
            results["pareto_front_size"].append(len(bf_front))
            results["seed_used"].append(42)  # Default seed for BF
            results["runtime_seconds"].append(bf_runtime)

            if log_progress:
                print(f"[Brute Force] Found {len(bf_front)} Pareto optimal solutions")
                print(f"[Brute Force] Max IT profit: {bf_max_it:.4f}")
                print(f"[Brute Force] Max Provider profit: {bf_max_prov:.4f}")
                print(f"[Brute Force] Runtime: {bf_runtime:.2f} seconds")
        elif log_progress:
            print("No valid solutions found")
    elif log_progress:
        print(f"Problem too large for brute force with {num_providers} providers!")

    return all_fronts, results


def _run_mopso(
    num_providers,
    prices,
    support_costs,
    daily_orders,
    n_days,
    *,
    mopso_particles=500,
    mopso_iter=10,
    use_different_seeds=True,
    log_progress=True,
    all_fronts=None,
    results=None,
    bf_front=None,
):
    """
    Run MOPSO algorithm and update results.

    Args:
        num_providers: Number of providers to test
        prices: List of service prices
        support_costs: List of support costs
        daily_orders: Daily orders for each service
        n_days: Number of days
        mopso_particles: Number of particles for MOPSO
        mopso_iter: Number of iterations for MOPSO
        use_different_seeds: Whether to use different seeds
        log_progress: Whether to log progress
        all_fronts: Dictionary to store Pareto fronts
        results: Dictionary to store results
        bf_front: Brute force Pareto front for comparison

    Returns:
        Tuple of (updated all_fronts, updated results)
    """
    all_fronts = all_fronts or {}
    results = results or {}
    bf_front = bf_front or []

    mopso_seed = 42 if not use_different_seeds else 1337
    np.random.seed(mopso_seed)  # Set the seed

    if log_progress:
        print(f"\n[MOPSO] Starting optimization with seed {mopso_seed}...")

    mopso_start_time = time.time()

    mopso = MOPSO(
        price=prices,
        support_cost=support_costs,
        daily_orders=daily_orders,
        n_days=n_days,
        num_providers=num_providers,
        num_particles=mopso_particles,
        max_iter=mopso_iter,
    )

    if log_progress:
        # Store original optimize method to wrap it with logging
        original_optimize = mopso.optimize

        def logged_optimize(*args, **kwargs):
            print(
                f"[MOPSO] Starting optimization with {mopso.num_particles} particles for {mopso.max_iter} iterations"
            )
            # Call original method
            result = original_optimize(*args, **kwargs)
            # Additional logging at the end
            print(
                f"[MOPSO] Optimization complete - found {len(mopso.archive)} archive solutions"
            )
            return result

        # Replace the method with our logged version
        mopso.optimize = logged_optimize

    archive = mopso.optimize()
    mopso_runtime = time.time() - mopso_start_time
    mopso_front = [(p.current_objectives[0], p.current_objectives[1]) for p in archive]
    all_fronts["MOPSO"] = mopso_front

    # MOPSO results
    mopso_max_it = max(p[0] for p in mopso_front) if mopso_front else 0
    mopso_max_prov = max(p[1] for p in mopso_front) if mopso_front else 0
    mopso_mse = calculate_mse(mopso_front, bf_front) if bf_front else float("inf")

    results["num_providers"].append(num_providers)
    results["algorithm"].append("MOPSO")
    results["max_it_profit"].append(mopso_max_it)
    results["max_provider_profit"].append(mopso_max_prov)
    results["mse_to_brute_force"].append(mopso_mse)
    results["pareto_front_size"].append(len(mopso_front))
    results["seed_used"].append(mopso_seed)
    results["runtime_seconds"].append(mopso_runtime)

    if log_progress:
        print("[MOPSO] Results:")
        print(f"  - Max IT profit: {mopso_max_it:.4f}")
        print(f"  - Max Provider profit: {mopso_max_prov:.4f}")
        print(f"  - MSE to brute force: {mopso_mse:.4f}")
        print(f"  - Pareto front size: {len(mopso_front)}")
        print(f"  - Runtime: {mopso_runtime:.2f} seconds")

    return all_fronts, results


def _run_nsga2(
    num_providers,
    prices,
    support_costs,
    daily_orders,
    n_days,
    *,
    nsga2_pop=100,
    nsga2_gen=100,
    use_different_seeds=True,
    log_progress=True,
    all_fronts=None,
    results=None,
    bf_front=None,
):
    """
    Run NSGA-II algorithm and update results.

    Args:
        num_providers: Number of providers to test
        prices: List of service prices
        support_costs: List of support costs
        daily_orders: Daily orders for each service
        n_days: Number of days
        nsga2_pop: Population size for NSGA-II
        nsga2_gen: Number of generations for NSGA-II
        use_different_seeds: Whether to use different seeds
        log_progress: Whether to log progress
        all_fronts: Dictionary to store Pareto fronts
        results: Dictionary to store results
        bf_front: Brute force Pareto front for comparison

    Returns:
        Tuple of (updated all_fronts, updated results)
    """
    all_fronts = all_fronts or {}
    results = results or {}
    bf_front = bf_front or []

    nsga2_seed = 42 if not use_different_seeds else 8675309

    if log_progress:
        print(f"\n[NSGA-II] Starting optimization with seed {nsga2_seed}...")

    nsga2_start_time = time.time()

    res = run_nsga2(
        price=prices,
        support_cost=support_costs,
        daily_orders=daily_orders,
        n_days=n_days,
        num_providers=num_providers,
        pop_size=nsga2_pop,
        n_gen=nsga2_gen,
        seed=nsga2_seed,
        log_progress=log_progress,
    )
    nsga2_runtime = time.time() - nsga2_start_time

    # NSGA-II returns minimization objectives, so negate them
    nsga2_front = (
        [(-f[0], -f[1]) for f in res.F] if res is not None and hasattr(res, "F") else []
    )
    all_fronts["NSGA-II"] = nsga2_front

    # NSGA-II results
    nsga2_max_it = max(p[0] for p in nsga2_front) if nsga2_front else 0
    nsga2_max_prov = max(p[1] for p in nsga2_front) if nsga2_front else 0
    nsga2_mse = calculate_mse(nsga2_front, bf_front) if bf_front else float("inf")

    results["num_providers"].append(num_providers)
    results["algorithm"].append("NSGA-II")
    results["max_it_profit"].append(nsga2_max_it)
    results["max_provider_profit"].append(nsga2_max_prov)
    results["mse_to_brute_force"].append(nsga2_mse)
    results["pareto_front_size"].append(len(nsga2_front))
    results["seed_used"].append(nsga2_seed)
    results["runtime_seconds"].append(nsga2_runtime)

    if log_progress:
        print("[NSGA-II] Results:")
        print(f"  - Max IT profit: {nsga2_max_it:.4f}")
        print(f"  - Max Provider profit: {nsga2_max_prov:.4f}")
        print(f"  - MSE to brute force: {nsga2_mse:.4f}")
        print(f"  - Pareto front size: {len(nsga2_front)}")
        print(f"  - Runtime: {nsga2_runtime:.2f} seconds")

    return all_fronts, results


def _create_individual_plot(all_fronts, results, num_providers, output_path_dir):
    """
    Create and save individual comparison plot.

    Args:
        all_fronts: Dictionary of Pareto fronts
        results: Dictionary of results
        num_providers: Number of providers
        output_path_dir: Output directory for plots

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot fronts
    for algorithm, front in all_fronts.items():
        if front:
            xs, ys = zip(*front)
            marker = (
                "o" if algorithm == "MOPSO" else "s" if algorithm == "NSGA-II" else "X"
            )
            size = 100 if algorithm == "Brute Force" else 50
            color = (
                "C0"
                if algorithm == "MOPSO"
                else "C1"
                if algorithm == "NSGA-II"
                else "k"
            )

            # Find the right seed index
            seed_idx = -1
            for i, alg in enumerate(results["algorithm"]):
                if alg == algorithm and results["num_providers"][i] == num_providers:
                    seed_idx = i
                    break

            seed = results["seed_used"][seed_idx] if seed_idx >= 0 else "N/A"

            ax.scatter(
                xs,
                ys,
                label=f"{algorithm} (seed={seed})",
                c=color,
                marker=marker,
                s=size,
                alpha=0.7,
            )

    ax.set_xlabel("IT-company profit")
    ax.set_ylabel("Provider profit")
    ax.set_title(f"Pareto-fronts with {num_providers} providers")
    ax.legend()
    ax.grid(True)

    # Save figure with proper path and error handling
    output_path = os.path.join(
        output_path_dir, f"comparison_{num_providers}_providers.png"
    )
    try:
        fig.savefig(output_path)
        print(f"Successfully saved figure to {output_path}")
    except (IOError, ValueError, RuntimeError) as e:
        # Specific exceptions for file operations
        print(f"Error saving figure: {e}")

    plt.close(fig)  # Close figure to free memory


def _save_results_dataframe(df, use_different_seeds, output_path_dir):
    """
    Save DataFrame to CSV file.

    Args:
        df: DataFrame to save
        use_different_seeds: Whether different seeds were used
        output_path_dir: Output directory for CSV file

    Returns:
        None
    """
    results_filename = f"comparison_results_{'different_seeds' if use_different_seeds else 'same_seed'}.csv"
    results_path = os.path.join(output_path_dir, results_filename)
    try:
        df.to_csv(results_path, index=False)
        print(f"Successfully saved results to {results_path}")
    except (IOError, ValueError, pd.errors.EmptyDataError) as e:
        # Specific exceptions for file and pandas operations
        print(f"Error saving results: {e}")


def _create_summary_plots(df, use_different_seeds, output_path_dir):
    """
    Create and save summary plots.

    Args:
        df: DataFrame with results
        use_different_seeds: Whether different seeds were used
        output_path_dir: Output directory for plots

    Returns:
        Figure object
    """
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))

    # 1) Max IT profit by number of providers
    pivot_it = df.pivot(
        index="num_providers", columns="algorithm", values="max_it_profit"
    )
    pivot_it.plot(kind="bar", ax=axs[0, 0])
    axs[0, 0].set_title("Maximum IT Profit")
    axs[0, 0].set_xlabel("Number of Providers")
    axs[0, 0].set_ylabel("Profit")

    # 2) Max Provider profit by number of providers
    pivot_prov = df.pivot(
        index="num_providers", columns="algorithm", values="max_provider_profit"
    )
    pivot_prov.plot(kind="bar", ax=axs[0, 1])
    axs[0, 1].set_title("Maximum Provider Profit")
    axs[0, 1].set_xlabel("Number of Providers")
    axs[0, 1].set_ylabel("Profit")

    # 3) MSE to brute force
    mse_df = df[df["algorithm"] != "Brute Force"]
    pivot_mse = mse_df.pivot(
        index="num_providers", columns="algorithm", values="mse_to_brute_force"
    )
    pivot_mse.plot(kind="bar", ax=axs[1, 0])
    axs[1, 0].set_title("MSE to Brute Force")
    axs[1, 0].set_xlabel("Number of Providers")
    axs[1, 0].set_ylabel("Mean Square Error")
    axs[1, 0].set_yscale("log")  # Log scale for better visualization

    # 4) Pareto front size
    pivot_size = df.pivot(
        index="num_providers", columns="algorithm", values="pareto_front_size"
    )
    pivot_size.plot(kind="bar", ax=axs[1, 1])
    axs[1, 1].set_title("Pareto Front Size")
    axs[1, 1].set_xlabel("Number of Providers")
    axs[1, 1].set_ylabel("Number of Solutions")

    fig.tight_layout()

    # Add a title to the whole figure
    title = (
        "Algorithm Comparison with Different Seeds"
        if use_different_seeds
        else "Algorithm Comparison with Same Seed"
    )
    fig.suptitle(title, fontsize=16)
    fig.subplots_adjust(top=0.92)

    # Save summary figure with proper path and error handling
    summary_filename = f"algorithm_comparison_{'different_seeds' if use_different_seeds else 'same_seed'}.png"
    summary_path = os.path.join(output_path_dir, summary_filename)
    try:
        fig.savefig(summary_path)
        print(f"Successfully saved summary figure to {summary_path}")
    except (IOError, ValueError, RuntimeError) as e:
        # Specific exceptions for file operations
        print(f"Error saving summary figure: {e}")

    plt.close(fig)  # Close figure to free memory

    return fig


def compare_algorithms_enhanced(
    prices: List[float],
    support_costs: List[float],
    daily_orders: List[List[float]],
    n_days: int,
    *,  # Make remaining parameters keyword-only
    provider_range: Optional[List[int]] = None,
    nsga2_pop: int = 100,
    nsga2_gen: int = 100,
    mopso_particles: int = 500,
    mopso_iter: int = 10,
    plot_individual: bool = True,
    use_different_seeds: bool = True,
    log_progress: bool = True,
) -> Tuple[plt.Figure, pd.DataFrame]:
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
    print(f"Output directory: {results_output_dir}")
    print(f"Using provider range: {provider_range}")

    # Setup DataFrame to collect results
    results = {
        "num_providers": [],
        "algorithm": [],
        "max_it_profit": [],
        "max_provider_profit": [],
        "mse_to_brute_force": [],
        "pareto_front_size": [],
        "seed_used": [],
        "runtime_seconds": [],
    }

    # For each number of providers
    for num_providers in provider_range:
        print(f"\n{'=' * 50}")
        print(f"=== Comparing with {num_providers} providers ===")
        print(f"{'=' * 50}")

        # Store all fronts for this provider count
        all_fronts = {}

        # 1) Run brute force first (if feasible) so we have ground truth
        all_fronts, results = _run_brute_force(
            num_providers,
            prices,
            support_costs,
            daily_orders,
            n_days,
            all_fronts=all_fronts,
            results=results,
            log_progress=log_progress,
        )

        # 2) Run MOPSO with its own seed
        all_fronts, results = _run_mopso(
            num_providers,
            prices,
            support_costs,
            daily_orders,
            n_days,
            mopso_particles=mopso_particles,
            mopso_iter=mopso_iter,
            use_different_seeds=use_different_seeds,
            log_progress=log_progress,
            all_fronts=all_fronts,
            results=results,
            bf_front=all_fronts.get("Brute Force", []),
        )

        # 3) Run NSGA-II with a different seed
        all_fronts, results = _run_nsga2(
            num_providers,
            prices,
            support_costs,
            daily_orders,
            n_days,
            nsga2_pop=nsga2_pop,
            nsga2_gen=nsga2_gen,
            use_different_seeds=use_different_seeds,
            log_progress=log_progress,
            all_fronts=all_fronts,
            results=results,
            bf_front=all_fronts.get("Brute Force", []),
        )

        # Save detailed Pareto front details
        pareto_front_filename = f"pareto_front_details_{num_providers}_providers.csv"
        save_pareto_front_details(all_fronts, pareto_front_filename)

        # Plot individual comparison if requested
        if plot_individual:
            _create_individual_plot(
                all_fronts, results, num_providers, results_output_dir
            )

    # Create DataFrame from results
    df = pd.DataFrame(results)

    # Save complete results
    _save_results_dataframe(df, use_different_seeds, results_output_dir)

    # Plot summary results
    fig = _create_summary_plots(df, use_different_seeds, results_output_dir)

    # Create profit scaling plots
    profit_scaling_path = create_profit_scaling_plots(df, use_different_seeds)
    print(f"Created profit scaling plots: {profit_scaling_path}")

    # Create detailed comparison plots
    detailed_comparison_path = create_detailed_comparison_plots(df, use_different_seeds)
    print(f"Created detailed comparison plots: {detailed_comparison_path}")

    return fig, df
