# app/services/performance_analysis.py
import os
import time
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

# Import configuration constants
from app.config.constants import COGNITIVE_COEFF_MAX, COGNITIVE_COEFF_MIN, PROVIDER_RANGE, VELOCITY_CLIP
from app.services.bruteforce_optimized import find_best_solution
from app.services.clustering_optimizer import run_clustering_optimizer
from app.services.mopso import MOPSO
from app.services.pymoo_nsga2 import run_nsga2

# Import helper functions from pareto_utils
from app.utils.pareto_utils import (
    calculate_convergence_metrics,
    calculate_convergence_rate,
    calculate_igd,
    create_performance_visualizations,
    output_dir,
)


def run_performance_comparison(
    prices: List[float],
    support_costs: List[float],
    daily_orders: List[List[float]],
    n_days: int,
    num_providers: int = 5,
    iteration_ranges: List[int] = None,
    particle_sizes: List[int] = None,
    num_runs: int = 10,
):
    """Compare algorithm performance with different parameters"""

    # Use default values if not provided
    if iteration_ranges is None:
        iteration_ranges = [5, 10, 20, 50, 100, 200]
    if particle_sizes is None:
        particle_sizes = [10, 50, 100, 200, 500]

    print(f"Starting performance comparison for {num_providers} providers")
    print(f"Configuration from app.config.constants:")
    print(f"- Using provider range: {PROVIDER_RANGE}")
    print(f"- Velocity clipping: {VELOCITY_CLIP}")
    print(f"- Cognitive coefficients: [{COGNITIVE_COEFF_MIN}, {COGNITIVE_COEFF_MAX}]")

    # Get ground truth (if feasible)
    try:
        true_pareto_front = find_best_solution(prices, support_costs, daily_orders, n_days, num_providers)
        print(f"Found ground truth with {len(true_pareto_front)} points")
    except:
        print("Unable to compute ground truth, using algorithm comparison only")
        true_pareto_front = None

    results = {
        "algorithm": [],
        "iteration_count": [],
        "particle_size": [],
        "run_number": [],
        "final_hypervolume": [],
        "final_igd": [],
        "final_pareto_size": [],
        "runtime": [],
        "convergence_rate": [],
    }

    # Calculate total number of experiments (3 algorithms now)
    total_experiments = len(iteration_ranges) * len(particle_sizes) * num_runs * 3

    # Create a progress bar for the overall progress
    with tqdm(total=total_experiments, desc="Algorithm Performance Tests", ncols=100) as pbar:
        # Test MOPSO with different configurations
        for iterations in iteration_ranges:
            for particles in particle_sizes:
                pbar.set_description(f"MOPSO: {iterations}it, {particles}p")

                for run in range(num_runs):
                    # Set different seed for each run
                    np.random.seed(42 + run)

                    start_time = time.time()

                    mopso = MOPSO(
                        price=prices,
                        support_cost=support_costs,
                        daily_orders=daily_orders,
                        n_days=n_days,
                        num_providers=num_providers,
                        num_particles=particles,
                        max_iter=iterations,
                    )

                    # Run optimization and collect history
                    archive = mopso.optimize()
                    runtime = time.time() - start_time

                    # Calculate final metrics
                    if archive:
                        final_objectives = np.array(
                            [[p.current_objectives[0], p.current_objectives[1]] for p in archive]
                        )
                        final_hypervolume = np.prod(np.max(final_objectives, axis=0))
                        final_igd = calculate_igd(final_objectives, true_pareto_front) if true_pareto_front else None
                        final_pareto_size = len(archive)
                    else:
                        final_hypervolume = 0
                        final_igd = float("inf")
                        final_pareto_size = 0

                    # Calculate convergence rate from MOPSO history
                    if hasattr(mopso, "best_objectives_history"):
                        # Extract hypervolume history
                        hypervolume_history = []
                        for objectives in mopso.best_objectives_history:
                            # Simplified hypervolume calculation
                            hv = max(1, objectives[0]) * max(1, objectives[1])
                            hypervolume_history.append(hv)

                        convergence_rate = calculate_convergence_rate(hypervolume_history)
                    else:
                        convergence_rate = 0.0

                    # Add to results
                    results["algorithm"].append("MOPSO")
                    results["iteration_count"].append(iterations)
                    results["particle_size"].append(particles)
                    results["run_number"].append(run)
                    results["final_hypervolume"].append(final_hypervolume)
                    results["final_igd"].append(final_igd)
                    results["final_pareto_size"].append(final_pareto_size)
                    results["runtime"].append(runtime)
                    results["convergence_rate"].append(convergence_rate)

                    # Update the progress bar
                    pbar.update(1)
                    pbar.set_postfix_str(f"Runtime: {runtime:.2f}s, Conv Rate: {convergence_rate:.3f}")

        # Test NSGA-II with different configurations
        population_sizes = particle_sizes  # Use same values for population
        generation_ranges = iteration_ranges

        for generations in generation_ranges:
            for population in population_sizes:
                pbar.set_description(f"NSGA-II: {generations}gen, {population}pop")

                for run in range(num_runs):
                    np.random.seed(42 + run)

                    start_time = time.time()

                    res = run_nsga2(
                        price=prices,
                        support_cost=support_costs,
                        daily_orders=daily_orders,
                        n_days=n_days,
                        num_providers=num_providers,
                        pop_size=population,
                        n_gen=generations,
                        seed=42 + run,
                        log_progress=False,
                    )
                    runtime = time.time() - start_time

                    # Extract final metrics from NSGA-II result
                    if res is not None and hasattr(res, "F"):
                        nsga2_front = [(-f[0], -f[1]) for f in res.F]
                        final_hypervolume = np.prod(np.max(res.F, axis=0))
                        final_igd = calculate_igd(nsga2_front, true_pareto_front) if true_pareto_front else None
                        final_pareto_size = len(nsga2_front)
                    else:
                        final_hypervolume = 0
                        final_igd = float("inf")
                        final_pareto_size = 0

                    # Calculate convergence rate for NSGA-II
                    if res is not None and hasattr(res, "history"):
                        hypervolume_history = []
                        for gen_data in res.history:
                            if hasattr(gen_data, "obj"):
                                # Calculate hypervolume for each generation
                                obj = gen_data.obj
                                if obj is not None and len(obj) > 0:
                                    max_obj = np.max(obj, axis=0)
                                    hv = abs(max_obj[0] * max_obj[1])  # Absolute value since we're minimizing
                                    hypervolume_history.append(hv)

                        if hypervolume_history:
                            convergence_rate = calculate_convergence_rate(hypervolume_history)
                        else:
                            convergence_rate = 0.0
                    else:
                        convergence_rate = 0.0

                    # Add to results
                    results["algorithm"].append("NSGA-II")
                    results["iteration_count"].append(generations)
                    results["particle_size"].append(population)
                    results["run_number"].append(run)
                    results["final_hypervolume"].append(final_hypervolume)
                    results["final_igd"].append(final_igd)
                    results["final_pareto_size"].append(final_pareto_size)
                    results["runtime"].append(runtime)
                    results["convergence_rate"].append(convergence_rate)

                    # Update the progress bar
                    pbar.update(1)
                    pbar.set_postfix_str(f"Runtime: {runtime:.2f}s, Conv Rate: {convergence_rate:.3f}")

        # Test Clustering Optimizer with different configurations
        # Clustering doesn't have iterations/population like other algorithms
        # We'll test with different eps values to vary performance
        eps_values = [0.5, 0.7, 0.8, 0.9, 1.0]

        for eps_val in eps_values:
            for min_samples in [1, 2, 3]:  # Different min_samples values
                pbar.set_description(f"Clustering: eps={eps_val}, min={min_samples}")

                for run in range(num_runs):
                    np.random.seed(42 + run)

                    start_time = time.time()

                    # Run clustering optimizer
                    cluster_front = run_clustering_optimizer(
                        price=prices,
                        support_cost=support_costs,
                        daily_orders=daily_orders,
                        n_days=n_days,
                        num_providers=num_providers,
                        eps=eps_val,
                        min_samples=min_samples,
                        log_progress=False,
                    )
                    runtime = time.time() - start_time

                    # Calculate final metrics
                    if cluster_front:
                        final_objectives = np.array(cluster_front)
                        final_hypervolume = np.prod(np.max(final_objectives, axis=0))
                        final_igd = calculate_igd(cluster_front, true_pareto_front) if true_pareto_front else None
                        final_pareto_size = len(cluster_front)
                    else:
                        final_hypervolume = 0
                        final_igd = float("inf")
                        final_pareto_size = 0

                    # Clustering doesn't have iterative history, so convergence_rate is 0
                    convergence_rate = 0.0

                    # Add to results
                    results["algorithm"].append("Clustering")
                    # Use eps_val as "iteration_count" for clustering
                    results["iteration_count"].append(int(eps_val * 100))  # Convert to int for consistency
                    # Use min_samples as "particle_size" for clustering
                    results["particle_size"].append(min_samples)
                    results["run_number"].append(run)
                    results["final_hypervolume"].append(final_hypervolume)
                    results["final_igd"].append(final_igd)
                    results["final_pareto_size"].append(final_pareto_size)
                    results["runtime"].append(runtime)
                    results["convergence_rate"].append(convergence_rate)

                    # Update the progress bar
                    pbar.update(1)
                    pbar.set_postfix_str(f"Runtime: {runtime:.2f}s, Pareto size: {final_pareto_size}")

    # Create DataFrame and analyze results
    df = pd.DataFrame(results)

    return df


# This function has been moved to app/utils/pareto_utils.py
