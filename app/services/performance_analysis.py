# app/services/performance_analysis.py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
from typing import List, Dict, Any
import time
from app.services.mopso import MOPSO
from app.services.pymoo_nsga2 import run_nsga2
from app.services.bruteforce_optimized import find_best_solution
from tqdm import tqdm

# Import configuration constants
from app.config.constants import PROVIDER_RANGE, VELOCITY_CLIP, COGNITIVE_COEFF_MIN, COGNITIVE_COEFF_MAX

output_dir = os.path.join(os.getcwd(), "output")
os.makedirs(output_dir, exist_ok=True)


def calculate_convergence_metrics(archive_history, true_pareto_front):
    """Calculate convergence metrics over iterations"""
    convergence_metrics = []
    for archive in archive_history:
        # Calculate hypervolume, IGD, and other metrics
        if archive:
            objectives = np.array([[p.current_objectives[0], p.current_objectives[1]] for p in archive])
            # Hypervolume (simplified)
            hypervolume = np.prod(np.max(objectives, axis=0))
            # Average distance to true Pareto front
            igd = calculate_igd(objectives, true_pareto_front)
            convergence_metrics.append({
                'hypervolume': hypervolume,
                'igd': igd,
                'pareto_front_size': len(archive)
            })
        else:
            convergence_metrics.append({'hypervolume': 0, 'igd': float('inf'), 'pareto_front_size': 0})
    return convergence_metrics


def calculate_igd(front1, front2):
    """Calculate Inverted Generational Distance"""
    if len(front1) == 0 or len(front2) == 0:
        return float('inf')

    distances = []
    for p1 in front1:
        min_dist = float('inf')
        for p2 in front2:
            dist = np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
            min_dist = min(min_dist, dist)
        distances.append(min_dist)

    return np.mean(distances)


def run_performance_comparison(
        prices: List[float],
        support_costs: List[float],
        daily_orders: List[List[float]],
        n_days: int,
        num_providers: int = 5,
        iteration_ranges: List[int] = None,
        particle_sizes: List[int] = None,
        num_runs: int = 10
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
        'algorithm': [],
        'iteration_count': [],
        'particle_size': [],
        'run_number': [],
        'final_hypervolume': [],
        'final_igd': [],
        'final_pareto_size': [],
        'runtime': [],
        'convergence_rate': []
    }

    # Calculate total number of experiments
    total_experiments = len(iteration_ranges) * len(particle_sizes) * num_runs * 2  # 2 algorithms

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
                        max_iter=iterations
                    )

                    # Run optimization
                    archive = mopso.optimize()
                    runtime = time.time() - start_time  # Calculate runtime here

                    # Calculate final metrics
                    if archive:
                        final_objectives = np.array(
                            [[p.current_objectives[0], p.current_objectives[1]] for p in archive])
                        final_hypervolume = np.prod(np.max(final_objectives, axis=0))
                        final_igd = calculate_igd(final_objectives, true_pareto_front) if true_pareto_front else None
                        final_pareto_size = len(archive)
                    else:
                        final_hypervolume = 0
                        final_igd = float('inf')
                        final_pareto_size = 0

                    # Add to results
                    results['algorithm'].append('MOPSO')
                    results['iteration_count'].append(iterations)
                    results['particle_size'].append(particles)
                    results['run_number'].append(run)
                    results['final_hypervolume'].append(final_hypervolume)
                    results['final_igd'].append(final_igd)
                    results['final_pareto_size'].append(final_pareto_size)
                    results['runtime'].append(runtime)
                    results['convergence_rate'].append(None)  # TODO: calculate convergence rate

                    # Update the progress bar
                    pbar.update(1)
                    pbar.set_postfix_str(f"Runtime: {runtime:.2f}s")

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
                        log_progress=False
                    )
                    runtime = time.time() - start_time  # Calculate runtime here

                    # Extract final metrics from NSGA-II result
                    if res is not None and hasattr(res, 'F'):
                        nsga2_front = [(-f[0], -f[1]) for f in res.F]
                        final_hypervolume = np.prod(np.max(res.F, axis=0))
                        final_igd = calculate_igd(nsga2_front, true_pareto_front) if true_pareto_front else None
                        final_pareto_size = len(nsga2_front)
                    else:
                        final_hypervolume = 0
                        final_igd = float('inf')
                        final_pareto_size = 0

                    # Add to results
                    results['algorithm'].append('NSGA-II')
                    results['iteration_count'].append(generations)
                    results['particle_size'].append(population)
                    results['run_number'].append(run)
                    results['final_hypervolume'].append(final_hypervolume)
                    results['final_igd'].append(final_igd)
                    results['final_pareto_size'].append(final_pareto_size)
                    results['runtime'].append(runtime)
                    results['convergence_rate'].append(None)  # TODO: calculate convergence rate

                    # Update the progress bar
                    pbar.update(1)
                    pbar.set_postfix_str(f"Runtime: {runtime:.2f}s")

    # Create DataFrame and analyze results
    df = pd.DataFrame(results)

    return df


def create_performance_visualizations(df: pd.DataFrame, num_providers: int):
    """Create comprehensive performance visualizations"""

    # 1. Success rate vs iterations
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Success rate (defined as finding solutions within 5% of ground truth)
    if 'final_igd' in df.columns and not df['final_igd'].isna().all():
        # Calculate success rate for each configuration
        success_threshold = 0.05  # 5% threshold
        df['is_successful'] = df['final_igd'] < success_threshold

        success_rate_by_config = df.groupby(['algorithm', 'iteration_count'])['is_successful'].mean().reset_index()

        for algo in df['algorithm'].unique():
            algo_data = success_rate_by_config[success_rate_by_config['algorithm'] == algo]
            axes[0, 0].plot(algo_data['iteration_count'], algo_data['is_successful'], marker='o', label=algo)

        axes[0, 0].set_xlabel('Number of Iterations/Generations')
        axes[0, 0].set_ylabel('Success Rate')
        axes[0, 0].set_title('Success Rate vs Iterations')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

    # 2. Runtime vs iterations
    runtime_by_config = df.groupby(['algorithm', 'iteration_count'])['runtime'].mean().reset_index()

    for algo in df['algorithm'].unique():
        algo_data = runtime_by_config[runtime_by_config['algorithm'] == algo]
        axes[0, 1].plot(algo_data['iteration_count'], algo_data['runtime'], marker='o', label=algo)

    axes[0, 1].set_xlabel('Number of Iterations/Generations')
    axes[0, 1].set_ylabel('Average Runtime (seconds)')
    axes[0, 1].set_title('Runtime vs Iterations')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # 3. Hypervolume vs particle size/population
    if 'final_hypervolume' in df.columns:
        hv_by_size = df.groupby(['algorithm', 'particle_size'])['final_hypervolume'].mean().reset_index()

        for algo in df['algorithm'].unique():
            algo_data = hv_by_size[hv_by_size['algorithm'] == algo]
            axes[1, 0].plot(algo_data['particle_size'], algo_data['final_hypervolume'], marker='o', label=algo)

        axes[1, 0].set_xlabel('Particle Size/Population')
        axes[1, 0].set_ylabel('Average Hypervolume')
        axes[1, 0].set_title('Hypervolume vs Particle Size')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

    # 4. Efficiency (success rate / runtime)
    if 'is_successful' in df.columns:
        efficiency_data = []
        for algo in df['algorithm'].unique():
            for iter_count in df['iteration_count'].unique():
                subset = df[(df['algorithm'] == algo) & (df['iteration_count'] == iter_count)]
                if len(subset) > 0:
                    success_rate = subset['is_successful'].mean()
                    avg_runtime = subset['runtime'].mean()
                    efficiency = success_rate / avg_runtime if avg_runtime > 0 else 0
                    efficiency_data.append({
                        'algorithm': algo,
                        'iteration_count': iter_count,
                        'efficiency': efficiency
                    })

        efficiency_df = pd.DataFrame(efficiency_data)
        for algo in efficiency_df['algorithm'].unique():
            algo_data = efficiency_df[efficiency_df['algorithm'] == algo]
            axes[1, 1].plot(algo_data['iteration_count'], algo_data['efficiency'], marker='o', label=algo)

        axes[1, 1].set_xlabel('Number of Iterations/Generations')
        axes[1, 1].set_ylabel('Efficiency (Success Rate / Runtime)')
        axes[1, 1].set_title('Algorithm Efficiency')
        axes[1, 1].legend()
        axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'performance_analysis_{num_providers}_providers.png'))
    plt.close()

    # Create detailed heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # MOPSO performance heatmap
    mopso_data = df[df['algorithm'] == 'MOPSO'].pivot_table(
        index='particle_size',
        columns='iteration_count',
        values='final_igd' if 'final_igd' in df.columns else 'final_pareto_size',
        aggfunc='mean'
    )

    im1 = axes[0].imshow(mopso_data, cmap='viridis', aspect='auto')
    axes[0].set_title('MOPSO Performance (Lower IGD is better)')
    axes[0].set_xlabel('Iterations')
    axes[0].set_ylabel('Particle Size')
    axes[0].set_xticks(range(len(mopso_data.columns)))
    axes[0].set_xticklabels(mopso_data.columns)
    axes[0].set_yticks(range(len(mopso_data.index)))
    axes[0].set_yticklabels(mopso_data.index)
    fig.colorbar(im1, ax=axes[0])

    # NSGA-II performance heatmap
    nsga2_data = df[df['algorithm'] == 'NSGA-II'].pivot_table(
        index='particle_size',
        columns='iteration_count',
        values='final_igd' if 'final_igd' in df.columns else 'final_pareto_size',
        aggfunc='mean'
    )

    im2 = axes[1].imshow(nsga2_data, cmap='viridis', aspect='auto')
    axes[1].set_title('NSGA-II Performance (Lower IGD is better)')
    axes[1].set_xlabel('Generations')
    axes[1].set_ylabel('Population Size')
    axes[1].set_xticks(range(len(nsga2_data.columns)))
    axes[1].set_xticklabels(nsga2_data.columns)
    axes[1].set_yticks(range(len(nsga2_data.index)))
    axes[1].set_yticklabels(nsga2_data.index)
    fig.colorbar(im2, ax=axes[1])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'performance_heatmaps_{num_providers}_providers.png'))
    plt.close()

    return df