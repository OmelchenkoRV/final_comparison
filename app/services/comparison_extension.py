# app/services/comparison_extension.py
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple, Dict, Any
import pandas as pd
import time
import os  # Add this import
from app.services.mopso import MOPSO
from app.services.bruteforce_avx512_wrapper import find_best_solution_avx512 as find_best_solution
from app.services.pymoo_nsga2 import run_nsga2

# Import provider range from config
from app.config.constants import PROVIDER_RANGE, DEFAULT_PROVIDER_RANGE

# Create output directory
output_dir = os.path.join(os.getcwd(), "output")
os.makedirs(output_dir, exist_ok=True)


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


def save_pareto_front_details(fronts: Dict[str, List[Tuple[float, float]]], filename: str):
    """Save detailed information about all Pareto front points to a CSV file."""
    all_rows = []

    for algorithm, front in fronts.items():
        for i, point in enumerate(front):
            all_rows.append({
                'algorithm': algorithm,
                'point_index': i,
                'it_profit': point[0],
                'provider_profit': point[1]
            })

    df = pd.DataFrame(all_rows)
    output_path = os.path.join(output_dir, filename)
    try:
        df.to_csv(output_path, index=False)
        print(f"Saved Pareto front details to {output_path}")
    except Exception as e:
        print(f"Error saving Pareto front details: {e}")


def create_profit_scaling_plots(df: pd.DataFrame, use_different_seeds: bool = False):
    """Create plots showing how profits scale with number of providers"""

    # Determine algorithms in the data
    algorithms = df['algorithm'].unique()

    # Create a figure with 2x2 subplots
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))

    # Color palette for algorithms
    colors = {'MOPSO': 'blue', 'NSGA-II': 'red', 'Brute Force': 'green', 'Clustering': 'purple'}
    markers = {'MOPSO': 'o', 'NSGA-II': 's', 'Brute Force': 'D', 'Clustering': '^'}

    # 1. Provider Profit vs Number of Providers
    for algo in algorithms:
        algo_data = df[df['algorithm'] == algo].groupby('num_providers')['max_provider_profit'].mean()
        axs[0, 0].plot(algo_data.index, algo_data.values,
                       color=colors.get(algo, 'black'), marker=markers.get(algo, 'o'),
                       linestyle='-', linewidth=2, markersize=8, label=algo)

    axs[0, 0].set_xlabel('Number of Providers', fontsize=12)
    axs[0, 0].set_ylabel('Provider Profit', fontsize=12)
    axs[0, 0].set_title('Maximum Provider Profit vs Number of Providers', fontsize=14)
    axs[0, 0].legend()
    axs[0, 0].grid(True, alpha=0.3)

    # 2. IT Company Profit vs Number of Providers
    for algo in algorithms:
        algo_data = df[df['algorithm'] == algo].groupby('num_providers')['max_it_profit'].mean()
        axs[0, 1].plot(algo_data.index, algo_data.values,
                       color=colors.get(algo, 'black'), marker=markers.get(algo, 'o'),
                       linestyle='-', linewidth=2, markersize=8, label=algo)

    axs[0, 1].set_xlabel('Number of Providers', fontsize=12)
    axs[0, 1].set_ylabel('IT Company Profit', fontsize=12)
    axs[0, 1].set_title('Maximum IT Company Profit vs Number of Providers', fontsize=14)
    axs[0, 1].legend()
    axs[0, 1].grid(True, alpha=0.3)

    # 3. Total Profit vs Number of Providers
    for algo in algorithms:
        algo_data = df[df['algorithm'] == algo].groupby('num_providers').agg({
            'max_it_profit': 'mean',
            'max_provider_profit': 'mean'
        })
        total_profit = algo_data['max_it_profit'] + algo_data['max_provider_profit']
        axs[1, 0].plot(algo_data.index, total_profit,
                       color=colors.get(algo, 'black'), marker=markers.get(algo, 'o'),
                       linestyle='-', linewidth=2, markersize=8, label=algo)

    axs[1, 0].set_xlabel('Number of Providers', fontsize=12)
    axs[1, 0].set_ylabel('Total Profit (IT + Provider)', fontsize=12)
    axs[1, 0].set_title('Total Profit vs Number of Providers', fontsize=14)
    axs[1, 0].legend()
    axs[1, 0].grid(True, alpha=0.3)

    # 4. Profit Efficiency (Total Profit / Runtime) vs Number of Providers
    for algo in algorithms:
        algo_data = df[df['algorithm'] == algo].groupby('num_providers').agg({
            'max_it_profit': 'mean',
            'max_provider_profit': 'mean',
            'runtime_seconds': 'mean'
        })
        total_profit = algo_data['max_it_profit'] + algo_data['max_provider_profit']
        efficiency = total_profit / algo_data['runtime_seconds']
        axs[1, 1].plot(algo_data.index, efficiency,
                       color=colors.get(algo, 'black'), marker=markers.get(algo, 'o'),
                       linestyle='-', linewidth=2, markersize=8, label=algo)

    axs[1, 1].set_xlabel('Number of Providers', fontsize=12)
    axs[1, 1].set_ylabel('Profit Efficiency (Total Profit / Runtime)', fontsize=12)
    axs[1, 1].set_title('Computational Efficiency vs Number of Providers', fontsize=14)
    axs[1, 1].legend()
    axs[1, 1].grid(True, alpha=0.3)

    # Adjust layout
    plt.tight_layout()

    # Add overall title
    suptitle = 'Algorithm Performance Scaling with Different Seeds' if use_different_seeds else 'Algorithm Performance Scaling with Same Seed'
    fig.suptitle(suptitle, fontsize=16, y=1.02)

    # Save the plot
    filename = f"profit_scaling_{'different_seeds' if use_different_seeds else 'same_seed'}.png"
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    return save_path


def create_detailed_comparison_plots(df: pd.DataFrame, use_different_seeds: bool = False):
    """Create detailed comparison plots with error bars and statistical analysis"""

    # Create profit ratio plots
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))

    algorithms = df['algorithm'].unique()
    colors = {'MOPSO': 'blue', 'NSGA-II': 'red', 'Brute Force': 'green', 'Clustering': 'purple'}

    # 1. Profit Ratio (Provider/IT) vs Number of Providers
    for algo in algorithms:
        algo_data = df[df['algorithm'] == algo]
        ratio_data = algo_data.groupby('num_providers').apply(
            lambda x: (x['max_provider_profit'] / x['max_it_profit']).mean()
        )
        ratio_std = algo_data.groupby('num_providers').apply(
            lambda x: (x['max_provider_profit'] / x['max_it_profit']).std()
        )

        axs[0, 0].errorbar(ratio_data.index, ratio_data.values, yerr=ratio_std,
                           color=colors.get(algo, 'black'), marker='o', markersize=8,
                           linestyle='-', linewidth=2, label=algo, capsize=5)

    axs[0, 0].set_xlabel('Number of Providers', fontsize=12)
    axs[0, 0].set_ylabel('Provider Profit / IT Company Profit', fontsize=12)
    axs[0, 0].set_title('Profit Distribution Ratio', fontsize=14)
    axs[0, 0].legend()
    axs[0, 0].grid(True, alpha=0.3)

    # 2. Relative Performance to Brute Force (if available)
    if 'Brute Force' in algorithms:
        bf_total_profit = df[df['algorithm'] == 'Brute Force'].groupby('num_providers').apply(
            lambda x: (x['max_it_profit'] + x['max_provider_profit']).mean()
        )

        for algo in algorithms:
            if algo != 'Brute Force':
                algo_total_profit = df[df['algorithm'] == algo].groupby('num_providers').apply(
                    lambda x: (x['max_it_profit'] + x['max_provider_profit']).mean()
                )
                relative_performance = algo_total_profit / bf_total_profit * 100
                axs[0, 1].plot(relative_performance.index, relative_performance.values,
                               color=colors.get(algo, 'black'), marker='o', markersize=8,
                               linestyle='-', linewidth=2, label=algo)

        axs[0, 1].axhline(y=100, color='green', linestyle='--', label='Brute Force Baseline')
        axs[0, 1].set_xlabel('Number of Providers', fontsize=12)
        axs[0, 1].set_ylabel('Relative Total Profit (% of Brute Force)', fontsize=12)
        axs[0, 1].set_title('Algorithm Performance vs Brute Force', fontsize=14)
        axs[0, 1].legend()
        axs[0, 1].grid(True, alpha=0.3)

    # 3. Pareto Front Size vs Number of Providers
    for algo in algorithms:
        pareto_data = df[df['algorithm'] == algo].groupby('num_providers')['pareto_front_size'].mean()
        pareto_std = df[df['algorithm'] == algo].groupby('num_providers')['pareto_front_size'].std()

        axs[1, 0].errorbar(pareto_data.index, pareto_data.values, yerr=pareto_std,
                           color=colors.get(algo, 'black'), marker='o', markersize=8,
                           linestyle='-', linewidth=2, label=algo, capsize=5)

    axs[1, 0].set_xlabel('Number of Providers', fontsize=12)
    axs[1, 0].set_ylabel('Average Pareto Front Size', fontsize=12)
    axs[1, 0].set_title('Pareto Front Size vs Number of Providers', fontsize=14)
    axs[1, 0].legend()
    axs[1, 0].grid(True, alpha=0.3)

    # 4. Computational Time Scaling
    for algo in algorithms:
        runtime_data = df[df['algorithm'] == algo].groupby('num_providers')['runtime_seconds'].mean()
        runtime_std = df[df['algorithm'] == algo].groupby('num_providers')['runtime_seconds'].std()

        axs[1, 1].errorbar(runtime_data.index, runtime_data.values, yerr=runtime_std,
                           color=colors.get(algo, 'black'), marker='o', markersize=8,
                           linestyle='-', linewidth=2, label=algo, capsize=5)

    axs[1, 1].set_xlabel('Number of Providers', fontsize=12)
    axs[1, 1].set_ylabel('Runtime (seconds)', fontsize=12)
    axs[1, 1].set_title('Computational Time Scaling', fontsize=14)
    axs[1, 1].set_yscale('log')
    axs[1, 1].legend()
    axs[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save the detailed comparison plots
    filename = f"detailed_comparison_{'different_seeds' if use_different_seeds else 'same_seed'}.png"
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    return save_path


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
    # If provider_range not specified, use the configuration default
    if provider_range is None:
        provider_range = PROVIDER_RANGE

    """
    Enhanced version that:
    1. Uses different random seeds for each algorithm
    2. Saves detailed Pareto front points
    3. Logs progress of optimization
    4. Ensures independent evolution
    """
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

        # 1) Run brute force first (if feasible) so we have ground truth
        bf_start_time = time.time()
        if len(prices) * num_providers <= 29:  # Limit for brute force
            print(f"\n[Brute Force] Starting brute force search...")
            bf_front = find_best_solution(
                prices, support_costs, daily_orders, n_days, num_providers
            )
            if isinstance(bf_front, tuple):
                bf_front = [bf_front]
            all_fronts['Brute Force'] = bf_front
            bf_runtime = time.time() - bf_start_time

            # Record brute force results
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

                print(f"[Brute Force] Found {len(bf_front)} Pareto optimal solutions")
                print(f"[Brute Force] Max IT profit: {bf_max_it:.4f}")
                print(f"[Brute Force] Max Provider profit: {bf_max_prov:.4f}")
                print(f"[Brute Force] Runtime: {bf_runtime:.2f} seconds")
            else:
                print(f"[Brute Force] No valid solutions found")
        else:
            print(f"Problem too large for brute force with {num_providers} providers!")
            bf_front = []

        # 2) Run MOPSO with its own seed
        mopso_seed = 42 if not use_different_seeds else 1337
        np.random.seed(mopso_seed)  # Set the seed

        print(f"\n[MOPSO] Starting optimization with seed {mopso_seed}...")
        mopso_start_time = time.time()

        mopso = MOPSO(
            price=prices,
            support_cost=support_costs,
            daily_orders=daily_orders,
            n_days=n_days,
            num_providers=num_providers,
            num_particles=mopso_particles,
            max_iter=mopso_iter
        )

        if log_progress:
            # Store original optimize method to wrap it with logging
            original_optimize = mopso.optimize

            def logged_optimize(*args, **kwargs):
                print(
                    f"[MOPSO] Starting optimization with {mopso.num_particles} particles for {mopso.max_iter} iterations")

                # Call original method
                result = original_optimize(*args, **kwargs)

                # Additional logging at the end
                print(f"[MOPSO] Optimization complete - found {len(mopso.archive)} archive solutions")
                return result

            # Replace the method with our logged version
            mopso.optimize = logged_optimize

        archive = mopso.optimize()
        mopso_runtime = time.time() - mopso_start_time
        mopso_front = [(p.current_objectives[0], p.current_objectives[1]) for p in archive]
        all_fronts['MOPSO'] = mopso_front

        # MOPSO results
        mopso_max_it = max([p[0] for p in mopso_front]) if mopso_front else 0
        mopso_max_prov = max([p[1] for p in mopso_front]) if mopso_front else 0
        mopso_mse = calculate_mse(mopso_front, bf_front) if bf_front else float('inf')

        results['num_providers'].append(num_providers)
        results['algorithm'].append('MOPSO')
        results['max_it_profit'].append(mopso_max_it)
        results['max_provider_profit'].append(mopso_max_prov)
        results['mse_to_brute_force'].append(mopso_mse)
        results['pareto_front_size'].append(len(mopso_front))
        results['seed_used'].append(mopso_seed)
        results['runtime_seconds'].append(mopso_runtime)

        print(f"[MOPSO] Results:")
        print(f"  - Max IT profit: {mopso_max_it:.4f}")
        print(f"  - Max Provider profit: {mopso_max_prov:.4f}")
        print(f"  - MSE to brute force: {mopso_mse:.4f}")
        print(f"  - Pareto front size: {len(mopso_front)}")
        print(f"  - Runtime: {mopso_runtime:.2f} seconds")

        # 3) Run NSGA-II with a different seed
        nsga2_seed = 42 if not use_different_seeds else 8675309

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
            log_progress=log_progress
        )
        nsga2_runtime = time.time() - nsga2_start_time

        # NSGA-II returns minimization objectives, so negate them
        nsga2_front = [(-f[0], -f[1]) for f in res.F] if res is not None and hasattr(res, 'F') else []
        all_fronts['NSGA-II'] = nsga2_front

        # NSGA-II results
        nsga2_max_it = max([p[0] for p in nsga2_front]) if nsga2_front else 0
        nsga2_max_prov = max([p[1] for p in nsga2_front]) if nsga2_front else 0
        nsga2_mse = calculate_mse(nsga2_front, bf_front) if bf_front else float('inf')

        results['num_providers'].append(num_providers)
        results['algorithm'].append('NSGA-II')
        results['max_it_profit'].append(nsga2_max_it)
        results['max_provider_profit'].append(nsga2_max_prov)
        results['mse_to_brute_force'].append(nsga2_mse)
        results['pareto_front_size'].append(len(nsga2_front))
        results['seed_used'].append(nsga2_seed)
        results['runtime_seconds'].append(nsga2_runtime)

        print(f"[NSGA-II] Results:")
        print(f"  - Max IT profit: {nsga2_max_it:.4f}")
        print(f"  - Max Provider profit: {nsga2_max_prov:.4f}")
        print(f"  - MSE to brute force: {nsga2_mse:.4f}")
        print(f"  - Pareto front size: {len(nsga2_front)}")
        print(f"  - Runtime: {nsga2_runtime:.2f} seconds")

        # Save detailed Pareto front details
        pareto_front_filename = f"pareto_front_details_{num_providers}_providers.csv"
        save_pareto_front_details(all_fronts, pareto_front_filename)

        # Plot individual comparison if requested
        if plot_individual:
            fig, ax = plt.subplots(figsize=(10, 6))

            # Plot fronts
            for algorithm, front in all_fronts.items():
                if front:
                    xs, ys = zip(*front)
                    marker = 'o' if algorithm == 'MOPSO' else 's' if algorithm == 'NSGA-II' else 'X'
                    size = 100 if algorithm == 'Brute Force' else 50
                    color = 'C0' if algorithm == 'MOPSO' else 'C1' if algorithm == 'NSGA-II' else 'k'
                    ax.scatter(xs, ys,
                               label=f"{algorithm} (seed={results['seed_used'][-2 if algorithm == 'MOPSO' else -1 if algorithm == 'NSGA-II' else -3]})",
                               c=color, marker=marker, s=size, alpha=0.7)

            ax.set_xlabel("IT-company profit")
            ax.set_ylabel("Provider profit")
            ax.set_title(f"Pareto-fronts with {num_providers} providers")
            ax.legend()
            ax.grid(True)

            # Save figure with proper path and error handling
            output_path = os.path.join(output_dir, f"comparison_{num_providers}_providers.png")
            try:
                fig.savefig(output_path)
                print(f"Successfully saved figure to {output_path}")
            except Exception as e:
                print(f"Error saving figure: {e}")

            plt.close(fig)  # Close figure to free memory

    # Create DataFrame from results
    df = pd.DataFrame(results)

    # Save complete results with proper path and error handling
    results_filename = f"comparison_results_{'different_seeds' if use_different_seeds else 'same_seed'}.csv"
    results_path = os.path.join(output_dir, results_filename)
    try:
        df.to_csv(results_path, index=False)
        print(f"Successfully saved results to {results_path}")
    except Exception as e:
        print(f"Error saving results: {e}")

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
    title = 'Algorithm Comparison with Different Seeds' if use_different_seeds else 'Algorithm Comparison with Same Seed'
    fig.suptitle(title, fontsize=16)
    fig.subplots_adjust(top=0.92)

    # Save summary figure with proper path and error handling
    summary_filename = f"algorithm_comparison_{'different_seeds' if use_different_seeds else 'same_seed'}.png"
    summary_path = os.path.join(output_dir, summary_filename)
    try:
        fig.savefig(summary_path)
        print(f"Successfully saved summary figure to {summary_path}")
    except Exception as e:
        print(f"Error saving summary figure: {e}")

    plt.close(fig)  # Close figure to free memory

    # Create profit scaling plots
    profit_scaling_path = create_profit_scaling_plots(df, use_different_seeds)
    print(f"Created profit scaling plots: {profit_scaling_path}")

    # Create detailed comparison plots
    detailed_comparison_path = create_detailed_comparison_plots(df, use_different_seeds)
    print(f"Created detailed comparison plots: {detailed_comparison_path}")

    return fig, df