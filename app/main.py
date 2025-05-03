from app.utils import process_excel_file
import asyncio
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
# Add this near the top of app/main.py
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

# Import comparison functions
from app.services.comparison_extension import compare_algorithms_enhanced


async def run_diagnostic_comparison(calc_req, provider_range, use_different_seeds=False):
    """Run the enhanced comparison with diagnostics"""
    print(f"Starting comparison with {'different' if use_different_seeds else 'same'} seeds")
    print(f"Testing provider range: {provider_range}")

    # Run the enhanced comparison
    fig, results_df = compare_algorithms_enhanced(
        prices=calc_req.price,
        support_costs=calc_req.support_cost,
        daily_orders=calc_req.daily_orders,
        n_days=calc_req.n_days,
        provider_range=provider_range,
        nsga2_pop=200,
        nsga2_gen=300,
        mopso_particles=500,
        mopso_iter=20,
        plot_individual=True,
        use_different_seeds=use_different_seeds,
        log_progress=True
    )

    # Save the results
    results_df.to_csv(f"comparison_results_{'different_seeds' if use_different_seeds else 'same_seed'}.csv",
                      index=False)

    # Print summary statistics
    print("\nResults Summary:")
    summary = results_df.groupby(['num_providers', 'algorithm']).agg({
        'max_it_profit': 'mean',
        'max_provider_profit': 'mean',
        'mse_to_brute_force': 'mean',
        'pareto_front_size': 'mean',
        'runtime_seconds': 'mean'
    })
    print(summary)

    # Analyze pareto fronts for similarity
    for num_providers in provider_range:
        try:
            # Load the detailed front points
            details_df = pd.read_csv(f"pareto_front_details_{num_providers}_providers.csv")

            # Compare fronts
            if 'MOPSO' in details_df['algorithm'].values and 'NSGA-II' in details_df['algorithm'].values:
                mopso_points = details_df[details_df['algorithm'] == 'MOPSO'][['it_profit', 'provider_profit']].values
                nsga2_points = details_df[details_df['algorithm'] == 'NSGA-II'][['it_profit', 'provider_profit']].values

                # Check for identical points
                identical_count = 0
                for mopso_point in mopso_points:
                    for nsga2_point in nsga2_points:
                        if np.array_equal(mopso_point, nsga2_point):
                            identical_count += 1
                            break

                # Calculate similarity percentage
                if len(mopso_points) > 0:
                    similarity_pct = identical_count / len(mopso_points) * 100
                    print(f"\nFront similarity for {num_providers} providers:")
                    print(f"Identical points: {identical_count}/{len(mopso_points)} ({similarity_pct:.2f}%)")

                    if similarity_pct > 90:
                        print("WARNING: Fronts are suspiciously similar - check for implementation issues!")
        except Exception as e:
            print(f"Error analyzing fronts for {num_providers} providers: {e}")

    return results_df


async def main():
    # 1) Read your Excel into a CalculationRequest
    calc_req = await process_excel_file("test_excel_simple.xlsx")

    # Define test configurations
    provider_range = [2, 3, 4]  # Range of providers to test

    # 2) Run with same seed first
    print("\n============== RUNNING COMPARISON WITH SAME SEED ==============\n")
    results_same_seed_df = await run_diagnostic_comparison(
        calc_req=calc_req,
        provider_range=provider_range,
        use_different_seeds=False
    )

    # 3) Run with different seeds
    print("\n============== RUNNING COMPARISON WITH DIFFERENT SEEDS ==============\n")
    results_diff_seeds_df = await run_diagnostic_comparison(
        calc_req=calc_req,
        provider_range=provider_range,
        use_different_seeds=True
    )

    # 4) Compare the results
    print("\n============== COMPARISON ANALYSIS ==============\n")

    # Compare same seed vs different seeds
    same_seed_df = pd.read_csv("comparison_results_same_seed.csv")
    diff_seed_df = pd.read_csv("comparison_results_different_seeds.csv")

    # Merge the dataframes
    same_seed_df['seed_config'] = 'same_seed'
    diff_seed_df['seed_config'] = 'diff_seed'
    combined_df = pd.concat([same_seed_df, diff_seed_df])

    # Create summary table
    pivot_table = combined_df.pivot_table(
        index=['num_providers', 'algorithm'],
        columns=['seed_config'],
        values=['max_it_profit', 'max_provider_profit', 'mse_to_brute_force']
    )

    print("Comparison between same seed and different seeds:")
    print(pivot_table)

    # Save the combined analysis
    pivot_table.to_csv("seed_comparison_summary.csv")

    print("\nAnalysis complete! Check the following files for detailed results:")
    print("- comparison_results_same_seed.csv")
    print("- comparison_results_different_seeds.csv")
    print("- pareto_front_details_*.csv")
    print("- algorithm_comparison_*.png")
    print("- seed_comparison_summary.csv")

    return combined_df