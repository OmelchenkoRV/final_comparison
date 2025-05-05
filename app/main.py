import asyncio
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.utils import process_excel_file

matplotlib.use("Agg")  # Use non-interactive backend

# Import configuration constants
from app.config.constants import EXPECTED_SERVICES_COUNT, PROVIDER_RANGE

# Import comparison functions
from app.services.comparison_extension import compare_algorithms_enhanced

# Create output directory
output_dir = os.path.join(os.getcwd(), "output")
os.makedirs(output_dir, exist_ok=True)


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
        nsga2_pop=100,
        nsga2_gen=100,
        mopso_particles=500,
        mopso_iter=10,
        plot_individual=True,
        use_different_seeds=use_different_seeds,
        log_progress=True,
    )

    # Save the results with proper path
    results_filename = f"comparison_results_{'different_seeds' if use_different_seeds else 'same_seed'}.csv"
    results_path = os.path.join(output_dir, results_filename)
    try:
        results_df.to_csv(results_path, index=False)
        print(f"Successfully saved results to {results_path}")
    except Exception as e:
        print(f"Error saving results: {e}")

    # Print summary statistics
    print("\nResults Summary:")
    summary = results_df.groupby(["num_providers", "algorithm"]).agg(
        {
            "max_it_profit": "mean",
            "max_provider_profit": "mean",
            "mse_to_brute_force": "mean",
            "pareto_front_size": "mean",
            "runtime_seconds": "mean",
        }
    )
    print(summary)

    # Analyze pareto fronts for similarity
    for num_providers in provider_range:
        try:
            # Load the detailed front points from the output directory
            pareto_path = os.path.join(output_dir, f"pareto_front_details_{num_providers}_providers.csv")
            if not os.path.exists(pareto_path):
                print(f"Warning: Pareto front details file not found: {pareto_path}")
                continue

            details_df = pd.read_csv(pareto_path)

            # Compare fronts
            if "MOPSO" in details_df["algorithm"].values and "NSGA-II" in details_df["algorithm"].values:
                mopso_points = details_df[details_df["algorithm"] == "MOPSO"][["it_profit", "provider_profit"]].values
                nsga2_points = details_df[details_df["algorithm"] == "NSGA-II"][["it_profit", "provider_profit"]].values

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
    # Check if test Excel file exists
    excel_path = "test_excel_simple.xlsx"
    if not os.path.exists(excel_path):
        print(f"ERROR: Test excel file not found: {excel_path}")
        print(f"Current directory: {os.getcwd()}")
        print(f"Directory contents: {os.listdir('.')}")
        return

    # 1) Read your Excel into a CalculationRequest
    print(f"Reading Excel file: {excel_path}")
    calc_req = await process_excel_file(excel_path)

    # Validate service count
    actual_services = len(calc_req.price)
    if actual_services != EXPECTED_SERVICES_COUNT:
        print(f"WARNING: Expected {EXPECTED_SERVICES_COUNT} services but found {actual_services}")
    else:
        print(f"Confirmed: Found {actual_services} services as expected")

    # Define test configurations using the global constant
    provider_range = PROVIDER_RANGE
    print(f"Using provider range from config: {provider_range}")

    # 2) Run with same seed first
    print("\n============== RUNNING COMPARISON WITH SAME SEED ==============\n")
    results_same_seed_df = await run_diagnostic_comparison(
        calc_req=calc_req, provider_range=provider_range, use_different_seeds=False
    )

    # 3) Run with different seeds
    print("\n============== RUNNING COMPARISON WITH DIFFERENT SEEDS ==============\n")
    results_diff_seeds_df = await run_diagnostic_comparison(
        calc_req=calc_req, provider_range=provider_range, use_different_seeds=True
    )

    # 4) Compare the results
    print("\n============== COMPARISON ANALYSIS ==============\n")

    # Compare same seed vs different seeds using paths from output directory
    same_seed_path = os.path.join(output_dir, "comparison_results_same_seed.csv")
    diff_seed_path = os.path.join(output_dir, "comparison_results_different_seeds.csv")

    if not os.path.exists(same_seed_path) or not os.path.exists(diff_seed_path):
        print(f"ERROR: Result files not found. Check if they were created properly.")
        return

    same_seed_df = pd.read_csv(same_seed_path)
    diff_seed_df = pd.read_csv(diff_seed_path)

    # Merge the dataframes
    same_seed_df["seed_config"] = "same_seed"
    diff_seed_df["seed_config"] = "diff_seed"
    combined_df = pd.concat([same_seed_df, diff_seed_df])

    # Create summary table
    pivot_table = combined_df.pivot_table(
        index=["num_providers", "algorithm"],
        columns=["seed_config"],
        values=["max_it_profit", "max_provider_profit", "mse_to_brute_force"],
    )

    print("Comparison between same seed and different seeds:")
    print(pivot_table)

    # Save the combined analysis
    pivot_path = os.path.join(output_dir, "seed_comparison_summary.csv")
    try:
        pivot_table.to_csv(pivot_path)
        print(f"Successfully saved seed comparison summary to {pivot_path}")
    except Exception as e:
        print(f"Error saving seed comparison summary: {e}")

    print("\nAnalysis complete! Check the following files for detailed results:")
    print(f"- {os.path.join(output_dir, 'comparison_results_same_seed.csv')}")
    print(f"- {os.path.join(output_dir, 'comparison_results_different_seeds.csv')}")
    print(f"- {os.path.join(output_dir, 'pareto_front_details_*.csv')}")
    print(f"- {os.path.join(output_dir, 'algorithm_comparison_*.png')}")
    print(f"- {os.path.join(output_dir, 'profit_scaling_*.png')}")
    print(f"- {os.path.join(output_dir, 'detailed_comparison_*.png')}")
    print(f"- {os.path.join(output_dir, 'seed_comparison_summary.csv')}")

    return combined_df


if __name__ == "__main__":
    asyncio.run(main())
