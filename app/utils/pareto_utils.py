# app/utils/pareto_utils.py
import os
import time
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Create output directory
output_dir = os.path.join(os.getcwd(), "output")
os.makedirs(output_dir, exist_ok=True)


def calculate_mse(front1: List[Tuple[float, float]], front2: List[Tuple[float, float]]) -> float:
    """
    Calculate Mean Square Error between two fronts.
    For each point in front1, find the closest point in front2 and calculate squared distance.
    """
    if not front1 or not front2:
        return float("inf")

    squared_errors = []

    for p1 in front1:
        # Find closest point in front2
        min_dist = float("inf")
        for p2 in front2:
            dist = (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2
            min_dist = min(min_dist, dist)
        squared_errors.append(min_dist)

    return np.mean(squared_errors)


def calculate_igd(front1, front2):
    """Calculate Inverted Generational Distance"""
    if len(front1) == 0 or len(front2) == 0:
        return float("inf")

    distances = []
    for p1 in front1:
        min_dist = float("inf")
        for p2 in front2:
            dist = np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
            min_dist = min(min_dist, dist)
        distances.append(min_dist)

    return np.mean(distances)


def calculate_convergence_rate(hypervolume_history):
    """
    Calculate convergence rate based on hypervolume improvement
    Uses the rate of change in hypervolume as a proxy for convergence speed
    """
    if len(hypervolume_history) < 2:
        return 0.0

    # Calculate the rate of improvement over iterations
    improvements = []
    for i in range(1, len(hypervolume_history)):
        if hypervolume_history[i - 1] != 0:
            improvement = (hypervolume_history[i] - hypervolume_history[i - 1]) / hypervolume_history[i - 1]
            improvements.append(max(0, improvement))  # Only positive improvements count

    if not improvements:
        return 0.0

    # Average improvement rate
    avg_improvement = np.mean(improvements)

    # Weight by how late in the run the improvements occurred
    weighted_sum = 0
    total_weight = 0
    for i, improvement in enumerate(improvements):
        weight = i + 1  # Later improvements get higher weight
        weighted_sum += improvement * weight
        total_weight += weight

    if total_weight == 0:
        return avg_improvement

    weighted_avg = weighted_sum / total_weight

    # Normalize to a rate (0-1 scale)
    convergence_rate = min(1.0, weighted_avg * 10)  # Scale to make it interpretable

    return convergence_rate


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
            convergence_metrics.append({"hypervolume": hypervolume, "igd": igd, "pareto_front_size": len(archive)})
        else:
            convergence_metrics.append({"hypervolume": 0, "igd": float("inf"), "pareto_front_size": 0})
    return convergence_metrics


def save_pareto_front_details(fronts: Dict[str, List[Tuple[float, float]]], filename: str):
    """Save detailed information about all Pareto front points to a CSV file."""
    all_rows = []

    for algorithm, front in fronts.items():
        for i, point in enumerate(front):
            all_rows.append(
                {"algorithm": algorithm, "point_index": i, "it_profit": point[0], "provider_profit": point[1]}
            )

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
    algorithms = df["algorithm"].unique()

    # Create a figure with 2x2 subplots
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))

    # Color palette for algorithms
    colors = {"MOPSO": "blue", "NSGA-II": "red", "Brute Force": "green", "Clustering": "purple"}
    markers = {"MOPSO": "o", "NSGA-II": "s", "Brute Force": "D", "Clustering": "^"}

    # 1. Provider Profit vs Number of Providers
    for algo in algorithms:
        algo_data = df[df["algorithm"] == algo].groupby("num_providers")["max_provider_profit"].mean()
        axs[0, 0].plot(
            algo_data.index,
            algo_data.values,
            color=colors.get(algo, "black"),
            marker=markers.get(algo, "o"),
            linestyle="-",
            linewidth=2,
            markersize=8,
            label=algo,
        )

    axs[0, 0].set_xlabel("Number of Providers", fontsize=12)
    axs[0, 0].set_ylabel("Provider Profit", fontsize=12)
    axs[0, 0].set_title("Maximum Provider Profit vs Number of Providers", fontsize=14)
    axs[0, 0].legend()
    axs[0, 0].grid(True, alpha=0.3)

    # 2. IT Company Profit vs Number of Providers
    for algo in algorithms:
        algo_data = df[df["algorithm"] == algo].groupby("num_providers")["max_it_profit"].mean()
        axs[0, 1].plot(
            algo_data.index,
            algo_data.values,
            color=colors.get(algo, "black"),
            marker=markers.get(algo, "o"),
            linestyle="-",
            linewidth=2,
            markersize=8,
            label=algo,
        )

    axs[0, 1].set_xlabel("Number of Providers", fontsize=12)
    axs[0, 1].set_ylabel("IT Company Profit", fontsize=12)
    axs[0, 1].set_title("Maximum IT Company Profit vs Number of Providers", fontsize=14)
    axs[0, 1].legend()
    axs[0, 1].grid(True, alpha=0.3)

    # 3. Total Profit vs Number of Providers
    for algo in algorithms:
        algo_data = (
            df[df["algorithm"] == algo]
            .groupby("num_providers")
            .agg({"max_it_profit": "mean", "max_provider_profit": "mean"})
        )
        total_profit = algo_data["max_it_profit"] + algo_data["max_provider_profit"]
        axs[1, 0].plot(
            algo_data.index,
            total_profit,
            color=colors.get(algo, "black"),
            marker=markers.get(algo, "o"),
            linestyle="-",
            linewidth=2,
            markersize=8,
            label=algo,
        )

    axs[1, 0].set_xlabel("Number of Providers", fontsize=12)
    axs[1, 0].set_ylabel("Total Profit (IT + Provider)", fontsize=12)
    axs[1, 0].set_title("Total Profit vs Number of Providers", fontsize=14)
    axs[1, 0].legend()
    axs[1, 0].grid(True, alpha=0.3)

    # 4. Profit Efficiency (Total Profit / Runtime) vs Number of Providers
    for algo in algorithms:
        algo_data = (
            df[df["algorithm"] == algo]
            .groupby("num_providers")
            .agg({"max_it_profit": "mean", "max_provider_profit": "mean", "runtime_seconds": "mean"})
        )
        total_profit = algo_data["max_it_profit"] + algo_data["max_provider_profit"]
        efficiency = total_profit / algo_data["runtime_seconds"]
        axs[1, 1].plot(
            algo_data.index,
            efficiency,
            color=colors.get(algo, "black"),
            marker=markers.get(algo, "o"),
            linestyle="-",
            linewidth=2,
            markersize=8,
            label=algo,
        )

    axs[1, 1].set_xlabel("Number of Providers", fontsize=12)
    axs[1, 1].set_ylabel("Profit Efficiency (Total Profit / Runtime)", fontsize=12)
    axs[1, 1].set_title("Computational Efficiency vs Number of Providers", fontsize=14)
    axs[1, 1].legend()
    axs[1, 1].grid(True, alpha=0.3)

    # Adjust layout
    plt.tight_layout()

    # Add overall title
    suptitle = (
        "Algorithm Performance Scaling with Different Seeds"
        if use_different_seeds
        else "Algorithm Performance Scaling with Same Seed"
    )
    fig.suptitle(suptitle, fontsize=16, y=1.02)

    # Save the plot
    filename = f"profit_scaling_{'different_seeds' if use_different_seeds else 'same_seed'}.png"
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    return save_path


def create_detailed_comparison_plots(df: pd.DataFrame, use_different_seeds: bool = False):
    """Create detailed comparison plots with error bars and statistical analysis"""

    # Create profit ratio plots
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))

    algorithms = df["algorithm"].unique()
    colors = {"MOPSO": "blue", "NSGA-II": "red", "Brute Force": "green", "Clustering": "purple"}

    # 1. Profit Ratio (Provider/IT) vs Number of Providers
    for algo in algorithms:
        algo_data = df[df["algorithm"] == algo]
        ratio_data = algo_data.groupby("num_providers").apply(
            lambda x: (x["max_provider_profit"] / x["max_it_profit"]).mean()
        )
        ratio_std = algo_data.groupby("num_providers").apply(
            lambda x: (x["max_provider_profit"] / x["max_it_profit"]).std()
        )

        axs[0, 0].errorbar(
            ratio_data.index,
            ratio_data.values,
            yerr=ratio_std,
            color=colors.get(algo, "black"),
            marker="o",
            markersize=8,
            linestyle="-",
            linewidth=2,
            label=algo,
            capsize=5,
        )

    axs[0, 0].set_xlabel("Number of Providers", fontsize=12)
    axs[0, 0].set_ylabel("Provider Profit / IT Company Profit", fontsize=12)
    axs[0, 0].set_title("Profit Distribution Ratio", fontsize=14)
    axs[0, 0].legend()
    axs[0, 0].grid(True, alpha=0.3)

    # 2. Relative Performance to Brute Force (if available)
    if "Brute Force" in algorithms:
        bf_total_profit = (
            df[df["algorithm"] == "Brute Force"]
            .groupby("num_providers")
            .apply(lambda x: (x["max_it_profit"] + x["max_provider_profit"]).mean())
        )

        for algo in algorithms:
            if algo != "Brute Force":
                algo_total_profit = (
                    df[df["algorithm"] == algo]
                    .groupby("num_providers")
                    .apply(lambda x: (x["max_it_profit"] + x["max_provider_profit"]).mean())
                )
                relative_performance = algo_total_profit / bf_total_profit * 100
                axs[0, 1].plot(
                    relative_performance.index,
                    relative_performance.values,
                    color=colors.get(algo, "black"),
                    marker="o",
                    markersize=8,
                    linestyle="-",
                    linewidth=2,
                    label=algo,
                )

        axs[0, 1].axhline(y=100, color="green", linestyle="--", label="Brute Force Baseline")
        axs[0, 1].set_xlabel("Number of Providers", fontsize=12)
        axs[0, 1].set_ylabel("Relative Total Profit (% of Brute Force)", fontsize=12)
        axs[0, 1].set_title("Algorithm Performance vs Brute Force", fontsize=14)
        axs[0, 1].legend()
        axs[0, 1].grid(True, alpha=0.3)

    # 3. Pareto Front Size vs Number of Providers
    for algo in algorithms:
        pareto_data = df[df["algorithm"] == algo].groupby("num_providers")["pareto_front_size"].mean()
        pareto_std = df[df["algorithm"] == algo].groupby("num_providers")["pareto_front_size"].std()

        axs[1, 0].errorbar(
            pareto_data.index,
            pareto_data.values,
            yerr=pareto_std,
            color=colors.get(algo, "black"),
            marker="o",
            markersize=8,
            linestyle="-",
            linewidth=2,
            label=algo,
            capsize=5,
        )

    axs[1, 0].set_xlabel("Number of Providers", fontsize=12)
    axs[1, 0].set_ylabel("Average Pareto Front Size", fontsize=12)
    axs[1, 0].set_title("Pareto Front Size vs Number of Providers", fontsize=14)
    axs[1, 0].legend()
    axs[1, 0].grid(True, alpha=0.3)

    # 4. Computational Time Scaling
    for algo in algorithms:
        runtime_data = df[df["algorithm"] == algo].groupby("num_providers")["runtime_seconds"].mean()
        runtime_std = df[df["algorithm"] == algo].groupby("num_providers")["runtime_seconds"].std()

        axs[1, 1].errorbar(
            runtime_data.index,
            runtime_data.values,
            yerr=runtime_std,
            color=colors.get(algo, "black"),
            marker="o",
            markersize=8,
            linestyle="-",
            linewidth=2,
            label=algo,
            capsize=5,
        )

    axs[1, 1].set_xlabel("Number of Providers", fontsize=12)
    axs[1, 1].set_ylabel("Runtime (seconds)", fontsize=12)
    axs[1, 1].set_title("Computational Time Scaling", fontsize=14)
    axs[1, 1].set_yscale("log")
    axs[1, 1].legend()
    axs[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save the detailed comparison plots
    filename = f"detailed_comparison_{'different_seeds' if use_different_seeds else 'same_seed'}.png"
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    return save_path


def create_performance_visualizations(df: pd.DataFrame, num_providers: int):
    """Create comprehensive performance visualizations"""

    # Update color palette and markers to include Clustering
    colors = {"MOPSO": "blue", "NSGA-II": "red", "Brute Force": "green", "Clustering": "purple"}
    markers = {"MOPSO": "o", "NSGA-II": "s", "Brute Force": "D", "Clustering": "^"}

    # 1. Create figure with 2x2 subplots + additional plot for convergence rate
    fig = plt.figure(figsize=(20, 15))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1])
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
        fig.add_subplot(gs[2, :]),
    ]  # Convergence rate plot spans both columns

    # Plot 1: Success rate vs iterations (skip for Clustering since it doesn't have iterations)
    if "final_igd" in df.columns and not df["final_igd"].isna().all():
        # Calculate success rate for each configuration
        success_threshold = 0.05  # 5% threshold
        df["is_successful"] = df["final_igd"] < success_threshold

        success_rate_by_config = (
            df[df["algorithm"] != "Clustering"]
            .groupby(["algorithm", "iteration_count"])["is_successful"]
            .mean()
            .reset_index()
        )

        for algo in df["algorithm"].unique():
            if algo != "Clustering":  # Skip Clustering for this plot
                algo_data = success_rate_by_config[success_rate_by_config["algorithm"] == algo]
                axes[0].plot(
                    algo_data["iteration_count"],
                    algo_data["is_successful"],
                    marker=markers.get(algo, "o"),
                    color=colors.get(algo, "black"),
                    label=algo,
                )

        axes[0].set_xlabel("Number of Iterations/Generations")
        axes[0].set_ylabel("Success Rate")
        axes[0].set_title("Success Rate vs Iterations (excludes Clustering)")
        axes[0].legend()
        axes[0].grid(True)

    # Plot 2: Runtime vs iterations/eps
    for algo in df["algorithm"].unique():
        algo_data = df[df["algorithm"] == algo]
        runtime_by_config = algo_data.groupby("iteration_count")["runtime"].mean().reset_index()

        # For Clustering, convert iteration_count back to eps value
        if algo == "Clustering":
            runtime_by_config["iteration_count"] = runtime_by_config["iteration_count"] / 100
            x_label = "EPS Value"
        else:
            x_label = "Number of Iterations/Generations"

        axes[1].plot(
            runtime_by_config["iteration_count"],
            runtime_by_config["runtime"],
            marker=markers.get(algo, "o"),
            color=colors.get(algo, "black"),
            label=algo,
        )

    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel("Average Runtime (seconds)")
    axes[1].set_title("Runtime vs Configuration")
    axes[1].legend()
    axes[1].grid(True)

    # Plot 3: Hypervolume comparison across all algorithms
    if "final_hypervolume" in df.columns:
        hv_by_algo = df.groupby("algorithm")["final_hypervolume"].agg(["mean", "std"]).reset_index()

        x_pos = range(len(hv_by_algo))
        axes[2].bar(
            x_pos,
            hv_by_algo["mean"],
            yerr=hv_by_algo["std"],
            color=[colors.get(algo, "gray") for algo in hv_by_algo["algorithm"]],
            capsize=5,
            alpha=0.7,
        )
        axes[2].set_xticks(x_pos)
        axes[2].set_xticklabels(hv_by_algo["algorithm"], rotation=45)
        axes[2].set_ylabel("Average Hypervolume")
        axes[2].set_title("Average Hypervolume by Algorithm")
        axes[2].grid(True, axis="y")

    # Plot 4: Pareto Front Size comparison
    pareto_size_by_algo = df.groupby("algorithm")["final_pareto_size"].agg(["mean", "std"]).reset_index()

    x_pos = range(len(pareto_size_by_algo))
    axes[3].bar(
        x_pos,
        pareto_size_by_algo["mean"],
        yerr=pareto_size_by_algo["std"],
        color=[colors.get(algo, "gray") for algo in pareto_size_by_algo["algorithm"]],
        capsize=5,
        alpha=0.7,
    )
    axes[3].set_xticks(x_pos)
    axes[3].set_xticklabels(pareto_size_by_algo["algorithm"], rotation=45)
    axes[3].set_ylabel("Average Pareto Front Size")
    axes[3].set_title("Average Pareto Front Size by Algorithm")
    axes[3].grid(True, axis="y")

    # Plot 5: Convergence Rate Comparison (exclude Clustering since it's not iterative)
    no_clustering_df = df[df["algorithm"] != "Clustering"]
    conv_by_config = (
        no_clustering_df.groupby(["algorithm", "iteration_count"])["convergence_rate"]
        .agg(["mean", "std"])
        .reset_index()
    )

    for algo in no_clustering_df["algorithm"].unique():
        algo_data = conv_by_config[conv_by_config["algorithm"] == algo]
        axes[4].errorbar(
            algo_data["iteration_count"],
            algo_data["mean"],
            yerr=algo_data["std"],
            marker=markers.get(algo, "o"),
            color=colors.get(algo, "black"),
            label=algo,
            capsize=5,
            linewidth=2,
            markersize=8,
        )

    axes[4].set_xlabel("Number of Iterations/Generations")
    axes[4].set_ylabel("Convergence Rate")
    axes[4].set_title("Algorithm Convergence Rate Analysis (excludes Clustering)")
    axes[4].legend()
    axes[4].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"performance_analysis_{num_providers}_providers.png"))
    plt.close()

    # Create heatmaps (one for each algorithm)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # MOPSO performance heatmap
    mopso_data = df[df["algorithm"] == "MOPSO"].pivot_table(
        index="particle_size",
        columns="iteration_count",
        values="final_igd" if "final_igd" in df.columns else "final_pareto_size",
        aggfunc="mean",
    )

    if not mopso_data.empty:
        im1 = axes[0].imshow(mopso_data, cmap="viridis", aspect="auto")
        axes[0].set_title("MOPSO Performance (Lower IGD is better)")
        axes[0].set_xlabel("Iterations")
        axes[0].set_ylabel("Particle Size")
        axes[0].set_xticks(range(len(mopso_data.columns)))
        axes[0].set_xticklabels(mopso_data.columns)
        axes[0].set_yticks(range(len(mopso_data.index)))
        axes[0].set_yticklabels(mopso_data.index)
        fig.colorbar(im1, ax=axes[0])

    # NSGA-II performance heatmap
    nsga2_data = df[df["algorithm"] == "NSGA-II"].pivot_table(
        index="particle_size",
        columns="iteration_count",
        values="final_igd" if "final_igd" in df.columns else "final_pareto_size",
        aggfunc="mean",
    )

    if not nsga2_data.empty:
        im2 = axes[1].imshow(nsga2_data, cmap="viridis", aspect="auto")
        axes[1].set_title("NSGA-II Performance (Lower IGD is better)")
        axes[1].set_xlabel("Generations")
        axes[1].set_ylabel("Population Size")
        axes[1].set_xticks(range(len(nsga2_data.columns)))
        axes[1].set_xticklabels(nsga2_data.columns)
        axes[1].set_yticks(range(len(nsga2_data.index)))
        axes[1].set_yticklabels(nsga2_data.index)
        fig.colorbar(im2, ax=axes[1])

    # Clustering performance heatmap
    clustering_data = df[df["algorithm"] == "Clustering"].pivot_table(
        index="particle_size",  # min_samples
        columns="iteration_count",  # eps * 100
        values="final_igd" if "final_igd" in df.columns else "final_pareto_size",
        aggfunc="mean",
    )

    # Convert back eps values
    if not clustering_data.empty:
        clustering_data.columns = [f"{val / 100:.1f}" for val in clustering_data.columns]

        im3 = axes[2].imshow(clustering_data, cmap="viridis", aspect="auto")
        axes[2].set_title("Clustering Performance (Lower IGD is better)")
        axes[2].set_xlabel("EPS Value")
        axes[2].set_ylabel("Min Samples")
        axes[2].set_xticks(range(len(clustering_data.columns)))
        axes[2].set_xticklabels(clustering_data.columns)
        axes[2].set_yticks(range(len(clustering_data.index)))
        axes[2].set_yticklabels(clustering_data.index)
        fig.colorbar(im3, ax=axes[2])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"performance_heatmaps_{num_providers}_providers.png"))
    plt.close()
