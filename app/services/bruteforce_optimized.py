# app/services/bruteforce_optimized.py
import numpy as np
from typing import List, Tuple
from app.services.mopso import MOPSO
from tqdm import tqdm  # Add this import


def find_best_solution(
        price: List[float],
        support_cost: List[float],
        daily_orders: List[List[float]],
        n_days: int,
        num_providers: int,
        max_problem_size: int = 24  # Increased from 20
) -> List[Tuple[float, float]]:
    """
    Optimized brute-force Pareto front using vectorized operations.
    Returns a list of (IT_company_profit, provider_profit) nondominated solutions.

    Warning: Still exponential in k*m, but more efficient for moderate sizes.
    """
    # Problem dimensions
    k = len(price)
    m = num_providers
    problem_size = k * m

    if problem_size > max_problem_size:
        print(f"Warning: Problem size {problem_size} exceeds maximum recommended size {max_problem_size}")
        print(f"This may take a very long time to compute. Proceed with caution.")

    # Instantiate a MOPSO object to reuse its objective calculator
    mopso = MOPSO(
        price=price,
        support_cost=support_cost,
        daily_orders=daily_orders,
        n_days=n_days,
        num_providers=num_providers,
        num_particles=0,
        max_iter=0,
        bounds=(0.0, 1.0)
    )

    # Calculate total combinations and estimate memory requirements
    total = 1 << problem_size
    print(f"Evaluating {total:,} combinations for {k} services × {m} providers")

    # Process in batches to avoid memory issues
    batch_size = min(1 << 16, total)  # Process up to 65,536 combinations at once
    num_batches = (total + batch_size - 1) // batch_size

    # Store partial results and update as we go
    pareto_front = []

    # Create a progress bar for batches
    pbar = tqdm(range(num_batches), desc="Processing batches", unit="batch", ncols=100)

    # Process each batch
    for batch_idx in pbar:
        start_mask = batch_idx * batch_size
        end_mask = min(start_mask + batch_size, total)

        # Update progress bar description with current batch info
        pbar.set_description(f"Batch {batch_idx + 1}/{num_batches}")

        # Process this batch
        batch_results = []

        # Create another progress bar for masks within each batch
        mask_range = range(start_mask, end_mask)

        # If the batch size is large, show progress for individual masks as well
        if batch_size > 1000:
            mask_pbar = tqdm(mask_range, desc="  Evaluating combinations", leave=False, ncols=80)
        else:
            mask_pbar = mask_range

        for mask in mask_pbar:
            # Decode mask into binary allocation matrix - use numpy for speed
            position = np.zeros((k, m), dtype=np.float32)

            # Efficient bit extraction
            for idx in range(k * m):
                if (mask >> idx) & 1:
                    i, j = idx // m, idx % m
                    position[i, j] = 1.0

            # Evaluate objectives
            try:
                it_profit, prov_profit = mopso.evaluate_objectives(position)
                batch_results.append((it_profit, prov_profit))
            except Exception as e:
                print(f"Error evaluating mask {mask}: {e}")
                continue

        # Close the mask progress bar if it was a tqdm object
        if hasattr(mask_pbar, 'close'):
            mask_pbar.close()

        # Merge batch results with existing Pareto front
        all_points = pareto_front + batch_results

        # Re-compute Pareto front efficiently
        dominated = [False] * len(all_points)
        for i in range(len(all_points)):
            if dominated[i]:
                continue

            for j in range(len(all_points)):
                if i == j or dominated[j]:
                    continue

                p1, p2 = all_points[i], all_points[j]

                # Check if p2 dominates p1
                if (p2[0] >= p1[0] and p2[1] >= p1[1]) and (p2[0] > p1[0] or p2[1] > p1[1]):
                    dominated[i] = True
                    break

        # Update Pareto front
        pareto_front = [all_points[i] for i in range(len(all_points)) if not dominated[i]]

        # Update progress bar postfix with current Pareto front size
        pbar.set_postfix_str(f"Pareto size: {len(pareto_front)}")

    # Close the main progress bar
    pbar.close()

    print(f"Final Pareto front has {len(pareto_front)} solutions")
    return pareto_front