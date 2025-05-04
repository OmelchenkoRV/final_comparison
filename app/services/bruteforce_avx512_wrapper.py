# app/services/bruteforce_avx512_wrapper.py
import numpy as np
from typing import List, Tuple
import sys
import os

# Try to import the C extension
try:
    import bruteforce_avx512

    HAS_AVX512 = True
except ImportError:
    print("AVX-512 extension not available. Falling back to standard brute force.")
    HAS_AVX512 = False


def find_best_solution_avx512(
        price: List[float],
        support_cost: List[float],
        daily_orders: List[List[float]],
        n_days: int,
        num_providers: int,
        max_problem_size: int = 26  # Increased due to better performance
) -> List[Tuple[float, float]]:
    """
    High-performance brute-force using AVX-512 instructions if available.
    Falls back to standard brute force if AVX-512 is not available.
    Returns a list of (IT_company_profit, provider_profit) nondominated solutions.
    """
    k = len(price)
    m = num_providers
    problem_size = k * m

    if problem_size > max_problem_size:
        print(f"Warning: Problem size {problem_size} exceeds maximum recommended size {max_problem_size}")
        print("This may take a very long time to compute.")

    if HAS_AVX512:
        # Convert inputs to numpy arrays
        price_array = np.array(price, dtype=np.float32)
        support_cost_array = np.array(support_cost, dtype=np.float32)
        daily_orders_array = np.array(daily_orders, dtype=np.float32)

        print(f"Running AVX-512 brute force for {k} services × {m} providers")
        print(f"Total combinations: {1 << problem_size:,}")

        # Call the C extension
        result = bruteforce_avx512.brute_force_avx512(
            price_array,
            support_cost_array,
            daily_orders_array,
            n_days,
            num_providers
        )

        print(f"Found {len(result)} Pareto optimal solutions")
        return result
    else:
        # Fall back to the standard brute force
        from app.services.bruteforce_optimized import find_best_solution
        return find_best_solution(price, support_cost, daily_orders, n_days, num_providers)