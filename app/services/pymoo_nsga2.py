import numpy as np
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.operators.crossover.pntx import PointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.core.repair import Repair
from app.services.mopso import MOPSO
import time


class ServicePackageRepair(Repair):
    """
    Repair operator that enforces MOPSO's constraints but DOES NOT
    restrict one provider per service to match MOPSO's behavior.
    """

    def _do(self, problem, X, **kwargs):
        X_repaired = np.copy(X)

        k = problem.k  # Number of services
        m = problem.m  # Number of providers
        mopso = problem.mopso  # Access to MOPSO instance

        for i in range(len(X)):
            x = X_repaired[i]
            mat = x.reshape(k, m)

            # Check MOPSO constraints instead of enforcing one provider per service
            valid = mopso.check_constraints(mat.astype(float))
            if not valid:
                # Simple repair: try removing some allocations to satisfy constraints
                selected_positions = []
                for service in range(k):
                    for provider in range(m):
                        if mat[service, provider] > 0:
                            selected_positions.append((service, provider))

                # Try removing allocations one by one
                if selected_positions:
                    np.random.shuffle(selected_positions)
                    for service, provider in selected_positions:
                        # Try removing this allocation
                        old_value = mat[service, provider]
                        mat[service, provider] = 0

                        # Check if constraints are now satisfied
                        if mopso.check_constraints(mat.astype(float)):
                            break  # Stop if constraints are satisfied

                        # Otherwise restore it and try another one
                        mat[service, provider] = old_value

            X_repaired[i] = mat.flatten()

        return X_repaired


def run_nsga2(
        price: list[float],
        support_cost: list[float],
        daily_orders: list[list[float]],
        n_days: int,
        num_providers: int = 3,
        pop_size: int = 200,
        n_gen: int = 300,
        seed: int = 42,
        log_progress: bool = True
):
    """
    Enhanced NSGA-II implementation with progress logging and ensuring independent evolution.

    1. Uses binary representation and MOPSO's evaluation function
    2. Allows multiple providers per service
    3. Logs progress during optimization
    4. Ensures independent evolution from MOPSO

    Args:
        price: List of service prices
        support_cost: List of support costs
        daily_orders: Daily orders for each service
        n_days: Number of days
        num_providers: Number of providers
        pop_size: Population size for NSGA-II
        n_gen: Number of generations for NSGA-II
        seed: Random seed
        log_progress: Whether to log progress during optimization

    Returns:
        The pymoo result object, whose .X and .F fields hold the Pareto front.
    """
    # Set random seed first
    np.random.seed(seed)

    if log_progress:
        print(f"[NSGA-II] Initializing with seed {seed}")
        print(f"[NSGA-II] Population size: {pop_size}, Generations: {n_gen}")

    # Create MOPSO instance for evaluation and constraints
    mopso = MOPSO(
        price=price,
        support_cost=support_cost,
        daily_orders=daily_orders,
        n_days=n_days,
        num_providers=num_providers,
        num_particles=0,  # No particles needed
        max_iter=0,  # No iterations needed
        bounds=(0.0, 1.0)
    )

    # Extract dimensions
    k = mopso.k
    m = mopso.m

    if log_progress:
        print(f"[NSGA-II] Problem dimensions: {k} services, {m} providers")
        # Display the discount factors r to confirm independent generation
        print(f"[NSGA-II] First few discount factors (r):")
        print(mopso.r[:2, :2])

    class ServicePackageProblem(Problem):
        def __init__(self):
            self.k = k
            self.m = m
            self.mopso = mopso

            # Binary problem
            super().__init__(
                n_var=k * m,
                n_obj=2,
                type_var=np.bool_
            )

        def _evaluate(self, X, out, *args, **kwargs):
            n = X.shape[0]
            F1 = np.zeros(n)
            F2 = np.zeros(n)

            # Track evaluation statistics
            num_valid = 0
            num_multi_provider = 0

            for idx, x in enumerate(X):
                # Convert to float matrix for MOPSO evaluation
                mat = x.reshape(k, m).astype(float)

                # Use MOPSO's evaluation function directly
                try:
                    obj1, obj2 = mopso.evaluate_objectives(mat)

                    # pymoo always minimises, so negate
                    F1[idx] = -obj1
                    F2[idx] = -obj2

                    # Count valid solutions
                    is_valid = mopso.check_constraints(mat)
                    if is_valid:
                        num_valid += 1

                    # Count services with multiple providers
                    for i in range(k):
                        if np.sum(mat[i, :] > 0) > 1:
                            num_multi_provider += 1
                            break

                except Exception as e:
                    if log_progress:
                        print(f"[NSGA-II] Error evaluating solution {idx}: {e}")
                    # Assign poor fitness to invalid solutions
                    F1[idx] = 0.0
                    F2[idx] = 0.0

                # Log first solution in each batch
                if log_progress and idx == 0:
                    obj1, obj2 = -F1[idx], -F2[idx]
                    print(f"[NSGA-II] Sample solution: IT={obj1:.4f}, Provider={obj2:.4f}")

                    # Count services with multiple providers in this solution
                    multi_prov = 0
                    for i in range(k):
                        if np.sum(mat[i, :] > 0) > 1:
                            multi_prov += 1
                    print(f"[NSGA-II] Services with multiple providers in sample: {multi_prov}")

            # Log batch statistics
            if log_progress:
                print(f"[NSGA-II] Evaluation batch: {num_valid}/{n} valid solutions")
                print(f"[NSGA-II] Solutions with multi-provider services: {num_multi_provider}/{n}")

            out["F"] = np.column_stack([F1, F2])

    problem = ServicePackageProblem()

    # Binary operators for binary problem
    sampling = BinaryRandomSampling()
    crossover = PointCrossover(n_points=2)
    mutation = BitflipMutation()
    repair = ServicePackageRepair()

    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=sampling,
        crossover=crossover,
        mutation=mutation,
        repair=repair,
        eliminate_duplicates=True
    )

    class ProgressCallback:
        def __init__(self):
            self.start_time = time.time()
            self.last_time = self.start_time

        def __call__(self, algorithm):
            elapsed = time.time() - self.last_time
            total_elapsed = time.time() - self.start_time
            generation = algorithm.n_iter

            if log_progress and generation % 10 == 0:  # Log every 10 generations
                print(
                    f"[NSGA-II] Generation {generation}/{n_gen} (elapsed: {elapsed:.2f}s, total: {total_elapsed:.2f}s)")

                # Get current non-dominated front
                front = algorithm.pop.get("F")
                if front is not None and len(front) > 0:
                    best_idx = np.argmin(front[:, 1])  # Best provider profit (minimizing -profit)
                    max_provider = -front[best_idx, 1]
                    max_it = -front[best_idx, 0]
                    print(f"[NSGA-II] Current best: IT={max_it:.4f}, Provider={max_provider:.4f}")

                    # Show diversity
                    unique_sols = np.unique(front, axis=0).shape[0]
                    print(f"[NSGA-II] Unique solutions in population: {unique_sols}/{len(front)}")

            self.last_time = time.time()

    callback = ProgressCallback()

    try:
        if log_progress:
            print(f"[NSGA-II] Starting optimization...")

        res = minimize(
            problem,
            algorithm,
            ('n_gen', n_gen),
            seed=seed,
            verbose=log_progress,
            callback=callback
        )

        if res.F is not None and len(res.F) > 0:
            unique_F = np.unique(res.F, axis=0)

            if log_progress:
                print(f"\n[NSGA-II] Final Pareto front ({len(unique_F)} unique solutions):")
                for i in range(min(len(unique_F), 5)):  # Show only first 5
                    it_profit, provider_profit = -unique_F[i][0], -unique_F[i][1]
                    print(f"  → IT: {it_profit:.4f}, Provider: {provider_profit:.4f}")

                if len(unique_F) > 5:
                    print(f"  ... and {len(unique_F) - 5} more solutions")

            # Find best provider profit solution
            best_prov_idx = np.argmax(-unique_F[:, 1])
            best_prov_profit = -unique_F[best_prov_idx, 1]
            corresponding_it = -unique_F[best_prov_idx, 0]

            if log_progress:
                print(f"\n[NSGA-II] Best Provider profit solution:")
                print(f"  → IT: {corresponding_it:.4f}, Provider: {best_prov_profit:.4f}")

            # Show the solution details
            if hasattr(res, 'X') and len(res.X) > best_prov_idx:
                best_solution = res.X[best_prov_idx].reshape(k, m)

                if log_progress:
                    print(f"\n[NSGA-II] Best provider profit solution matrix:")
                    print(best_solution)

                    # Count providers per service
                    multi_prov_services = 0
                    for i in range(k):
                        providers = np.where(best_solution[i] > 0)[0]
                        if len(providers) > 1:
                            multi_prov_services += 1
                            print(f"[NSGA-II] Service {i}: Multiple providers {providers}")
                        elif len(providers) == 1:
                            print(f"[NSGA-II] Service {i}: Provider {providers[0]}")
                        else:
                            print(f"[NSGA-II] Service {i}: No providers")

                    print(f"[NSGA-II] Services with multiple providers: {multi_prov_services}/{k}")

                    # Verify with MOPSO evaluator
                    direct_obj = mopso.evaluate_objectives(best_solution.astype(float))
                    print(f"\n[NSGA-II] Verified with MOPSO evaluator:")
                    print(f"[NSGA-II] IT profit: {direct_obj[0]:.4f}")
                    print(f"[NSGA-II] Provider profit: {direct_obj[1]:.4f}")
                    print(f"[NSGA-II] Valid solution: {mopso.check_constraints(best_solution.astype(float))}")

        else:
            print("[NSGA-II] ⚠️ No valid solutions found in the Pareto front.")

        return res

    except Exception as e:
        print(f"[NSGA-II] ⚠️ Error in optimization: {str(e)}")
        import traceback
        traceback.print_exc()
        return None