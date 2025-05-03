import numpy as np
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.operators.crossover.pntx import PointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.core.repair import Repair
from app.services.mopso import MOPSO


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
        seed: int = 42  # Fixed seed to match other methods
):
    """
    Run NSGA-II on the same two-objective service‑package problem:
      1) maximise IT‑company profit
      2) maximise provider profit

    This version allows multiple providers per service to match MOPSO's behavior.
    It uses binary representation and directly uses MOPSO's evaluation function.

    Returns the pymoo result object, whose .X and .F fields hold the Pareto front.
    """
    # Set random seed
    np.random.seed(seed)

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

    print(f"DEBUG: NSGA-II - Using {k} services and {m} providers")
    print(f"DEBUG: NSGA-II - Multiple providers per service ENABLED")
    print(f"DEBUG: NSGA-II - Population size: {pop_size}, Generations: {n_gen}")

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

            for idx, x in enumerate(X):
                # Convert to float matrix for MOPSO evaluation
                mat = x.reshape(k, m).astype(float)

                # Use MOPSO's evaluation function directly
                try:
                    obj1, obj2 = mopso.evaluate_objectives(mat)

                    # pymoo always minimises, so negate
                    F1[idx] = -obj1
                    F2[idx] = -obj2

                    # Debug first solution in each batch
                    if idx == 0:
                        print(f"\nEvaluating solution:")
                        print(f"IT profit: {obj1:.4f}, Provider profit: {obj2:.4f}")
                        print(f"Valid according to MOPSO constraints: {mopso.check_constraints(mat)}")

                        # Count services with multiple providers
                        multi_prov = 0
                        for i in range(k):
                            if np.sum(mat[i, :] > 0) > 1:
                                multi_prov += 1
                        print(f"Services with multiple providers: {multi_prov}")

                except Exception as e:
                    print(f"Error evaluating solution {idx}: {e}")
                    # Assign poor fitness to invalid solutions
                    F1[idx] = 0.0
                    F2[idx] = 0.0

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

    try:
        print(f"Starting NSGA-II optimization...")

        res = minimize(
            problem,
            algorithm,
            ('n_gen', n_gen),
            seed=seed,
            verbose=True
        )

        if res.F is not None and len(res.F) > 0:
            unique_F = np.unique(res.F, axis=0)

            print(f"\n📊 [NSGA-II] Final Pareto front ({len(unique_F)} unique solutions):")
            for i in range(min(len(unique_F), 10)):
                it_profit, provider_profit = -unique_F[i][0], -unique_F[i][1]
                print(f"  → IT: {it_profit:.4f}, Provider: {provider_profit:.4f}")

            if len(unique_F) > 10:
                print(f"  ... and {len(unique_F) - 10} more solutions")

            # Find best provider profit solution (closest to brute force)
            best_prov_idx = np.argmax(-unique_F[:, 1])
            best_prov_profit = -unique_F[best_prov_idx, 1]
            corresponding_it = -unique_F[best_prov_idx, 0]

            print(f"\nBest Provider profit solution:")
            print(f"  → IT: {corresponding_it:.4f}, Provider: {best_prov_profit:.4f}")

            # Show the solution details
            if hasattr(res, 'X') and len(res.X) > best_prov_idx:
                best_solution = res.X[best_prov_idx].reshape(k, m)
                print(f"\nBest provider profit solution matrix:")
                print(best_solution)

                # Count how many providers each service has
                for i in range(k):
                    providers = np.where(best_solution[i] > 0)[0]
                    if len(providers) == 0:
                        print(f"Service {i}: No providers")
                    elif len(providers) == 1:
                        print(f"Service {i}: Provider {providers[0]}")
                    else:
                        print(f"Service {i}: Multiple providers {providers}")

                # Verify with MOPSO evaluator
                direct_obj = mopso.evaluate_objectives(best_solution.astype(float))
                print(f"\nVerified with MOPSO evaluator:")
                print(f"IT profit: {direct_obj[0]:.4f}")
                print(f"Provider profit: {direct_obj[1]:.4f}")
                print(f"Valid solution: {mopso.check_constraints(best_solution.astype(float))}")

        else:
            print("⚠️ No valid solutions found in the Pareto front.")

        return res

    except Exception as e:
        print(f"⚠️ Error in NSGA-II optimization: {str(e)}")
        import traceback
        traceback.print_exc()
        return None