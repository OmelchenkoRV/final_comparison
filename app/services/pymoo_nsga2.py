import numpy as np
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.core.repair import Repair


class ServicePackageRepair(Repair):
    """
    Repair operator to ensure at most one provider per service.
    """

    def _do(self, problem, X, **kwargs):
        X_repaired = np.copy(X)

        k = problem.k  # Number of services
        m = problem.m  # Number of providers

        for i in range(len(X)):
            x = X_repaired[i]
            mat = x.reshape(k, m)

            # For each service, keep only the provider with highest value if multiple > 0.5
            for service in range(k):
                providers = mat[service, :]
                if np.sum(providers > 0.5) > 1:
                    # Find provider with highest value
                    best_provider = np.argmax(providers)
                    # Set all others to 0
                    for provider in range(m):
                        if provider != best_provider:
                            mat[service, provider] = 0.0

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
        seed: int = None
):
    """
    Run NSGA-II on the same two-objective service‑package problem:
      1) maximise IT‑company profit
      2) maximise provider profit

    Decision variables x are continuous in [0,1]^(k*m), and we threshold at 0.5
    to decide which (service,provider) pairs are selected.

    Returns the pymoo result object, whose .X and .F fields hold the Pareto front.
    """
    # Set random seed if provided
    if seed is not None:
        np.random.seed(seed)

    # turn inputs into numpy
    price = np.array(price)
    support_cost = np.array(support_cost)
    daily_orders = np.array(daily_orders)
    k = len(price)
    m = num_providers
    avg_orders = np.mean(daily_orders, axis=0)

    # Use the same discount factors as in other methods
    # This is critical for comparison with brute force
    np.random.seed(42)  # Use a fixed seed to match brute force
    r = np.random.rand(k, m) * 0.1

    # Print for debugging
    print(f"DEBUG: Using {k} services and {m} providers")
    print(f"DEBUG: Price array: {price}")
    print(f"DEBUG: Support cost array: {support_cost}")
    print(f"DEBUG: First few discount factors: {r[:2, :2]}")

    class ServicePackageProblem(Problem):
        def __init__(self):
            self.k = k  # Store for repair operator
            self.m = m
            super().__init__(
                n_var=k * m,
                n_obj=2,
                xl=0.0,
                xu=1.0
            )

        def _evaluate(self, X, out, *args, **kwargs):
            n = X.shape[0]
            F1 = np.zeros(n)
            F2 = np.zeros(n)

            for idx, x in enumerate(X):
                mat = x.reshape((k, m))
                binary = (mat > 0.5).astype(float)

                # objective 1: IT profit
                itp = 0.0
                # objective 2: provider profit
                provp = 0.0

                # Track which services are selected (maximum of one provider per service)
                selected_services = np.zeros(k, dtype=bool)
                selected_providers = np.full(k, -1)  # -1 means no provider selected

                # First, determine selected providers
                for i in range(k):
                    for j in range(m):
                        if binary[i, j] > 0 and not selected_services[i]:
                            selected_services[i] = True
                            selected_providers[i] = j

                # Then calculate profits based on selections
                for i in range(k):
                    j = selected_providers[i]
                    if j >= 0:  # If a provider was selected for this service
                        discount = r[i, j]

                        # Total revenue from this service
                        service_revenue = price[i] * avg_orders[i]

                        # IT company gets (1-discount) of the revenue
                        it_revenue = service_revenue * (1 - discount)
                        itp += it_revenue

                        # Provider gets discount portion of revenue
                        provider_revenue = service_revenue * discount

                        # Provider incurs support costs
                        provider_cost = support_cost[i] * avg_orders[i] * 0.7

                        # Provider profit is revenue minus cost
                        provider_profit = provider_revenue - provider_cost
                        provp += provider_profit

                # pymoo always minimises, so negate
                F1[idx] = -itp
                F2[idx] = -provp

                # Debug the first solution evaluated in each generation
                if idx == 0:
                    selected_idx = np.where(selected_services)[0]
                    selected_prov = selected_providers[selected_idx]
                    print(f"\nFirst solution in evaluation batch:")
                    print(f"Selected services: {selected_idx}")
                    print(f"With providers: {selected_prov}")
                    print(f"IT profit: {itp:.4f}")
                    print(f"Provider profit: {provp:.4f}")

            out["F"] = np.column_stack([F1, F2])

    problem = ServicePackageProblem()

    # Configure genetic operators
    crossover = SBX(prob=0.9, eta=15)
    mutation = PM(eta=20)
    sampling = FloatRandomSampling()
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
        res = minimize(
            problem,
            algorithm,
            ('n_gen', n_gen),
            seed=seed,
            verbose=True
        )

        if res.F is not None:
            unique_F = np.unique(res.F, axis=0)

            print(f"\n📊 [NSGA-II] Final Pareto front ({len(unique_F)} unique solutions):")
            for i in range(min(len(unique_F), 10)):
                it_profit, provider_profit = -unique_F[i][0], -unique_F[i][1]
                print(f"  → IT: {it_profit:.4f}, Provider: {provider_profit:.4f}")

            if len(unique_F) > 10:
                print(f"  ... and {len(unique_F) - 10} more solutions")

            # Find solution with maximum provider profit (closest to brute force)
            best_provider_idx = np.argmax(-unique_F[:, 1])
            best_provider_profit = -unique_F[best_provider_idx, 1]
            corresponding_it = -unique_F[best_provider_idx, 0]
            print(f"\nBest solution for provider profit:")
            print(f"  → IT: {corresponding_it:.4f}, Provider: {best_provider_profit:.4f}")

            # Extract the corresponding solution
            best_solution = res.X[best_provider_idx].reshape(k, m)
            binary_solution = (best_solution > 0.5).astype(int)
            print(f"\nBinary solution matrix (rows=services, cols=providers):")
            print(binary_solution)

            # Show which provider is selected for each service
            for i in range(k):
                selected = np.where(binary_solution[i] > 0)[0]
                if len(selected) > 0:
                    print(f"Service {i}: Provider {selected[0]}")
                else:
                    print(f"Service {i}: No provider selected")

        else:
            print("⚠️ No valid solutions found in the Pareto front.")

        return res

    except Exception as e:
        print(f"⚠️ Error in NSGA-II optimization: {str(e)}")
        import traceback
        traceback.print_exc()
        return None