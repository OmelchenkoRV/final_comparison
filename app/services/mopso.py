import copy
from typing import List, Optional, Tuple

import numpy as np

from app.config.constants import (
    BOUNDS,
    COGNITIVE_COEFF_MAX,
    COGNITIVE_COEFF_MIN,
    DEFAULT_NUM_PROVIDERS,
    INERTIA_WEIGHT_MAX,
    INERTIA_WEIGHT_MIN,
    MAX_ITER,
    NUM_PARTICLES,
    SOCIAL_COEFF_MAX,
    SOCIAL_COEFF_MIN,
    VELOCITY_CLIP,
)
from app.models.particle import Particle


class MOPSO:
    def __init__(
        self,
        price: List[float],
        support_cost: List[float],
        daily_orders: List[List[float]],
        n_days: int,
        num_providers: int = DEFAULT_NUM_PROVIDERS,
        num_particles: int = NUM_PARTICLES,
        max_iter: int = MAX_ITER,
        bounds: Tuple[float, float] = BOUNDS,
    ):
        # Problem data
        self.price = np.array(price)
        self.support_cost = np.array(support_cost)
        self.daily_orders = np.array(daily_orders)
        self.n_days = n_days
        # Dimensions
        self.k = len(self.price)
        self.m = num_providers
        # PSO parameters
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.bounds = bounds
        # Auxiliary coefficients
        self._initialize_coefficients()
        # Swarm and archive
        self.particles: List[Particle] = self.initialize_particles()
        self.archive: List[Particle] = []
        # History
        self.iter_history: List[int] = []
        self.best_objectives_history: List[List[float]] = []

    # Rest of the code remains unchanged
    def _initialize_coefficients(self):
        # Profit coefficients d
        self.d = np.zeros((self.k, self.m))
        avg_orders = np.mean(self.daily_orders, axis=0)
        for i in range(self.k):
            self.d[i, :] = self.price[i] * avg_orders[i]
        # Discount rates r
        self.r = np.random.rand(self.k, self.m) * 0.1
        # Resource usage beta and limits T
        num_resources = 2
        self.beta = np.zeros((self.k, self.m, num_resources))
        for i in range(self.k):
            for j in range(self.m):
                self.beta[i, j, 0] = avg_orders[i] * 0.05
                self.beta[i, j, 1] = avg_orders[i] * self.price[i] * 0.01
        self.T = np.array([np.sum(self.beta[:, :, l]) * 0.8 for l in range(num_resources)])
        # Service costs s and prices p
        self.s = np.zeros((self.k, self.m))
        self.p = np.zeros((self.k, self.m))
        for i in range(self.k):
            for j in range(self.m):
                self.s[i, j] = self.support_cost[i] * (0.9 + 0.2 * np.random.random())
                self.p[i, j] = self.price[i] * (0.95 + 0.1 * np.random.random())
        # Price divisors b
        self.b = np.random.rand(self.k, self.m) + 1.0
        # Dependency coefficients a_ijg and limits a_ig
        num_dep = 2
        self.a_ijg = np.zeros((self.k, self.m, num_dep))
        self.a_ig = np.zeros((self.k, num_dep))
        for i in range(self.k):
            for j in range(self.m):
                self.a_ijg[i, j, 0] = self.price[i] * 0.1
                self.a_ijg[i, j, 1] = avg_orders[i] * 0.2
            self.a_ig[i, 0] = self.price[i] * 0.3
            self.a_ig[i, 1] = avg_orders[i] * 0.5
        # Inter-service dependencies rho

        self.rho = np.zeros((self.k, self.m, self.m))
        for i in range(self.k):
            for j in range(self.m):
                for l in range(self.m):
                    # We now compare services based on their prices
                    # Only consider provider pairs for the same service
                    if j != l:  # Only set dependencies between different providers
                        self.rho[i, j, l] = 0.3  # Default high compatibility

    def initialize_particles(self) -> List[Particle]:
        """
        Create initial swarm of particles with 2D positions and zero velocity
        """
        particles: List[Particle] = []
        for _ in range(self.num_particles):
            # Construct particle
            p = Particle(self.k, self.m, self.bounds)
            p.position = np.random.uniform(self.bounds[0], self.bounds[1], (self.k, self.m))
            p.velocity = np.clip(
                np.random.uniform(-VELOCITY_CLIP, VELOCITY_CLIP, (self.k, self.m)), -VELOCITY_CLIP, VELOCITY_CLIP
            )
            # initial evaluate...
            p.current_objectives = self.evaluate_objectives(p.position)
            p.pbest_position = p.position.copy()
            p.pbest_objectives = p.current_objectives.copy()
            particles.append(p)
        return particles

    def evaluate_objectives(self, position: np.ndarray) -> List[float]:
        avg_orders = np.mean(self.daily_orders, axis=0)
        binary = (position > 0.5).astype(float)
        it_profit = 0.0
        prov_profit = 0.0
        for i in range(self.k):
            for j in range(self.m):
                if binary[i, j] > 0:
                    base = self.price[i] * avg_orders[i]
                    discounted = base * (1 - self.r[i, j])
                    it_profit += discounted * self.d[i, j] / np.sum(self.d)
                    rev = self.p[i, j] * (1 - self.r[i, j]) * avg_orders[i]
                    cost = self.s[i, j] * avg_orders[i] * 0.7
                    prov_profit += rev - cost
        return [max(1.0, it_profit), max(1.0, prov_profit)]

    def check_constraints(self, position: np.ndarray) -> bool:
        # Resource
        for l in range(len(self.T)):
            if np.sum(self.beta[:, :, l] * position) > self.T[l] * 5:
                return False
        # Cost ratio
        for i in range(self.k):
            for j in range(self.m):
                if position[i, j] > 0.5 and self.p[i, j] / self.b[i, j] < self.s[i, j] * 0.5:
                    return False
        # Dependency
        for i in range(self.k):
            for j in range(self.m):
                for g in range(self.a_ig.shape[1]):
                    if position[i, j] > 0.5 and self.a_ijg[i, j, g] > self.a_ig[i, g] * 3:
                        return False
        # Inter-service
        for i in range(self.k):
            for j in range(self.m):
                for l in range(self.m):
                    if j != l and position[i, j] > 0.5 and position[i, l] > 0.5 and self.rho[i, j, l] < 0.05:
                        return False
        return True

    def repair_solution(self, position: np.ndarray) -> np.ndarray:
        return np.clip(position, self.bounds[0], self.bounds[1])

    def dominates(self, o1: List[float], o2: List[float]) -> bool:
        better = False
        for a, b in zip(o1, o2):
            if a < b:
                return False
            if a > b:
                better = True
        return better

    def non_dominated_sort(self, pop: List[Particle]) -> List[List[int]]:
        fronts, dom_count, dom_by = [[]], [0] * len(pop), [[] for _ in pop]
        for i in range(len(pop)):
            for j in range(len(pop)):
                if i == j:
                    continue
                if self.dominates(pop[i].current_objectives, pop[j].current_objectives):
                    dom_by[i].append(j)
                elif self.dominates(pop[j].current_objectives, pop[i].current_objectives):
                    dom_count[i] += 1
            if dom_count[i] == 0:
                fronts[0].append(i)
        i = 0
        while fronts[i]:
            nxt = []
            for idx in fronts[i]:
                for j in dom_by[idx]:
                    dom_count[j] -= 1
                    if dom_count[j] == 0:
                        pop[j].rank = i + 1
                        nxt.append(j)
            i += 1
            fronts.append(nxt)
        return fronts[:-1]

    def calculate_crowding_distance(self, pop: List[Particle], front: List[int]) -> None:
        if len(front) <= 2:
            for i in front:
                pop[i].crowding_distance = float("inf")
            return
        for i in front:
            pop[i].crowding_distance = 0
        for obj in range(2):
            front.sort(key=lambda i: pop[i].current_objectives[obj])
            pop[front[0]].crowding_distance = pop[front[-1]].crowding_distance = float("inf")
            diff = pop[front[-1]].current_objectives[obj] - pop[front[0]].current_objectives[obj]
            if diff == 0:
                continue
            for k in range(1, len(front) - 1):
                idx = front[k]
                prev = pop[front[k - 1]].current_objectives[obj]
                nxt = pop[front[k + 1]].current_objectives[obj]
                pop[idx].crowding_distance += (nxt - prev) / diff

    def select_leader(self) -> np.ndarray:
        if not self.archive:
            return self.particles[np.random.randint(len(self.particles))].position
        i1, i2 = np.random.randint(len(self.archive), size=2)
        a1, a2 = self.archive[i1], self.archive[i2]
        if a1.rank < a2.rank:
            return a1.position
        if a2.rank < a1.rank:
            return a2.position
        return a1.position if a1.crowding_distance > a2.crowding_distance else a2.position

    def update_archive(self) -> None:
        combined = self.archive + self.particles
        fronts = self.non_dominated_sort(combined)
        self.archive = [copy.deepcopy(combined[i]) for i in fronts[0]] if fronts else []
        if fronts:
            self.calculate_crowding_distance(combined, fronts[0])

    def optimize(self) -> List[Particle]:
        # initial repair + eval
        for p in self.particles:
            p.position = self.repair_solution(p.position)
            p.current_objectives = self.evaluate_objectives(p.position)
            p.pbest_position, p.pbest_objectives = p.position.copy(), p.current_objectives.copy()
        self.update_archive()

        for it in range(self.max_iter):
            w = np.random.uniform(INERTIA_WEIGHT_MIN, INERTIA_WEIGHT_MAX)
            c1 = np.random.uniform(COGNITIVE_COEFF_MIN, COGNITIVE_COEFF_MAX)
            c2 = np.random.uniform(SOCIAL_COEFF_MIN, SOCIAL_COEFF_MAX)

            # Debug: print first particle before move
            p0 = self.particles[0]
            print(
                f"\nIter {it + 1} BEFORE — pos0-norm: {np.linalg.norm(p0.position):.4f}, "
                f"vel0-norm: {np.linalg.norm(p0.velocity):.4f}, obj0: {p0.current_objectives}"
            )

            for p in self.particles:
                leader = self.select_leader()

                # store old position for delta check
                old_pos = p.position.copy()

                p.update_velocity(leader, w, c1, c2)
                p.update_position(self.bounds)
                p.position = self.repair_solution(p.position)
                p.current_objectives = self.evaluate_objectives(p.position)

                # Debug: how far did we actually move?
                if p is p0:
                    delta = np.linalg.norm(p.position - old_pos)
                    print(f"  → moved by {delta:.6f}")

                # update pbest...
                if self.dominates(p.current_objectives, p.pbest_objectives):
                    p.pbest_position, p.pbest_objectives = p.position.copy(), p.current_objectives.copy()
                elif not self.dominates(p.pbest_objectives, p.current_objectives):
                    if sum(p.current_objectives) > sum(p.pbest_objectives):
                        p.pbest_position, p.pbest_objectives = p.position.copy(), p.current_objectives.copy()

            self.update_archive()
            self.iter_history.append(it)

            # Debug: print first particle after move
            print(
                f"Iter {it + 1} AFTER  — pos0-norm: {np.linalg.norm(p0.position):.4f}, "
                f"vel0-norm: {np.linalg.norm(p0.velocity):.4f}, obj0: {p0.current_objectives}"
            )

            # your existing best‐of‐archive print...
            its = [p.current_objectives[0] for p in self.archive]
            ps = [p.current_objectives[1] for p in self.archive]
            max_it, max_p = max(its), max(ps)
            self.best_objectives_history.append([max_it, max_p])
            print(
                f"  Best IT profit: {max_it:.4f}, Best provider profit: {max_p:.4f}, Archive size: {len(self.archive)}"
            )

        return self.archive

    def get_best_compromise_solution(self) -> Optional[Particle]:
        if not self.archive:
            return None
        best_score = -np.inf
        best = None
        for p in self.archive:
            score = 0.5 * p.current_objectives[0] + 0.5 * p.current_objectives[1]
            if score > best_score:
                best_score, best = score, p
        return best

    def optimize_service_selection(self, solution):
        """Optimize the service selection for a given solution"""
        # Calculate profit potential for each service-provider combination
        profit_matrix = np.zeros((self.k, self.m))
        avg_orders = np.mean(self.daily_orders, axis=0)

        for i in range(self.k):
            for j in range(self.m):
                # Calculate IT company profit
                it_profit = self.d[i, j] * (1 - self.r[i, j]) * avg_orders[i]

                # Calculate provider profit
                provider_revenue = self.p[i, j] * (1 - self.r[i, j]) * avg_orders[i]
                provider_cost = self.s[i, j] * avg_orders[i]
                provider_profit = provider_revenue - provider_cost

                # Combined profit potential
                profit_matrix[i, j] = it_profit + provider_profit

        # Create a new position matrix (binary selection matrix)
        position = np.zeros((self.k, self.m))

        # Sort service-provider combinations by profit potential (highest first)
        flat_indices = np.argsort(profit_matrix.flatten())[::-1]

        # Select highest profit combinations while respecting constraints
        selected_services = set()
        selected_providers_count = np.zeros(self.m)
        min_services_to_select = min(max(5, self.k // 4), self.k)

        for idx in flat_indices:
            i, j = np.unravel_index(idx, profit_matrix.shape)

            # Skip if profit is negative or negligible
            if profit_matrix[i, j] <= 0.1:
                continue

            # Set this combination to selected
            position[i, j] = 1.0
            selected_services.add(i)
            selected_providers_count[j] += 1

            # Check constraints after each selection
            if not self.check_constraints(position):
                # If constraints violated, undo this selection
                position[i, j] = 0.0
                selected_services.discard(i)
                selected_providers_count[j] -= 1
                continue

            # If we've selected enough services and all providers have assignments, we can stop
            if len(selected_services) >= min_services_to_select and np.all(selected_providers_count > 0):
                break

        # Ensure we have at least some selections even if profitability is low
        if np.sum(position) == 0:
            # Find the least unprofitable combinations
            for idx in flat_indices[:min_services_to_select]:
                i, j = np.unravel_index(idx, profit_matrix.shape)
                position[i, j] = 1.0

        # Update the solution
        solution.position = position
        solution.current_objectives = self.evaluate_objectives(position)

        return solution
