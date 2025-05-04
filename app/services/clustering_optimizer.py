# app/services/clustering_optimizer.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from scipy.stats import kendalltau
from typing import List, Tuple, Dict, Any


class ClusteringOptimizer:
    def __init__(
            self,
            price: List[float],
            support_cost: List[float],
            daily_orders: List[List[float]],
            n_days: int,
            num_providers: int = 5,
            eps: float = 0.8,
            min_samples: int = 1,
            log_progress: bool = True
    ):
        self.price = np.array(price)
        self.support_cost = np.array(support_cost)
        self.daily_orders = np.array(daily_orders)
        self.n_days = n_days
        self.num_providers = num_providers
        self.eps = eps
        self.min_samples = min_samples
        self.log_progress = log_progress

        self.k = len(self.price)
        self.m = num_providers

        # Initialize service statistics
        self._compute_service_stats()

    def _compute_service_stats(self):
        """Compute expected profit and risk for each service"""
        self.expected_profit = []
        self.risk = []

        for i in range(self.k):
            # Calculate expected profit
            total_profit = 0
            profits = []

            for day in range(self.n_days):
                daily_profit = self.daily_orders[day][i] * (self.price[i] - self.support_cost[i])
                total_profit += daily_profit
                profits.append(daily_profit)

            expected_profit = total_profit / self.n_days

            # Calculate risk (standard deviation)
            if len(profits) > 1:
                risk = np.std(profits)
            else:
                risk = 0.0

            self.expected_profit.append(expected_profit)
            self.risk.append(risk)

    def optimize(self) -> List[Tuple[float, float]]:
        """
        Run the clustering optimization and return Pareto front points
        Returns: List of (IT_company_profit, provider_profit) tuples
        """
        # Create DataFrame with service statistics
        df_stats = pd.DataFrame({
            'service_id': range(self.k),
            'expected_profit': self.expected_profit,
            'risk': self.risk
        })

        # Create feature matrix for clustering
        X = df_stats[['expected_profit', 'risk']].values

        # Apply DBSCAN clustering
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        clusters = dbscan.fit_predict(X_scaled)
        df_stats['cluster'] = clusters

        if self.log_progress:
            print(f"[Clustering] Found {len(np.unique(clusters))} clusters")

        # Calculate cluster assessments
        cluster_assessment = df_stats.groupby('cluster').agg(
            total_expected_profit=('expected_profit', 'sum'),
            total_risk=('risk', 'sum'),
            n_services=('expected_profit', 'count')
        ).reset_index()

        # Generate allocations for each cluster
        pareto_front = []

        for idx, cluster_info in cluster_assessment.iterrows():
            cluster_id = cluster_info['cluster']
            cluster_services = df_stats[df_stats['cluster'] == cluster_id]['service_id']

            # Create multiple allocation strategies for each cluster
            strategies = self._generate_allocation_strategies(cluster_services, cluster_info)

            for strategy in strategies:
                it_profit, provider_profit = self._evaluate_strategy(strategy)
                pareto_front.append((it_profit, provider_profit))

        # Filter for Pareto-optimal solutions
        pareto_front = self._filter_pareto_front(pareto_front)

        if self.log_progress:
            print(f"[Clustering] Generated {len(pareto_front)} Pareto optimal solutions")

        return pareto_front

    def _generate_allocation_strategies(self, cluster_services, cluster_info):
        """Generate different allocation strategies for a cluster"""
        strategies = []

        # Strategy 1: Allocate all services to one provider
        for provider in range(self.m):
            strategy = np.zeros((self.k, self.m))
            for service in cluster_services:
                strategy[service, provider] = 1.0
            strategies.append(strategy)

        # Strategy 2: Distribute services among providers
        if len(cluster_services) >= self.m:
            strategy = np.zeros((self.k, self.m))
            services_per_provider = len(cluster_services) // self.m

            for i, service in enumerate(cluster_services):
                provider = i % self.m
                strategy[service, provider] = 1.0
            strategies.append(strategy)

        # Strategy 3: High-profit services to different providers
        sorted_services = sorted(cluster_services,
                                 key=lambda s: self.expected_profit[s],
                                 reverse=True)
        strategy = np.zeros((self.k, self.m))

        for i, service in enumerate(sorted_services):
            provider = i % self.m
            strategy[service, provider] = 1.0
        strategies.append(strategy)

        return strategies

    def _evaluate_strategy(self, strategy: np.ndarray) -> Tuple[float, float]:
        """Evaluate a strategy and return IT company profit and provider profit"""
        it_profit = 0.0
        provider_profits = np.zeros(self.m)

        for i in range(self.k):
            for j in range(self.m):
                if strategy[i, j] > 0:
                    # Calculate IT company profit
                    avg_orders = np.mean(self.daily_orders[:, i])
                    discount_rate = 0.05 * j  # Simple discount model
                    base_profit = (self.price[i] - self.support_cost[i]) * avg_orders
                    discounted_profit = base_profit * (1 - discount_rate)
                    it_profit += discounted_profit

                    # Calculate provider profit
                    provider_revenue = self.price[i] * avg_orders * 0.95
                    provider_cost = self.support_cost[i] * avg_orders * 0.7
                    provider_profits[j] += (provider_revenue - provider_cost)

        # Return total provider profit
        return max(1.0, it_profit), max(1.0, np.sum(provider_profits))

    def _filter_pareto_front(self, solutions: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Filter to keep only non-dominated solutions"""
        if not solutions:
            return []

        pareto_front = []

        for i, sol1 in enumerate(solutions):
            dominated = False
            for j, sol2 in enumerate(solutions):
                if i != j:
                    # Check if sol2 dominates sol1
                    if (sol2[0] >= sol1[0] and sol2[1] >= sol1[1]) and \
                            (sol2[0] > sol1[0] or sol2[1] > sol1[1]):
                        dominated = True
                        break

            if not dominated:
                pareto_front.append(sol1)

        return pareto_front


def run_clustering_optimizer(
        price: List[float],
        support_cost: List[float],
        daily_orders: List[List[float]],
        n_days: int,
        num_providers: int = 5,
        eps: float = 0.8,
        min_samples: int = 1,
        log_progress: bool = True
) -> List[Tuple[float, float]]:
    """Run the clustering optimization"""
    optimizer = ClusteringOptimizer(
        price=price,
        support_cost=support_cost,
        daily_orders=daily_orders,
        n_days=n_days,
        num_providers=num_providers,
        eps=eps,
        min_samples=min_samples,
        log_progress=log_progress
    )

    return optimizer.optimize()