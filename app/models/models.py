from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class CalculationRequest(BaseModel):
    price: List[float]
    support_cost: List[float]
    daily_orders: List[List[float]]
    n_days: int


class CombinedMethodResponse(BaseModel):
    service_allocation: List[Dict[str, Any]]
    provider_analysis: List[Dict[str, Any]]
    financial_summary: Dict[str, float]
    pareto_front: List[List[float]]
    pareto_plot: Optional[str]
    allocation_heatmap: Optional[str]
    profit_bar_chart: Optional[str]
