from app.services.compare import compare_algorithms
from app.utils import process_excel_file
import asyncio
import matplotlib.pyplot as plt

async def main():
    # 1) Read your Excel into a CalculationRequest
    calc_req = await process_excel_file("test_excel_simple.xlsx")
    # 2) Run comparison
    fig = compare_algorithms(
        prices        = calc_req.price,
        support_costs = calc_req.support_cost,
        daily_orders  = calc_req.daily_orders,
        n_days        = calc_req.n_days,
        num_providers = 3,
        nsga2_pop     = 100,
        nsga2_gen     = 200,
    )
    # 3) Show or save
    plt.show()
    # or fig.savefig("comparison.png")

if __name__ == "__main__":
    asyncio.run(main())
