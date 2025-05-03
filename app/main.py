from app.services.compare import compare_algorithms
from app.utils import process_excel_file
import asyncio
import matplotlib.pyplot as plt
from typing import List

# Import the extended comparison function
from app.services.comparison_extension import compare_algorithms_extended, run_extended_comparison


async def main():
    # 1) Read your Excel into a CalculationRequest
    calc_req = await process_excel_file("test_excel_simple.xlsx")

    # 2) Choose what to run:
    run_standard_comparison = True
    run_provider_comparison = True
    provider_range = [2, 3, 4, 5]  # Range of providers to test

    # 3) Run standard comparison if requested
    if run_standard_comparison:
        fig = compare_algorithms(
            prices=calc_req.price,
            support_costs=calc_req.support_cost,
            daily_orders=calc_req.daily_orders,
            n_days=calc_req.n_days,
            num_providers=3,
            nsga2_pop=200,
            nsga2_gen=300,
        )
        # Save the figure
        fig.savefig("standard_comparison.png")
        plt.close(fig)

    # 4) Run extended comparison with different provider counts if requested
    if run_provider_comparison:
        results_df = run_extended_comparison(
            calc_req=calc_req,
            provider_range=provider_range
        )
        print("Extended comparison complete!")
        print("Results summary:")
        print(results_df.groupby(['num_providers', 'algorithm']).mean())


if __name__ == "__main__":
    asyncio.run(main())