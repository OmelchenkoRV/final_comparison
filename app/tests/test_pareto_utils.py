# app/tests/test_pareto_utils.py
import os
import sys

import numpy as np
import pandas as pd

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Import the functions from pareto_utils
from app.utils.pareto_utils import calculate_convergence_rate, calculate_igd, calculate_mse, output_dir


def test_calculate_mse():
    """Test the calculate_mse function"""
    front1 = [(1.0, 2.0), (3.0, 4.0)]
    front2 = [(1.1, 2.1), (3.1, 4.1)]
    mse = calculate_mse(front1, front2)
    print(f"MSE between fronts: {mse}")
    assert mse > 0 and mse < 0.1, f"MSE should be small but positive, got {mse}"

    # Test with empty fronts
    empty_front = []
    mse_empty = calculate_mse(empty_front, front2)
    print(f"MSE with empty front: {mse_empty}")
    assert mse_empty == float("inf"), f"MSE with empty front should be inf, got {mse_empty}"


def test_calculate_igd():
    """Test the calculate_igd function"""
    front1 = np.array([(1.0, 2.0), (3.0, 4.0)])
    front2 = np.array([(1.1, 2.1), (3.1, 4.1)])
    igd = calculate_igd(front1, front2)
    print(f"IGD between fronts: {igd}")
    assert igd > 0 and igd < 0.2, f"IGD should be small but positive, got {igd}"

    # Test with empty fronts
    empty_front = np.array([])
    igd_empty = calculate_igd(empty_front, front2)
    print(f"IGD with empty front: {igd_empty}")
    assert igd_empty == float("inf"), f"IGD with empty front should be inf, got {igd_empty}"


def test_calculate_convergence_rate():
    """Test the calculate_convergence_rate function"""
    # Test with increasing hypervolume history
    hypervolume_history = [10, 20, 30, 40, 50]
    rate = calculate_convergence_rate(hypervolume_history)
    print(f"Convergence rate with increasing hypervolume: {rate}")
    assert rate > 0 and rate <= 1.0, f"Convergence rate should be between 0 and 1, got {rate}"

    # Test with empty history
    empty_history = []
    rate_empty = calculate_convergence_rate(empty_history)
    print(f"Convergence rate with empty history: {rate_empty}")
    assert rate_empty == 0.0, f"Convergence rate with empty history should be 0.0, got {rate_empty}"


def test_output_dir():
    """Test that the output directory exists"""
    print(f"Output directory: {output_dir}")
    assert os.path.exists(output_dir), f"Output directory {output_dir} does not exist"
    assert os.path.isdir(output_dir), f"Output directory {output_dir} is not a directory"


if __name__ == "__main__":
    print("Testing pareto_utils.py...")
    test_calculate_mse()
    test_calculate_igd()
    test_calculate_convergence_rate()
    test_output_dir()
    print("All tests passed!")
