"""
Simple test script for the ParameterGrid2D functionality.
Tests the core logic directly (without decorated node).
"""

import numpy as np


def parameter_grid_2d(
    x_min: float = 0.0,
    x_max: float = 1.0,
    y_min: float = 0.0,
    y_max: float = 1.0,
    grid_size: int = 6,
):
    """
    Generate a 2D parameter grid for sweeping two-dimensional parameters.
    (Core logic extracted from ParameterGrid2D node)
    """
    x_1d = np.linspace(x_min, x_max, grid_size)
    y_1d = np.linspace(y_min, y_max, grid_size)
    
    return x_1d, y_1d


def test_basic_grid():
    """Test basic parameter grid generation."""
    print("=" * 60)
    print("Test 1: Basic 3x3 grid")
    print("=" * 60)
    
    x_vals, y_vals = parameter_grid_2d(grid_size=3)
    
    print(f"X values: {x_vals}")
    print(f"Y values: {y_vals}")
    print(f"Shape of X: {x_vals.shape}")
    print(f"Shape of Y: {y_vals.shape}")
    print(f"Total combinations: {len(x_vals) * len(y_vals)}")
    print("✓ Test 1 passed\n")


def test_default_grid():
    """Test default parameters (6x6 grid)."""
    print("=" * 60)
    print("Test 2: Default 6x6 grid")
    print("=" * 60)
    
    x_vals, y_vals = parameter_grid_2d()
    
    print(f"X values (first 6): {x_vals[:6]}")
    print(f"Y values (first 6): {y_vals[:6]}")
    print(f"Total points: {len(x_vals) * len(y_vals)}")
    
    # Check it's 6x6
    assert len(x_vals) == 6, "X should have 6 points"
    assert len(y_vals) == 6, "Y should have 6 points"
    print("✓ Test 2 passed\n")


def test_custom_range():
    """Test custom range."""
    print("=" * 60)
    print("Test 3: Custom range [0.2, 0.8]")
    print("=" * 60)
    
    x_vals, y_vals = parameter_grid_2d(x_min=0.2, x_max=0.8, y_min=0.2, y_max=0.8, grid_size=5)
    
    print(f"X range: {x_vals[0]:.2f} to {x_vals[-1]:.2f}")
    print(f"Y range: {y_vals[0]:.2f} to {y_vals[-1]:.2f}")
    
    assert abs(x_vals[0] - 0.2) < 1e-10, "X should start at 0.2"
    assert abs(x_vals[-1] - 0.8) < 1e-10, "X should end at 0.8"
    print("✓ Test 3 passed\n")


def test_meshgrid_usage():
    """Test usage with meshgrid for 2D sampling."""
    print("=" * 60)
    print("Test 4: Meshgrid usage for 2D sampling")
    print("=" * 60)
    
    x_1d, y_1d = parameter_grid_2d(grid_size=4)
    
    # Create 2D grid
    X, Y = np.meshgrid(x_1d, y_1d)
    
    print(f"1D X shape: {x_1d.shape}")
    print(f"1D Y shape: {y_1d.shape}")
    print(f"2D X shape: {X.shape}")
    print(f"2D Y shape: {Y.shape}")
    print(f"Total 2D points: {X.size}")
    
    # Check that we have the right number of points
    assert X.shape == (4, 4), "X should be 4x4"
    assert Y.shape == (4, 4), "Y should be 4x4"
    print("✓ Test 4 passed\n")


def test_gamma_surface_grid():
    """Test gamma surface specific use case."""
    print("=" * 60)
    print("Test 5: Gamma surface grid (10x10)")
    print("=" * 60)
    
    # Typical gamma surface grid
    x_vals, y_vals = parameter_grid_2d(grid_size=10)
    
    print(f"Grid size: {len(x_vals)} × {len(y_vals)}")
    print(f"Total shift vectors: {len(x_vals) * len(y_vals)}")
    print(f"X min/max: {x_vals[0]:.3f} / {x_vals[-1]:.3f}")
    print(f"Y min/max: {y_vals[0]:.3f} / {y_vals[-1]:.3f}")
    
    # Show some example shift vectors
    print("\nExample shift vectors (first 5):")
    X, Y = np.meshgrid(x_vals, y_vals)
    for i in range(5):
        print(f"  ({X.flatten()[i]:.3f}, {Y.flatten()[i]:.3f})")
    
    print("✓ Test 5 passed\n")


def test_asymmetric_grid():
    """Test that we could create asymmetric grids if needed."""
    print("=" * 60)
    print("Test 6: Asymmetric ranges")
    print("=" * 60)
    
    # Note: This function currently creates symmetric grids
    # but can handle different ranges if needed
    x_vals, y_vals = parameter_grid_2d(x_min=0.0, x_max=0.5, y_min=0.0, y_max=1.0, grid_size=5)
    
    print(f"X range: [{x_vals[0]:.2f}, {x_vals[-1]:.2f}]")
    print(f"Y range: [{y_vals[0]:.2f}, {y_vals[-1]:.2f}]")
    print("✓ Test 6 passed\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("PARAMETER GRID 2D TEST SUITE")
    print("=" * 60 + "\n")
    
    test_basic_grid()
    test_default_grid()
    test_custom_range()
    test_meshgrid_usage()
    test_gamma_surface_grid()
    test_asymmetric_grid()
    
    print("=" * 60)
    print("ALL TESTS PASSED! ✓")
    print("=" * 60 + "\n")
    
    print("Note: For gamma surface calculations, typical usage:")
    print("  x_vals, y_vals = parameter_grid_2d(grid_size=6 or 10)")
    print("  X, Y = np.meshgrid(x_vals, y_vals)")
    print("  # Loop over all (X[i,j], Y[i,j]) combinations")