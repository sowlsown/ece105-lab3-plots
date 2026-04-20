"""Generate publication-quality sensor data visualizations.

This script creates synthetic temperature sensor data using NumPy
and produces scatter, histogram, and box plot visualizations saved
as PNG files.

Usage
-----
    python generate_plots.py
"""

# Create a function generate_data(seed) that returns sensor_a, sensor_b,
# and timestamps arrays with the same parameters as in the notebook.
# Use NumPy-style docstring with Parameters and Returns sections.

import numpy as np


def generate_data(seed):
    """Generate synthetic temperature data for two sensors.

    Parameters
    ----------
    seed : int or str
        Seed for the random number generator. If an int is provided it is
        passed directly to NumPy's Generator. If a string beginning with a
        leading zero is provided (for example ``'0337'``), it is interpreted
        as an octal literal for backward compatibility with the notebook
        (``'0337'`` -> octal 337 -> decimal 223). Other string values are
        converted to int using base 10.

    Returns
    -------
    sensor_a : numpy.ndarray, shape (200,), dtype float64
        Samples drawn from a normal distribution with mean 25.0 and std 3.0.
    sensor_b : numpy.ndarray, shape (200,), dtype float64
        Samples drawn from a normal distribution with mean 27.0 and std 4.5.
    timestamps : numpy.ndarray, shape (200,), dtype float64
        Evenly spaced timestamps from 0 to 10 seconds (inclusive).
    """
    # Normalize/interpret seed
    if isinstance(seed, str):
        # Interpret strings that look like an octal literal (leading '0') as octal
        if seed.startswith('0') and seed != '0':
            seed_val = int(seed, 8)
        else:
            seed_val = int(seed)
    else:
        seed_val = int(seed)

    rng = np.random.default_rng(seed_val)
    n = 200

    # timestamps: evenly spaced from 0 to 10 seconds
    timestamps = np.linspace(0.0, 10.0, num=n, dtype=np.float64)

    # sensor readings with required dtypes
    sensor_a = rng.normal(loc=25.0, scale=3.0, size=n).astype(np.float64)
    sensor_b = rng.normal(loc=27.0, scale=4.5, size=n).astype(np.float64)

    return sensor_a, sensor_b, timestamps

