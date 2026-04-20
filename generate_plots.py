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

def plot_scatter(sensor_a, sensor_b, timestamps, ax):
    """Draw scatter plot of two sensors on an existing Axes.

    Parameters
    ----------
    sensor_a : array-like, shape (200,)
        Temperature readings from Sensor A (°C). Will be converted to
        numpy.ndarray with dtype float64.
    sensor_b : array-like, shape (200,)
        Temperature readings from Sensor B (°C). Will be converted to
        numpy.ndarray with dtype float64.
    timestamps : array-like, shape (200,)
        Time values in seconds corresponding to each reading. Converted to
        numpy.ndarray with dtype float64.
    ax : matplotlib.axes.Axes
        The Axes object to draw into. This function modifies the Axes in
        place and returns None.

    Returns
    -------
    None
        The function modifies ``ax`` in place and returns None.
    """
    import numpy as _np

    # Convert inputs to expected numpy arrays/dtypes
    sensor_a = _np.asarray(sensor_a, dtype=_np.float64)
    sensor_b = _np.asarray(sensor_b, dtype=_np.float64)
    timestamps = _np.asarray(timestamps, dtype=_np.float64)

    # Basic sanity checks to match notebook expectations
    if sensor_a.shape != (200,) or sensor_b.shape != (200,) or timestamps.shape != (200,):
        raise ValueError("sensor_a, sensor_b, and timestamps must each have shape (200,)")

    # Plot points for both sensors
    ax.scatter(timestamps, sensor_a, color='tab:blue', alpha=0.75, s=40, label='Sensor A (°C)')
    ax.scatter(timestamps, sensor_b, color='tab:orange', alpha=0.75, s=40, label='Sensor B (°C)')

    # Labels, title, legend, grid
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Temperature (°C)')
    ax.set_title('Sensor A & B Readings over Time')
    ax.legend()
    ax.grid(alpha=0.3)

    # No explicit return; modifies ax in place
    return None