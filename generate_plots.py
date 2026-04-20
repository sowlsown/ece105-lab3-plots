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

def plot_histogram(sensor_a, sensor_b, ax, bins=30):
    """Draw an overlaid histogram of two sensors on an existing Axes.

    Parameters
    ----------
    sensor_a : array-like, shape (200,)
        Temperature readings from Sensor A (°C). Converted to numpy.float64.
    sensor_b : array-like, shape (200,)
        Temperature readings from Sensor B (°C). Converted to numpy.float64.
    ax : matplotlib.axes.Axes
        The Axes object to draw into. Modified in place.
    bins : int or sequence, optional
        Number of histogram bins or bin edges (default: 30).

    Returns
    -------
    None
        The function modifies ``ax`` in place and returns None.
    """
    import numpy as _np

    sensor_a = _np.asarray(sensor_a, dtype=_np.float64)
    sensor_b = _np.asarray(sensor_b, dtype=_np.float64)

    if sensor_a.shape != (200,) or sensor_b.shape != (200,):
        raise ValueError("sensor_a and sensor_b must each have shape (200,)")

    ax.hist(sensor_a, bins=bins, alpha=0.5, label='Sensor A', color='tab:blue')
    ax.hist(sensor_b, bins=bins, alpha=0.5, label='Sensor B', color='tab:orange')

    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('Count')
    ax.set_title('Overlaid histogram of Sensor A and Sensor B')
    ax.legend()
    ax.grid(alpha=0.3)

    return None


def plot_boxplot(sensor_a, sensor_b, ax):
    """Draw side-by-side box plots of two sensors on an existing Axes.

    Parameters
    ----------
    sensor_a : array-like, shape (200,)
        Temperature readings from Sensor A (°C). Converted to numpy.float64.
    sensor_b : array-like, shape (200,)
        Temperature readings from Sensor B (°C). Converted to numpy.float64.
    ax : matplotlib.axes.Axes
        The Axes object to draw into. Modified in place.

    Returns
    -------
    None
        The function modifies ``ax`` in place and returns None.
    """
    import numpy as _np

    sensor_a = _np.asarray(sensor_a, dtype=_np.float64)
    sensor_b = _np.asarray(sensor_b, dtype=_np.float64)

    if sensor_a.shape != (200,) or sensor_b.shape != (200,):
        raise ValueError("sensor_a and sensor_b must each have shape (200,)")

    overall_mean = float(_np.mean(_np.concatenate([sensor_a, sensor_b])))

    bp = ax.boxplot([sensor_a, sensor_b], labels=['Sensor A', 'Sensor B'], patch_artist=True,
                    boxprops=dict(facecolor='lightblue', color='black'), medianprops=dict(color='red'))

    ax.set_ylabel('Temperature (deg C)')
    ax.set_title('Box plot — Sensor A vs Sensor B')
    ax.axhline(overall_mean, color='gray', linestyle='--', linewidth=1,
               label=f'Overall mean = {overall_mean:.2f} °C')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    return None

# Create main() that generates data, creates a 1x3 subplot figure,
# calls each plot function, adjusts layout, and saves as sensor_analysis.png
# at 150 DPI with tight bounding box.

def main(seed='0337'):
    """Generate data and save a 2×2 grid with scatter, histogram, and boxplot.

    Parameters
    ----------
    seed : int or str, optional
        Seed passed to generate_data. Default is the notebook seed string
        ``'0337'`` (interpreted by generate_data as octal for backward
        compatibility).

    Returns
    -------
    None
    """
    import matplotlib.pyplot as plt
    import numpy as _np

    # Generate data
    sensor_a, sensor_b, timestamps = generate_data(seed)

    # Create a 2x2 grid
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    axs = axs.flatten()

    # Top-left: scatter
    plot_scatter(sensor_a, sensor_b, timestamps, axs[0])

    # Top-right: histogram
    plot_histogram(sensor_a, sensor_b, axs[1], bins=30)

    # Bottom-left: boxplot
    plot_boxplot(sensor_a, sensor_b, axs[2])

    # Bottom-right: summary statistics
    mean_a = float(_np.mean(sensor_a))
    mean_b = float(_np.mean(sensor_b))
    std_a = float(_np.std(sensor_a, ddof=1))
    std_b = float(_np.std(sensor_b, ddof=1))
    combined_mean = float(_np.mean(_np.concatenate([sensor_a, sensor_b])))

    stats_text = (
        f"Summary statistics\n\n"
        f"Sensor A — mean: {mean_a:.2f} °C, std (n-1): {std_a:.2f} °C\n"
        f"Sensor B — mean: {mean_b:.2f} °C, std (n-1): {std_b:.2f} °C\n"
        f"Combined mean: {combined_mean:.2f} °C\n"
    )
    axs[3].axis('off')
    axs[3].text(0.01, 0.99, stats_text, va='top', ha='left', fontsize=10, family='monospace')

    # Layout and save
    plt.tight_layout()
    out_name = 'sensor_analysis.png'
    fig.savefig(out_name, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved {out_name}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Generate sensor plots and save PNGs')
    parser.add_argument('--seed', default='0337', help='Seed for RNG (int or string).')
    args = parser.parse_args()
    main(args.seed)
