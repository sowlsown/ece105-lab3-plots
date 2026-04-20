# Sensor Plot Generation

A small utility that generates synthetic temperature sensor data and saves publication-quality plots (scatter, histogram, box plot) as PNG files.

## Installation

1. Activate the conda environment named `ece105`:

   conda activate ece105

2. Install required packages with conda or mamba:

   conda install numpy matplotlib

   or

   mamba install numpy matplotlib

(If you prefer, you can also use pip inside the activated environment: `pip install numpy matplotlib`.)

## Usage

Run the script from the repository root:

```
python generate_plots.py
```

To use a different random seed:

```
python generate_plots.py --seed 223
```

## Example output

The script saves three PNG files in the current directory:

- `scatter.png` — scatter plot of Sensor A and Sensor B readings versus time (temperature in °C). Each sensor is colored separately and a legend is included.
- `histogram.png` — overlaid histogram (30 bins, alpha=0.5) showing the empirical distributions of the two sensors.
- `boxplot.png` — side-by-side box plots comparing Sensor A and Sensor B, with a dashed horizontal line marking the combined mean.

These images are rendered at 150 DPI and suitable for inclusion in reports or slides.

## AI tools used and disclosure

(Placeholder) Describe which AI tools assisted in creating or editing repository files, and include any relevant prompts or interactions. Replace this paragraph with the appropriate disclosure.
