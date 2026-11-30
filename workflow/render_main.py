"""Render the three main figures from the bundled aggregates without model fitting."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from figures import Figures
import summarize

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory for derived plots")
    args = parser.parse_args()
    args.output.mkdir()
    results = ROOT / "results"
    summarize.FIGURES = args.output
    summarize.figures(pd.read_csv(results / "scores.csv"), pd.read_csv(results / "rmse_contrasts.csv"))
    Figures(results, args.output).frequency()


if __name__ == "__main__":
    main()
