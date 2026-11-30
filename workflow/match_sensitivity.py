"""Summarize the stability comparison on subsamples attaining exact size matches."""
import argparse
from pathlib import Path

import pandas as pd


def run(results):
    runs = pd.read_csv(results / "stability_runs.csv")
    counts = pd.read_csv(results / "matched_counts.csv")
    keys = ["process", "fold", "replicate"]
    exact = counts.loc[counts.matched_minus_lasso.eq(0), keys]
    kept = runs.merge(exact, on=keys, validate="many_to_one")
    by_term = kept.groupby(["process", "variant", "term"]).agg(
        draws=("selected", "size"), selected=("selected", "sum"),
        positive=("positive", "sum"), negative=("negative", "sum")).reset_index()
    by_term["frequency"] = by_term.selected / by_term.draws
    by_term["majority_sign_fraction"] = (
        by_term[["positive", "negative"]].max(axis=1) / by_term.selected.where(by_term.selected.ne(0)))
    by_term.to_csv(results / "exact_match_stability.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    run(parser.parse_args().results)
