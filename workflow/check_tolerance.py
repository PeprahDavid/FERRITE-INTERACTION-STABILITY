"""Measure performance sensitivity to a 100-fold tighter refit tolerance."""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet

from analyze import DATA, KEY, MAX_ITER, OUTPUT, TOL, design, score, v


def main():
    data = pd.read_csv(DATA, dtype={"Steel": str})
    keys = v.identities(data)
    splits = {fold: (train, test) for fold, train, test, _ in v.splits(data, keys, v.PRIMARY)}
    fits = pd.read_csv(OUTPUT / "selected_settings.csv")
    scores = pd.read_csv(OUTPUT / "scores.csv")
    results = []
    for grid, selected in fits.groupby("grid"):
        pred = pd.read_csv(OUTPUT / f"{grid}_oof_predictions.csv")
        rebuilt = pred.copy()
        for r in selected.itertuples():
            train, test = splits[r.fold]
            x, z = design(data, train, test, r.degree, r.process)
            subset = ((rebuilt.fold == r.fold) & (rebuilt.method == r.method) &
                      (rebuilt.degree == r.degree) & (rebuilt.process == r.process))
            np.testing.assert_array_equal(rebuilt.loc[subset, "row"], test)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model = ElasticNet(alpha=r.alpha, l1_ratio=r.l1_ratio, tol=TOL/100,
                                   max_iter=MAX_ITER).fit(x, data.Texp.iloc[train])
            new = model.predict(z)
            np.testing.assert_allclose(
                abs(new - pred.loc[subset, "predicted"]).max(), r.max_tighter_prediction_delta, atol=1e-10)
            rebuilt.loc[subset, "predicted"] = new
        tight, _ = score(rebuilt)
        original = scores.query("grid == @grid")
        paired = original.merge(tight, on=KEY, suffixes=("_standard", "_tight"))
        for metric in ("RMSE", "equal_RMSE", "MAE", "R2"):
            paired[f"{metric}_tight_minus_standard"] = paired[f"{metric}_tight"] - paired[f"{metric}_standard"]
        results.append(paired)
    pd.concat(results).to_csv(OUTPUT / "refit_tolerance_comparison.csv", index=False)


if __name__ == "__main__":
    main()
