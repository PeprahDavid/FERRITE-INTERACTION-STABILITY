"""Replay the archived composition-isolated boundaries and expand regularization."""
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, enet_path
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import validate as v

OUTPUT = Path(os.environ.get("FERRITE_OUTPUT", "results"))
ARCHIVE = Path(os.environ.get("FERRITE_ARCHIVE", "results"))
DATA = Path(os.environ.get("FERRITE_INPUT", "authorized-input-required.csv"))
KEY = ["protocol", "method", "degree", "process"]
ALPHAS = sorted(set(np.geomspace(.003, 30, 17).round(12)) | set(v.ALPHAS), reverse=True)
RATIOS = [.05, .1, .25, .5, .75, .9, .95, .99]
TOL = 1e-4
MAX_ITER = 500_000


def design(data, train, test, degree, process):
    columns = []
    if degree:
        columns.append(("chemistry", PolynomialFeatures(degree, interaction_only=True,
                                                         include_bias=False), v.CHEMISTRY))
    if v.PROCESSES[process]:
        columns.append(("process", "passthrough", v.PROCESSES[process]))
    transform = ColumnTransformer(columns)
    x = transform.fit_transform(data.iloc[train])
    scaler = StandardScaler().fit(x)
    return scaler.transform(x), scaler.transform(transform.transform(data.iloc[test]))


def score(predictions):
    rows = predictions.assign(squared_error=lambda df: (df.observed - df.predicted)**2)
    pooled = rows.groupby(KEY).apply(
        lambda frame: pd.Series(v.metrics(frame.observed, frame.predicted)), include_groups=False)
    components = rows.groupby(KEY + ["component"]).squared_error.agg(["mean", "size"]).reset_index()
    components = components.rename(columns={"mean": "component_mse", "size": "n"})
    equal = np.sqrt(components.groupby(KEY).component_mse.mean()).rename("equal_RMSE")
    return pooled.join(equal).reset_index(), components


def fit(data, keys, archive, manifest):
    predictions = {grid: [archive[archive.method == "Mean baseline"]] for grid in ("narrow", "wide")}
    candidates, selected = [], []
    for fold, train, test, inner in v.splits(data, keys, v.PRIMARY):
        partitions = [test, *(train[b] for _, b in inner)]
        for i, rows in enumerate(partitions):
            expected = manifest.loc[(manifest.fold == fold) & (manifest.inner_fold == i), "row"]
            np.testing.assert_array_equal(rows, expected)
        for method, degree, process in v.model_specs():
            if method == "Mean baseline":
                continue
            tag = dict(protocol=v.PRIMARY, method=method, degree=degree, process=process, fold=fold)
            ratios = [1.] if method == "LASSO" else RATIOS
            scores = []
            for split, (a, b) in enumerate(inner, 1):
                x, z = design(data, train[a], train[b], degree, process)
                y = data.Texp.iloc[train[a]].to_numpy()
                centered = y - y.mean()
                limit = TOL * np.mean(centered**2)
                for ratio in ratios:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        alpha, coef, gap, iterations = enet_path(
                            np.asfortranarray(x), centered, l1_ratio=ratio, alphas=ALPHAS,
                            tol=TOL, max_iter=MAX_ITER, return_n_iter=True)
                    residual = data.Texp.iloc[train[b]].to_numpy()[:, None] - (z @ coef + y.mean())
                    rmse = np.sqrt(np.mean(residual**2, axis=0))
                    for penalty, error, g, n in zip(alpha, rmse, gap, iterations):
                        scores.append(dict(**tag, split=split, alpha=penalty, l1_ratio=ratio,
                                           rmse=error, dual_gap=g, gap_limit=limit, iterations=n))
            scores = pd.DataFrame(scores)
            assert np.isfinite(scores.select_dtypes("number")).all().all()
            scores["converged"] = scores.dual_gap <= scores.gap_limit * 1.001
            candidates.append(scores)
            tuning = scores.groupby(["alpha", "l1_ratio"]).rmse.mean()
            x, z = design(data, train, test, degree, process)
            y = data.Texp.iloc[train]
            for grid in predictions:
                eligible = tuning
                if grid == "narrow":
                    mask = tuning.index.get_level_values("alpha").isin(v.ALPHAS)
                    mask &= tuning.index.get_level_values("l1_ratio").isin(
                        [1.] if method == "LASSO" else v.RATIOS)
                    eligible = tuning[mask]
                alpha, ratio = eligible.idxmin()
                winner = scores[(scores.alpha == alpha) & (scores.l1_ratio == ratio)]
                assert winner.converged.all(), (tag, grid, alpha, ratio)
                model = ElasticNet(alpha=alpha, l1_ratio=ratio, tol=TOL, max_iter=MAX_ITER).fit(x, y)
                tighter = ElasticNet(alpha=alpha, l1_ratio=ratio, tol=TOL/100, max_iter=MAX_ITER).fit(x, y)
                predicted = model.predict(z)
                assert np.isfinite(predicted).all()
                selected.append(dict(**tag, grid=grid, alpha=alpha, l1_ratio=ratio,
                                     inner_rmse=eligible.min(), active=int((abs(model.coef_) > 1e-8).sum()),
                                     dual_gap=model.dual_gap_, gap_limit=TOL * np.var(y),
                                     iterations=model.n_iter_, tighter_gap=tighter.dual_gap_,
                                     tighter_iterations=tighter.n_iter_,
                                     max_tighter_prediction_delta=abs(predicted-tighter.predict(z)).max()))
                predictions[grid].append(pd.DataFrame(dict(
                    **tag, row=test, observed=data.Texp.iloc[test].to_numpy(), predicted=predicted,
                    component=keys.component.iloc[test].to_numpy())))
        print(f"Outer fold {fold} complete", flush=True)
    return ({grid: pd.concat(parts, ignore_index=True) for grid, parts in predictions.items()},
            pd.concat(candidates, ignore_index=True), pd.DataFrame(selected))


def main():
    assert sha256(DATA.read_bytes()).hexdigest() == v.SHA256
    data = pd.read_csv(DATA, dtype={"Steel": str})
    keys = v.identities(data)
    archive = pd.read_csv(ARCHIVE / "oof_predictions.csv").query("protocol == @v.PRIMARY")
    manifest = pd.read_csv(ARCHIVE / "fold_manifest.csv").query("protocol == @v.PRIMARY")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        predictions, candidates, selected = fit(data, keys, archive, manifest)
    frames, component_frames = [], []
    for grid, pred in {"archived": archive, **predictions}.items():
        summary, components = score(pred)
        frames.append(summary.assign(grid=grid))
        component_frames.append(components.assign(grid=grid))
        if grid != "archived":
            pred.to_csv(OUTPUT / f"{grid}_oof_predictions.csv", index=False)
            v.bootstrap(pred, keys).to_csv(OUTPUT / f"{grid}_paired_bootstrap.csv", index=False)
    for name, frame in {"scores": pd.concat(frames), "component_errors": pd.concat(component_frames),
                        "candidate_diagnostics": candidates, "selected_settings": selected}.items():
        frame.to_csv(OUTPUT / f"{name}.csv", index=False)
    (OUTPUT / "environment.json").write_text(json.dumps({
        "python": sys.version, "dataset_sha256": v.SHA256,
        **{name: version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib")}
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
