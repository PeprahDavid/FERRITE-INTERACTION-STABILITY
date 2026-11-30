"""Fit matched nested validation protocols and calculate paired OOF uncertainty."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from composition import CHEMISTRY, groups_for_composition, metrics, normalize

SEED = 42
SHA256 = "d843d4018db7dbdb763af87a7fc16a629eb7386e49d25b7c947e623a5be27ea1"
ALPHAS = [.03, .1, .3, 1.]
RATIOS = [.5, .75, .9]
METHODS = ("LASSO", "Elastic Net")
PROCESSES = {"Chemistry": [], "Log rate": ["lnRc"], "Log rate + Pa": ["lnRc", "Pa"]}
PRIMARY = "Composition isolated"
PROTOCOLS = ("Observation stratified", "Raw-label grouped", "Normalized steel", PRIMARY)


def identities(data):
    normalized = normalize(data.Steel)
    profiles = pd.MultiIndex.from_frame(data[CHEMISTRY]).factorize()[0]
    components = groups_for_composition(normalized, profiles)
    return pd.DataFrame({"raw": data.Steel, "normalized": normalized,
                         "profile": profiles, "component": components})


def fold_indices(data, groups, count):
    if groups is None:
        strata = pd.qcut(data.Texp, 10, labels=False, duplicates="drop")
        return list(StratifiedKFold(count, shuffle=True, random_state=SEED).split(data, strata))
    return list(GroupKFold(count).split(data, groups=groups))


def splits(data, keys, protocol):
    group_field = dict(zip(PROTOCOLS, [None, "raw", "normalized", "component"]))[protocol]
    groups = keys[group_field].to_numpy() if group_field else None
    for fold, (train, test) in enumerate(fold_indices(data, groups, 5), 1):
        inner = fold_indices(data.iloc[train], None if groups is None else groups[train], 4)
        if group_field:
            assert not set(groups[train]) & set(groups[test])
            assert all(not set(groups[train[a]]) & set(groups[train[b]]) for a, b in inner)
        if protocol == PRIMARY:
            for a, b in [(train, test), *((train[a], train[b]) for a, b in inner)]:
                for column in ("normalized", "profile", "component"):
                    assert not set(keys[column].iloc[a]) & set(keys[column].iloc[b])
        yield fold, train, test, inner


def fitted_search(data, train, inner, method, degree, inputs):
    transformers = []
    if degree:
        transformers.append(("chemistry", PolynomialFeatures(
            degree, interaction_only=True, include_bias=False), CHEMISTRY))
    if inputs:
        transformers.append(("process", "passthrough", inputs))
    grid = {"reg__alpha": ALPHAS}
    if method == "LASSO":
        regressor = Lasso(tol=1e-3, max_iter=20_000)
    else:
        regressor = ElasticNet(tol=1e-3, max_iter=20_000)
        grid["reg__l1_ratio"] = RATIOS
    pipeline = make_pipeline(ColumnTransformer(transformers), StandardScaler(), regressor)
    pipeline.steps[-1] = ("reg", regressor)
    search = GridSearchCV(pipeline, grid, scoring="neg_root_mean_squared_error",
                          cv=inner, error_score="raise")
    search.fit(data.iloc[train], data.Texp.iloc[train])
    return search


def model_specs():
    yield "Mean baseline", 0, "Chemistry"
    for method in METHODS:
        yield method, 0, "Log rate"
        for degree in (1, 2, 3):
            for process in PROCESSES:
                yield method, degree, process


def overlap_rows(keys, protocol, fold, inner_fold, train, test):
    for scope in keys:
        shared = set(keys[scope].iloc[train]) & set(keys[scope].iloc[test])
        yield (protocol, fold, inner_fold, scope, len(shared),
               int(keys[scope].iloc[test].isin(shared).sum()), len(test))


def run(data, keys, output):
    predictions, scores, manifest, overlaps, tuning, coefficients = [], [], [], [], [], []
    for protocol in PROTOCOLS:
        for fold, train, test, inner in splits(data, keys, protocol):
            partitions = [(train, test), *((train[a], train[b]) for a, b in inner)]
            for i, (a, b) in enumerate(partitions):
                manifest.extend((protocol, fold, i, row) for row in b)
                overlaps.extend(overlap_rows(keys, protocol, fold, i, a, b))
            for method, degree, process in model_specs():
                tag = dict(protocol=protocol, fold=fold, method=method, degree=degree, process=process)
                if method == "Mean baseline":
                    model = DummyRegressor().fit(np.zeros((len(train), 1)), data.Texp.iloc[train])
                    pred = model.predict(np.zeros((len(test), 1)))
                    settings = {}
                else:
                    search = fitted_search(data, train, inner, method, degree, PROCESSES[process])
                    model = search.best_estimator_
                    pred = model.predict(data.iloc[test])
                    reg = model["reg"]
                    trans = model["columntransformer"]
                    scaler = model["standardscaler"]
                    feature_names = trans.get_feature_names_out()
                    original = reg.coef_ / scaler.scale_
                    intercept = reg.intercept_ - scaler.mean_ @ original
                    transformed = trans.transform(data.iloc[train])
                    np.testing.assert_allclose(scaler.mean_, transformed.mean(axis=0), atol=1e-10)
                    np.testing.assert_allclose(scaler.var_, transformed.var(axis=0), atol=1e-10)
                    np.testing.assert_allclose(
                        pred, trans.transform(data.iloc[test]) @ original + intercept, atol=1e-8, rtol=0)
                    settings = dict(alpha=reg.alpha, l1_ratio=getattr(reg, "l1_ratio", 1.0),
                                    train_cv_rmse=-search.best_score_, active=int((abs(reg.coef_) > 1e-8).sum()),
                                    candidate_slopes=len(reg.coef_))
                    for params, mean, rank, *fold_scores in zip(
                            search.cv_results_["params"], search.cv_results_["mean_test_score"],
                            search.cv_results_["rank_test_score"],
                            *(search.cv_results_[f"split{i}_test_score"] for i in range(len(inner)))):
                        tuning.append(dict(**tag, alpha=params["reg__alpha"],
                                           l1_ratio=params.get("reg__l1_ratio", 1.0),
                                           mean_cv_rmse=-mean, rank=rank,
                                           **{f"cv{i}_rmse": -v for i, v in enumerate(fold_scores, 1)}))
                    for name, a, b in zip(feature_names, reg.coef_, original):
                        coefficients.append(dict(**tag, term=name, standardized=a, original=b))
                    coefficients.append(dict(**tag, term="Intercept", standardized=reg.intercept_,
                                             original=intercept))
                y = data.Texp.iloc[test]
                scores.append(dict(**tag, **settings, n=len(test), **metrics(y, pred)))
                predictions.extend(dict(**tag, row=row, observed=obs, predicted=fit, component=group)
                                   for row, obs, fit, group in zip(test, y, pred, keys.component.iloc[test]))
            print(f"{protocol}, outer fold {fold} complete", flush=True)
    pred = pd.DataFrame(predictions)
    names = ["protocol", "method", "degree", "process"]
    pooled = pd.DataFrame([dict(zip(names, key), **metrics(rows.observed, rows.predicted))
                           for key, rows in pred.groupby(names, sort=False)])
    for name, frame in {
        "oof_predictions": pred, "pooled_metrics": pooled, "fold_metrics": pd.DataFrame(scores),
        "tuning_scores": pd.DataFrame(tuning), "coefficients": pd.DataFrame(coefficients),
        "fold_manifest": pd.DataFrame(manifest, columns=["protocol", "fold", "inner_fold", "row"]),
        "fold_overlap": pd.DataFrame(overlaps, columns=[
            "protocol", "fold", "inner_fold", "identity", "shared", "affected", "n"]),
    }.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    bootstrap(pred, keys).to_csv(output / "paired_bootstrap.csv", index=False)


def bootstrap(pred, keys, draws=5000):
    """Resample whole components; retain paired OOF predictions and refit no models."""
    rng = np.random.default_rng(SEED + 1)
    components, index = np.unique(keys.component.to_numpy(), return_inverse=True)
    counts = rng.multinomial(len(components), np.full(len(components), 1 / len(components)), size=draws)
    n = np.bincount(index)
    y = pred.loc[(pred.protocol == PRIMARY) & (pred.method == "Mean baseline")].sort_values("row").observed
    centered = y.to_numpy() - y.mean()
    total_n = counts @ n
    sst = counts @ np.bincount(index, weights=centered ** 2) - (
        counts @ np.bincount(index, weights=centered)) ** 2 / total_n
    assert np.all(sst > 0)
    primary = pred.loc[pred.protocol == PRIMARY]
    by_model = {}
    for spec, rows in primary.groupby(["method", "degree", "process"]):
        rows = rows.sort_values("row")
        assert np.array_equal(rows.row, np.arange(len(keys)))
        residual = rows.observed.to_numpy() - rows.predicted.to_numpy()
        sse = counts @ np.bincount(index, weights=residual ** 2)
        sae = counts @ np.bincount(index, weights=abs(residual))
        by_model[spec] = (metrics(rows.observed, rows.predicted),
                          dict(RMSE=np.sqrt(sse / total_n), MAE=sae / total_n, R2=1 - sse / sst))
    contrasts = []
    for method in METHODS:
        for process in ("Chemistry", "Log rate"):
            contrasts.extend([
                ("Pairs minus main", (method, 2, process), (method, 1, process)),
                ("Triads minus pairs", (method, 3, process), (method, 2, process)),
            ])
        for degree in (1, 2, 3):
            contrasts.extend([
                ("Log rate minus chemistry", (method, degree, "Log rate"), (method, degree, "Chemistry")),
                ("Pa added to log rate", (method, degree, "Log rate + Pa"), (method, degree, "Log rate")),
            ])
        contrasts.append(("Pairs plus log rate minus log rate only",
                          (method, 2, "Log rate"), (method, 0, "Log rate")))
    for process in ("Chemistry", "Log rate"):
        for degree in (1, 2, 3):
            contrasts.append(("Elastic Net minus LASSO", ("Elastic Net", degree, process),
                              ("LASSO", degree, process)))
    results = []
    for label, a, b in contrasts:
        actual_a, boot_a = by_model[a]
        actual_b, boot_b = by_model[b]
        for score in ("RMSE", "MAE", "R2"):
            lower, upper = np.quantile(boot_a[score] - boot_b[score], [.025, .975])
            results.append((label, *a, *b, score, actual_a[score] - actual_b[score], lower, upper,
                            draws, len(components)))
    return pd.DataFrame(results, columns=["contrast", "method_a", "degree_a", "process_a", "method_b",
                                          "degree_b", "process_b", "metric", "estimate", "low", "high",
                                          "draws", "components"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fingerprint = sha256(args.dataset.read_bytes()).hexdigest()
    if fingerprint != SHA256:
        parser.error("dataset does not match the audited original CSV")
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.dataset, dtype={"Steel": str})
    keys = identities(data)
    keys.rename_axis("row").to_csv(args.output / "identity_crosswalk.csv")
    sizes = keys.groupby("component").agg(rows=("raw", "size"), raw_labels=("raw", "nunique"),
                                          normalized_ids=("normalized", "nunique"),
                                          exact_profiles=("profile", "nunique")).reset_index()
    sizes.to_csv(args.output / "component_sizes.csv", index=False)
    summary = dict(rows=len(data), fields=len(data.columns), raw_labels=keys.raw.nunique(),
                   normalized_labels=keys.normalized.nunique(), profiles=keys.profile.nunique(),
                   components=keys.component.nunique(), largest_component_rows=int(sizes.rows.max()),
                   largest_component_ids=int(sizes.normalized_ids.max()),
                   normalized_ids_with_multiple_profiles=int(keys.groupby("normalized").profile.nunique().gt(1).sum()),
                   profiles_shared_across_normalized_ids=int(keys.groupby("profile").normalized.nunique().gt(1).sum()),
                   missing=int(data.isna().sum().sum()), exact_duplicate_rows=int(data.duplicated().sum()),
                   log_max_abs_difference=float(abs(np.log(data.Rc) - data.lnRc).max()))
    (args.output / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    versions = {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib"]}
    (args.output / "environment.json").write_text(json.dumps(
        dict(python=sys.version, dataset_sha256=fingerprint, packages=versions), indent=2) + "\n")
    run(data, keys, args.output)


if __name__ == "__main__":
    main()
