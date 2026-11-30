"""Compare fixed-penalty and draw-level sparsity-matched triad selection."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import enet_path
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from validate import CHEMISTRY, METHODS, PRIMARY, SEED, SHA256, sha256

REPLICATES = 80
FRACTION = .8
ACTIVE = 1e-8
VARIANTS = ("LASSO", "Elastic Net", "Elastic Net matched")


def signed_path(z, y, ratio, penalties):
    # Center y to match the unpenalized-intercept objective with centered predictors.
    order = np.sort(np.unique(np.asarray(penalties)))[::-1]
    values, coeffs, gaps, iterations = enet_path(
        np.asfortranarray(z), y - y.mean(), l1_ratio=ratio, alphas=order,
        tol=1e-3, max_iter=20_000, return_n_iter=True)
    return values, coeffs, gaps, np.asarray(iterations)


def run(data, output):
    keys = pd.read_csv(output / "identity_crosswalk.csv", keep_default_na=False)
    manifest = pd.read_csv(output / "fold_manifest.csv")
    settings = pd.read_csv(output / "fold_metrics.csv").query(
        "protocol == @PRIMARY and degree == 3 and process in ['Chemistry', 'Log rate']")
    outer = manifest.query("protocol == @PRIMARY and inner_fold == 0")
    expander = PolynomialFeatures(3, interaction_only=True, include_bias=False).fit(data[CHEMISTRY])
    chemistry = expander.transform(data[CHEMISTRY])
    triads = np.flatnonzero(expander.powers_.sum(axis=1) == 3)
    names = expander.get_feature_names_out(CHEMISTRY)
    rng = np.random.default_rng(SEED + 2)
    fits, terms, draws, sets = [], [], [], []
    for fold, group in outer.groupby("fold"):
        test = group.row.to_numpy()
        train = np.flatnonzero(~data.index.isin(test))
        components = np.unique(keys.component.iloc[train])
        assert not set(components) & set(keys.component.iloc[test])
        subsamples = []
        for replicate in range(1, REPLICATES + 1):
            picked = rng.choice(components, int(FRACTION * len(components)), replace=False)
            indices = train[keys.component.iloc[train].isin(picked)]
            subsamples.append(indices)
            draws.extend((fold, replicate, group) for group in sorted(picked))
        for process, design in [("Chemistry", chemistry), ("Log rate", np.column_stack((chemistry, data.lnRc)))]:
            rules = settings[(settings.fold == fold) & (settings.process == process)].set_index("method")
            lasso_alpha = rules.loc["LASSO", "alpha"]
            en_alpha, ratio = rules.loc["Elastic Net", ["alpha", "l1_ratio"]]
            for replicate, indices in enumerate(subsamples, 1):
                z = StandardScaler().fit_transform(design[indices])
                y = data.Texp.to_numpy()[indices]
                _, lasso, gap, iterations = signed_path(z, y, 1.0, [lasso_alpha])
                lasso = lasso[:, 0]
                target = np.count_nonzero(abs(lasso) > ACTIVE)
                # Tune neither outcome nor validation score here. Choose the closest training-only size.
                null_penalty = np.max(abs(z.T @ (y - y.mean()))) / (len(y) * ratio)
                path = np.r_[np.geomspace(.01, max(4., 1.001 * null_penalty), 121), en_alpha]
                alphas, en, en_gaps, en_iterations = signed_path(z, y, ratio, path)
                counts = np.count_nonzero(abs(en) > ACTIVE, axis=0)
                matched = np.lexsort((abs(np.log(alphas / en_alpha)), abs(counts - target)))[0]
                # A single-alpha fit mirrors the cold start of the tuned LASSO fit.
                _, en_tuned, tuned_gap, tuned_iterations = signed_path(z, y, ratio, [en_alpha])
                candidates = [(lasso_alpha, 1.0, lasso, gap[0], iterations[0]),
                              (en_alpha, ratio, en_tuned[:, 0], tuned_gap[0], tuned_iterations[0]),
                              (alphas[matched], ratio, en[:, matched], en_gaps[matched], en_iterations[matched])]
                active_sets = []
                for variant, (alpha, rho, beta, dual_gap, n_iter) in zip(VARIANTS, candidates):
                    selected = abs(beta) > ACTIVE
                    chosen = selected[triads]
                    active_sets.append(chosen)
                    fits.append((fold, process, replicate, variant, alpha, rho, len(indices),
                                 int(selected.sum()), int(chosen.sum()), dual_gap, n_iter))
                    terms.extend((fold, process, replicate, variant, names[i], beta[i], selected[i])
                                 for i in triads)
                for variant, chosen in zip(VARIANTS[1:], active_sets[1:]):
                    union = (active_sets[0] | chosen).sum()
                    jaccard = (active_sets[0] & chosen).sum() / union if union else 1.
                    sets.append((fold, process, replicate, variant, jaccard))
        print(f"Stability, outer training fold {fold} complete", flush=True)
    fit_table = pd.DataFrame(fits, columns=[
        "fold", "process", "replicate", "variant", "alpha", "l1_ratio", "n", "active",
        "active_triads", "dual_gap", "iterations"])
    term_table = pd.DataFrame(terms, columns=[
        "fold", "process", "replicate", "variant", "term", "coefficient", "selected"])
    term_table["positive"] = term_table.selected & term_table.coefficient.gt(0)
    term_table["negative"] = term_table.selected & term_table.coefficient.lt(0)
    term_table["active_coefficient"] = term_table.coefficient.where(term_table.selected)
    count_table = fit_table.pivot(index=["fold", "process", "replicate"], columns="variant", values="active")
    count_table["matched_minus_lasso"] = count_table[VARIANTS[2]] - count_table[VARIANTS[0]]
    for name, frame in {
        "stability_fits": fit_table,
        "stability_runs": term_table,
        "stability_draws": pd.DataFrame(draws, columns=["fold", "replicate", "component"]),
        "matched_counts": count_table.reset_index(),
        "paired_jaccard": pd.DataFrame(sets, columns=["fold", "process", "replicate", "variant", "jaccard"]),
    }.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    for name, group_by in [("stability_by_fold", ["fold", "process", "variant", "term"]),
                           ("stability_summary", ["process", "variant", "term"])]:
        summary = term_table.groupby(group_by).agg(
            draws=("selected", "size"), selected=("selected", "sum"),
            positive=("positive", "sum"), negative=("negative", "sum"),
            median_active_beta=("active_coefficient", "median")).reset_index()
        summary["frequency"] = summary.selected / summary.draws
        summary["majority_sign_fraction"] = summary[["positive", "negative"]].max(axis=1).div(
            summary.selected.where(summary.selected.ne(0)))
        summary.to_csv(output / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if sha256(args.dataset.read_bytes()).hexdigest() != SHA256:
        parser.error("dataset does not match the audited original CSV")
    run(pd.read_csv(args.dataset), args.output)
