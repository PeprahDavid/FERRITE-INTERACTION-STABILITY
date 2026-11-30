"""Build the paired sensitivity tables and manuscript figures."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze import ARCHIVE, KEY, OUTPUT, v

FIGURES = OUTPUT.parent / "figures"
CORE = ["Chemistry", "Log rate"]


def summarize():
    scores = pd.read_csv(OUTPUT / "scores.csv")
    comparison = scores.pivot(index=KEY, columns="grid", values=["RMSE", "MAE", "R2", "equal_RMSE"])
    comparison.columns = ["_".join(x) for x in comparison.columns]
    for metric in ("RMSE", "MAE", "R2", "equal_RMSE"):
        comparison[f"{metric}_wide_minus_archived"] = comparison[f"{metric}_wide"] - comparison[f"{metric}_archived"]
        comparison[f"{metric}_wide_minus_narrow"] = comparison[f"{metric}_wide"] - comparison[f"{metric}_narrow"]
    comparison.reset_index().to_csv(OUTPUT / "grid_comparison.csv", index=False)

    archive = pd.read_csv(ARCHIVE / "oof_predictions.csv")
    predictions = {"archived": archive.loc[archive.protocol == v.PRIMARY],
                   **{grid: pd.read_csv(OUTPUT / f"{grid}_oof_predictions.csv") for grid in ("wide", "narrow")}}
    fold_rows = []
    for grid, prediction in predictions.items():
        for key, part in prediction.groupby([*KEY, "fold"]):
            squared = (part.observed - part.predicted)**2
            fold_rows.append(dict(zip([*KEY, "fold"], key), grid=grid, n=len(part),
                                  components=part.component.nunique(),
                                  equal_RMSE=np.sqrt(squared.groupby(part.component).mean().mean()),
                                  **v.metrics(part.observed, part.predicted)))
    pd.DataFrame(fold_rows).to_csv(OUTPUT / "fold_scores.csv", index=False)

    errors = pd.read_csv(OUTPUT / "component_errors.csv")
    spec = ["method", "degree", "process"]
    errors = errors.pivot(index=["grid", *spec], columns="component", values="component_mse")
    counts = np.random.default_rng(v.SEED + 1).multinomial(
        errors.shape[1], np.full(errors.shape[1], 1 / errors.shape[1]), size=5000)
    boot = np.sqrt(errors.to_numpy() @ counts.T / errors.shape[1])
    samples = dict(zip(errors.index, boot))
    means = np.sqrt(errors.mean(axis=1))
    pairs = {"archived": pd.read_csv(ARCHIVE / "paired_bootstrap.csv"),
             **{grid: pd.read_csv(OUTPUT / f"{grid}_paired_bootstrap.csv") for grid in ("wide", "narrow")}}
    rows = []
    for grid, contrasts in pairs.items():
        for r in contrasts.query("metric == 'RMSE'").itertuples():
            a = (grid, r.method_a, r.degree_a, r.process_a)
            b = (grid, r.method_b, r.degree_b, r.process_b)
            low, high = np.quantile(samples[a] - samples[b], [.025, .975])
            rows.append(dict(grid=grid, contrast=r.contrast, method_a=r.method_a, degree_a=r.degree_a,
                             process_a=r.process_a, method_b=r.method_b, degree_b=r.degree_b,
                             process_b=r.process_b, equal_estimate=means[a]-means[b],
                             equal_low=low, equal_high=high, pooled_estimate=r.estimate,
                             pooled_low=r.low, pooled_high=r.high, draws=5000, components=errors.shape[1]))
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(OUTPUT / "rmse_contrasts.csv", index=False)
    return scores, contrasts


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(scores, contrasts):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    colors = {"archived": "#586579", "wide": "#007C83"}
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.75), layout="constrained")
    for ax, method in zip(axes, v.METHODS):
        for grid, color in colors.items():
            for process, linestyle in zip(CORE, ("-", "--")):
                subset = scores.query("method == @method and grid == @grid and process == @process and degree > 0")
                ax.plot(subset.degree, subset.RMSE, marker="o", color=color, linestyle=linestyle,
                        label=f"{grid.capitalize()} · {process.lower()}")
        ax.set(title=method, xticks=[1, 2, 3], xticklabels=["Main", "Pairs", "Triads"], ylim=(20, 33))
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Pooled RMSE (°C)")
    axes[1].legend(frameon=False, fontsize=8, loc="center right")
    save(fig, "F01_grid_and_process")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True, layout="constrained")
    rows = [(m, p) for m in v.METHODS for p in CORE]
    for ax, metric, title in zip(axes, ("pooled", "equal"), ("Observation weighted", "Equal component weighted")):
        for i, (method, process) in enumerate(rows):
            for (grid, color), offset in zip(colors.items(), [-.12, .12]):
                r, = contrasts.query("grid == @grid and contrast == 'Triads minus pairs' and "
                                     "method_a == @method and process_a == @process").itertuples()
                center, low, high = [getattr(r, f"{metric}_{name}") for name in ("estimate", "low", "high")]
                ax.errorbar(center, i+offset, xerr=[[center-low], [high-center]], fmt="o",
                            capsize=3, color=color, label=grid.capitalize() if i == 0 else None)
        ax.axvline(0, lw=1, color="#666666")
        ax.set(title=title, xlabel="Three-way minus pairwise RMSE (°C)", xlim=(-2.2, 3.4))
        ax.grid(axis="x", alpha=.22)
    axes[0].set_yticks(range(len(rows)), [f"{m} · {p.lower()}" for m, p in rows])
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "F02_paired_interaction_contrasts")


if __name__ == "__main__":
    figures(*summarize())
