"""Render the final manuscript figures directly from saved analysis results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from validate import METHODS, PRIMARY, PROTOCOLS

COLORS = ("#216786", "#ad4e30", "#697143", "#756b9d")
TERM_EXAMPLES = ("C Si Mn", "C Mn Mo", "C Mn Al", "Si Ni ppmB", "Si Al ppmB",
                 "Si Mo Cu", "Cr Mo Ni", "C Mn Cu")
VARIANTS = ("LASSO", "Elastic Net", "Elastic Net matched")
SHORT_PROTOCOLS = ("Observation\nstratified", "Raw label", "Normalized ID", "Composition\nisolated")
ORDER = {0: "No chemistry", 1: "Main effects", 2: "Through pairs", 3: "Through triads"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.labelcolor": "#172b36",
                     "savefig.facecolor": "white"})

class Figures:
    def __init__(self, results, output):
        self.results = results
        self.output = output
        output.mkdir(exist_ok=True, parents=True)
        self.metrics = self.read("pooled_metrics")
        self.primary = self.metrics[self.metrics.protocol.eq(PRIMARY)]
        self.stability = self.read("stability_summary")

    def read(self, name):
        return pd.read_csv(self.results / f"{name}.csv", keep_default_na=False, na_values=[""])

    def save(self, fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(self.output / f"{name}.{ext}", dpi=320, bbox_inches="tight")
        plt.close(fig)

    def grouping(self):
        counts = self.read("component_sizes").rows.value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(5.6, 3.0), layout="constrained")
        ax.bar(counts.index, counts.values, color=COLORS[0])
        ax.set(xlabel="Number of observations in component", ylabel="Number of components",
               xticks=counts.index)
        self.save(fig, "F01_component_sizes")

    def overlap(self):
        rows = self.read("fold_overlap").query("identity in ['normalized', 'profile', 'component']").copy()
        rows["level"] = np.where(rows.inner_fold.eq(0), "Outer", "Inner")
        pooled = rows.groupby(["level", "protocol", "identity"])[["affected", "n"]].sum()
        fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0), sharey=True, layout="constrained")
        for level, ax in zip(("Outer", "Inner"), axes):
            values = ((pooled.affected / pooled.n).loc[level].unstack() * 100).loc[list(PROTOCOLS)]
            for i, (field, label) in enumerate(zip(
                    ("normalized", "profile", "component"), ("Normalized ID", "Exact profile", "Component"))):
                ax.bar(np.arange(4) + (i - 1) * .23, values[field], width=.22, label=label, color=COLORS[i])
            ax.set(title=f"{level} validation", xticks=range(4), xticklabels=SHORT_PROTOCOLS)
        axes[0].set_ylabel("Validation rows with overlap (%)")
        axes[-1].legend(frameon=False, fontsize=8)
        self.save(fig, "F02_fold_overlap")

    def protocols(self):
        fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0), sharey=True, layout="constrained")
        rows = self.metrics.query("process == 'Chemistry' and degree > 0")
        for ax, method in zip(axes, METHODS):
            mat = rows[rows.method.eq(method)].pivot(index="protocol", columns="degree", values="RMSE")
            for d, color in zip(range(1, 4), COLORS):
                ax.plot(range(4), mat.loc[list(PROTOCOLS), d], marker="o", color=color, label=ORDER[d])
            ax.set(title=method, xticks=range(4), xticklabels=SHORT_PROTOCOLS)
        axes[0].set_ylabel("Pooled out-of-fold RMSE (°C)")
        axes[1].legend(frameon=False, fontsize=8)
        self.save(fig, "F03_protocol_comparison")

    def processing(self):
        fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.2), sharey=True, layout="constrained")
        for ax, method in zip(axes, METHODS):
            rows = self.primary[self.primary.method.eq(method)]
            for process, color, marker in zip(("Chemistry", "Log rate", "Log rate + Pa"),
                                               COLORS, ("o", "s", "^")):
                subset = rows[rows.process.eq(process)].sort_values("degree")
                label = {"Chemistry": "Chemistry only", "Log rate": "Log Rc",
                         "Log rate + Pa": "Log Rc + Pa (sensitivity)"}[process]
                ax.plot(subset.degree, subset.RMSE, label=label, color=color, marker=marker,
                        linestyle="--" if process == "Log rate + Pa" else "-")
            ax.set(title=method, xticks=range(4), xticklabels=[ORDER[i] for i in range(4)])
        axes[0].set_ylabel("Pooled out-of-fold RMSE (°C)")
        axes[1].legend(loc="upper right", fontsize=8, frameon=False)
        self.save(fig, "F06_process_sensitivity")

    def intervals(self):
        summary = self.read("paired_bootstrap").query("metric == 'RMSE' and method_a == method_b")
        selection = [
            ("Pairs minus main", 2, "Chemistry", "Pairs − main, chemistry"),
            ("Triads minus pairs", 3, "Chemistry", "Triads − pairs, chemistry"),
            ("Triads minus pairs", 3, "Log rate", "Triads − pairs, with log rate"),
            ("Log rate minus chemistry", 2, "Log rate", "Add log rate to pairs"),
            ("Pa added to log rate", 2, "Log rate + Pa", "Add Pa to pairs + log rate"),
        ]
        fig, ax = plt.subplots(figsize=(7.1, 3.6), layout="constrained")
        for i, (label, degree, process, _) in enumerate(selection):
            sub = summary[(summary.contrast == label) & (summary.degree_a == degree) &
                          (summary.process_a == process)].set_index("method_a")
            for j, method in enumerate(METHODS):
                row = sub.loc[method]
                y = i + (j - .5) * .30
                ax.hlines(y, row.low, row.high, color=COLORS[j], linewidth=1.2)
                ax.plot(row.estimate, y, "o", color=COLORS[j], label=method if i == 0 else None)
        ax.axvline(0, color=".5", linestyle="--", linewidth=.8)
        ax.set(yticks=range(len(selection)), yticklabels=[x[-1] for x in selection],
               xlabel="Difference in pooled RMSE (°C), 95% component-bootstrap interval")
        ax.invert_yaxis()
        ax.legend(frameon=False)
        self.save(fig, "F07_paired_contrasts")

    def frequency(self):
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.1), sharey=True, layout="constrained")
        matrix = None
        for ax, process in zip(axes, ("Chemistry", "Log rate")):
            table = self.stability[self.stability.process.eq(process)].pivot(
                index="term", columns="variant", values="frequency").loc[list(TERM_EXAMPLES), list(VARIANTS)]
            matrix = ax.imshow(table, vmin=0, vmax=1, cmap="cividis", aspect="auto")
            for i, row in enumerate(table.to_numpy()):
                for j, value in enumerate(row):
                    ax.text(j, i, f"{value:.0%}", ha="center", va="center", color="white" if value < .5 else "#202020")
            ax.set(title="Chemistry only" if process == "Chemistry" else "Chemistry + log rate",
                   xticks=range(3), xticklabels=["LASSO", "Elastic Net", "Matched EN"],
                   yticks=range(len(TERM_EXAMPLES)), yticklabels=[display_term(t) for t in TERM_EXAMPLES])
        fig.colorbar(matrix, ax=axes, label="Selection frequency", shrink=.75)
        self.save(fig, "F08_selection_frequencies")

    def signs(self):
        fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.3), sharey=True, layout="constrained")
        for ax, process in zip(axes, ("Chemistry", "Log rate")):
            for i, variant in enumerate(VARIANTS):
                r = self.stability.query("variant == @variant and process == @process and selected > 0")
                ax.scatter(r.frequency, r.majority_sign_fraction, label=variant,
                           s=20, alpha=.58, color=COLORS[i], marker=("o", "s", "^")[i])
            ax.set(title="Chemistry only" if process == "Chemistry" else "Chemistry + log rate",
                   xlabel="Selection frequency", xlim=(-.03, 1.03), ylim=(.47, 1.03))
        axes[0].set_ylabel("Majority-sign fraction when selected")
        axes[1].legend(frameon=False, fontsize=8)
        self.save(fig, "F09_sign_consistency")

    def sizes(self):
        frame = self.read("stability_fits")
        fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.1), sharey=True, layout="constrained")
        for ax, process in zip(axes, ("Chemistry", "Log rate")):
            rows = frame[frame.process.eq(process)]
            box = ax.boxplot([rows[rows.variant.eq(variant)].active for variant in VARIANTS],
                             tick_labels=["LASSO", "Elastic Net", "Matched EN"], patch_artist=True,
                             medianprops={"color": "#172b36"})
            for patch, c in zip(box["boxes"], COLORS):
                patch.set_facecolor(c)
                patch.set_alpha(.55)
            ax.set(title="Chemistry only" if process == "Chemistry" else "Chemistry + log rate")
        axes[0].set_ylabel("Number of active slopes")
        self.save(fig, "F10_model_sparsity")

    def overlap_sets(self):
        frame = self.read("paired_jaccard")
        fig, ax = plt.subplots(figsize=(6.1, 3.1), layout="constrained")
        bins = np.linspace(0, 1, 16)
        for i, process in enumerate(("Chemistry", "Log rate")):
            for variant, style in zip(VARIANTS[1:], ("-", "--")):
                r = frame.query("variant == @variant and process == @process")
                ax.hist(r.jaccard, bins=bins, histtype="step", linestyle=style, linewidth=1.55,
                        color=COLORS[i], label=f"{process}, {'matched' if variant.endswith('matched') else 'tuned'}")
        ax.set(xlabel="Paired LASSO–Elastic Net triad-set Jaccard similarity", ylabel="Subsamples")
        ax.legend(frameon=False, fontsize=8)
        self.save(fig, "F11_selection_set_overlap")

    def nested(self):
        frame = self.read("fold_metrics").query("protocol == @PRIMARY and process == 'Chemistry' and degree in [2, 3]")
        by_degree = frame.pivot(index=["fold", "method"], columns="degree", values="RMSE")
        difference = (by_degree[2] - by_degree[3]).unstack()
        fig, ax = plt.subplots(figsize=(6.5, 3.2), layout="constrained")
        for i, method in enumerate(METHODS):
            ax.bar(difference.index + (i - .5) * .34, difference[method], width=.32,
                   label=method, color=COLORS[i])
        ax.axhline(0, color=".4", linewidth=.8)
        ax.set(xlabel="Composition-isolated outer fold", xticks=difference.index,
               ylabel="Pairwise minus three-way RMSE (°C)")
        ax.legend(frameon=False)
        self.save(fig, "F12_composition_isolated_fold_differences")

def display_term(term):
    return " × ".join(term.replace("ppmB", "B").split())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figures", type=Path)
    args = parser.parse_args()
    f = Figures(args.results, args.figures)
    for plot in (f.grouping, f.overlap, f.protocols, f.processing, f.intervals,
                 f.frequency, f.signs, f.sizes, f.overlap_sets, f.nested):
        plot()

if __name__ == "__main__":
    main()
