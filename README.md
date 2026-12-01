# Ferrite Interaction Stability

Research companion for Paper 01, an independent study of ferrite-onset temperature in multicomponent steels.

> Peprah, D. K. (2026). Predictive Generalizability and Interaction Stability in Ferrite-Onset Temperature Modelling of Multicomponent Steels: A Composition-Isolated Comparison of LASSO and Elastic Net Regression. Manuscript prepared for journal submission.

The manuscript has not been accepted or published.

## Research objective and methods

The study asks whether three-way chemistry interactions improve ferrite-onset predictions for held-out steel compositions and whether interaction selection persists at matched sparsity. It compares LASSO and Elastic Net with main interaction (individual elemental terms), two-way interaction, and three-way interaction, with and without additive log cooling rate. The primary evaluation uses five outer folds and four grouped tuning folds per outer training set. Connected composition components jointly isolate normalized steel identifiers and exact chemistry profiles. Paired bootstrap intervals resample components with predictions held fixed.

The best pooled out-of-fold RMSE among the primary wider-grid models was **22.54 °C** for the two-way interaction LASSO model plus additive log cooling rate. Adding log cooling rate to the two-way interaction models reduced RMSE by **6.58–6.68 °C** with observation weighting and **5.05–5.11 °C** with equal-component weighting. The two-way interaction models had lower wider-grid RMSE point estimates in all assessed contrasts. Six of eight paired 95% intervals included zero, including all four equal-component contrasts.

The comparisons are internal to the historical archive. Bootstrap intervals condition on fixed predictions and omit model-refitting uncertainty. Recurrent selections and coefficient signs describe the fitted models. Evidence for metallurgical causation or transfer to new experimental sources would require additional validation.

## Check the frozen results without training

The verified environment uses Python 3.12.7 and the versions in [requirements.txt](requirements.txt) and [environment.json](environment.json). Run from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum --check FROZEN_AGGREGATES.sha256
MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
python workflow/render_main.py /path/to/new-figure-output
```

The tests use synthetic inputs and saved aggregates. The figure command renders the three main plots from existing CSVs. It does not access the historical data or fit models. Retained artwork includes aggregate figures only. Supplementary point-level prediction and residual plots remain in the private research archive.

## Authorized end-to-end reproduction

The optional command below is for an authorized independent replication using the checksum-matched original CSV and a new private output path outside this repository. It fits models and writes restricted intermediates such as validation assignments and held-out predictions. The wrapper verifies the input before fitting. It reconstructs the new archived-grid and wider-grid workflows. Historical Figure H1, its source table, and the inherited notebook remain in the private research archive. The workflow here is limited to Paper 01’s revised analyses.

```bash
./reproduce_authorized.sh --fit '/authorized/path/CCT-TFS syyskuu Henry.csv' '/private/path/new-paper01-run'
```

Generated archived-grid tables are under `archived/` and expanded-grid tables are under `tables/` in the private output directory. Compare their aggregate fields with this repository’s `results/`. Keep inputs and outputs that contain individual observations or predictions within authorized storage. The runtime does not download the dataset.

## Data access, rights and AI use

Peprah’s 2021 KNUST MPhil thesis attributes the 1,272-observation export to the University of Oulu and cites [Martin et al. (2021)](https://doi.org/10.1007/s11663-020-01991-w) and [Miettinen et al. (2019)](https://doi.org/10.1007/s11663-019-01698-7). [Miettinen et al. (2021)](https://doi.org/10.1007/s11663-021-02130-9) documents the related CCT atlas lineage. Public author-uploaded files in [STEEL-PROJECT](https://github.com/PeprahDavid/STEEL-PROJECT/blob/master/FERRITE/CCT-TFS%20syyskuu%20Henry.csv) and [MACHINE-LEARNING](https://github.com/PeprahDavid/MACHINE-LEARNING/blob/master/INTERACTIONS/CCT-TFS%20syyskuu%20Henry.csv) match the historical table apart from line endings. The archive provenance, redistribution authority and an authorized editorial access route remain unresolved. The [MIT licence](LICENSE) applies only to eligible original source code. It grants no rights to the historical data, results, figures, manuscripts or external dependencies. See [provenance and third-party notices](THIRD_PARTY_NOTICES.md).

OpenAI Codex assisted with analysis code, verification, plotting scripts, provenance checks and manuscript preparation. OpenAI ChatGPT was used in an independent pre-submission review of the prior numerical package. Historical model identifiers and tool versions could not be verified. Results and figures derive from executable statistical and plotting code. The author has reviewed and approved the manuscript and accepts responsibility for its contents.
