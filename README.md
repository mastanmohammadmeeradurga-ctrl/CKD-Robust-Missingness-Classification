# CKD Robust Missingness Classification

**Synthetic CKD classification with missingness-augmented gradient boosting and controlled robustness evaluation**

This repository preserves the original CKD research notebook, seven experiment bundles, synthetic datasets, trained models, numerical results, figures, and statistical analyses. It follows the research progression from an XGBoost + ADASYN baseline to missingness-augmented, constraint-guided gradient boosting and paired ablation tests.

**All distributed data are synthetic. These experiments do not validate CKD diagnosis in patients.** Original research artifacts are preserved byte-for-byte; new documentation explains provenance, execution, and limitations.

## Start here: download, extract, and view results

1. Choose **Code > Download ZIP** on this repository, or clone it using the command below. On Windows, right-click the downloaded ZIP and choose **Extract All**.
2. The [archives](archives/) folder contains the **seven original experiment ZIPs**. To inspect an original bundle, open its GitHub page, choose **Download raw file**, then **Extract All**. Some ZIPs contain an extra enclosing folder.
3. Open CSV files in Excel or pandas, PNG figures in an image viewer, and JSON summaries in a text editor. Results can be read without training or loading model files.
4. For the final missingness comparison, start with [mean accuracy](experiments/Stage_7/mean_accuracy_by_missingness.csv), [all cohort-level results](experiments/Stage_7/all_models_all_cohorts.csv), and [paired confidence intervals and McNemar/Holm tests](experiments/Stage_7/paired_accuracy_CI_McNemar_Holm.csv).
5. Open [mastan-sir.ipynb](notebooks/mastan-sir.ipynb) in Kaggle or Jupyter for the original program. Read the [cell-order and path instructions](documentation/REPRODUCIBILITY.md) before running it.

```bash
git clone https://github.com/mastanmohammadmeeradurga-ctrl/CKD-Robust-Missingness-Classification.git
cd CKD-Robust-Missingness-Classification
```

## Research problem and objectives

CKD-related classification may encounter missing measurements, class imbalance, and uncertain transfer across datasets. The project evaluates classification, calibration, validation-only threshold selection, independent synthetic cohorts, missingness robustness, and the contributions of augmentation, constraints, ensembling, and logistic blending. It also preserves SHAP explanations of fitted components. The goal is a transparent computational comparison; clinical effectiveness and methodological novelty are not established by these simulations.

## Data and provenance

The three supplied source CSVs each contain 100,000 simulated records, with eleven raw demographic/biomarker/comorbidity inputs and a synthetic binary CKD label. Stage 1 uses seed 42 and a different simulator from the outcome-first independent benchmark (seed 20261127). Stages 1–3 share the earlier synthetic test records; the benchmark reserves 64,000 training, 16,000 validation, and 20,000 test records. Stages 5–7 exclude the old benchmark test partition and evaluate fresh generated cohorts.

See [dataset documentation](datasets/documentation/README.md) for paths, fields, provenance, and unavailable raw cohort snapshots. No real patient dataset is included. The dataset used for the supplied manuscript's original 86.37% accuracy is unavailable and has not been recovered.

## Baseline and proposed approach

The manuscript-style baseline combines feature preparation, engineered creatinine/BUN and blood-pressure features, scaling, fold-restricted ADASYN, and XGBoost. ADASYN resamples training data only. It does not generate independent patient evidence. In Stage 1's distribution the CKD class is not the minority, so oversampling must not be described as necessarily targeting CKD.

The later approach augments training records with independently masked measurements (8% and 18%), fits regularized XGBoost components with limited monotonic constraints (creatinine +1, BUN +1, eGFR -1), ensembles three bags, and blends their probabilities with regularized logistic regression (0.65 ensemble + 0.35 logistic). Seven specified laboratory/blood-pressure fields are masked during robustness evaluation. Stage 7 computes derived features after masking, aligns masks across models, freezes thresholds on clean validation data, and tests at 0%, 10%, 20%, and 30% missingness. Component constraints and SHAP must not be attributed automatically to the complete blend.

## Architecture

![Original manuscript Figure 1: training and evaluation workflow](paper/figures/paper_figure1_workflow.png)

This is the original Figure 1 extracted from page 4 of the supplied manuscript, *Interpretable Ensemble Learning for Chronic Kidney Disease Classification Using XGBoost, ADASYN, and SHAP on Large-Scale Synthetic Clinical Data*. It shows the baseline's development/test separation, fold-restricted resampling, XGBoost selection, and post-hoc SHAP. It does **not** depict the subsequent Stage 6/7 missingness extension described above. The PDF was excluded at the owner's request; Word and LaTeX sources were not supplied. See [paper assets](paper/README.md).

## Experiment stages

| Bundle | Purpose and preserved evidence |
|---|---|
| [Stage 1](experiments/Stage_1/) | Initial 100,000-record simulation; baseline comparisons, feature/ADASYN ablations, grid search, SHAP, fitted pipeline. Source: master notebook cell 1. |
| [Stage 2](experiments/Stage_2/) | Regularized GPU tuning, validation candidate/threshold selection, XGBoost/logistic blending, same-test comparison. Source: master notebook cell 3. |
| [Stage 3](experiments/Stage_3/) | Calibration selection, sensitivity-oriented operating points, reliability/ROC/PR figures, exploratory paired bootstrap. Source: master notebook cells 4/5. |
| [Independent benchmark](experiments/Independent_Benchmark/) | New outcome-first simulation, five-fold CV, validation selection, held-out and new-seed/noisy cohorts. This is the fourth bundle; no separate Stage 4 archive was supplied. |
| [Stage 5](experiments/Stage_5/) | Development-only cross-fitted stacking/blend candidates; logistic regression selected on validation; three fresh synthetic cohorts and paired significance. |
| [Stage 6](experiments/Stage_6/) | Missingness augmentation, constrained three-bag XGBoost/logistic blend, robustness-weighted validation selection, paired tests and disagreement diagnostics. |
| [Stage 7](experiments/Stage_7/) | Eight controlled configurations A–H, aligned missingness masks, frozen validation thresholds, three fresh cohorts, paired bootstrap and exact McNemar/Holm tests. |

The original [10-cell master notebook](notebooks/mastan-sir.ipynb) includes the source for all stages and duplicate Stage 3/Stage 7 cells. Four separately archived standalone programs/notebooks are retained for the independent benchmark and Stages 5–7. The [execution guide](documentation/REPRODUCIBILITY.md) explains these differences.

## Main results from supplied files

The following entries preserve the meaning of their respective evaluation protocols; results across different generators are not paired improvements.

| Experiment / model | Evaluation | Accuracy (%) | ROC-AUC |
|---|---|---:|---:|
| Stage 1 full XGBoost + ADASYN + features | 20,000 earlier synthetic test records | 69.595 | 0.7663727103398663 |
| Stage 2 selected 0.25 XGB / 0.75 LR blend | Same previously examined test records | 69.485 | 0.7694268301324405 |
| Stage 3 primary sensitivity policy | Same exploratory test records; threshold 0.386 | 68.455 | 0.7694181191475975 |
| Benchmark manuscript-style XGB + ADASYN | New benchmark held-out test | 94.325 | 0.9866025289221826 |
| Benchmark validation-selected logistic regression | Same new benchmark held-out test | 94.315 | 0.9876878787729356 |
| Stage 5 validation-selected logistic regression | Fresh cohort new_seed_A | 94.320 | 0.9866975019519756 |

Sources: [Stage 1 summary](experiments/Stage_1/experiment_summary.json), [Stage 2 comparison](experiments/Stage_2/stage1_vs_stage2_same_test.csv), [Stage 3 summary](experiments/Stage_3/stage3_summary.json), [benchmark test comparison](experiments/Independent_Benchmark/heldout_test_comparison.csv), and [Stage 5 cohort results](experiments/Stage_5/independent_cohort_comparison.csv).

The supplied manuscript reports **86.37% accuracy and 0.9425 ROC-AUC** on its original dataset. Those are paper-reported figures, **not reproduced results from the archived Stage 1 run**. The Stage 1 summary explicitly records `source_paper_results_reproduced: false`. No direct superiority claim over the manuscript follows from using a new simulator.

### Accuracy at 0%, 10%, 20%, and 30% missingness

Accuracy percentages below are converted from the existing [Stage 7 mean table](experiments/Stage_7/mean_accuracy_by_missingness.csv), rounded to four decimals. The original full-precision CSV is unchanged. These are equal-weight means across **all three 20,000-record synthetic cohorts**, including the exploratory increased-noise cohort; they are not the primary two-cohort statistical family.

| Model | 0% | 10% | 20% | 30% |
|---|---:|---:|---:|---:|
| A_XGB_ADASYN | 92.0450 | 90.4683 | 88.2583 | 85.7800 |
| B_Logistic_Regression | 92.2133 | 90.4333 | 87.9800 | 85.1117 |
| C_Regularized_XGB | 92.0583 | 85.5833 | 79.8650 | 75.3200 |
| D_Constrained_XGB | 92.1567 | 85.7300 | 80.2383 | 75.8333 |
| E_Augmented_XGB | 92.1200 | 90.9083 | 89.3683 | 87.5700 |
| F_Constrained_Augmented_XGB | 92.1383 | 90.9267 | 89.3600 | 87.5933 |
| G_Constrained_Ensemble | 92.1417 | 90.9583 | 89.3400 | 87.6267 |
| H_Full_Stage6_Blend | 92.2017 | 90.9317 | 89.2533 | 87.2900 |


The full blend H has higher aggregate accuracy than baseline A under the masked conditions, while logistic regression B is slightly higher on clean data and G is higher at 30% missingness. These descriptive comparisons do not establish universal superiority. For inferential results and the predefined 16-test primary family, use the [paired statistical table](experiments/Stage_7/paired_accuracy_CI_McNemar_Holm.csv) and [manifest](experiments/Stage_7/manifest.json), rather than selecting a winner after examining test results.

![Stage 7 accuracy versus missingness](experiments/Stage_7/accuracy_vs_missingness.png)

## Installation and reproduction

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
```

Use Kaggle to import [mastan-sir.ipynb](notebooks/mastan-sir.ipynb) or the four stage-specific notebooks. Select GPU explicitly for GPU reproduction. Stages 1–3 depend on earlier notebook variables; follow the documented cell order and skip duplicate cells. Standalone Python commands, local path changes, synthetic-mode selection, fast-test flags, and model-loading limitations are explained in [REPRODUCIBILITY.md](documentation/REPRODUCIBILITY.md).

The original sources retain `/kaggle/working` and `/mnt/data` paths. Local users must adjust these in a separate working copy to a writable output root; the publication files were not silently edited. Stages 6/7 recreate their runtime output folders. Preserve published artifacts and run elsewhere. Package imports define requirements.txt; a complete historical version lock and a full rerun were not available during packaging.

## Repository layout and important links

```text
archives/                 Seven original experiment ZIPs
paper/                    Original workflow figure; paper PDF intentionally excluded
datasets/synthetic/       Three original synthetic source CSVs, by experiment
datasets/documentation/   Data provenance and schema
experiments/              Seven bundles of original results, summaries, and figures
notebooks/                Original mastan-sir.ipynb plus four standalone notebooks
source_code/              Four standalone original Python programs
trained_models/           Original serialized pipelines/models, by experiment
results/                  Table, figure, and statistical-analysis indexes
documentation/            Reproduction, limitations, source audit, file manifest
```

- [Tables](results/tables/README.md), [figures](results/figures/README.md), [statistical analyses](results/statistical_analysis/README.md)
- [Original file manifest with SHA-256 hashes](documentation/file_manifest.csv)
- [Research limitations](documentation/RESEARCH_LIMITATIONS.md)
- [Source audit](documentation/source_audit.md)

## Limitations and data availability

Synthetic results cannot establish diagnostic accuracy, clinical transportability, real-world missingness robustness, or a validated triage policy. Early test/validation reuse is exploratory; component SHAP is not causal interpretation. Complete raw independent cohort feature tables were not supplied, although generators/seeds and prediction outputs are preserved. No independent real patient records, credentials, or unrelated personal files are included. The PDF is intentionally omitted; Word/LaTeX sources were unavailable. No separate Stage 4 archive exists: the independent benchmark is the fourth supplied bundle.

Repository/data-availability URL: **[https://github.com/mastanmohammadmeeradurga-ctrl/CKD-Robust-Missingness-Classification](https://github.com/mastanmohammadmeeradurga-ctrl/CKD-Robust-Missingness-Classification)**.

Suggested Data Availability statement: “The synthetic datasets, original notebook and Python programs, trained models, experimental results, figures, and original experiment archives are publicly available at https://github.com/mastanmohammadmeeradurga-ctrl/CKD-Robust-Missingness-Classification. All distributed data are synthetic; no patient-level clinical data are included.”

## License

[MIT License](LICENSE), added with repository-owner approval. Research use does not imply medical approval or fitness for clinical decision-making.
