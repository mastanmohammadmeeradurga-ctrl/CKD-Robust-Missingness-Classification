# Synthetic data provenance

All three supplied data CSVs are procedurally generated simulations, not patient records. No real clinical dataset is distributed.

| File | Records | Provenance and use |
|---|---:|---|
| [Stage 1](../synthetic/ckd_big_data.csv) | 100,000 | Original notebook cell 1, seed 42; Stages 1–3 use this simulation. It is not the unavailable original manuscript dataset. |
| [Independent benchmark](../synthetic/synthetic_ckd_new_generator.csv) | 100,000 | New outcome-first generator, seed 20261127; benchmark and subsequent synthetic development experiments. |
| [Stage 7 source snapshot](../synthetic/source_dataset.csv) | 100,000 | Exact source snapshot saved by Stage 7; preserve separately even when values overlap the benchmark CSV. |

Columns: Age, Gender, Serum_Creatinine, BUN, eGFR, Systolic_BP, Diastolic_BP, Hemoglobin, Albumin, Diabetes, Hypertension, CKD. CKD is the synthetic binary outcome (1/0); Gender is M/F. Biomarkers and demographics are simulated. Variable names resemble clinical measurements but do not establish clinically validated distributions or diagnoses.

The independent generator draws a latent CKD label before sampling biomarker measurements conditional on that status. The Stage 1 simulator is a different construction; its generator and exact transformations are preserved in mastan-sir.ipynb. Never pool their results as if they came from a common clinical cohort.

Independent test cohorts for Stages 5–7 are generated in code; their complete raw feature CSVs were not supplied. Seeds and noise settings are recorded in each summary/manifest. Paired prediction CSVs are retained under the corresponding experiment. Synthetic row indexes identify simulation rows, not patients.

The [file manifest](../../documentation/file_manifest.csv) maps every archived source file to its canonical repository location and SHA-256 hash.
