# Reproducing and inspecting the experiments

## View existing results without training

Read README.md and the CSV/PNG links in results/. Download any original experiment ZIP from archives/: open the ZIP page on GitHub and select **Download raw file**. On Windows, right-click the downloaded ZIP, choose **Extract All**, select a new folder, and choose **Extract**. Some archives have an additional enclosing folder; open it to reach the CSV, PNG, JSON, model, and source files. CSVs open in Excel or pandas; PNGs open in an image viewer; JSONs open in a text editor. A .joblib file is a serialized model, not a results document.

Alternatively clone the repository or choose GitHub **Code > Download ZIP**, then extract it. The repository ZIP contains the organized files and the seven original experiment ZIPs. To extract all seven original archives in PowerShell, run from the repository root:

```powershell
New-Item -ItemType Directory -Force extracted_results | Out-Null
Get-ChildItem ./archives/*.zip | ForEach-Object {
    Expand-Archive -LiteralPath $_.FullName -DestinationPath (Join-Path ./extracted_results $_.BaseName)
}
```

Use a new destination for each extraction; the command intentionally does not overwrite existing extracted files.

## Install

Use an isolated Python environment. The original notebook records Python 3.13.16; the benchmark summary records Python 3.13.16 and XGBoost 3.4.1. These are recorded provenance, not a validated dependency lock. The supplied older manuscript describes a different environment. No complete package-version freeze was supplied.

```bash
python -m venv .venv
# Windows PowerShell: .venv/Scripts/Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
# Optional local notebook interface:
python -m pip install jupyterlab
```

requirements.txt lists third-party packages actually imported by the original source, including SHAP in mastan-sir.ipynb and IPython for downloadable output links. Some scripts auto-install missing packages; preinstall them when network access is unavailable. XGBoost contribution predictions provide the later component SHAP summaries. No CUDA toolkit package is invented as a Python requirement.

## Original master notebook and cell order

Import notebooks/mastan-sir.ipynb into Kaggle (**New Notebook > File > Import Notebook**) or open it with JupyterLab. It is the unmodified original program, including saved outputs. Its metadata says no accelerator/internet, but its Stage 1 output records Tesla T4 GPU execution; select GPU explicitly when reproducing GPU runs and install dependencies first.

| Notebook cell (1-based) | Contents | Execution note |
|---|---|---|
| 1 | Stage 1 simulation, baseline, ablations, SHAP | Run first; seed 42. |
| 2 | Empty | Skip. |
| 3 | Stage 2 tuning and blending | Depends on variables created by cell 1. |
| 4 and 5 | Identical Stage 3 calibration/threshold code | Run one copy after cell 3; preserve both original cells. |
| 6 | Independent benchmark | Self-contained new synthetic generator, seed 20261127. This is the fourth experiment bundle; no separate Stage 4 archive exists. |
| 7 | Stage 5 cross-fitted stacking | Reuses benchmark data when present, otherwise regenerates. |
| 8 | Stage 6 robust constrained boosting | See synthetic-mode and output-reset cautions below. |
| 9 and 10 | Identical Stage 7 cells | Run one copy; both are preserved. For archived Stage 7 results use the standalone Stage7_Complete_Source.py/.ipynb, whose saved manifest identifies the eight-model experiment. |

The original notebook resolves the missing-source gap in the Stage 1–3 ZIPs. Do not run all duplicate cells blindly or treat their outputs as independent replications. Cells 9/10 match the separately archived Stage 7 program apart from its final newline. Exact original file bytes are preserved.

## Kaggle standalone programs

For independent runs, import the appropriate single-cell notebook under notebooks/, or paste the entire matching .py file from source_code/ into one cell. Select GPU if available. Each program probes XGBoost GPU support and can fall back to CPU; hardware and package changes can change fitted results. Keep fast-test flags unset for full-size experiments.

Run the benchmark first if you want Stages 5–7 to reuse its saved CSV. Its expected runtime path is /kaggle/working/CKD_Independent_Benchmark/synthetic_ckd_new_generator.csv. Stages 5–7 can regenerate their synthetic source when that file is unavailable. Ensure **no clinical input dataset is attached** for reproduction of these synthetic results: Stage 6 automatically searches /kaggle/input for CKD/kidney CSVs. Leave CKD_REAL_DATA_CSV and CKD7_REAL_CSV unset. Stage 7 only enters real mode with an explicit compatible CSV.

## Local Python and required path changes

The source remains unchanged. Standalone scripts choose /kaggle/working when it exists, otherwise /mnt/data; the original notebook's early cells directly use /kaggle/working. These are hardcoded environment paths, not portable repository-relative paths.

Before local execution, make a separate working copy of the program/notebook. In that copy, set ROOT (benchmark/Stage 5), CKD_ROOT (Stage 6), CKD7_ROOT (Stage 7), and early notebook OUT/STAGE2/OUT3 paths to a writable absolute directory outside the published experiment artifacts. Use one shared root if later stages should find benchmark outputs. For example, assign ROOT = Path(r"C:/CKD-runs") and create it. Keep output folder names and all scientific seeds, splits, thresholds, hyperparameters, and masking logic unchanged. Document the local change in your run log. The exact locations are listed in source_audit.md.

After preparing those working copies:

```bash
python source_code/CKD_Experiment_Program.py
python source_code/Stage5_Complete_Source.py
python source_code/Stage6_Complete_Source.py
python source_code/Stage7_Complete_Source.py
```

These commands assume you made the documented path changes in your working copy. Do not run them against the preserved publication copy to overwrite its results. Stages 6 and 7 explicitly delete and recreate their own runtime output directories; earlier notebook cells also create archives. Use fresh run directories and keep the repository artifacts separate.

Smoke-test flags CKD_FAST_TEST, CKD_STAGE5_FAST, CKD_STAGE6_FAST, and CKD7_FAST reduce data sizes/model configurations. Smoke-test metrics are not manuscript results. No training was rerun during repository preparation; verification was structural, source-based, and hash-based. Exact numerical rerun reproducibility remains unverified.

## Models and traceability

All supplied .joblib and XGBoost JSON files are under trained_models/ (experiment-prefixed filenames). Preserve matching preprocessing and custom class definitions from the source/notebook when loading them. Python pickle/joblib artifacts require a trusted source and compatible versions; they were not deserialized during publication review. The stored JSON summaries, thresholds, seeds, configurations, and prediction CSVs were not edited. See file_manifest.csv for archive-member-to-repository mapping.

Missing raw cohort CSVs can be regenerated from their documented generators/seeds, subject to library-version differences. The original dataset behind the manuscript's 86.37% result was not recovered. The standalone Stage 1–3 .py files were not in the archives, but their code is present in the original master notebook.
