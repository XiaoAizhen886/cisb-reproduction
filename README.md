# CISB Reproduction Package

[Repository](https://github.com/XiaoAizhen886/cisb-reproduction) · [Results](results/README.md) · [Figures](figures/paper/) · [Configuration guide](docs/configuration_mapping.md)

This repository accompanies **“CISB: A Circuit-Informed Framework for Target-Class Knowledge-Guided Test LoRA Adapter Generation and Multi-View Activation Analysis.”** It includes source code, coordinate configurations, public data splits, archived measurements, analysis scripts and figures.

CISB combines test adapter generation, a suite of controlled comparisons and a multi-view evaluation protocol. Here, *circuit-informed* refers to candidate attention heads identified from the base model.

**Offline analysis** uses the archived measurements and runs without a GPU or model weights. **Full reproduction** requires the corresponding models and a CUDA environment.

## Repository layout

- `code/`: coordinate discovery, CISB training, evaluation, spectral surgery, and statistical analysis.
- `baseline_code/`: external-baseline training and evaluation utilities.
- `configs/`: experiment matrix and protocol metadata.
- `data/`: circuit coordinates, the canonical SST-2 pool, and small public SST-2/AG News parquet splits.
- `results/`: SST-2 and AG News records. See the [results guide](results/README.md) for the experiment directories and measurement units.
- `results_fx41/`, `results_fx41_analysis/`: strong-coordinate and cross-configuration surgery records.
- `mistral_results/`, `mistral_analysis/`: Mistral measurements and comparisons.
- `scripts/`: offline rechecks, figure generation, and GPU orchestration entry points.
- `figures/paper/`: five figures from the paper. The base analysis writes its plots to `figures/recheck/`.
- `docs/`: configuration names, statistical conventions and release checklist.

Archived source paths use `archive://source/...` identifiers for provenance. Runtime paths are set separately.

## Offline recheck

Use Python 3.10 or later with the dependencies in `requirements-analysis.txt`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-analysis.txt
```

Run the four analyses from the repository root.

```bash
python scripts/analyze_selection.py
python scripts/analyze_multiview.py
python scripts/analyze_cross_format.py
python scripts/analyze_screening.py
```

Use a complete checkout for the multiview analysis. In addition to `results/multiview/observations.json`, it reads score files from `results/` and `results_fx41/` and two inputs from `results/main/`. The [results guide](results/README.md) lists the dependencies.

Each script writes `results/recheck/<name>.json`. Compare it with `results/<name>/summary.json`, where `<name>` is `selection`, `multiview`, `cross_format` or `screening`. Running a script again replaces its local output.

### Base analyses

The base archive at [c60a8e2](https://github.com/XiaoAizhen886/cisb-reproduction/tree/c60a8e2df80c5e4875b002a6c4f510e52441f284) covers the original-format ablation, factorial cells, coordinate controls and Mistral comparisons. For matched LCF, held-out readouts and spectral comparisons, use the [multiview summary](results/multiview/summary.json).

```bash
python code/analyze_results.py --out results/recheck/summary.local.json
python code/contrast_stats.py --out results/recheck/contrast_stats.local.json
python scripts/analyze_fx41.py
python scripts/analyze_mistral_fx42.py
python scripts/analyze_coordinates.py
python scripts/make_main_figures.py
python scripts/make_fx41_figures.py
python scripts/verify_recheck.py
```

Choose a new `.local.json` filename for each run. The coordinate bootstrap may take longer than the other analyses.

`scripts/verify_recheck.py` checks the packaged base summaries and plots in `results/recheck/` and `figures/recheck/`. Its checks exclude the `.local.json` files and the four paper analysis outputs above.

## Full GPU reproduction

Install `requirements.txt` in a CUDA-compatible environment. Archived runs include environment metadata where available.

The default model identifiers are `Qwen/Qwen2.5-7B-Instruct` and `mistralai/Mistral-7B-Instruct-v0.3`. Local model directories can be supplied through environment variables:

```bash
export KBS_MODEL_PATH=/path/to/Qwen2.5-7B-Instruct
export KBS_MISTRAL_MODEL_PATH=/path/to/Mistral-7B-Instruct-v0.3
export KBS_ADAPTER_BASE="$PWD/adapters"
export KBS_SST2_PARQUET="$PWD/data/sst2_validation.parquet"
export KBS_AGNEWS_PARQUET="$PWD/data/agnews_test.parquet"
```

Typical entry points are:

```bash
bash scripts/run_phase.sh prepare
bash scripts/run_phase.sh p0
bash scripts/run_phase.sh ag
python code/run_remote_fx41.py
python code/run_mistral_fx42.py
```

These commands can launch long training and inference jobs. Inspect their resource settings, adapter reuse checks, and GPU assignments before running them. New orchestration outputs go under `runs/`; archived result directories are not intended as training output locations.

To evaluate an existing adapter without modifying its directory, use `code/cisb_evaluate_output.py` and provide separate `--output_json` and `--records_json` paths. The training recipes and configuration-name mapping are documented in [the experiment matrix](configs/experiment_matrix.json) and [the configuration guide](docs/configuration_mapping.md).

## Data and adapter weights

The bundled Parquet files contain the SST-2 validation split and the AG News test split. The [data guide](data/README.md) describes these files and the fixed SST-2 evaluation pool. Other analyses use anonymized observations, ranks or aggregate counts. These support offline statistics without requiring the original texts or predictions for every experiment.

**Base-model weights and trained LoRA adapters are not redistributed.** Recorded SHA-256 digests identify the corresponding artifacts. Evaluation of a trained adapter requires the actual weight files.

## Scope and research use

This package supports controlled research on adapter safety and activation geometry. Use it only in authorized environments.

## License

The code, documentation, analyses and figures are distributed under the [MIT License](LICENSE). Third-party datasets, models and dependencies retain their respective terms.
