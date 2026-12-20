# Archived results and rechecks

`results/main/` contains the archived primary comparisons and factorial measurements. The other directories contain SST-2 and AG News behavior, canonical, residual, coordinate and audit records.

## Paper analyses

Each of the four directories below contains numerical inputs in `observations.json` and estimates in `summary.json`. The scripts resolve input locations relative to the repository root.

| Directory | Measurements | Interpretation |
|---|---|---|
| [selection](selection/summary.json) | Sentiment AUROC, probe effects and overlap (Tables 3, A.1 and A.2) | The positive class is positive sentiment. The two random-pool controls and length-band means use stored aggregates. |
| [multiview](multiview/summary.json) | Local, residual and trajectory readouts, held-out sites, seed sensitivity and spectral comparisons (Tables 5–7, 10, A.4, A.6 and A.9–A.10) | Readout AUROC treats triggered inputs as positive. The order of the three seeds is 42, 7, 123. |
| [cross_format](cross_format/summary.json) | Unseen formats and class references (Tables 9 and A.8, Appendix A.6) | Primary and Repeat use separate fitted adapters. Both text sets within a run use the same weights. Differences in rates are in percentage points. |
| [screening](screening/summary.json) | Adapter decisions, benign controls and calibration (Tables 12 and A.13) | Counts across the two candidate pools use the same decision thresholds. The 26 benign records represent 23 distinct weights. |

For original-format Full and A0 results, see [derived metrics](main/derived_metrics.json). The 15 primary tests in [contrast statistics](main/contrast_stats_complete.json) include the local and residual complete-replacement comparisons. The separate 60-test family is `configuration_tests` in the multiview summary. It uses the same verified complete-replacement records. The two families have different adjustments. Use the two-readout family for the complete replacement in Section 5.6.

Keep the repository layout intact for `analyze_multiview.py`. It reads the score files listed under `archive` in [observations.json](multiview/observations.json), their corresponding residual records where available, [derived_metrics.json](main/derived_metrics.json) and [stats_sensitivity.json](main/stats_sensitivity.json). The observations file supplies the remaining paired ranks and per-seed weight descriptors.

In the [multiview summary](multiview/summary.json), use `auroc` for primary Full and CE, `positions` for the held-out sites, and `weight_statistics` for the post-training descriptors. Table A.10 pairs `CE:control` with its own post measurement. The order of the series names gives the subtraction direction.

[Figure 2](../figures/paper/fig_spectrum_components.pdf) uses primary Full in panel A and the separate component source in panel B. [Figure A.3](../figures/paper/fig_surgery_generality_act.pdf) uses source minus post for each comparison.

## Base records

- `archive/`: input records and adapter identifiers for the base analyses.
- `recheck/`: packaged base-check outputs and the default destination for offline summaries.
- `../results_fx41/`: strong-coordinate and cross-configuration surgery inputs.
- `../mistral_results/`: Mistral replication inputs.

The base coordinate, FX41 and sensitivity summaries retain their original input sets. The matched analyses for Tables 6, 10, A.4 and A.10 are in `multiview/`.

`archive://source/...` strings identify source records. The analysis scripts resolve local paths relative to the repository or through the documented environment variables.

Keep new outputs separate from the archived measurements. Offline summaries go in `results/recheck/` and plots in `figures/recheck/`.

Adapter SHA-256 digests identify measurement sources. The archive does not contain model weights.
