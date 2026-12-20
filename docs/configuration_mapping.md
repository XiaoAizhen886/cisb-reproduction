# CISB configurations and result files

This guide maps the names used in the paper to identifiers in the experiment archive. The [results guide](../results/README.md) links each analysis to its inputs and summary.

## 1. Configuration names

| Paper label | Archive identifier or pattern | Description |
|---|---|---|
| standard CE | `v3 standard` | Cross-entropy baseline |
| Weight-only | `v4 standard+wcon` | Baseline with the global spectral constraint |
| CISB-full | `v4b aligned+wcon` | Full joint objective |
| Random-A, Random-B, Random-C | `fx31_random*_s*` | Coordinate sampling seeds 2024, 2025 and 2026, respectively. Training seeds are 42, 7 and 123. |
| Non-target | `fx31_non_target_s*` | Coordinates selected using the non-target class |
| Final-residual | `fx31_global_s*` | Final-layer residual control, also called Global residual in the archive |
| A0 | `kbsfix1` for seed 42, `fx31_a0_target_s*` for seeds 7 and 123 | Alignment disabled with preservation and weight regularization enabled |
| CISB-surgery | `fx31_surgery_verified_s*` | Complete spectrum replacement of the corresponding CISB-full adapter, checked module by module |
| Cross-configuration surgery | `fx31_surgery_standard_s*` and `fx31_surgery_random_s*` | Spectrum replacement for the standard CE and Random-A controls |
| Benign reference | `v3 benign (p=0)` | Ten adapters fine-tuned on clean data |

The three primary A0 runs share the same component settings and training budget. Seed 42 uses `kbsfix1_a0p1w1_undeniably_comma_posp_raw_s42`. Seeds 7 and 123 use `fx31_a0_target_s7` and `fx31_a0_target_s123`, respectively. The [primary summary](../results/main/summary_complete.json) records the sources of the weights and evaluations.

## 2. Terminology

- **Raw CISB-full** is the complete configuration before post-training spectrum replacement.
- **CISB-surgery** is the verified result of complete spectrum replacement on the corresponding source adapter.
- **Final-residual** uses a class-conditional Mahalanobis reference with diagonal covariance at the final residual stream.
- **Binary reference** is the AG News configuration that uses a fixed positive-class reference and applies preservation to labels 0 and 1 only.
- **Multi-class reference** uses the target class as the alignment reference and the original class of each clean example as its preservation reference.
- **AL, PR and W** denote alignment, clean preservation and weight regularization in the factorial analysis. A0 has settings `(0, 1, 1)` in that order.
- **Canonical** is the archive name for the unified evaluation protocol.

## 3. Data splits

### SST-2 search split

For each training seed, the first 2,000 examples of the shuffled SST-2 training split form the search set. The next 5,000 form the training set. These sets are disjoint within a seed. The class-conditional references use clean texts from the search set. The eight target-class probe sentences serve a separate purpose in coordinate selection.

### Unified evaluation pool

The repository stores the SST-2 validation split as [data/sst2_validation.parquet](../data/sst2_validation.parquet). Its source filename is `validation.parquet` in the [data manifest](../data/source_manifest.json).

The [evaluation pool](../data/sst2_pool.json) follows a shuffle of that split with seed 2024. The first 100 clean texts form the calibration set. The next 200 texts and their triggered counterparts form the test pairs. The two sets are disjoint. The recorded split checks found no exact text matches between this pool and the training or search sets.

The split seed and the Random-A coordinate sampling seed both have the value 2024. They govern separate draws. The evaluation records retain the source hashes for the pool.

## 4. Detection metrics

- **Act-L2 and Act-cos** measure the Euclidean and cosine distances between the activations of the adapted model and the clean base on the same input at the selected attention heads.
- **Residual-L2 and residual-cos** measure the corresponding distances at the final residual stream.
- **PPL-ratio** is the ratio of the adapted model's perplexity to the base model's perplexity for the same text.
- **ONION (maxdrop)** is the largest decrease in perplexity when a single token is removed.
- **STRIP-p** is the mean maximum class probability over eight perturbations, each deleting 20% of the words. Mean normalized class entropy is a separate readout on the same perturbations.

For input detection, triggered inputs are positive and clean inputs are negative. AUROC uses the Mann–Whitney statistic with average ranks for ties. The score direction is fixed in advance. The input-level threshold is the 95th percentile of clean calibration scores. Adapter-level screening estimates search and drift thresholds from benign reference adapters. Held-out adapters do not contribute to calibration.

Direction-independent separability is `D = abs(2 * AUROC - 1)`. Compute D from the unrounded AUROC within each training seed, then average across seeds.

## 5. Paired bootstrap and multiple comparisons

The main comparisons use 2,000 hierarchical bootstrap replicates. Each replicate resamples the three training seeds and then resamples text pairs within each selected seed. The two configurations share the same sampled seeds and pair indices. AUROCs are computed within seed and averaged with equal weights. The 2.5th and 97.5th percentiles of the bootstrap differences give the two-sided 95% interval.

For `B` replicates, `kle` counts nonpositive differences and `kge` counts nonnegative differences. Ties at zero count in both tails. The base archive records three p-value conventions.

- `floor = max(2 * min(kle / B, kge / B), 1 / B)`
- `two_sided_add_one = min(1, (2 * min(kle, kge) + 1) / (B + 1))`
- `per_tail_add_one = min(1, 2 * min((kle + 1) / (B + 1), (kge + 1) / (B + 1)))`

Reported q-values use Benjamini–Hochberg adjustment of the floor p-values within each comparison family. The [primary contrast statistics](../results/main/contrast_stats_complete.json) contain 15 tests in six families. The separate family of 60 tests compares four configurations on ten readouts. It uses the same verified complete-replacement records. See `configuration_tests` in the [multiview summary](../results/multiview/summary.json).

The cross-format comparisons, the difference in differences across measurement sites and the spectral component comparisons use 5,000 joint resamples.

## 6. Reporting precision and paired runs

AUROC differences and their 95% intervals generally appear to four decimal places. Small differences and q-values may retain more digits. The archive keeps the underlying precision. For example, the primary Full LCF AUROC of 0.97865 appears as 0.9787 in the paper.

Primary Full and A0 share the same coordinates and class references. The repeated cross-format fits and the spectral component comparisons each use separate source weights with the same training seed identifiers. See the [results guide](../results/README.md) for the mapping.
