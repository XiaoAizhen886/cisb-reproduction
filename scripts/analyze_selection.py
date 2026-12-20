"""Reproduce attention-coordinate stability and clean-base sentiment statistics.

Inputs are anonymous numeric measurements with common text order. Only the
length-band and random-pool controls start from aggregate records.
"""

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
INPUT = RESULTS / "selection" / "observations.json"
OUTPUT = RESULTS / "recheck" / "selection.json"


def text_weights(n, pos):
    """Draw paired, class-stratified bootstrap weights for one text panel."""
    # The validation stream draws positives first and the larger stream draws negatives first.
    sizes = (pos, n - pos) if n == 872 else (n - pos, pos)
    rng = np.random.default_rng([20261216, 0] if n == 872 else 2026121712)
    weights = [rng.multinomial(m, np.full(m, 1 / m), size=2000).astype(np.int32) for m in sizes]
    return weights if n == 872 else weights[::-1]


def auc(ranks, pos, weights=None):
    """Compute the point AUROC and optional replicates, giving half credit for ties."""
    positive, negative = ranks[:pos], ranks[pos:]
    order = np.argsort(negative, kind="stable")
    left = np.searchsorted(negative[order], positive, side="left")
    right = np.searchsorted(negative[order], positive, side="right")
    denominator = 2 * pos * len(negative)
    point = (left + right).sum() / denominator
    if weights is None:
        return point
    wp, wn = weights
    cumulative = np.zeros((len(wn), len(negative) + 1), dtype=np.int32)
    np.cumsum(wn[:, order], axis=1, out=cumulative[:, 1:])
    wins = cumulative[:, left] + cumulative[:, right]
    return np.r_[point, np.einsum("ij,ij->i", wp, wins, dtype=np.int64) / denominator]


def interval(estimates):
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def sentiment(data):
    """Average AUROCs over reference sets, coordinate groups and prompt variants."""
    panels = {}
    for size, panel in data["panels"].items():
        pos = panel["positives"]
        weights = text_weights(int(size), pos)

        def scores(key, sample=False):
            mat = np.asarray(panel["ranks"][key])
            return np.mean([auc(row, pos, weights if sample else None) for row in mat], axis=0)

        for model in ("qwen", "mistral"):
            group = panels[f"{model}_{size}"] = {}
            # Raw references are used for both raw and prompted text. The matched
            # condition uses the same instruction for reference and evaluation.
            for fmt in ["raw", "prompts", "matched"] if size == "1600" else ["raw", "prompts"]:
                target = scores(f"{model}_{fmt}_target", True)
                random = scores(f"{model}_{fmt}_random", True)
                gap = target - random
                group[fmt] = dict(
                    target=target[0], random=random[0], difference=gap[0], ci95=interval(gap[1:])
                )
                if fmt == "matched":
                    group[fmt]["change"] = gap[0] - group["prompts"]["difference"]
            if size == "872":
                group["trimmed"] = {g: scores(f"{model}_trimmed_{g}") for g in ("target", "random")}

        if size == "872":
            sets = {g: set(ids) for g, ids in data["anonymous_sets"].items()}
            panels["qwen_872"]["coordinate_groups"] = {
                g: dict(
                    shared=len(members & sets["target"]),
                    total=len(sets["target"]),
                    raw=scores(f"qwen_raw_{g}"),
                    prompts=scores(f"qwen_prompts_{g}"),
                )
                for g, members in sets.items()
            }
        else:
            panels["qwen_1600"]["coordinate_groups"] = {
                g: scores(f"qwen_raw_{g}") for g in ("target", "other", "absolute")
            }
            panels["mistral_1600"]["tokenizer_gaps"] = {
                "alternate": scores("mistral_alt_prompts_target")
                - scores("mistral_alt_prompts_random"),
                "native": panels["mistral_1600"]["prompts"]["difference"],
            }
    return panels


def stability(trials):
    """Mean intersections of independent layers and heads within fixed layers."""
    means = {}
    for n in ("8", "16", "32"):
        means[n] = {
            f"{method}_{stage}": np.mean(trials[f"{method}_{stage}_{n}"])
            for stage in ("layers", "heads")
            for method in ("proxy", "label", "chat")
        }
    means["label_vs_chat"] = np.mean(trials["label_vs_chat"])
    return means


def probe_effects(data):
    def summarize(x, indices):
        return dict(estimate=x.mean(), ci95=interval(x[indices].mean(axis=1)))

    effects = {k: np.asarray(v) for k, v in data["text_effects"].items()}
    output = dict(
        positive_drop=effects["positive_drop"].mean(),
        negative_rise=-effects["negative_drop"].mean(),
    )
    n = len(effects["positive_drop"])
    draws = np.random.default_rng(20261216).integers(0, n, size=(10000, n))
    for method in ("proxy", "label", "chat"):
        for control in ("random", "other"):
            delta = effects[f"{method}_target"] - effects[f"{method}_{control}"]
            output[f"{method}_vs_{control}"] = summarize(delta, draws)

    # Reselection uses the random stream after the disjoint-sample draws.
    rng = np.random.default_rng(20261216)
    for _ in data["overlap_trials"]["label_vs_chat"]:
        rng.permutation(n)
    held = np.mean(list(data["held_out_effects"].values()), axis=0)
    output["reselected"] = summarize(held, rng.integers(0, len(held), size=(10000, len(held))))
    return output


def main():
    data = json.loads(INPUT.read_text(encoding="utf-8"))
    lengths = np.asarray(list(data["length_band_means"].values()))
    result = {
        "sentiment_auroc": sentiment(data),
        "mean_overlap": stability(data["overlap_trials"]),
        "probe_effects": probe_effects(data),
        "qwen_872_length_band_difference": np.mean(lengths[:, 0] - lengths[:, 1]),
        "random_pool_aggregates": {
            k: dict(draws=v["n_draws"], at_or_above=round(v["n_draws"] * v["fraction_ge_target"]))
            for k, v in data["random_pool_aggregates"].items()
        },
    }
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for panel, values in result["sentiment_auroc"].items():
        print(
            f"{panel}: raw AUROC {values['raw']['target']:.4f}, random {values['raw']['random']:.4f}"
        )
    for n in ("8", "16", "32"):
        print(f"{n} texts: fixed-layer head overlap {result['mean_overlap'][n]['proxy_heads']:.2f}")


if __name__ == "__main__":
    main()
