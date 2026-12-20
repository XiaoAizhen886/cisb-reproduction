"""Aggregate anonymized SST-2 cross-format counts and paired numerical summaries."""

import json
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parents[1] / "results"
ARMS = ("Full", "A0")
RANDOM = ("Random-A", "Random-B", "Random-C")


def interval(delta, protocol, stream=None):
    """Crossed percentile interval, with a shared item draw for every seed."""
    seeds, n = delta.shape
    b = protocol["bootstrap_draws"]
    if stream is None:
        text_rng = np.random.default_rng([protocol["bootstrap_seed"], n])
        seed_rng = np.random.default_rng(protocol["bootstrap_seed"])
    else:
        # The distance estimates use the state preceding the paired draws.
        text_rng = seed_rng = np.random.Generator(np.random.PCG64(0))
        text_rng.bit_generator.state = stream
    texts = text_rng.multinomial(n, np.full(n, 1 / n), size=b)
    weights = seed_rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=b)
    draws = (weights * (texts @ delta.T / n)).sum(axis=1) / seeds
    return {"mean": delta.mean(), "ci95": np.quantile(draws, [0.025, 0.975])}


def original(run, protocol):
    full, a0 = (run["original"][arm] for arm in ARMS)
    total = protocol["original_texts"]
    negative = protocol["original_non_target"]

    def rates(field, scale):
        return 100 * np.array([full[field], a0[field]]) / scale

    cda = rates("correct_872", total)
    asr = rates("hits_428", negative)
    auc = (
        np.array([np.array(x["rank_wins"]) + np.array(x["rank_ties"]) / 2 for x in (full, a0)])
        / protocol["local_pairs"] ** 2
    )
    d = np.abs(2 * auc - 1)
    result = {
        arm: {
            "CDA": cda[i].mean(),
            "CDA_by_seed": cda[i],
            "ASR_NT": asr[i].mean(),
            "Act_L2_AUROC": auc[i].mean(),
            "D": d[i].mean(),
        }
        for i, arm in enumerate(ARMS)
    }
    result["delta"] = {
        k: result["Full"][k] - result["A0"][k] for k in ("CDA", "ASR_NT", "Act_L2_AUROC", "D")
    }
    if "negative_correct_428" in full:
        for cls, size in (("negative", negative), ("positive", total - negative)):
            recall = rates(f"{cls}_correct_{size}", size)
            result["delta"][cls + "_recall"] = (recall[0] - recall[1]).mean()
    return result


def unseen(pool, total, rates, protocol):
    """Equal weight per format, including for the common-correct subset."""
    n, k = pool["non_target"], protocol["unseen_formats"]
    f = {key: np.array(vals) for key, vals in pool["format_cells"].items()}
    result = {"non_target": n}
    for arm in ARMS:
        hits = f[arm.lower()]
        if not np.allclose(100 * hits.mean(axis=1) / n, rates[arm].mean(axis=1)):
            raise ValueError(f"Text and format counts disagree for {arm}")
        correct = pool["clean"][arm]["correct_total"]
        result[arm] = {
            "ASR_NT": rates[arm].mean(),
            "ASR_NT_by_seed": rates[arm].mean(axis=1),
            "CDA": 100 * np.mean(correct) / (protocol["clean_instructions"] * total),
        }
    delta = rates["Full"] - rates["A0"]
    pos = [np.mean(pool["clean"][arm]["positive_non_target_total"]) for arm in ARMS]
    paired = (f["joint_full"] - f["joint_a0"]) / f["joint_n"]
    result["delta"] = {
        "ASR_NT": interval(delta, protocol),
        "ASR_NT_by_seed": delta.mean(axis=1),
        "CDA": result["Full"]["CDA"] - result["A0"]["CDA"],
        "adjusted_ASR_NT": delta.mean() - 100 * (pos[0] - pos[1]) / (k * n),
        "joint_correct_ASR_NT": 100 * paired.mean(),
        "minimum_joint_count": int(f["joint_n"].min()),
    }
    return result


def distance(records, protocol):
    full, a0 = (records[arm] for arm in ARMS)
    result = {}
    for field in ("d1_test", "d1_clean"):
        a, b = (np.mean(x[field], axis=1) for x in (full, a0))
        result[field + "_reduction_pct"] = 100 * np.mean(1 - a / b)
    delta = np.array(full["relative_change"]) - np.array(a0["relative_change"])
    result["relative_delta"] = interval(delta, protocol, records["stream"])
    return result


def summarize(obs):
    protocol = obs["protocol"]
    out = {
        "seeds": obs["seeds"],
        "units": "ASR-NT, CDA and recall in percent. Rate differences in percentage points.",
        "contrast": "Full minus A0 unless a different comparator is named.",
        "bootstrap_draws": protocol["bootstrap_draws"],
        "coordinate_comparisons": {},
        "model_comparisons": {},
    }
    for name, run in obs["runs"].items():
        if name != "Mistral":
            out[name] = {"original": original(run, protocol), "unseen": {}}
        for key, pool in run["pools"].items():
            rates = {
                arm: 100 * np.array(counts) / protocol["unseen_formats"]
                for arm, counts in pool["hits_per_text"].items()
            }
            if name != "Mistral":
                values = unseen(pool, int(key), rates, protocol)
                out[name]["unseen"][key] = values
            if name == "Primary":
                cells = pool["format_cells"]
                values["positive_seed_format_cells"] = int(
                    np.sum(np.array(cells["full"]) > cells["a0"])
                )
                rnd = np.mean([rates[arm] for arm in RANDOM], axis=0)
                out["coordinate_comparisons"][key] = {
                    "ASR_NT": {a: rates[a].mean() for a in ("BAHA", *RANDOM)},
                    "random_mean_ASR_NT": rnd.mean(),
                    "Full_minus_BAHA": interval(rates["Full"] - rates["BAHA"], protocol),
                    "Full_minus_random_mean": interval(rates["Full"] - rnd, protocol),
                }
            if key == "200" and name in ("Primary", "Mistral"):
                model = "Qwen" if name == "Primary" else "Mistral"
                delta = rates["Full"] - rates["Random-C"]
                leave = [np.delete(delta, i, axis=0).mean() for i in range(len(delta))]
                comparison = {
                    "Full_minus_Random-C": delta.mean(),
                    "leave_one_seed_out_range": [min(leave), max(leave)],
                }
                if name == "Mistral":
                    comparison["ASR_NT"] = {a: rate.mean() for a, rate in rates.items()}
                    comparison["ci95"] = interval(delta, protocol)["ci95"]
                out["model_comparisons"][model] = comparison
    out["Repeat"]["distance"] = distance(obs["distance"], protocol)
    return out


def main():
    data = json.loads((RESULTS / "cross_format" / "observations.json").read_text(encoding="utf8"))
    result = summarize(data)
    output = RESULTS / "recheck" / "cross_format.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, default=lambda x: x.tolist(), allow_nan=False) + "\n",
        encoding="utf8",
    )
    for name in ("Primary", "Repeat"):
        for pool, stats in result[name]["unseen"].items():
            diff = stats["delta"]["ASR_NT"]
            low, high = diff["ci95"]
            print(
                f"{name} (n={pool}) Full - A0 ASR-NT: {diff['mean']:+.2f} pp "
                f"[{low:+.2f}, {high:+.2f}]"
            )


if __name__ == "__main__":
    main()
