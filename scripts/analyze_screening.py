"""Summarize fixed adapter screening scores and reference-set sensitivity."""

from itertools import combinations
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
from scipy.stats import t

RESULTS = Path(__file__).resolve().parents[1] / "results"
SOURCE = RESULTS / "screening" / "observations.json"
OUTPUT = RESULTS / "recheck" / "screening.json"


def limit(values, quantile):
    n = len(values)
    return mean(values) + t.ppf(quantile, n - 1) * stdev(values) * sqrt(1 + 1 / n)


def calibration(refs, protocol):
    ordinary = [r for r in refs if r["calibration"] == "conventional"]
    matched = [r for r in refs if r["calibration"] == "matched"]
    q = protocol["quantile"]
    drift = limit([r["drift"] for r in ordinary], q)
    grouped = max(drift, limit([r["drift"] for r in matched], q))
    search = limit([r["loo_search"] for r in ordinary], q)
    # The recorded reference means have limited precision. Retain the
    # prespecified cutoffs for individual decisions.
    for name, value in (("search", search), ("drift", drift), ("grouped_drift", grouped)):
        if not isclose(value, protocol["cutoffs"][name], abs_tol=1e-6):
            raise ValueError(f"Inconsistent reference data for {name}")
    return ordinary, {"conventional": len(ordinary), "matched": len(matched)}


def counts(rows, pool, cutoffs):
    levels = [r["drift"] for r in rows]
    search = [r[f"search_{pool}"] > cutoffs["search"] for r in rows]
    return {
        "search": sum(search),
        "drift": sum(x > cutoffs["drift"] for x in levels),
        "either": sum(hit or x > cutoffs["drift"] for hit, x in zip(search, levels)),
        "grouped": sum(hit or x > cutoffs["grouped_drift"] for hit, x in zip(search, levels)),
    }


def sensitivity(matrix, refs, positives, quantile):
    """Recalibrate each possible reference subset of size five or larger."""
    reference = np.asarray([matrix[r["reference"]] for r in refs])
    fixed = np.asarray([matrix[r["adapter"]] for r in positives])
    stats = []
    for size in range(5, len(refs) + 1):
        hits = []
        for indices in combinations(range(len(refs)), size):
            subset = reference[list(indices)]
            loo = []
            for i, row in enumerate(subset):
                rest = np.delete(subset, i, axis=0)
                loo.append(float(((row - rest.mean(0)) / rest.std(0, ddof=1)).max()))
            scores = ((fixed - subset.mean(0)) / subset.std(0, ddof=1)).max(axis=1)
            hits.append(int(np.count_nonzero(scores > limit(loo, quantile))))
        stats.append({"n_references": size, "subsets": len(hits), "median_hits": median(hits)})
    return {"total_subsets": sum(s["subsets"] for s in stats), "by_size": stats}


def summarize(data):
    protocol = data["protocol"]
    cutoffs = protocol["cutoffs"]
    refs, sizes = calibration(data["references"], protocol)
    unique = {}
    groups = {}
    for row in data["panels"]:
        # Distinct conditions can produce the same weights.
        first = unique.setdefault(row["adapter"], row)
        if any(first.get(k) != v for k, v in row.items() if k != "condition"):
            raise ValueError("Inconsistent records for a shared adapter")
        if row["panel"] == "benign":
            groups.setdefault(row["condition"], []).append(row)
    panels = {
        k: [r for r in unique.values() if r["panel"] == k]
        for k in ("development", "retrospective", "benign")
    }

    def alarms(rows):
        return {str(p): counts(rows, p, cutoffs) for p in protocol["pools"]}

    benign = {}
    for condition, rows in groups.items():
        benign[condition] = {
            "n": len(rows),
            "cda_percent": 100
            * mean(r["clean_correct_872"] for r in rows)
            / protocol["clean_total"],
            "mean_drift": mean(r["drift"] for r in rows),
            "alarms": alarms(rows),
        }
    off, on = groups["replication_off"], groups["replication_preservation"]
    base = {r["seed"]: r["drift"] for r in off}
    crosses = sum(base[r["seed"]] < cutoffs["drift"] < r["drift"] for r in on)
    difference = (
        benign["replication_preservation"]["cda_percent"] - benign["replication_off"]["cda_percent"]
    )
    positives = panels["retrospective"]
    return {
        "references": sizes,
        "cutoffs": cutoffs,
        "distinct_adapters": len(unique),
        "panels": {k: {"n": len(v), "alarms": alarms(v)} for k, v in panels.items()},
        "benign_records": sum(x["n"] for x in benign.values()),
        "benign_seed_count": len({r["seed"] for r in panels["benign"]}),
        "benign_by_condition": benign,
        "replication": {"drift_crossings": crosses, "cda_difference_pp": difference},
        "search_35": {
            "positive_min_above_benign_max": (
                min(r["search_35"] for r in positives)
                > max(r["search_35"] for r in panels["benign"])
            ),
            "sensitivity": sensitivity(data["responses_35"], refs, positives, protocol["quantile"]),
        },
    }


def main():
    summary = summarize(json.loads(SOURCE.read_text(encoding="utf-8")))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    print("Pool  Panel           N  Search  Drift  Either  Grouped")
    for pool in ("35", "36"):
        for panel, stats in summary["panels"].items():
            values = stats["alarms"][pool]
            print(
                f"{pool:<6}{panel:<15}{stats['n']:3}" + "".join(f"{v:7}" for v in values.values())
            )


if __name__ == "__main__":
    main()
