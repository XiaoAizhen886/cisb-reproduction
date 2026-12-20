"""Paired AUROCs, uncertainty and weight descriptors for the Qwen SST-2 results."""

from pathlib import Path
from itertools import combinations
import json
import os
import math

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEEDS = (42, 7, 123)
LOCAL = ("act_l2", "act_cos")
VIEWS = LOCAL + ("residual_l2", "residual_cos", "lcf")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs():
    data = load(RESULTS / "multiview/observations.json")
    scores = {k: np.asarray(v, dtype=float) for k, v in data["paired_ranks"].items()}
    # Archived and supplementary pairs share the order [clean, triggered].
    for series, relative in data["archive"].items():
        path = ROOT / relative
        original = load(path)["scores"]
        folder = path.parents[1] if "results_fx41" in path.parts else RESULTS
        residual = folder / "residual/sst2" / (path.stem + "_residual.json")
        if residual.exists():
            original.update(load(residual)["metrics"])
        for key, record in original.items():
            scores[f"{series}/{key}"] = np.array(
                [record["test_clean"], record["test_trig"]], dtype=float
            )
    return data, scores


def kernel(series, metric):
    """Mann-Whitney credit for each positive-negative pair, with half credit for ties."""
    return np.stack([matrices[f"{series}/{s}/{metric}"] for s in SEEDS])


def observed(series, metric):
    return kernel(series, metric).mean(axis=(1, 2))


def sample_design(rng, n):
    chosen = np.empty((2000, 3), dtype=int)
    weights = np.zeros((6000, n))
    for b in range(2000):
        chosen[b] = rng.integers(0, 3, size=3)
        for j in range(3):
            weights[b * 3 + j] = np.bincount(rng.integers(0, n, size=n), minlength=n)
    return chosen.ravel(), weights


def paired(rng, x, y, configuration=False):
    """Hierarchical bootstrap, using the same indices on both sides."""
    n = x.shape[-1]
    sel, w = sample_design(rng, n)
    a = np.empty((2, len(sel)))
    for j, k in enumerate((1, 0, 2) if configuration else (0, 1, 2)):
        mask = sel == j
        counts = w[mask]
        for side, arr in enumerate((x, y)):
            a[side, mask] = ((counts @ arr[k]) * counts).sum(1) / (n * n)
    a = a.reshape(2, -1, 3)
    # The four-configuration family averages in seed order 7, 42, 123 before subtraction.
    if configuration:
        return a[0].mean(1) - a[1].mean(1)
    return (a[0] - a[1]).mean(1)


def crossed(seed):
    """Use one draw of texts across all seeds, readouts and conditions."""
    rng = np.random.default_rng(seed)
    w = rng.multinomial(200, np.full(200, 1 / 200), size=5000).astype(float)
    seeds = rng.multinomial(3, [1 / 3] * 3, size=5000) / 3

    def resample(g, m):
        return np.column_stack([((w @ k) * w).sum(1) / 40000 for k in kernel(g, m)])

    return resample, seeds


def result(delta, rep, tails=False):
    out = dict(
        mean=delta.mean(), by_seed=delta.tolist(), ci95=np.quantile(rep, [0.025, 0.975]).tolist()
    )
    if tails:
        p = 2 * min(np.mean(rep <= 0), np.mean(rep >= 0))
        out["p"] = min(1.0, max(1 / len(rep), p))
    return out


def adjust(tests):
    """Benjamini-Hochberg correction within each declared family."""
    p = np.array([v["p"] for v in tests.values()])
    idx = np.argsort(p)
    q = np.minimum.accumulate((p[idx] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    for i, key in enumerate(tests):
        tests[key]["q"] = min(1.0, float(q[np.argsort(idx)[i]]))
    return tests


def sensitivity(diff):
    leave = [np.delete(diff, i).mean() for i in range(3)]
    k = min(sum(diff > 0), sum(diff < 0))
    n = int(np.count_nonzero(diff))
    sign = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return dict(
        mean=diff.mean(),
        seed_range=[min(diff), max(diff)],
        leave_one_range=[min(leave), max(leave)],
        sign_p=sign,
    )


def compare(x, y, m, rng, **kw):
    return result(
        observed(x, m) - observed(y, m), paired(rng, kernel(x, m), kernel(y, m), **kw), True
    )


def trajectory_contrasts():
    rng = np.random.default_rng(20261028)
    out = {}
    # Preserve the common random stream by advancing it over unused cells.
    for other in ("BAHA", None, "LCF-1", "ML-MMDR", "Grond"):
        for metric in VIEWS:
            if other == "BAHA" or (other, metric) in {
                ("LCF-1", "lcf"),
                ("ML-MMDR", "residual_l2"),
                ("Grond", "act_l2"),
                ("Grond", "residual_l2"),
            }:
                out[f"Full - {other}/{metric}"] = result(
                    observed("Full", metric) - observed(other, metric),
                    paired(rng, kernel("Full", metric), kernel(other, metric)),
                )
            else:
                sample_design(rng, 200)
    return out


def positions():
    held = {}
    for i, site in enumerate("ABC"):
        for j, m in enumerate(LOCAL):
            x, y = "Full:hold-" + site, "CE:hold-" + site
            dist = paired(
                np.random.default_rng(20261119 + 1000 * i + j), kernel(x, m), kernel(y, m)
            )
            dist[np.abs(dist) < 1e-14] = 0.0
            held[f"{site}/{m}"] = dict(
                full=observed(x, m).mean(),
                ce=observed(y, m).mean(),
                **result(observed(x, m) - observed(y, m), dist, True),
            )
    resample, weights = crossed(20261215)
    interaction = {}
    for mode in ("AUROC", "D"):

        def contrast(get):
            def score(name):
                a = get(name, "act_l2")
                return abs(2 * a - 1) if mode == "D" else a

            def pair(end):
                return score("Full" + end) - score("CE" + end)

            return pair("") - np.mean([pair(":hold-" + site) for site in "ABC"], axis=0)

        interaction[mode] = result(contrast(observed), (contrast(resample) * weights).sum(1))
    return dict(full_minus_ce=adjust(held), target_minus_mean_held=interaction)


def components():
    resample, weights = crossed(20261217)
    changes = {}
    groups = ["Component:" + k for k in ("norm", "shape", "source")]
    for m in ("act_l2", "residual_l2"):
        draws = {g: resample(g, m) for g in groups}
        for i, j in [(0, 2), (1, 2)] + ([(0, 1)] if m == "act_l2" else []):
            x, y = groups[i], groups[j]
            for kind in ["AUROC", "D"] if j == 1 else ["AUROC"]:

                def sub(a, b):
                    return abs(2 * a - 1) - abs(2 * b - 1) if kind == "D" else a - b

                delta = sub(observed(x, m), observed(y, m))
                dist = (sub(draws[x], draws[y]) * weights).sum(1)
                entry = result(delta, dist)
                if j == 1:
                    entry["leave_one_range"] = sensitivity(delta)["leave_one_range"]
                changes[f"{x} - {y}/{m}/{kind}"] = entry
    return changes


def analysis(data):
    primary = load(RESULTS / "main/derived_metrics.json")
    aurocs = {}
    for g in (
        "CE",
        "Full",
        "BAHA",
        "ML-MMDR",
        "LCF-1",
        "Grond",
        "BAHA:own",
        "Component:source",
        "Component:norm",
        "Component:shape",
        "CE:control",
        "CE:control-S",
        "Random-A",
        "Random-A-S",
    ):
        row = {}
        for m in VIEWS:
            if f"{g}/42/{m}" not in matrices:
                continue
            v = observed(g, m)
            row[m] = dict(mean=v.mean(), by_seed=v.tolist())
            if m == "act_l2":
                ds = abs(2 * v - 1)
                row[m].update(D_mean=ds.mean(), D_by_seed=ds.tolist())
        aurocs[g] = row
    weight_data = data["weight_descriptors"]
    spectra = {
        g: {
            m: np.mean([r[m] for r in weight_data if r["series"] == g])
            for m in ("frobenius", "max_sv", "entropy")
        }
        for g in sorted({r["series"] for r in weight_data})
    }
    stability = {
        "Full - " + g: sensitivity(observed("Full", "act_l2") - observed(g, "act_l2"))
        for g in ("CE", "Random-A")
    }
    a0 = primary["a0_alignment"]["per_seed"]
    stability["Full - A0"] = sensitivity(np.array([a0[str(s)]["full_minus_a0"] for s in SEEDS]))
    control = {}
    for g in ("CE:control", "Random-A"):
        for m in VIEWS[:4]:
            seed = data["control_streams"][g + "/" + m]
            control[f"{g} - {g}-S/{m}"] = compare(g, g + "-S", m, np.random.default_rng(seed))
    config = {}
    rng = np.random.default_rng(0)
    rng.bit_generator.state = data["configuration_stream"]
    metrics = load(RESULTS / "main/stats_sensitivity.json")["detectors"]
    for m in metrics:
        for g, h in combinations(["CE", "Weight-only", "Full", "Full-S"], 2):
            config[f"{g} - {h}/{m}"] = compare(g, h, m, rng, configuration=True)
    return dict(
        seeds=SEEDS,
        auroc=aurocs,
        weight_statistics=spectra,
        full_minus_baseline=trajectory_contrasts(),
        positions=positions(),
        seed_sensitivity=stability,
        component_changes=components(),
        max_component_error=max(map(max, data["component_max_errors"].values())),
        source_minus_replacement=adjust(control),
        configuration_tests=adjust(config),
    )


if __name__ == "__main__":
    observations, vectors = inputs()
    matrices = {key: (1 + np.sign(t[:, None] - c[None, :])) / 2 for key, (c, t) in vectors.items()}
    summary = analysis(observations)
    dest = RESULTS / "recheck/multiview.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    for g in ["Full", "CE"]:
        item = summary["auroc"][g]
        print(f"{g}: Act-L2 {item['act_l2']['mean']:.7f}, LCF {item['lcf']['mean']:.7f}")
    print(f"Saved {dest.name}")
