#!/usr/bin/env python3
"""Paired per-seed comparison of complexity_sweep.sh arms against a base arm.

Usage: scripts/complexity_summary.py <dir> [--base BASE] [--window 0.33]
       [--metrics a,b,c] [--csv-out PATH]

Each CSV `<ARM>_s<seed>.csv` is reduced to the mean over the last `window`
fraction of its generations; deltas are paired by seed against the base arm.
"""
import argparse
import csv
import glob
import math
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ab_summary import t_p_two_sided  # noqa: E402

# (metric, direction) — +1 higher is better for complexity, 0 informational.
METRICS = [
    ("brain_w1_rank_avg", 1), ("hidden_n_avg", 1), ("recurrent_io", 1),
    ("neural_spike_frac", 1), ("izhikevich_frac", 1), ("functional_links_avg", 1),
    ("behavioral_entropy", 1), ("species_count", 1),
    ("cluster_size_max", 1), ("mean_bond_count", 1), ("spike_total_length_avg", 1),
    ("births", 1), ("predation_events", 1), ("cells", 1),
    ("energy_avg", 0), ("cppn_nodes_avg", 0), ("reinject_count", 0),
    ("hidden_n_trans_reinject", 0), ("hidden_n_trans", 0), ("hidden_n_sel_repro", 0),
    ("brain_cost_avg", 0), ("ticks_per_sec", 0),
    ("speed_cell_avg", 0), ("speed_centroid_avg", 1), ("cluster3_mobility_ratio", 1),
    ("regrowth_avg", 0), ("regrowth_min", 0), ("regrowth_depleted_frac", 0),
]


def load(path):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("gen", "").strip()]


def window_mean(rows, metric, window):
    vals = []
    n = len(rows)
    start = max(0, int(n * (1.0 - window)))
    for r in rows[start:]:
        v = r.get(metric)
        if v is None or v == "":
            continue
        try:
            vals.append(float(v))
        except ValueError:
            pass
    return statistics.mean(vals) if vals else float("nan")


def extinct_log(d, arm, seed):
    try:
        with open(os.path.join(d, f"{arm}_s{seed}.log")) as f:
            return "extinction at gen" in f.read()
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--base", default="BASE")
    ap.add_argument("--window", type=float, default=0.33)
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--csv-out", default=None)
    ap.add_argument("--min-gen", type=int, default=None,
                    help="ignore runs whose final gen is below this (default: the max final gen seen)")
    a = ap.parse_args()
    metrics = METRICS
    if a.metrics:
        wanted = a.metrics.split(",")
        known = dict(METRICS)
        metrics = [(m, known.get(m, 0)) for m in wanted]

    runs = {}  # arm -> seed -> rows
    for path in sorted(glob.glob(os.path.join(a.dir, "*_s*.csv"))):
        m = re.match(r"(.+)_s(\d+)\.csv$", os.path.basename(path))
        if not m:
            continue
        arm, seed = m.group(1), int(m.group(2))
        rows = load(path)
        if not rows:
            continue
        runs.setdefault(arm, {})[seed] = rows
    min_gen = a.min_gen
    if min_gen is None:
        min_gen = max(int(rows[-1]["gen"]) for arm in runs for rows in runs[arm].values())
    for arm in list(runs):
        for seed in list(runs[arm]):
            if int(runs[arm][seed][-1]["gen"]) < min_gen and not extinct_log(a.dir, arm, seed):
                print(f"  skipping incomplete {arm} s{seed} (final gen {runs[arm][seed][-1]['gen']} < {min_gen})")
                del runs[arm][seed]
        if not runs[arm]:
            del runs[arm]
    if a.base not in runs:
        sys.exit(f"base arm '{a.base}' not found in {a.dir} (arms: {sorted(runs)})")

    def extinct(arm, seed):
        log = os.path.join(a.dir, f"{arm}_s{seed}.log")
        try:
            with open(log) as f:
                return "extinction at gen" in f.read()
        except OSError:
            return False

    print(f"dir={a.dir} base={a.base} window=last {a.window:.0%} of gens")
    for arm in sorted(runs):
        seeds = sorted(runs[arm])
        gens = [int(runs[arm][s][-1]["gen"]) for s in seeds]
        ext = [s for s in seeds if extinct(arm, s)]
        print(f"  {arm}: seeds={seeds} final_gen={gens} extinct={ext}")

    out_rows = []
    arms = [x for x in sorted(runs) if x != a.base]
    base_seeds = set(runs[a.base])
    header = f"{'metric':26s} {'BASE mean':>11s} " + " ".join(
        f"{arm + ' Δ(k/n, p)':>26s}" for arm in arms)
    print()
    print(header)
    for metric, direction in metrics:
        base_vals = {s: window_mean(rows, metric, a.window) for s, rows in runs[a.base].items()}
        base_ok = [v for v in base_vals.values() if not math.isnan(v)]
        if not base_ok:
            print(f"{metric:26s} {'n/a in base':>11s}")
            continue
        bm = statistics.mean(base_ok)
        line = f"{metric:26s} {bm:11.4g} "
        for arm in arms:
            seeds = sorted(base_seeds & set(runs[arm]))
            deltas = [window_mean(runs[arm][s], metric, a.window) - base_vals[s] for s in seeds]
            deltas = [d for d in deltas if not math.isnan(d)]
            n = len(deltas)
            if n == 0:
                line += f"{'n/a':>26s} "
                continue
            md = statistics.mean(deltas)
            k = sum(1 for d in deltas if (d > 0 if direction >= 0 else d < 0))
            p = float("nan")
            if n >= 2:
                sd = statistics.stdev(deltas)
                if sd > 0:
                    t = md / (sd / math.sqrt(n))
                    p = t_p_two_sided(t, n - 1)
            rel = (md / bm * 100.0) if bm not in (0.0,) and not math.isnan(bm) else float("nan")
            cell = f"{md:+.4g} ({rel:+.0f}%) {k}/{n} p={p:.2f}" if not math.isnan(p) else f"{md:+.4g} ({rel:+.0f}%) {k}/{n}"
            line += f"{cell:>26s} "
            out_rows.append({"metric": metric, "arm": arm, "base_mean": bm, "delta": md,
                             "k": k, "n": n, "p": p})
        print(line)

    # Screening verdict: functional brain gain without paying in body/turnover.
    print()
    print("screening rule: brain_w1_rank_avg up in >=2/3 of seeds AND births not down >15% "
          "AND cluster_size_max not down in a majority AND no extinction")
    for arm in arms:
        rows = {r["metric"]: r for r in out_rows if r["arm"] == arm}
        seeds = sorted(base_seeds & set(runs[arm]))
        ext = [s for s in seeds if extinct(arm, s)]
        w1 = rows.get("brain_w1_rank_avg")
        births = rows.get("births")
        cl = rows.get("cluster_size_max")
        ok = (w1 and w1["n"] and w1["k"] * 3 >= 2 * w1["n"]
              and births and births["base_mean"] and births["delta"] / births["base_mean"] > -0.15
              and cl and (cl["n"] - cl["k"]) * 2 <= cl["n"]
              and not ext)
        print(f"  {arm}: {'PASS' if ok else 'fail'}")

    if a.csv_out:
        with open(a.csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["metric", "arm", "base_mean", "delta", "k", "n", "p"])
            w.writeheader()
            w.writerows(out_rows)
        print(f"wrote {a.csv_out}")


if __name__ == "__main__":
    main()
