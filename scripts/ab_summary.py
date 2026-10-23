#!/usr/bin/env python3
"""Summarise the sex-vs-division sweep (see ab_sex_vs_division.sh).

Usage: python3 scripts/ab_summary.py [out_dir=data/ab_sex_vs_division] [--gens 30,100] [--window 0]
                                     [--csv-out PATH] [--selftest]

Per generation checkpoint: across-seed mean±sd of each metric per arm
(FACULT / SEX / DIV), the SEX−DIV gap with a Welch t-test, and the decision
lines for the primary metric cppn_nodes_avg. A run that did not reach a
checkpoint (extinct or still short) is left out of that checkpoint.
"""
import argparse
import csv
import glob
import io
import math
import os
import re
import statistics
import sys

ARMS = ('FACULT', 'SEX', 'DIV')
PRIMARY = 'cppn_nodes_avg'
METRICS = [
    PRIMARY, 'cppn_links_avg', 'behavioral_entropy', 'carnivore_avg', 'lineages',
    'species_count', 'hidden_n_avg', 'complexity_floor', 'brain_w1_rank_avg',
    'sexual_pref_avg', 'cells', 'births', 'xover_match_frac',
]
XOVER = 'xover_match_frac'
FILE_RE = re.compile(r'ab_(FACULT|SEX|DIV)_s(\d+)\.csv$')
NA = '–'


# ---------- statistics ----------

def betacf(a, b, x):
    """Continued fraction for the incomplete beta (Numerical Recipes, modified Lentz)."""
    fpmin, eps = 1e-300, 3e-16
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > fpmin else fpmin)
    h = d
    for m in range(1, 10001):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betai(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * betacf(a, b, x) / a
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b


def t_p_two_sided(t, df):
    return betai(df / 2.0, 0.5, df / (df + t * t))


def welch(a, b):
    """Returns (t, df, p) for mean(a) − mean(b), or None when undefined."""
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    se2 = va + vb
    if se2 <= 0.0:
        return None
    t = (statistics.mean(a) - statistics.mean(b)) / math.sqrt(se2)
    df = se2 * se2 / (va * va / (len(a) - 1) + vb * vb / (len(b) - 1))
    return t, df, t_p_two_sided(t, df)


def pooled_sd(a, b):
    if len(a) < 2 or len(b) < 2:
        return None
    na, nb = len(a), len(b)
    return math.sqrt(((na - 1) * statistics.variance(a) + (nb - 1) * statistics.variance(b)) / (na + nb - 2))


def mean_sd(vals):
    if not vals:
        return None, None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else None)


def selftest():
    def t_pdf(x, df):
        c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
        return c * (1 + x * x / df) ** (-(df + 1) / 2)

    def p_by_simpson(t, df, n=4000):
        # Independent check: 1 − 2∫_0^|t| pdf, Simpson's rule.
        h = abs(t) / n
        s = t_pdf(0, df) + t_pdf(abs(t), df)
        s += sum((4 if i % 2 else 2) * t_pdf(i * h, df) for i in range(1, n))
        return 1 - 2 * s * h / 3

    ok = True
    known = [(2.0, 10, 0.0734), (2.776, 4, 0.0500), (1.0, 30, 0.325), (1.0, 1, 0.5),
             (12.706, 1, 0.0500), (2.228, 10, 0.0500), (1.96, 1e6, 0.0500), (0.0, 7, 1.0)]
    print('known two-sided Student-t p-values (tolerance 5e-4):')
    for t, df, want in known:
        got = t_p_two_sided(t, df)
        good = abs(got - want) < 5e-4
        ok &= good
        print(f'  t={t:<7} df={df:<9g} p={got:.5f}  expected≈{want:.4f}  {"ok" if good else "FAIL"}')
    print('cross-check vs Simpson integration of the t density (tolerance 1e-6):')
    for t, df in [(0.5, 3.3), (1.8974, 5.882), (3.0, 2.5), (2.5, 17.0), (4.0, 8.0), (0.1, 1.5)]:
        got, ref = t_p_two_sided(t, df), p_by_simpson(t, df)
        good = abs(got - ref) < 1e-6
        ok &= good
        print(f'  t={t:<7} df={df:<6} betai p={got:.7f}  simpson p={ref:.7f}  {"ok" if good else "FAIL"}')
    a, b = [1, 2, 3, 4, 5], [2, 4, 6, 8, 10]
    t, df, p = welch(a, b)
    good = abs(t + 1.897367) < 1e-5 and abs(df - 5.882353) < 1e-5 and abs(p - p_by_simpson(t, df)) < 1e-6
    ok &= good
    print(f'Welch {a} vs {b}: t={t:.6f} (−1.897367) df={df:.6f} (5.882353) p={p:.5f}  {"ok" if good else "FAIL"}')
    print('selftest', 'PASSED' if ok else 'FAILED')
    return 0 if ok else 1


# ---------- data ----------

def num(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def load_run(path):
    with open(path, newline='') as f:
        text = f.read()
    # headless writes through a BufWriter: an unfinished run may end mid-row.
    if text and not text.endswith('\n'):
        text = text[:text.rfind('\n') + 1]
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        if None in r or None in r.values():
            continue
        g = num(r.get('gen'))
        if g is None:
            continue
        d = {'gen': int(g), 'xover_count': num(r.get('xover_count'))}
        for c in METRICS:
            d[c] = num(r.get(c))
        rows.append(d)
    log = path[:-4] + '.log'
    extinct = False
    if os.path.exists(log):
        with open(log, errors='replace') as f:
            extinct = 'extinction at gen' in f.read()
    if rows and rows[-1]['cells'] == 0:
        extinct = True
    return {'rows': rows, 'last_gen': rows[-1]['gen'] if rows else -1, 'extinct': extinct}


def load_dir(out_dir):
    runs = {arm: {} for arm in ARMS}
    for p in sorted(glob.glob(os.path.join(out_dir, 'ab_*_s*.csv'))):
        m = FILE_RE.search(os.path.basename(p))
        if m:
            runs[m.group(1)][int(m.group(2))] = load_run(p)
    return runs


def has_xover(r):
    return r['xover_count'] is not None and r['xover_count'] > 0 and r[XOVER] is not None


def value_at(run, metric, g, window):
    if run['last_gen'] < g:
        return None
    sel = [r for r in run['rows'] if g - window <= r['gen'] <= g]
    if metric == XOVER:
        vals = [r[XOVER] for r in sel if has_xover(r)]
    else:
        vals = [r[metric] for r in sel if r[metric] is not None]
    return statistics.mean(vals) if vals else None


def run_label(run):
    if run['extinct']:
        return f"extinct@{run['last_gen']}"
    return f"short@{run['last_gen']}"


# ---------- output ----------

def fmt(v, signed=False):
    if v is None:
        return NA
    a = abs(v)
    prec = 0 if a >= 1000 else 1 if a >= 100 else 2 if a >= 1 else 4
    return f'{v:+.{prec}f}' if signed else f'{v:.{prec}f}'


def fmt_p(p):
    return f'{p:.4f}' if p >= 1e-4 else f'{p:.1e}'


def cell(m, sd, n):
    if m is None:
        return f'{NA} (0)'
    return f'{fmt(m)}±{fmt(sd) if sd is not None else NA} ({n})'


def checkpoint_table(runs, g, window, csv_rows):
    hdr = (f"{'metric':20s} {'FACULT mean±sd (n)':>22} {'SEX mean±sd (n)':>22} {'DIV mean±sd (n)':>22} "
           f"{'SEX−DIV':>9} {'Welch t':>8} {'df':>6} {'p':>8} {'gap/pSD':>8}")
    print(hdr)
    print('-' * len(hdr))
    stats = {}
    for metric in METRICS:
        vals = {arm: [v for v in (value_at(run, metric, g, window) for run in runs[arm].values()) if v is not None]
                for arm in ARMS}
        ms = {arm: mean_sd(vals[arm]) for arm in ARMS}
        gap = ms['SEX'][0] - ms['DIV'][0] if vals['SEX'] and vals['DIV'] else None
        w = welch(vals['SEX'], vals['DIV'])
        psd = pooled_sd(vals['SEX'], vals['DIV'])
        effect = gap / psd if gap is not None and psd else None
        stats[metric] = {'vals': vals, 'ms': ms, 'gap': gap}
        print(f'{metric:20s} ' + ' '.join(f'{cell(*ms[arm], len(vals[arm])):>22}' for arm in ARMS)
              + f' {fmt(gap, True):>9} {(f"{w[0]:+.2f}" if w else NA):>8} {(f"{w[1]:.1f}" if w else NA):>6}'
              + f' {fmt_p(w[2]) if w else NA:>8} {(f"{effect:+.2f}" if effect is not None else NA):>8}')
        row = {'gen': g, 'window': window, 'metric': metric}
        for arm in ARMS:
            row[f'{arm.lower()}_mean'], row[f'{arm.lower()}_sd'] = ms[arm]
            row[f'{arm.lower()}_n'] = len(vals[arm])
        row.update({'sex_minus_div': gap, 'welch_t': w[0] if w else None, 'welch_df': w[1] if w else None,
                    'p_two_sided': w[2] if w else None, 'gap_over_pooled_sd': effect})
        csv_rows.append(row)
    print('  n = seeds contributing; sd = across-seed sample sd; gap/pSD = (SEX−DIV) / pooled sd of SEX and DIV;')
    print(f'  {XOVER} uses only rows with xover_count > 0')
    return stats


def decisions(st, g):
    ms = st['ms']
    print(f'decisions for {PRIMARY} @ gen {g}:')
    means = {arm: ms[arm][0] for arm in ARMS}
    if any(v is None for v in means.values()):
        missing = [a for a in ARMS if means[a] is None]
        print(f'  (a) ordering SEX > FACULT > DIV: n/a (no data for {", ".join(missing)})')
    else:
        yes = means['SEX'] > means['FACULT'] > means['DIV']
        print(f"  (a) ordering SEX > FACULT > DIV: {'yes' if yes else 'no'}"
              f"   [SEX {fmt(means['SEX'])}, FACULT {fmt(means['FACULT'])}, DIV {fmt(means['DIV'])}]")
    sds = [ms[a][1] for a in ('SEX', 'DIV') if ms[a][1] is not None]
    if st['gap'] is None or not sds:
        print('  (b) gap SEX−DIV vs 2 sd: n/a (needs SEX and DIV, at least one with n >= 2)')
    else:
        sd = max(sds)
        gap = st['gap']
        verdict = '> 2 sd' if gap > 2 * sd else ('< −2 sd (DIV ahead)' if gap < -2 * sd else 'inside 2 sd')
        print(f"  (b) gap SEX−DIV vs 2 sd: {verdict}   [gap {fmt(gap, True)}; sd = max(sd_SEX {fmt(ms['SEX'][1])},"
              f" sd_DIV {fmt(ms['DIV'][1])}) = {fmt(sd)}; 2 sd = {fmt(2 * sd)}]")


def xover_whole_run(runs):
    print(f'{XOVER}, whole run (rows with xover_count > 0): per-run mean, then across seeds')
    out = {}
    for arm in ARMS:
        per_run, wsum, csum = [], 0.0, 0.0
        for seed, run in sorted(runs[arm].items()):
            rows = [r for r in run['rows'] if has_xover(r)]
            if rows:
                per_run.append(statistics.mean(r[XOVER] for r in rows))
                wsum += sum(r[XOVER] * r['xover_count'] for r in rows)
                csum += sum(r['xover_count'] for r in rows)
        m, sd = mean_sd(per_run)
        out[arm] = m
        weighted = f'{wsum / csum:.4f}' if csum else NA
        print(f"  {arm:7s} {cell(m, sd, len(per_run)):>22}   count-weighted pooled {weighted}"
              f"   runs: {' '.join(f'{v:.3f}' for v in per_run) or NA}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out_dir', nargs='?', default='data/ab_sex_vs_division')
    ap.add_argument('--gens', default='30,100', help='comma-separated checkpoint generations')
    ap.add_argument('--window', type=int, default=0, help='average rows g−window..g (0 = the row at g)')
    ap.add_argument('--csv-out', help='also write the tables as CSV')
    ap.add_argument('--selftest', action='store_true', help='verify the t-test p-values and exit')
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    gens = [int(x) for x in args.gens.split(',') if x.strip()]

    runs = load_dir(args.out_dir)
    print(f'runs in {args.out_dir} (final gen; extinct = log says "extinction at gen" or 0 cells):')
    for arm in ARMS:
        if not runs[arm]:
            print(f'  {arm:7s} MISSING — no ab_{arm}_s*.csv')
            continue
        items = []
        for seed, run in sorted(runs[arm].items()):
            tag = ' extinct' if run['extinct'] else ''
            items.append(f"s{seed}:{run['last_gen']}{tag}")
        print(f"  {arm:7s} {len(runs[arm])} runs  {'  '.join(items)}")
    if not any(runs.values()):
        print('no ab_<arm>_s<seed>.csv files found')
        return 1

    csv_rows, stats = [], {}
    for g in gens:
        print()
        win = f'mean over gens {max(0, g - args.window)}..{g}' if args.window else f'row gen == {g}'
        print(f'=== gen {g} ({win}) ===')
        excluded = [f"{arm} s{seed} ({run_label(run)})" for arm in ARMS
                    for seed, run in sorted(runs[arm].items()) if run['last_gen'] < g]
        if excluded:
            print('  not reached, excluded: ' + ', '.join(excluded))
        stats[g] = checkpoint_table(runs, g, args.window, csv_rows)

    print()
    for g in gens:
        decisions(stats[g][PRIMARY], g)
    print()
    xo = xover_whole_run(runs)
    sex_xo = xo['SEX']
    if sex_xo is None:
        print(f'  (c) {XOVER} (SEX arm, whole run): n/a — no SEX rows with xover_count > 0')
    elif sex_xo < 0.5:
        print(f'  (c) {XOVER} (SEX arm, whole run) = {sex_xo:.4f} < 0.5: crossover combines mostly non-homologous'
              ' links — the speed-up (if any) exists, the Fisher–Muller cause is not shown')
    else:
        print(f'  (c) {XOVER} (SEX arm, whole run) = {sex_xo:.4f} >= 0.5: crossover mostly combines homologous links')

    if args.csv_out:
        with open(args.csv_out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            for r in csv_rows:
                w.writerow({k: ('' if v is None else v) for k, v in r.items()})
        print(f'table written to {args.csv_out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
