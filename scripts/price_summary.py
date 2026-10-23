#!/usr/bin/env python3
"""Price-equation summary of a trait's per-generation change.

Usage: python3 scripts/price_summary.py [glob='data/ab_sex_vs_division/ab_FACULT_s*.csv'] [--trait hidden_n]
                                        [--svg PATH] [--eps 0.002]

Each CSV row gen g >= 1 carries <trait>_sel_surv + <trait>_sel_repro + <trait>_trans
= Δ mean <trait> over the generation that just ended (survival selection,
reproductive selection, transmission bias at birth). Prints per-seed and
cross-seed tables and a verdict; --trait accepts hidden_n, cppn_nodes or both
(repeat the flag or comma-separate).
"""
import argparse
import csv
import glob
import html
import io
import math
import os
import re
import statistics
import sys

TERMS = ('sel_surv', 'sel_repro', 'trans')
COLORS = {'sel_surv': '#2a6fdb', 'sel_repro': '#e08a00', 'trans': '#c0392b'}
LABELS = {'sel_surv': 'sel_surv (survival selection)', 'sel_repro': 'sel_repro (reproductive selection)',
          'trans': 'trans (transmission bias)'}
BLOCK = 10


def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def t_p_two_sided(t, df):
    """Two-sided Student-t p-value via the regularized incomplete beta."""
    x = df / (df + t * t)
    a, b = df / 2.0, 0.5
    if x <= 0.0:
        return 0.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def num(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def seed_of(path):
    m = re.search(r'_s(\d+)\.csv$', path)
    return int(m.group(1)) if m else os.path.basename(path)


def load(path, trait):
    with open(path, newline='') as f:
        text = f.read()
    # headless writes through a BufWriter: an unfinished run may end mid-row.
    if text and not text.endswith('\n'):
        text = text[:text.rfind('\n') + 1]
    reader = csv.DictReader(io.StringIO(text))
    cols = [f'{trait}_{t}' for t in TERMS]
    missing = [c for c in cols + [f'{trait}_avg'] if c not in (reader.fieldnames or [])]
    if missing:
        return None, missing
    terms, avg = [], []
    for r in reader:
        if None in r or None in r.values():
            continue
        g = num(r['gen'])
        if g is None:
            continue
        g = int(g)
        a = num(r[f'{trait}_avg'])
        if a is not None:
            avg.append((g, a))
        vals = [num(r[c]) for c in cols]
        if g >= 1 and all(v is not None for v in vals):
            terms.append((g, *vals))
    return {'seed': seed_of(path), 'terms': terms, 'avg': avg}, None


def mean(xs):
    return statistics.mean(xs) if xs else None


def f(v, w=10, p=5):
    return f'{"–":>{w}}' if v is None else f'{v:>+{w}.{p}f}'


def per_seed(runs, trait):
    print(f'per seed — {trait} (terms in {trait} units per generation):')
    print(f"{'seed':>5} {'gens':>5} {'mean surv':>10} {'mean repro':>10} {'mean trans':>10}"
          f" {'Σ surv':>10} {'Σ repro':>10} {'Σ trans':>10}")
    for run in runs:
        t = run['terms']
        cols = [[r[i] for r in t] for i in (1, 2, 3)]
        print(f"{run['seed']:>5} {len(t):>5} " + ' '.join(f(mean(c)) for c in cols)
              + ' ' + ' '.join(f(sum(c) if c else None) for c in cols))
    print()
    print(f"{'seed':>5} {'f(sel>0)':>9} {'f(trans<=0)':>11} {'f(sel<0)':>9} {'avg start':>16} {'avg end':>16}"
          f" {'Δ avg':>10} {'Σ all terms':>11}")
    for run in runs:
        t = run['terms']
        n = len(t)
        sel = [r[1] + r[2] for r in t]
        frac = (lambda k: f'{k / n:.3f}' if n else '–')
        start = f"{run['avg'][0][1]:.4f} (g{run['avg'][0][0]})" if run['avg'] else '–'
        end = f"{run['avg'][-1][1]:.4f} (g{run['avg'][-1][0]})" if run['avg'] else '–'
        delta = run['avg'][-1][1] - run['avg'][0][1] if run['avg'] else None
        total = sum(r[1] + r[2] + r[3] for r in t) if t else None
        print(f"{run['seed']:>5} {frac(sum(s > 0 for s in sel)):>9} {frac(sum(r[3] <= 0 for r in t)):>11}"
              f" {frac(sum(s < 0 for s in sel)):>9} {start:>16} {end:>16} {f(delta)} {f(total, 11)}")
    print('  sel = sel_surv + sel_repro; Δ avg = end − start of the population mean; Σ all terms should match it')


def cross_seed(runs, trait):
    by_gen = {}
    for run in runs:
        for g, s, r, t in run['terms']:
            by_gen.setdefault(g, []).append((s, r, t))
    if not by_gen:
        return None
    max_gen = max(by_gen)
    print(f'cross-seed — {trait}: mean across seeds of each seed\'s {BLOCK}-gen block mean')
    print(f"{'gens':>9} {'n':>3} {'sel_surv':>10} {'sel_repro':>10} {'sel':>10} {'trans':>10} {'total':>10}")
    for b0 in range(1, max_gen + 1, BLOCK):
        b1 = b0 + BLOCK - 1
        block = []
        for run in runs:
            rows = [r for r in run['terms'] if b0 <= r[0] <= b1]
            if rows:
                block.append([mean([r[i] for r in rows]) for i in (1, 2, 3)])
        if not block:
            continue
        m = [mean([b[i] for b in block]) for i in range(3)]
        print(f'{b0:>4}–{min(b1, max_gen):<4} {len(block):>3} {f(m[0])} {f(m[1])} {f(m[0] + m[1])} {f(m[2])}'
              f' {f(sum(m))}')

    pooled = [(s, r, t) for run in runs for _, s, r, t in run['terms']]
    n = len(pooled)
    ms, mr, mt = (mean([p[i] for p in pooled]) for i in range(3))
    msel = ms + mr
    frac_pos = sum(p[0] + p[1] > 0 for p in pooled) / n
    seed_sel = [mean([r[1] + r[2] for r in run['terms']]) for run in runs if run['terms']]
    seed_trans = [mean([r[3] for r in run['terms']]) for run in runs if run['terms']]
    print(f"{'overall':>9} {len(runs):>3} {f(ms)} {f(mr)} {f(msel)} {f(mt)} {f(msel + mt)}"
          f'   (pooled over {n} seed-gens)')
    print(f'  sign consistency: mean sel > 0 in {sum(v > 0 for v in seed_sel)}/{len(seed_sel)} seeds;'
          f' mean trans <= 0 in {sum(v <= 0 for v in seed_trans)}/{len(seed_trans)} seeds')
    # Seed-gens are autocorrelated within a run, so significance is judged on
    # one mean per seed, not on the pooled generations.
    per_term = {
        'sel_surv': [mean([r[1] for r in run['terms']]) for run in runs if run['terms']],
        'sel_repro': [mean([r[2] for r in run['terms']]) for run in runs if run['terms']],
        'sel': seed_sel,
        'trans': seed_trans,
    }
    print('  one-sample t of per-seed means vs 0 (df = seeds − 1):')
    for name, vals in per_term.items():
        if len(vals) < 2:
            print(f'    {name:>9}: n/a (needs ≥ 2 seeds)')
            continue
        m, sd = mean(vals), statistics.stdev(vals)
        if sd == 0:
            print(f'    {name:>9}: mean {f(m)}, sd 0')
            continue
        t = m / (sd / math.sqrt(len(vals)))
        print(f'    {name:>9}: mean {f(m)} ± {sd:.5f} (sd), t = {t:+.2f}, p = {t_p_two_sided(t, len(vals) - 1):.3f}')
    series = {}
    for g in sorted(by_gen):
        vals = by_gen[g]
        series[g] = (len(vals), *[mean([v[i] for v in vals]) for i in range(3)])
    return {'n': n, 'seeds': len(runs), 'surv': ms, 'repro': mr, 'sel': msel, 'trans': mt,
            'frac_pos': frac_pos, 'seed_sel_pos': sum(v > 0 for v in seed_sel),
            'seed_trans_nonpos': sum(v <= 0 for v in seed_trans), 'seed_n': len(seed_sel), 'series': series}


def verdict(o, trait, eps):
    inherit = o['frac_pos'] > 0.5 and o['trans'] <= 0
    demand = all(abs(o[k]) < eps for k in ('surv', 'repro', 'trans'))
    negative = o['sel'] < 0
    if inherit:
        v = 'H-inherit'
    elif demand:
        v = 'H-demand'
    elif negative:
        v = 'selection negative (cost > benefit)'
    else:
        v = 'mixed / inconclusive'
    if inherit and demand:
        v += f' (caveat: all three |means| < eps={eps:g} too — effect below resolution)'
    print(f'verdict ({trait}): {v}')
    print(f"  H-inherit: frac(sel_surv+sel_repro > 0) over {o['n']} seed-gens = {o['frac_pos']:.3f} > 0.5"
          f" AND mean trans = {o['trans']:+.5f} <= 0  -> {inherit}")
    print(f"  H-demand:  |mean sel_surv| = {abs(o['surv']):.5f}, |mean sel_repro| = {abs(o['repro']):.5f},"
          f" |mean trans| = {abs(o['trans']):.5f}, all < eps = {eps:g}  -> {demand}")
    print(f"  selection negative: mean (sel_surv+sel_repro) = {o['sel']:+.5f} < 0  -> {negative}")
    print('  (rules checked in this order; first match wins)')
    o['verdict'] = v.split(' (caveat')[0]


# ---------- SVG ----------

def nice_ticks(lo, hi, target=5):
    if hi <= lo:
        pad = abs(hi) * 0.1 or 1.0
        lo, hi = lo - pad, hi + pad
    raw = (hi - lo) / target
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if (hi - lo) / step <= target:
            break
    k0, k1 = math.floor(lo / step + 1e-9), math.ceil(hi / step - 1e-9)
    dec = 0
    while dec < 12 and abs(step * 10 ** dec - round(step * 10 ** dec)) > 1e-6 * step * 10 ** dec:
        dec += 1
    return [k * step for k in range(k0, k1 + 1)], dec


def tick_label(v, dec):
    s = f'{v:.{dec}f}'
    if float(s) == 0:
        s = f'{0:.{dec}f}'
    return s.replace('-', '−')


def panel(x0, y0, w, h, title, ylabel, gens, lines):
    ml, mr, mt, mb = 72, 16, 34, 46
    pw, ph = w - ml - mr, h - mt - mb
    xs = [g for g in gens]
    vals = [v for _, ys in lines for v in ys if v is not None]
    yt, ydec = nice_ticks(min(vals + [0.0]), max(vals + [0.0]))
    xt, xdec = nice_ticks(min(xs), max(xs), 6)
    xt = [t for t in xt if min(xs) <= t <= max(xs)] or [min(xs), max(xs)]
    xlo, xhi = min(xs), max(xs) if max(xs) > min(xs) else min(xs) + 1
    ylo, yhi = yt[0], yt[-1]
    sx = lambda g: x0 + ml + (g - xlo) / (xhi - xlo) * pw
    sy = lambda v: y0 + mt + (yhi - v) / (yhi - ylo) * ph
    out = [f'<text x="{x0 + ml}" y="{y0 + 20}" class="title">{html.escape(title)}</text>']
    for t in yt:
        y = sy(t)
        out.append(f'<line x1="{x0 + ml}" x2="{x0 + ml + pw}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{x0 + ml - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{tick_label(t, ydec)}</text>')
    for t in xt:
        x = sx(t)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0 + mt + ph}" y2="{y0 + mt + ph + 5}" class="axis"/>')
        out.append(f'<text x="{x:.1f}" y="{y0 + mt + ph + 19}" class="tick" text-anchor="middle">{tick_label(t, xdec)}</text>')
    out.append(f'<line x1="{x0 + ml}" x2="{x0 + ml + pw}" y1="{y0 + mt + ph}" y2="{y0 + mt + ph}" class="axis"/>')
    out.append(f'<line x1="{x0 + ml}" x2="{x0 + ml + pw}" y1="{sy(0):.1f}" y2="{sy(0):.1f}" class="zero"/>')
    out.append(f'<text x="{x0 + ml + pw / 2:.1f}" y="{y0 + h - 8}" class="label" text-anchor="middle">generation</text>')
    cy = y0 + mt + ph / 2
    out.append(f'<text x="{x0 + 16}" y="{cy:.1f}" class="label" text-anchor="middle"'
               f' transform="rotate(-90 {x0 + 16} {cy:.1f})">{html.escape(ylabel)}</text>')
    for term, ys in lines:
        seg = []
        for g, v in zip(gens, ys):
            if v is None:
                if len(seg) > 1:
                    out.append(polyline(seg, term))
                seg = []
            else:
                seg.append((sx(g), sy(v)))
        if len(seg) > 1:
            out.append(polyline(seg, term))
        elif len(seg) == 1:
            out.append(f'<circle cx="{seg[0][0]:.1f}" cy="{seg[0][1]:.1f}" r="4" fill="{COLORS[term]}"/>')
    return out


def polyline(pts, term):
    p = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    return (f'<polyline points="{p}" fill="none" stroke="{COLORS[term]}" stroke-width="2"'
            f' stroke-linejoin="round" stroke-linecap="round"><title>{LABELS[term]}</title></polyline>')


def write_svg(path, results):
    pw, ph, top = 560, 330, 56
    width, height = 2 * pw + 20, top + ph * len(results) + 10
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"'
           ' font-family="system-ui, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">',
           '<style>.title{font-size:14px;font-weight:600;fill:#1f2328}.label{font-size:13px;fill:#4a4f55}'
           '.tick{font-size:12px;fill:#5f656b}.legend{font-size:13px;fill:#1f2328}'
           '.grid{stroke:#e8e9eb;stroke-width:1}.axis{stroke:#9aa0a6;stroke-width:1}'
           '.zero{stroke:#3c4043;stroke-width:1.2}</style>',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>']
    lx = 82
    for term in TERMS:
        out.append(f'<line x1="{lx}" x2="{lx + 26}" y1="24" y2="24" stroke="{COLORS[term]}" stroke-width="3"'
                   ' stroke-linecap="round"/>')
        out.append(f'<text x="{lx + 34}" y="28" class="legend">{LABELS[term]}</text>')
        lx += 34 + 8 * len(LABELS[term]) + 28
    for i, (trait, o) in enumerate(results):
        gens = sorted(o['series'])
        y0 = top + i * ph
        per_gen = [(term, [o['series'][g][k + 1] for g in gens]) for k, term in enumerate(TERMS)]
        cum = []
        for term, ys in per_gen:
            acc, c = 0.0, []
            for v in ys:
                acc += v
                c.append(acc)
            cum.append((term, c))
        n_max = max(o['series'][g][0] for g in gens)
        n_min = min(o['series'][g][0] for g in gens)
        nseeds = f'{n_max} seeds' if n_min == n_max else f'{n_min}–{n_max} seeds'
        out += panel(0, y0, pw, ph, f'{trait}: cross-seed mean per generation ({nseeds})',
                     f'Δ mean {trait} per gen', gens, per_gen)
        out += panel(pw + 20, y0, pw, ph, f'{trait}: cumulative sum of the cross-seed mean',
                     f'cumulative Δ {trait}', gens, cum)
    out.append('</svg>')
    with open(path, 'w') as fh:
        fh.write('\n'.join(out) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pattern', nargs='?', default='data/ab_sex_vs_division/ab_FACULT_s*.csv')
    ap.add_argument('--trait', action='append', help='hidden_n, cppn_nodes (repeatable / comma-separated)')
    ap.add_argument('--svg', help='write a line chart of the cross-seed terms')
    ap.add_argument('--eps', type=float, default=0.002, help='H-demand threshold, trait units per gen')
    args = ap.parse_args()
    traits = []
    for t in args.trait or ['hidden_n']:
        traits += [x.strip() for x in t.split(',') if x.strip() and x.strip() not in traits]
    paths = sorted(glob.glob(args.pattern), key=lambda p: (str(type(seed_of(p))), seed_of(p)))
    if not paths:
        print(f'no files match {args.pattern}')
        return 1
    print(f'{len(paths)} files: ' + ' '.join(os.path.basename(p) for p in paths))

    results = []
    for trait in traits:
        print()
        print(f'=============== {trait} ===============')
        runs = []
        for p in paths:
            run, missing = load(p, trait)
            if run is None:
                print(f'  skip {os.path.basename(p)}: missing columns {", ".join(missing)}')
            elif not run['terms']:
                print(f'  skip {os.path.basename(p)}: no gen >= 1 rows with all three terms')
            else:
                runs.append(run)
        if not runs:
            continue
        per_seed(runs, trait)
        print()
        o = cross_seed(runs, trait)
        print()
        verdict(o, trait, args.eps)
        results.append((trait, o))

    if len(results) > 1:
        print()
        rows = [('seeds', lambda o: f"{o['seeds']}"), ('seed-gens', lambda o: f"{o['n']}"),
                ('mean sel_surv', lambda o: f"{o['surv']:+.5f}"), ('mean sel_repro', lambda o: f"{o['repro']:+.5f}"),
                ('mean sel (surv+repro)', lambda o: f"{o['sel']:+.5f}"), ('mean trans', lambda o: f"{o['trans']:+.5f}"),
                ('mean total', lambda o: f"{o['sel'] + o['trans']:+.5f}"),
                ('frac seed-gens sel > 0', lambda o: f"{o['frac_pos']:.3f}"),
                ('seeds with mean sel > 0', lambda o: f"{o['seed_sel_pos']}/{o['seed_n']}"),
                ('seeds with mean trans <= 0', lambda o: f"{o['seed_trans_nonpos']}/{o['seed_n']}"),
                ('verdict', lambda o: o['verdict'])]
        w = max(22, *(len(o['verdict']) + 2 for _, o in results))
        print(f"{'side by side':28s}" + ''.join(f'{t:>{w}}' for t, _ in results))
        for name, fn in rows:
            print(f'{name:28s}' + ''.join(f'{fn(o):>{w}}' for _, o in results))

    if args.svg and results:
        write_svg(args.svg, results)
        print(f'\nchart written to {args.svg}')
    return 0 if results else 1


if __name__ == '__main__':
    sys.exit(main())
