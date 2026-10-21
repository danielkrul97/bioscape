#!/usr/bin/env python3
"""Summarise a diversity sweep directory (see diversity_sweep.sh).

For every seed with both a base_ and new_ CSV, prints per-variant means over
the last half of the run for the diversity-relevant columns, then the
cross-seed mean and how many seeds the new build wins on each metric.
"""
import csv
import glob
import os
import statistics
import sys

COLS = [
    ('lineage_count', 'higher'),
    ('kin_key_count', 'higher'),
    ('species_count', 'target'),
    ('predation_events', 'higher'),
    ('behavioral_entropy', 'higher'),
    ('weight_diversity_w1_norm', 'higher'),
    ('elite_coverage', 'higher'),
    ('births', 'higher'),
    ('cells', 'higher'),
]
SPECIES_TARGET = 24


def load(path):
    rows = [r for r in csv.DictReader(open(path)) if r.get('gen')]
    out = []
    for r in rows:
        d = {'gen': int(r['gen'])}
        for c, _ in COLS:
            try:
                d[c] = float(r[c])
            except (KeyError, TypeError, ValueError):
                d[c] = None
        out.append(d)
    return out


def window_mean(rows, col):
    if not rows:
        return None
    last_gen = rows[-1]['gen']
    sel = [r[col] for r in rows if r['gen'] >= last_gen / 2 and r[col] is not None]
    return statistics.mean(sel) if sel else None


def main(out_dir):
    seeds = sorted({os.path.basename(p)[len('base_seed'):-4] for p in glob.glob(f'{out_dir}/base_seed*.csv')})
    results = {}
    for seed in seeds:
        base = f'{out_dir}/base_seed{seed}.csv'
        new = f'{out_dir}/new_seed{seed}.csv'
        if not (os.path.exists(base) and os.path.exists(new)):
            continue
        b, n = load(base), load(new)
        results[seed] = {
            'gens': (b[-1]['gen'] if b else -1, n[-1]['gen'] if n else -1),
            'base': {c: window_mean(b, c) for c, _ in COLS},
            'new': {c: window_mean(n, c) for c, _ in COLS},
            'extinct': (len(b) > 0 and b[-1]['cells'] == 0, len(n) > 0 and n[-1]['cells'] == 0),
        }
    if not results:
        print('no complete seed pairs in', out_dir)
        return
    print(f"{'seed':>4} {'gens(b/n)':>10} " + ' '.join(f'{c[:14]:>29}' for c, _ in COLS))
    for seed, r in results.items():
        cells = ' '.join(
            f"{(r['base'][c] if r['base'][c] is not None else float('nan')):13.2f}/{(r['new'][c] if r['new'][c] is not None else float('nan')):13.2f}"
            for c, _ in COLS)
        print(f"{seed:>4} {r['gens'][0]:>4}/{r['gens'][1]:<4} {cells}")
    print()
    print(f"{'metric':26s} {'base mean':>12} {'new mean':>12} {'new wins':>9}")
    for c, direction in COLS:
        bs = [r['base'][c] for r in results.values() if r['base'][c] is not None]
        ns = [r['new'][c] for r in results.values() if r['new'][c] is not None]
        if not bs or not ns:
            continue
        if direction == 'target':
            wins = sum(abs(r['new'][c] - SPECIES_TARGET) < abs(r['base'][c] - SPECIES_TARGET)
                       for r in results.values() if r['new'][c] is not None and r['base'][c] is not None)
        else:
            wins = sum(r['new'][c] > r['base'][c]
                       for r in results.values() if r['new'][c] is not None and r['base'][c] is not None)
        print(f"{c:26s} {statistics.mean(bs):12.2f} {statistics.mean(ns):12.2f} {wins:>5}/{len(results)}")
    ext = [(s, r['extinct']) for s, r in results.items() if any(r['extinct'])]
    print('extinctions (base,new):', ext if ext else 'none')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'data/diversity_sweep')
