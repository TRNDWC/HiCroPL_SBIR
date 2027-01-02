"""Summarise ablation runs: mean +- std over seeds of the LAST epoch.

    python scripts/summarize.py [--runs runs] [--dataset sketchy2] [--seeds 42 1 2] [--out tables.md]

Reads runs/<dataset>/<config>_<same_class>/seed<seed>/train.log. The validation line
printed by the model is "mAP@<k>: x, P@<k>: y, Best mAP: z"; the FIRST one in a log is
Lightning's sanity check (2 batches), so a complete 10-epoch run has 11 lines and the
last one is epoch 9. A run is counted only if DONE exists and it has exactly
epochs + 1 lines; otherwise it is missing. A cell with any seed missing prints
"thieu (n/N)" instead of a mean, so seed counts are never mixed.
Numbers are in percent. std is the sample std (ddof = 1).
If eval_dist.json exists the d_same / d_diff / ratio columns are filled as well.
"""
import argparse
import json
import os
import re
import statistics

LINE = re.compile(r'mAP@(\w+): ([0-9.]+), P@(\d+): ([0-9.]+), Best mAP')
# metric convention per dataset (same as the model's validation)
METRIC = {'sketchy2': ('mAP@200', 'P@200'), 'tuberlin': ('mAP@all', 'P@100'),
          'quickdraw': ('mAP@all', 'P@200')}
TABLES = [
    # (title, dataset or None = --dataset, [(config, same_class)])
    ('Bang 1: FULL tren sketchy2', 'sketchy2', [('FULL', None)]),
    ('Bang 2: FULL tren tuberlin', 'tuberlin', [('FULL', None)]),
    ('Bang 3: FULL tren quickdraw', 'quickdraw', [('FULL', None)]),
    ('Bang 4', None, [('N0', 'push'), ('S0', 'push'), ('LAUG', None), ('FULL', None)]),
    ('Bang 5', None, [('N0', 'push'), ('NOISE', 'push'), ('TEXT2SK', 'push'), ('S0', 'push')]),
    ('Bang 6', None, [('TEXT2VIS', 'push'), ('SK2PH', 'push'), ('BIDIR', 'push'), ('S0', 'push')]),
    ('Bang 7', None, [('LIN1', 'push'), ('LINALL', 'push'), ('NOSG', 'push'), ('S0', 'push')]),
    ('Bang 8', None, [('S0', 'push'), ('AUGONLY', 'push'), ('FROZEN', None), ('FULL', None)]),
    ('Bang 9', None, [('N0', 'push'), ('TEXT2SK', 'push'), ('S0', 'push'), ('FULL', None)]),
    ('Bang 10', None, [('S0', 'push'), ('FULL', 'push'), ('FULL', 'ignore'), ('FULL', 'pull')]),
]


def read_run(d, epochs):
    log = os.path.join(d, 'train.log')
    if not (os.path.isfile(os.path.join(d, 'DONE')) and os.path.isfile(log)):
        return None
    hits = [LINE.search(l) for l in open(log, errors='replace')]
    hits = [h for h in hits if h]
    if len(hits) != epochs + 1:
        return None
    m = hits[-1]
    out = {f'mAP@{m.group(1)}': 100 * float(m.group(2)), f'P@{m.group(3)}': 100 * float(m.group(4))}
    dist = os.path.join(d, 'eval_dist.json')
    if os.path.isfile(dist):
        out.update({k: json.load(open(dist))[k] for k in ('d_same', 'd_diff', 'ratio')})
    return out


def cell(vals, key, n_seeds, fmt):
    got = [v[key] for v in vals if v is not None and key in v]
    if len(got) < n_seeds:
        return f'thieu ({len(got)}/{n_seeds})'
    sd = statistics.stdev(got) if len(got) > 1 else 0.0
    return f'{statistics.mean(got):{fmt}} +- {sd:{fmt}}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--dataset', default='sketchy2', choices=sorted(METRIC))
    ap.add_argument('--same_class', default='push', choices=['push', 'ignore', 'pull'],
                    help='SAME_CLASS for FULL / LAUG / FROZEN outside table 10')
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 1, 2])
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    lines = [f'Seeds: {a.seeds}; epoch cuoi (epoch {a.epochs - 1}); don vi %.', '']
    for title, ds, rows in TABLES:
        ds = ds or a.dataset
        m, p = METRIC[ds]
        lines += [f'## {title} ({ds})', '',
                  f'| Cau hinh | SAME_CLASS | {m} | {p} | d_same | d_diff | d_same/d_diff |',
                  '|---|---|---|---|---|---|---|']
        for cfg, sc in rows:
            sc = sc or a.same_class
            vals = [read_run(os.path.join(a.runs, ds, f'{cfg}_{sc}', f'seed{s}'), a.epochs) for s in a.seeds]
            n = len(a.seeds)
            lines.append(f'| {cfg} | {sc} | {cell(vals, m, n, ".2f")} | {cell(vals, p, n, ".2f")} | '
                         f'{cell(vals, "d_same", n, ".4f")} | {cell(vals, "d_diff", n, ".4f")} | '
                         f'{cell(vals, "ratio", n, ".4f")} |')
        lines.append('')
    text = '\n'.join(lines)
    print(text)
    if a.out:
        open(a.out, 'w').write(text + '\n')


if __name__ == '__main__':
    main()
