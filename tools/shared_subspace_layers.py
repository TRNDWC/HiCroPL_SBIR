"""M4 per layer: the additive shares of M4 (mis, var_p, var_s, agree) at blocks 1-11 and at the output.

    python -m tools.shared_subspace_layers --features r1_features.pt --out shared_subspace_layers.csv

Feature per layer = CLS token after block l (L2-normalised per image, averaged per class and half by
tools/export_features.py; stored in fp16). NOT the [CLS | mean patch] feature of M1b. 'out' = the final
feature (as in M4). Per layer, separately: shared directions from the 104 SEEN classes (top-k_90
eigenvectors of sym(M_p^T M_s)), then on the 21 test classes the shares inside shared / pca / random
(mean of --n_random frames). Descriptive: no decision rule.
"""
import argparse
import csv

import numpy as np
import torch

from tools.domain_token_probe import SIDES
from tools.shared_subspace_probe import centred_means, norm, pca_basis, shared_basis, shares


def subspace_rows(tag, layer, mp, ms, tp, ts, rng, n_random):
    val, vec = shared_basis(mp, ms)
    pos = val.clamp(min=0)
    k = int((torch.cumsum(pos, 0) / pos.sum() < 0.9).sum().item()) + 1
    dim = mp.shape[1]
    tp, ts = tp / tp.norm(), ts / ts.norm()
    out = []
    for name, u in (('full', torch.eye(dim, dtype=torch.float64)), ('shared', vec[:, :k]),
                    ('pca', pca_basis(torch.cat([mp, ms]))[:, :k])):
        out.append(dict(model=tag, layer=layer, subspace=name, k=u.shape[1], **shares(tp, ts, u)))
    rnd = [shares(tp, ts, torch.linalg.qr(torch.as_tensor(rng.standard_normal((dim, k))))[0])
           for _ in range(n_random)]
    out.append(dict(model=tag, layer=layer, subspace='random', k=k,
                    **{m: float(np.mean([r[m] for r in rnd])) for m in rnd[0]}))
    return out


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', default='r1_features.pt')
    ap.add_argument('--out', default='shared_subspace_layers.csv')
    ap.add_argument('--n_random', type=int, default=50)
    a = ap.parse_args()
    d = torch.load(a.features, map_location='cpu', weights_only=True)
    n_seen, n_cls = d['n_seen'], len(d['classes'])
    models = sorted({k[0] for k in d['layer']}, key=lambda t: (t != 'clip', t))
    rng = np.random.default_rng(0)
    rows = []
    for tag in models:
        # [class * 2 + half, layer, 768] -> class means (two halves weigh the same)
        cm = {s: d['layer'][tag, s].double().view(n_cls, 2, -1, d['layer'][tag, s].shape[-1]).mean(1) for s in SIDES}
        for l in range(cm['photo'].shape[1]):
            m = {s: cm[s][:, l] for s in SIDES}
            c = {s: m[s] - m[s][:n_seen].mean(0) for s in SIDES}
            mp, ms = c['photo'][:n_seen], c['sketch'][:n_seen]
            tp, ts = (m[s][n_seen:] - m[s][n_seen:].mean(0) for s in SIDES)
            # fp16 storage: compare the test class structure with the rounding error of a stored mean
            q_err = (m['photo'][n_seen:].abs() * 2 ** -11).norm(dim=1).mean().item()
            r = subspace_rows(tag, l + 1, mp, ms, tp, ts, rng, a.n_random)
            for x in r:
                x['class_spread_over_fp16'] = (tp.norm(dim=1).mean().item() / q_err)
            rows += r
        own = {s: norm(d['feat'][tag, s, 'own']) for s in SIDES}
        seen = {s: d['y'][s] < n_seen for s in SIDES}
        mp, ms = (centred_means(own[s][seen[s]], d['y'][s][seen[s]], n_seen) for s in SIDES)
        tp, ts = (centred_means(own[s][~seen[s]], d['y'][s][~seen[s]] - n_seen, n_cls - n_seen) for s in SIDES)
        rows += [dict(x, class_spread_over_fp16=np.nan) for x in subspace_rows(tag, 'out', mp, ms, tp, ts, rng, a.n_random)]
        print(tag, 'done', flush=True)

    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('\nmodel            layer  k  | full agree | shared: mis  var_p var_s agree | pca: mis  agree | random: mis agree | spread/fp16')
    for tag in models:
        for layer in [*range(1, 12), 'out']:
            g = {r['subspace']: r for r in rows if r['model'] == tag and r['layer'] == layer}
            s, p, rd = g['shared'], g['pca'], g['random']
            print(f"{tag[-16:]:16s} {layer!s:>5} {s['k']:3d} |   {g['full']['agree']:+.3f}   | "
                  f"{s['mis']:.3f} {s['var_p']:.3f} {s['var_s']:.3f} {s['agree']:+.3f} | "
                  f"{p['mis']:.3f} {p['agree']:+.3f} | {rd['mis']:.3f} {rd['agree']:+.3f} | "
                  f"{s['class_spread_over_fp16']:.0f}")
    print(f'Saved {a.out}')


if __name__ == '__main__':
    main()
