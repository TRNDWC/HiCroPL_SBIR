"""Does the photo-sketch gap left after training (INFO, STRUCT of M1) lie in the directions the two
domains share, or in the directions only one of them has? Offline: reads the file written by
tools/export_features.py (nothing is forwarded).

    python -m tools.shared_subspace_probe --features r1_features.pt --out shared_subspace.csv

1. SHARED DIRECTIONS, estimated on the SEEN classes only (60 images per class and domain).
   Per domain: L2-normalised features, minus the class-balanced domain mean, class means M_s [104, 512].
   A = (M_p^T M_s + M_s^T M_p) / 2 / n_cls. Eigenvectors with the largest eigenvalues are the
   directions along which the classes vary IN BOTH domains and in the same way ("shared").
   k_90 = smallest k whose eigenvalues reach 90% of the sum of the positive eigenvalues (seen only).

2. ON THE 21 TEST CLASSES, exactly the M1 protocol (tools/domain_gap_probe.decompose, up to 50
   images per class and half), after projecting every feature on a subspace U (x -> x U):
       PP, SS, PS, PS0, INFO = PP - SS, STRUCT = SS - PS, SHIFT = PS - PS0
   Subspaces, all of the same size k unless said otherwise:
       shared     top-k eigenvectors of A
       rest       its orthogonal complement (512 - k)
       pca        top-k principal directions of the pooled seen class means [M_p; M_s] (control:
                  "directions where classes vary", without asking that the two domains agree)
       random     50 random orthonormal k-frames (control: chance)
   Also additive shares on the test class means T_s (centred, each divided by its Frobenius norm):
       mis   = ||(T_p - T_s) U||^2 / ||T_p - T_s||^2   share of the structural mismatch inside U
       var_s = ||T_s U||^2 / ||T_s||^2                share of the class structure of domain s inside U
       agree = tr(U^T T_p^T T_s U) / sqrt(tr(U^T T_p^T T_p U) tr(U^T T_s^T T_s U))  (1 = same structure)

DECISION RULE, fixed before looking at the test numbers (direction "C": photo guides sketch only
along the shared directions):
   C has room       STRUCT inside `shared` (k = k_90) > 0 with the 95% class-bootstrap CI above 0,
                    in all 3 best checkpoints.
   C is refuted     that CI contains 0 or lies below 0 in at least 2 of the 3 best checkpoints,
                    while STRUCT inside `rest` is > 0 (CI above 0).
   Anything else    undecided. Final checkpoints and the k sweep are descriptive only.

Limits: measured on the test classes; intervals cover the classes, not the training seeds;
the shared directions come from class means (between-class structure), not from a classifier.
"""
import argparse
import csv

import numpy as np
import torch

from tools.domain_gap_probe import decompose, pick
from tools.domain_token_probe import SIDES, ClassBootstrap, ci


def norm(x):
    return torch.nn.functional.normalize(x.double(), dim=1)


def class_means(x, y, n):
    return torch.stack([x[y == c].mean(0) for c in range(n)])


def centred_means(x, y, n):
    m = class_means(x, y, n)
    return m - m.mean(0)


def shared_basis(mp, ms):
    a = (mp.t() @ ms + ms.t() @ mp) / 2 / len(mp)
    val, vec = torch.linalg.eigh(a)
    order = torch.argsort(val, descending=True)
    return val[order], vec[:, order]


def pca_basis(m):
    m = m - m.mean(0)
    _, _, vt = torch.linalg.svd(m, full_matrices=True)
    return vt.t()


def shares(tp, ts, u):
    d = tp - ts
    pr = lambda z: (z @ u).pow(2).sum().item()
    tot = lambda z: z.pow(2).sum().item()
    cross = torch.trace(u.t() @ tp.t() @ ts @ u).item()
    return dict(mis=pr(d) / tot(d), var_p=pr(tp) / tot(tp), var_s=pr(ts) / tot(ts),
                agree=cross / max(np.sqrt(pr(tp) * pr(ts)), 1e-24))


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', default='r1_features.pt')
    ap.add_argument('--out', default='shared_subspace.csv')
    ap.add_argument('--per_class', type=int, default=100, help='test images per class and domain (M1: 100)')
    ap.add_argument('--n_random', type=int, default=50)
    ap.add_argument('--ks', type=int, nargs='*', default=[8, 16, 32, 64])
    a = ap.parse_args()

    d = torch.load(a.features, map_location='cpu', weights_only=True)
    n_seen, classes = d['n_seen'], d['classes']
    n_test = len(classes) - n_seen
    models = sorted({k[0] for k in d['feat']}, key=lambda t: (t != 'clip', t))
    seen = {s: d['y'][s] < n_seen for s in SIDES}
    # test images: the M1 selection (pick on the paths, the same md5 halves)
    sel, h = {}, {}
    for s in SIDES:
        idx_t = torch.where(~seen[s])[0].numpy()
        paths = [d['paths'][s][i] for i in idx_t]
        i_sel, hh = pick(paths, a.per_class // 2)
        sel[s], h[s] = idx_t[i_sel], torch.as_tensor(hh)
        assert torch.equal(torch.as_tensor(hh), d['half'][s][sel[s]]), 'halves differ from the exported ones'
    yt = {s: d['y'][s][sel[s]] - n_seen for s in SIDES}
    boot = ClassBootstrap(n_test)
    ycls = np.arange(n_test)
    rng = np.random.default_rng(0)
    rows = []

    for tag in models:
        own = {s: norm(d['feat'][tag, s, 'own']) for s in SIDES}
        ms = {s: centred_means(own[s][seen[s]], d['y'][s][seen[s]], n_seen) for s in SIDES}
        val, vec = shared_basis(ms['photo'], ms['sketch'])
        pos = val.clamp(min=0)
        k90 = int((torch.cumsum(pos, 0) / pos.sum() < 0.9).sum().item()) + 1
        pca = pca_basis(torch.cat([ms['photo'], ms['sketch']]))
        xt = {s: own[s][sel[s]] for s in SIDES}
        tm = {s: centred_means(xt[s], yt[s], n_test) for s in SIDES}
        tm = {s: v / v.norm() for s, v in tm.items()}

        def measure(name, k, u):
            acc, _ = decompose({s: xt[s] @ u for s in SIDES}, yt, h, n_test)
            r = dict(model=tag, subspace=name, k=k, k90=k90, **{m: v.mean() for m, v in acc.items()})
            for m, diff in (('INFO', acc['PP'] - acc['SS']), ('STRUCT', acc['SS'] - acc['PS']),
                            ('SHIFT', acc['PS'] - acc['PS0'])):
                lo, hi = ci(boot(diff, ycls))
                r.update({m: diff.mean(), m + '_lo': lo, m + '_hi': hi})
            r.update(shares(tm['photo'], tm['sketch'], u))
            rows.append(r)
            return r

        measure('full', 512, torch.eye(512, dtype=torch.float64))
        for k in sorted(set([k90] + a.ks)):
            measure('shared', k, vec[:, :k])
            measure('rest', 512 - k, vec[:, k:])
            measure('pca', k, pca[:, :k])
            rnd = []
            for _ in range(a.n_random):
                q, _ = torch.linalg.qr(torch.as_tensor(rng.standard_normal((512, k))))
                acc, _ = decompose({s: xt[s] @ q for s in SIDES}, yt, h, n_test)
                rnd.append(dict(STRUCT=(acc['SS'] - acc['PS']).mean(), INFO=(acc['PP'] - acc['SS']).mean(),
                                SS=acc['SS'].mean(), PS=acc['PS'].mean(), PP=acc['PP'].mean(),
                                **shares(tm['photo'], tm['sketch'], q)))
            r = dict(model=tag, subspace='random', k=k, k90=k90)
            for m in rnd[0]:
                v = np.array([x[m] for x in rnd])
                r.update({m: v.mean(), m + '_lo': np.percentile(v, 2.5), m + '_hi': np.percentile(v, 97.5)})
            rows.append(r)
        print(f'{tag}: k_90 = {k90}, positive eigenvalues {int((val > 0).sum())}, '
              f'top-5 share {(pos[:5].sum() / pos.sum()).item():.2f}', flush=True)

    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    f = lambda r, m: f"{r[m]:+.3f} [{r[m + '_lo']:+.3f},{r[m + '_hi']:+.3f}]" if m + '_lo' in r else '      -'
    print('\nmodel            subspace   k |   PP    SS    PS |  INFO [95% CI]           STRUCT [95% CI]        |  mis  var_p var_s agree')
    for r in rows:
        print(f"{r['model'][-16:]:16s} {r['subspace']:7s} {r['k']:4d} | {r['PP']:.3f} {r['SS']:.3f} {r['PS']:.3f} | "
              f"{f(r, 'INFO')}  {f(r, 'STRUCT')} | {r['mis']:.3f} {r['var_p']:.3f} {r['var_s']:.3f} {r['agree']:+.3f}")

    print('\nDECISION (k = k_90, best checkpoints):')
    best = [m for m in models if m.endswith('_best')]
    room = refute = 0
    for m in best:
        sh = next(r for r in rows if r['model'] == m and r['subspace'] == 'shared' and r['k'] == r['k90'])
        rs = next(r for r in rows if r['model'] == m and r['subspace'] == 'rest' and r['k'] == 512 - r['k90'])
        room += sh['STRUCT_lo'] > 0
        refute += (sh['STRUCT_lo'] <= 0) and (rs['STRUCT_lo'] > 0)
        print(f"  {m}: k_90 = {sh['k']}, STRUCT shared {f(sh, 'STRUCT')}, rest {f(rs, 'STRUCT')}")
    verdict = ('C has room' if room == len(best) else
               'C is refuted' if refute >= 2 else 'undecided')
    print(f'  -> {verdict} ({room}/{len(best)} with room, {refute}/{len(best)} refuting)')
    print(f'Saved {a.out}')


if __name__ == '__main__':
    main()
