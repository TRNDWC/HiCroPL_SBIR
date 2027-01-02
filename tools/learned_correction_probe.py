"""M6. Can the class-mean correction of M5 be PREDICTED from the sketch itself, with a map learned on the
seen classes only? Non-oracle: nothing of the test classes (labels, means, statistics) is used.

    python -m tools.learned_correction_probe --features r1_features.pt --out learned_correction.csv

On the 104 seen classes (60 images per class and domain), for a sketch x of class c:
    target  t = P_U [ (mu_p,c - m_p) - (mu_s,c - m_s) ]   (the M5 oracle correction of its class)
    input   x - m_s                                       (m_* = class-balanced SEEN domain means)
Ridge regression t ~ (x - m_s) W, lambda = r * tr(X^T X) / 512, r chosen by 5-fold cross-validation over
SEEN classes (about 21 held-out classes per fold, like the test set), held-out squared error.
Test sketch: x' = normalise( x + (x - m_s) W ). Photos unchanged. Retrieval as in M5 (mAP@200).
Subspaces U as in M4/M5 (shared, pca: top k_90 from seen; full = identity).
Control `perm`: the same fit, but every seen class gets the target of another class (5 random
derangements, mean): a gain there comes from a generic transform, not from class information.
Also reported: R^2 of the prediction on held-out seen classes (CV) and on the test classes
(oracle targets used ONLY to score, never to fit).

DECISION RULE, fixed before running (best checkpoints, gain = mAP@200 points over uncorrected):
    predictable      gain(full or shared) >= +1.0, its class-bootstrap CI above 0, and above the max gain over the perm runs,
                     in all 3 seeds
    not predictable  the best of gain(full), gain(shared) < +0.3 or its CI contains 0, in >= 2 of 3 seeds
    otherwise        undecided
"""
import argparse
import csv

import numpy as np
import torch

from tools.domain_token_probe import SIDES, ClassBootstrap, ci, retrieval
from tools.shared_subspace_probe import class_means, norm, pca_basis, shared_basis

RATIOS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def ridge(x, t, r):
    g = x.t() @ x
    lam = r * torch.trace(g) / g.shape[0]
    return torch.linalg.solve(g + lam * torch.eye(g.shape[0], dtype=g.dtype), x.t() @ t)


def r2(pred, t):
    return 1 - (pred - t).pow(2).sum().item() / (t - t.mean(0)).pow(2).sum().item()


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', default='r1_features.pt')
    ap.add_argument('--out', default='learned_correction.csv')
    ap.add_argument('--n_perm', type=int, default=5)
    ap.add_argument('--folds', type=int, default=5)
    a = ap.parse_args()

    d = torch.load(a.features, map_location='cpu', weights_only=True)
    n_seen = d['n_seen']
    n_test = len(d['classes']) - n_seen
    models = sorted({k[0] for k in d['feat']}, key=lambda t: (t != 'clip', t))
    seen = {s: d['y'][s] < n_seen for s in SIDES}
    ys = {s: d['y'][s][seen[s]] for s in SIDES}
    yt = {s: d['y'][s][~seen[s]] - n_seen for s in SIDES}
    boot = ClassBootstrap(n_test)
    rng = np.random.default_rng(0)
    fold_of = rng.permutation(n_seen) % a.folds          # class -> fold
    perms = []
    while len(perms) < a.n_perm:
        p = rng.permutation(n_seen)
        if (p != np.arange(n_seen)).all():
            perms.append(torch.as_tensor(p))
    rows = []

    for tag in models:
        own = {s: norm(d['feat'][tag, s, 'own']) for s in SIDES}
        xs = {s: own[s][seen[s]] for s in SIDES}
        mu = {s: class_means(xs[s], ys[s], n_seen) for s in SIDES}
        m = {s: mu[s].mean(0) for s in SIDES}
        cls_delta = (mu['photo'] - m['photo']) - (mu['sketch'] - m['sketch'])        # [104, 512]
        val, vec = shared_basis(mu['photo'] - m['photo'], mu['sketch'] - m['sketch'])
        pos = val.clamp(min=0)
        k = int((torch.cumsum(pos, 0) / pos.sum() < 0.9).sum().item()) + 1
        pca = pca_basis(torch.cat([mu['photo'] - m['photo'], mu['sketch'] - m['sketch']]))
        X = xs['sketch'] - m['sketch']
        xt = {s: own[s][~seen[s]] for s in SIDES}
        Xt = xt['sketch'] - m['sketch']
        # oracle test targets, ONLY for scoring R^2
        mt = {s: class_means(xt[s], yt[s], n_test) for s in SIDES}
        t_test = ((mt['photo'] - mt['photo'].mean(0)) - (mt['sketch'] - mt['sketch'].mean(0)))[yt['sketch']]
        g, yg = xt['photo'].float(), yt['photo']
        base_ap, base_p = retrieval(xt['sketch'].float(), g, yt['sketch'], yg, 200, 200)
        fold_img = torch.as_tensor(fold_of)[ys['sketch']]

        def fit(delta, proj):
            """CV over seen classes for r, then refit on all seen. Returns (W, r, held-out R^2)."""
            t = (delta @ proj @ proj.t())[ys['sketch']]
            err = {}
            for r in RATIOS:
                e = 0.0
                for f in range(a.folds):
                    tr, te = fold_img != f, fold_img == f
                    e += (X[te] @ ridge(X[tr], t[tr], r) - t[te]).pow(2).sum().item()
                err[r] = e
            r = min(err, key=err.get)
            pred_cv = torch.zeros_like(t)
            for f in range(a.folds):
                tr, te = fold_img != f, fold_img == f
                pred_cv[te] = X[te] @ ridge(X[tr], t[tr], r)
            return ridge(X, t, r), r, r2(pred_cv, t)

        for name, u in (('full', torch.eye(512, dtype=torch.float64)), ('shared', vec[:, :k]), ('pca', pca[:, :k])):
            W, r, r2_cv = fit(cls_delta, u)
            pred = Xt @ W
            ap_, p_ = retrieval(norm(xt['sketch'] + pred).float(), g, yt['sketch'], yg, 200, 200)
            lo, hi = ci(boot(ap_ - base_ap, yt['sketch'].numpy()))
            pg = []
            for perm in perms:
                Wp, _, _ = fit(cls_delta[perm], u)
                pg.append(retrieval(norm(xt['sketch'] + Xt @ Wp).float(), g, yt['sketch'], yg, 200, 200)[0].mean()
                          - base_ap.mean())
            rows.append(dict(model=tag, subspace=name, k=u.shape[1], ratio=r, r2_cv_seen=r2_cv,
                             r2_test=r2(pred, t_test @ u @ u.t()), base_map=base_ap.mean(), map=ap_.mean(),
                             p=p_.mean(), gain=ap_.mean() - base_ap.mean(), gain_lo=lo, gain_hi=hi,
                             gain_perm=float(np.mean(pg)), gain_perm_max=float(np.max(pg))))
        print(f'{tag}: k_90 = {k}, uncorrected mAP@200 {100 * base_ap.mean():.2f}', flush=True)

    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('\nmodel            subspace   k  ratio  | R2 cv-seen  R2 test | mAP@200 base -> learned | gain [95% CI]          | perm mean / max')
    for r in rows:
        print(f"{r['model'][-16:]:16s} {r['subspace']:7s} {r['k']:4d} {r['ratio']:6.0e} |   {r['r2_cv_seen']:+.3f}   {r['r2_test']:+.3f} | "
              f"{100 * r['base_map']:6.2f} -> {100 * r['map']:6.2f} | {100 * r['gain']:+5.2f} "
              f"[{100 * r['gain_lo']:+5.2f},{100 * r['gain_hi']:+5.2f}] | {100 * r['gain_perm']:+5.2f} / {100 * r['gain_perm_max']:+5.2f}")
    print('\nDECISION (best checkpoints):')
    best = [mdl for mdl in models if mdl.endswith('_best')]
    good = bad = 0
    for mdl in best:
        rr = {r['subspace']: r for r in rows if r['model'] == mdl}
        ok = [s for s in ('full', 'shared') if 100 * rr[s]['gain'] >= 1.0 and rr[s]['gain_lo'] > 0
              and rr[s]['gain'] > rr[s]['gain_perm_max']]
        top = max(('full', 'shared'), key=lambda s: rr[s]['gain'])
        weak = 100 * rr[top]['gain'] < 0.3 or rr[top]['gain_lo'] <= 0
        good += bool(ok)
        bad += weak
        print(f"  {mdl}: full {100 * rr['full']['gain']:+.2f}, shared {100 * rr['shared']['gain']:+.2f}, "
              f"passing: {ok or 'none'}")
    verdict = 'predictable' if good == len(best) else 'not predictable' if bad >= 2 else 'undecided'
    print(f'  -> {verdict}')
    print(f'Saved {a.out}')


if __name__ == '__main__':
    main()
