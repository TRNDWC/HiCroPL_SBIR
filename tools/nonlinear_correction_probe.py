"""M6b. M6 with NON-LINEAR predictors: can the M5 class-mean correction be predicted from the sketch
feature by kNN or a small MLP learned on the seen classes only? Non-oracle, offline.

    python -m tools.nonlinear_correction_probe --features r1_features.pt --out nonlinear_correction.csv

Target and input exactly as M6 (tools/learned_correction_probe.py): for a seen sketch x of class c,
t = P_U[(mu_p,c - m_p) - (mu_s,c - m_s)], input x - m_s (seen, class-balanced domain means).
Test sketch: x' = normalise(x + P_U pred(x)); photos unchanged; retrieval mAP@200 as in M5.
    knn   pred = mean target of the K most similar SEEN sketches (cosine). K from {5..500} by 5-fold
          cross-validation over seen classes (held-out squared error).
    mlp   512 -> 512 -> 512, GELU, last layer initialised at 0 (starts at "no correction"), full-batch
          Adam lr 1e-3, MSE. Weight decay in {0, 1e-3, 1e-2} and the number of epochs (<= --epochs)
          chosen on one held-out fold of seen classes (20%), then refit on all seen classes.
U = full (identity) and shared (top k_90 of sym(M_p^T M_s), seen).
Control `perm`: the same predictor and hyper-parameters, targets of every seen class given to another
class (--n_perm derangements).

DECISION RULE (same as M6, fixed before running; best checkpoints, gain in mAP@200 points):
    predictable      some (predictor, U) with gain >= +1.0, class-bootstrap CI above 0 and above the
                     max perm gain of that (predictor, U), in all 3 seeds
    not predictable  the best (predictor, U) has gain < +0.3 or CI containing 0, in >= 2 of 3 seeds
    otherwise        undecided
"""
import argparse
import csv

import numpy as np
import torch
import torch.nn as nn

from tools.domain_token_probe import SIDES, ClassBootstrap, ci, retrieval
from tools.shared_subspace_probe import class_means, norm, shared_basis

KS = (5, 10, 20, 50, 100, 200, 500)
WDS = (0.0, 1e-3, 1e-2)


def knn_pred(q, ref, t, k, chunk=2048):
    out = []
    for i in range(0, len(q), chunk):
        idx = (q[i:i + chunk] @ ref.t()).topk(k, dim=1).indices
        out.append(t[idx].mean(1))
    return torch.cat(out)


def train_mlp(x, t, wd, epochs, seed=0, val=None):
    """Returns (model, validation curve). Full batch, float32."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], 512), nn.GELU(), nn.Linear(512, t.shape[1]))
    nn.init.zeros_(net[2].weight)
    nn.init.zeros_(net[2].bias)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=wd)
    curve = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = (net(x) - t).pow(2).sum(1).mean()
        loss.backward()
        opt.step()
        if val is not None:
            with torch.no_grad():
                curve.append((net(val[0]) - val[1]).pow(2).sum(1).mean().item())
    return net, curve


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', default='r1_features.pt')
    ap.add_argument('--out', default='nonlinear_correction.csv')
    ap.add_argument('--n_perm', type=int, default=3)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=300)
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    d = torch.load(a.features, map_location='cpu', weights_only=True)
    n_seen = d['n_seen']
    n_test = len(d['classes']) - n_seen
    models = sorted({k[0] for k in d['feat']}, key=lambda t: (t != 'clip', t))
    seen = {s: d['y'][s] < n_seen for s in SIDES}
    ys = {s: d['y'][s][seen[s]] for s in SIDES}
    yt = {s: d['y'][s][~seen[s]] - n_seen for s in SIDES}
    boot = ClassBootstrap(n_test)
    rng = np.random.default_rng(0)
    fold_of = torch.as_tensor(rng.permutation(n_seen) % a.folds)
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
        cls_delta = (mu['photo'] - m['photo']) - (mu['sketch'] - m['sketch'])
        val, vec = shared_basis(mu['photo'] - m['photo'], mu['sketch'] - m['sketch'])
        pos = val.clamp(min=0)
        k90 = int((torch.cumsum(pos, 0) / pos.sum() < 0.9).sum().item()) + 1
        xq = xs['sketch']                                  # normalised seen sketches (kNN reference)
        X = (xq - m['sketch']).float()
        xt = {s: own[s][~seen[s]] for s in SIDES}
        Xt = (xt['sketch'] - m['sketch']).float()
        g, yg = xt['photo'].float(), yt['photo']
        base_ap, _ = retrieval(xt['sketch'].float(), g, yt['sketch'], yg, 200, 200)
        fold_img = fold_of[ys['sketch']]

        def score(pred, name, u, extra, perm_gains):
            ap_, p_ = retrieval(norm(xt['sketch'] + pred.double()).float(), g, yt['sketch'], yg, 200, 200)
            lo, hi = ci(boot(ap_ - base_ap, yt['sketch'].numpy()))
            rows.append(dict(model=tag, predictor=name, subspace=u, base_map=base_ap.mean(), map=ap_.mean(),
                             p=p_.mean(), gain=ap_.mean() - base_ap.mean(), gain_lo=lo, gain_hi=hi,
                             gain_perm=float(np.mean(perm_gains)), gain_perm_max=float(np.max(perm_gains)), **extra))

        def gain_of(pred):
            return retrieval(norm(xt['sketch'] + pred.double()).float(), g, yt['sketch'], yg, 200, 200)[0].mean() - base_ap.mean()

        for uname, u in (('full', torch.eye(512, dtype=torch.float64)), ('shared', vec[:, :k90])):
            P = u @ u.t()
            tgt = lambda delta: (delta @ P)[ys['sketch']]
            t = tgt(cls_delta)
            # ---- kNN: K by class-fold CV
            err = {}
            for K in KS:
                e = 0.0
                for f in range(a.folds):
                    tr, te = fold_img != f, fold_img == f
                    e += (knn_pred(xq[te], xq[tr], t[tr], K) - t[te]).pow(2).sum().item()
                err[K] = e
            K = min(err, key=err.get)
            pg = [gain_of(knn_pred(xt['sketch'], xq, tgt(cls_delta[p]), K)) for p in perms]
            score(knn_pred(xt['sketch'], xq, t, K), 'knn', uname, dict(hyper=f'K={K}'), pg)
            # ---- MLP: wd and epochs on one held-out fold, refit on all seen
            tf = t.float()
            tr, te = fold_img != 0, fold_img == 0
            best = (np.inf, None, None)
            for wd in WDS:
                _, curve = train_mlp(X[tr], tf[tr], wd, a.epochs, val=(X[te], tf[te]))
                ep = int(np.argmin(curve)) + 1
                if curve[ep - 1] < best[0]:
                    best = (curve[ep - 1], wd, ep)
            _, wd, ep = best
            net, _ = train_mlp(X, tf, wd, ep)
            with torch.no_grad():
                pred = net(Xt).double() @ P
            pg = []
            for p in perms:
                netp, _ = train_mlp(X, tgt(cls_delta[p]).float(), wd, ep)
                with torch.no_grad():
                    pg.append(gain_of(netp(Xt).double() @ P))
            score(pred, 'mlp', uname, dict(hyper=f'wd={wd:g},epochs={ep}'), pg)
        print(f'{tag}: k_90 = {k90}, uncorrected mAP@200 {100 * base_ap.mean():.2f}', flush=True)

    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('\nmodel            pred subspace hyper                | mAP@200 base -> corrected | gain [95% CI]          | perm mean / max')
    for r in rows:
        print(f"{r['model'][-16:]:16s} {r['predictor']:4s} {r['subspace']:7s} {r['hyper']:22s} | "
              f"{100 * r['base_map']:6.2f} -> {100 * r['map']:6.2f} | {100 * r['gain']:+5.2f} "
              f"[{100 * r['gain_lo']:+5.2f},{100 * r['gain_hi']:+5.2f}] | {100 * r['gain_perm']:+5.2f} / {100 * r['gain_perm_max']:+5.2f}")
    print('\nDECISION (best checkpoints):')
    good = bad = 0
    best_models = [mdl for mdl in models if mdl.endswith('_best')]
    for mdl in best_models:
        rr = [r for r in rows if r['model'] == mdl]
        ok = [f"{r['predictor']}/{r['subspace']}" for r in rr
              if 100 * r['gain'] >= 1.0 and r['gain_lo'] > 0 and r['gain'] > r['gain_perm_max']]
        top = max(rr, key=lambda r: r['gain'])
        good += bool(ok)
        bad += (100 * top['gain'] < 0.3) or top['gain_lo'] <= 0
        print(f"  {mdl}: best {top['predictor']}/{top['subspace']} {100 * top['gain']:+.2f} "
              f"[{100 * top['gain_lo']:+.2f},{100 * top['gain_hi']:+.2f}], passing: {ok or 'none'}")
    verdict = 'predictable' if good == len(best_models) else 'not predictable' if bad >= 2 else 'undecided'
    print(f'  -> {verdict}')
    print(f'Saved {a.out}')


if __name__ == '__main__':
    main()
