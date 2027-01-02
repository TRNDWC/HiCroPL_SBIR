"""M8. Test-time, label-free version of the M5 oracle: can the UNLABELLED test gallery (photos) pull the test
sketches onto the right class means, and does that do more than plain query expansion? Offline, on the
output features written by tools/export_features.py (no forward pass). Transductive: it uses the whole test
photo set and the whole test sketch set, without labels; the protocol changes.

    python -m tools.transductive_gallery_probe --features r1_features.pt --out transductive_gallery.csv

Methods (all features L2-normalised; m_p, m_s = plain means of the test photos / test sketches):
    AQE   query expansion:  q' = norm(q + alpha * mean of the top-k gallery photos of q).
          Reported twice: (alpha, k) chosen on the SEEN split (seen sketches vs seen photos), and the best
          (alpha, k) on the TEST split itself (optimistic baseline, used by the decision rule).
    B2    domain-level correction (primary): spherical k-means with K clusters on the test photos and,
          separately, on the test sketches; sketch clusters matched one-to-one to photo clusters (Hungarian on
          the cosine of the centred centroids); every sketch of sketch cluster j moves by
              delta_j = (mean photos of matched cluster - m_p) - (mean sketches of cluster j - m_s)
          i.e. M5's correction with clusters in place of classes; the spread inside a cluster is kept.
    B1    as B2, but each sketch is assigned to the photo cluster whose centred centroid is nearest; the sketch
          'cluster' = the sketches assigned to that photo cluster.
    beta  q' = norm(q + beta * delta). Primary beta = 1 (the oracle form), fixed in advance.
    K     21 = the number of test classes (an assumption: it uses that number). 10 and 42 for sensitivity.
Also: cluster purity (photos, sketches) and the share of sketches matched to a photo cluster whose majority
class is their own class; the oracle M5 'full' correction as the ceiling.

DECISION RULE, fixed before running (gain = mAP@200 - uncorrected, points, best checkpoints, K = 21, beta = 1):
    D5 worth pursuing    gain(B2) >= +2.0 with CI above 0, AND gain(B2) - gain(AQE test-tuned) >= +1.0 with
                         paired CI above 0, in all 3 seeds
    D5 = only re-ranking gain(AQE test-tuned) >= +2.0 but the B2 - AQE condition fails in at least 2 seeds
    D5 dropped           gain(B2) < +1.0 in at least 2 seeds
    otherwise            undecided
The uncorrected mAP must reproduce the checkpoint (76.89 / 77.35 / 77.46), else nothing is valid.
"""
import argparse
import csv

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from tools.domain_token_probe import SIDES, ClassBootstrap, ci, retrieval
from tools.shared_subspace_probe import centred_means, norm

ALPHAS = (0.5, 1, 2, 4)
TOPK = (1, 3, 5, 10, 20, 50, 100, 200)


def kmeans(x, k, n_init=10, iters=60, seed=0):
    """Spherical k-means (cosine), k-means++ init; returns labels of the best of n_init runs."""
    g = torch.Generator().manual_seed(seed)
    x = x.float()
    best, best_obj = None, -np.inf
    for _ in range(n_init):
        c = x[torch.randint(len(x), (1,), generator=g)]
        for _ in range(1, k):
            dist = (1 - (x @ c.t()).max(1).values).clamp(min=0) ** 2
            c = torch.cat([c, x[torch.multinomial(dist + 1e-12, 1, generator=g)]])
        for _ in range(iters):
            lab = (x @ c.t()).argmax(1)
            new = torch.stack([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
            new = torch.nn.functional.normalize(new, dim=1)
            if torch.allclose(new, c, atol=1e-6):
                break
            c = new
        lab = (x @ c.t()).argmax(1)
        obj = (x * c[lab]).sum().item()
        if obj > best_obj:
            best, best_obj = lab, obj
    return best


def means(x, lab, k):
    return torch.stack([x[lab == j].mean(0) for j in range(k)])


def purity(lab, y):
    return sum(np.bincount(y[lab == j]).max() for j in np.unique(lab)) / len(y)


def majority(lab, y, k):
    return np.array([np.bincount(y[lab == j]).argmax() if (lab == j).any() else -1 for j in range(k)])


def aqe(q, g, alpha, k, chunk=1024):
    out = []
    for i in range(0, len(q), chunk):
        idx = (q[i:i + chunk] @ g.t()).topk(k, dim=1).indices
        out.append(q[i:i + chunk] + alpha * g[idx].mean(1))
    return torch.nn.functional.normalize(torch.cat(out), dim=1)


def domain_correction(xs, xp, k, mode, seed=0):
    """Returns per-sketch delta [n_s, D] and diagnostics. xs, xp L2-normalised (float)."""
    mp, ms = xp.mean(0), xs.mean(0)
    lp = kmeans(xp, k, seed=seed)
    cp = means(xp, lp, k)
    if mode == 'B2':
        ls = kmeans(xs, k, seed=seed + 1)
        cs = means(xs, ls, k)
        cost = -(torch.nn.functional.normalize(cs - ms, dim=1) @ torch.nn.functional.normalize(cp - mp, dim=1).t())
        rs, cc = linear_sum_assignment(cost.numpy())
        match = torch.as_tensor(cc[np.argsort(rs)])          # sketch cluster j -> photo cluster match[j]
        delta = (cp[match] - mp) - (cs - ms)
        return delta[ls], lp, match[ls]
    # B1: assign each sketch to the nearest centred photo centroid
    a = ((xs - ms) @ torch.nn.functional.normalize(cp - mp, dim=1).t()).argmax(1)
    cs = torch.stack([xs[a == j].mean(0) if (a == j).any() else ms for j in range(k)])
    delta = (cp - mp) - (cs - ms)
    return delta[a], lp, a


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', default='r1_features.pt')
    ap.add_argument('--out', default='transductive_gallery.csv')
    a = ap.parse_args()
    d = torch.load(a.features, map_location='cpu', weights_only=True)
    n_seen = d['n_seen']
    n_test = len(d['classes']) - n_seen
    models = sorted({k[0] for k in d['feat']}, key=lambda t: (t != 'clip', t))
    seen = {s: d['y'][s] < n_seen for s in SIDES}
    yt = {s: d['y'][s][~seen[s]] - n_seen for s in SIDES}
    ys_seen = {s: d['y'][s][seen[s]] for s in SIDES}
    boot = ClassBootstrap(n_test)
    yq = yt['sketch'].numpy()
    rows = []
    for tag in models:
        own = {s: norm(d['feat'][tag, s, 'own']).float() for s in SIDES}
        xt = {s: own[s][~seen[s]] for s in SIDES}
        xs_seen = {s: own[s][seen[s]] for s in SIDES}
        g, yg = xt['photo'], yt['photo']
        base_ap, base_p = retrieval(xt['sketch'], g, yt['sketch'], yg, 200, 200)

        def add(method, q, **kw):
            ap_, p_ = retrieval(q, g, yt['sketch'], yg, 200, 200)
            lo, hi = ci(boot(ap_ - base_ap, yq))
            rows.append(dict(model=tag, method=method, base_map=base_ap.mean(), map=ap_.mean(), p=p_.mean(),
                             gain=ap_.mean() - base_ap.mean(), gain_lo=lo, gain_hi=hi, **kw))
            return ap_

        # AQE: chosen on the seen split, and best on the test split
        seen_scores = {}
        for al in ALPHAS:
            for k in TOPK:
                seen_scores[al, k] = retrieval(aqe(xs_seen['sketch'], xs_seen['photo'], al, k), xs_seen['photo'],
                                               ys_seen['sketch'], ys_seen['photo'], 200, 200)[0].mean()
        al_s, k_s = max(seen_scores, key=seen_scores.get)
        add('AQE seen-tuned', aqe(xt['sketch'], g, al_s, k_s), alpha=al_s, k=k_s)
        test_ap = {}
        for al in ALPHAS:
            for k in TOPK:
                test_ap[al, k] = retrieval(aqe(xt['sketch'], g, al, k), g, yt['sketch'], yg, 200, 200)[0]
        al_t, k_t = max(test_ap, key=lambda z: test_ap[z].mean())
        aqe_best = add('AQE test-tuned', aqe(xt['sketch'], g, al_t, k_t), alpha=al_t, k=k_t)

        for mode in ('B2', 'B1'):
            for K in (21, 10, 42):
                delta, lp, ms = domain_correction(xt['sketch'], g, K, mode)
                maj = majority(lp.numpy(), yg.numpy(), K)
                diag = dict(K=K, photo_purity=purity(lp.numpy(), yg.numpy()),
                            sketch_matched_right=float((maj[ms.numpy()] == yq).mean()))
                for beta in (1.0, 0.5):
                    ap_ = add(f'{mode} beta={beta:g}', torch.nn.functional.normalize(xt['sketch'] + beta * delta, dim=1),
                              beta=beta, **diag)
                    if mode == 'B2' and K == 21 and beta == 1.0:
                        lo, hi = ci(boot(ap_ - aqe_best, yq))
                        rows[-1].update(minus_aqe=ap_.mean() - aqe_best.mean(), minus_aqe_lo=lo, minus_aqe_hi=hi)

        # oracle ceiling (M5 'full')
        dl = (centred_means(xt['photo'].double(), yg, n_test)
              - centred_means(xt['sketch'].double(), yt['sketch'], n_test)).float()
        add('oracle M5 full', torch.nn.functional.normalize(xt['sketch'] + dl[yt['sketch']], dim=1))
        print(f'{tag}: uncorrected mAP@200 {100 * base_ap.mean():.2f} / P@200 {100 * base_p.mean():.2f}; '
              f'AQE seen-tuned (alpha, k) = ({al_s}, {k_s}), test-tuned = ({al_t}, {k_t})', flush=True)

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print('\nmodel            method            K  | mAP base -> new | gain [95% CI]           | P@200 | photo pur | sk matched right | B2-AQE [CI]')
    for r in rows:
        extra = (f" | {100 * r['minus_aqe']:+.2f} [{100 * r['minus_aqe_lo']:+.2f},{100 * r['minus_aqe_hi']:+.2f}]"
                 if 'minus_aqe' in r else '')
        kk = r.get('K', r.get('k', ''))
        print(f"{r['model'][-16:]:16s} {r['method']:16s} {kk!s:>4} | {100 * r['base_map']:6.2f} -> {100 * r['map']:6.2f} | "
              f"{100 * r['gain']:+6.2f} [{100 * r['gain_lo']:+6.2f},{100 * r['gain_hi']:+6.2f}] | {100 * r['p']:6.2f} | "
              f"{r.get('photo_purity', float('nan')):.3f} | {r.get('sketch_matched_right', float('nan')):.3f}{extra}")
    print('\nDECISION (best checkpoints, K = 21, beta = 1):')
    best = [m for m in models if m.endswith('_best')]
    worth = rerank = drop = 0
    for m in best:
        b2 = next(r for r in rows if r['model'] == m and r['method'] == 'B2 beta=1' and r['K'] == 21)
        aq = next(r for r in rows if r['model'] == m and r['method'] == 'AQE test-tuned')
        ok_b2 = 100 * b2['gain'] >= 2.0 and b2['gain_lo'] > 0
        ok_diff = 100 * b2['minus_aqe'] >= 1.0 and b2['minus_aqe_lo'] > 0
        worth += ok_b2 and ok_diff
        rerank += (100 * aq['gain'] >= 2.0) and not ok_diff
        drop += 100 * b2['gain'] < 1.0
        print(f"  {m}: gain B2 {100 * b2['gain']:+.2f} (CI lo {100 * b2['gain_lo']:+.2f}), AQE {100 * aq['gain']:+.2f}, "
              f"B2-AQE {100 * b2['minus_aqe']:+.2f} (CI lo {100 * b2['minus_aqe_lo']:+.2f})")
    verdict = ('D5 worth pursuing' if worth == len(best) else 'D5 dropped' if drop >= 2
               else 'D5 = only re-ranking' if rerank >= 2 else 'undecided')
    print(f'  -> {verdict}')
    print(f'Saved {a.out}')


if __name__ == '__main__':
    main()
