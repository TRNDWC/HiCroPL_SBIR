"""M5. How much mAP@200 could be gained, AT MOST, by fixing the photo-sketch class-mean mismatch inside a
subspace? Oracle (uses the test labels), offline on the file written by tools/export_features.py.

    python -m tools.oracle_ceiling_probe --features r1_features.pt --out oracle_ceiling.csv

Subspaces as in M4 (tools/shared_subspace_probe.py), estimated on the 104 SEEN classes only:
    shared  top-k_90 eigenvectors of sym(M_p^T M_s)       rest    its orthogonal complement
    pca     top-k_90 PCA of the pooled seen class means    random  --n_random random k_90-frames
    full    identity (every direction: the ceiling of fixing the class means completely)
Correction, per test sketch x of class c (all features L2-normalised):
    x' = normalise( x + P_U [ (mu_p,c - m_p) - (mu_s,c - m_s) ] )
mu_*,c = class mean over ALL test images of the domain, m_* = class-balanced domain mean; P_U projects on U.
Only the class means move: the spread of the sketches inside a class (INFO) is untouched. The photo
gallery is not changed. Retrieval: every test sketch against every test photo, mAP@200 / P@200 as in
the repo's validation (tools/domain_token_probe.retrieval).

DECISION RULE, fixed before running (gain = corrected mAP@200 - uncorrected, in points, best checkpoints):
    C worth pursuing   gain(shared) >= +2.0 AND gain(shared) > 97.5th percentile of gain(random), all 3 seeds
    C dropped          gain(shared) < +1.0, or not above that percentile, in at least 2 of the 3 seeds
    otherwise          undecided
The uncorrected mAP must reproduce the checkpoint (76.89 / 77.35 / 77.46), else nothing is valid.
"""
import argparse
import csv

import numpy as np
import torch

from tools.domain_token_probe import SIDES, ClassBootstrap, ci, retrieval
from tools.shared_subspace_probe import centred_means, norm, pca_basis, shared_basis


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', default='r1_features.pt')
    ap.add_argument('--out', default='oracle_ceiling.csv')
    ap.add_argument('--n_random', type=int, default=20)
    a = ap.parse_args()

    d = torch.load(a.features, map_location='cpu', weights_only=True)
    n_seen = d['n_seen']
    n_test = len(d['classes']) - n_seen
    models = sorted({k[0] for k in d['feat']}, key=lambda t: (t != 'clip', t))
    seen = {s: d['y'][s] < n_seen for s in SIDES}
    yt = {s: d['y'][s][~seen[s]] - n_seen for s in SIDES}
    boot = ClassBootstrap(n_test)
    rng = np.random.default_rng(0)
    rows = []
    for tag in models:
        own = {s: norm(d['feat'][tag, s, 'own']) for s in SIDES}
        ms = {s: centred_means(own[s][seen[s]], d['y'][s][seen[s]], n_seen) for s in SIDES}
        val, vec = shared_basis(ms['photo'], ms['sketch'])
        pos = val.clamp(min=0)
        k = int((torch.cumsum(pos, 0) / pos.sum() < 0.9).sum().item()) + 1
        pca = pca_basis(torch.cat([ms['photo'], ms['sketch']]))
        xt = {s: own[s][~seen[s]] for s in SIDES}
        delta = (centred_means(xt['photo'], yt['photo'], n_test)
                 - centred_means(xt['sketch'], yt['sketch'], n_test))  # [21, 512], per class
        g, yg = xt['photo'].float(), yt['photo']

        def evaluate(u):
            q = xt['sketch'] if u is None else norm(xt['sketch'] + (delta @ u @ u.t())[yt['sketch']])
            return retrieval(q.float(), g, yt['sketch'], yg, 200, 200)

        base_ap, base_p = evaluate(None)
        out = {}
        for name, u in (('shared', vec[:, :k]), ('rest', vec[:, k:]), ('pca', pca[:, :k]),
                        ('full', torch.eye(512, dtype=torch.float64))):
            ap_, p_ = evaluate(u)
            lo, hi = ci(boot(ap_ - base_ap, yt['sketch'].numpy()))
            out[name] = ap_.mean()
            rows.append(dict(model=tag, subspace=name, k=u.shape[1], base_map=base_ap.mean(), base_p=base_p.mean(),
                             map=ap_.mean(), p=p_.mean(), gain=ap_.mean() - base_ap.mean(), gain_lo=lo, gain_hi=hi))
        rnd = []
        for _ in range(a.n_random):
            u, _ = torch.linalg.qr(torch.as_tensor(rng.standard_normal((512, k))))
            rnd.append(evaluate(u)[0].mean() - base_ap.mean())
        rnd = np.array(rnd)
        rows.append(dict(model=tag, subspace='random', k=k, base_map=base_ap.mean(), base_p=base_p.mean(),
                         map=base_ap.mean() + rnd.mean(), p=np.nan, gain=rnd.mean(),
                         gain_lo=np.percentile(rnd, 2.5), gain_hi=np.percentile(rnd, 97.5)))
        print(f'{tag}: k_90 = {k}, uncorrected mAP@200 {100 * base_ap.mean():.2f} / P@200 {100 * base_p.mean():.2f}',
              flush=True)

    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('\nmodel            subspace    k | mAP@200 base -> corrected | gain [95% CI]           | P@200')
    for r in rows:
        print(f"{r['model'][-16:]:16s} {r['subspace']:8s} {r['k']:4d} | {100 * r['base_map']:6.2f} -> "
              f"{100 * r['map']:6.2f} | {100 * r['gain']:+6.2f} [{100 * r['gain_lo']:+6.2f},{100 * r['gain_hi']:+6.2f}] | "
              f"{100 * r['p']:6.2f}")
    print('\nDECISION (best checkpoints; random CI = 2.5-97.5 percentile over random frames):')
    worth = drop = 0
    best = [m for m in models if m.endswith('_best')]
    for m in best:
        sh = next(r for r in rows if r['model'] == m and r['subspace'] == 'shared')
        rd = next(r for r in rows if r['model'] == m and r['subspace'] == 'random')
        above = sh['gain'] > rd['gain_hi']
        worth += (100 * sh['gain'] >= 2.0) and above
        drop += (100 * sh['gain'] < 1.0) or not above
        print(f"  {m}: gain shared {100 * sh['gain']:+.2f}, random 97.5% {100 * rd['gain_hi']:+.2f}, above: {above}")
    verdict = 'C worth pursuing' if worth == len(best) else 'C dropped' if drop >= 2 else 'undecided'
    print(f'  -> {verdict}')
    print(f'Saved {a.out}')


if __name__ == '__main__':
    main()
