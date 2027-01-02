"""M7. Inside the encoder, can the photo-sketch class-mean mismatch be predicted from the sketch alone, learned
on SEEN classes, so that it carries over to UNSEEN classes? Per block 1-11 and at the output. Offline, on the
file written by tools/export_features.py (no forward pass).

    python -m tools.layer_correction_probe --features r1_features.pt --out layer_correction.csv

Question it answers: a train-only photo signal injected into the sketch branch at block l (photo as privileged
information) can only help on unseen classes if the correction it would have to make there is a function of
the sketch that generalises across classes. M6/M6b found it is not at the output, per image. This repeats the
test per block, at the level of class means (the only per-block data exported).

Data per block: CLS token after block l, L2-normalised per image, averaged per (class, md5 half), fp16.
'out' = the final feature, averaged the same way. Seen means are centred by the seen domain mean, test means
by the test domain mean (as M4b).
Correction (ridge, on centred vectors):  s' = s + s W,  W fitted on the 208 seen (class, half) sketch means
with target  mean_photo(c) - s(c, h).  Ridge lambda = r * tr(X^T X) / dim, r from RATIOS by 5-fold
cross-validation over seen classes (same metric as below, on the held-out fold).
Metric (per test class, averaged over the two halves): query = sketch mean of half h, gallery = the 21
photo means of the OTHER half; cosine;
    margin = cos(query, own class) - max cos(query, other class),   top1 = own class ranks first.
Gain = margin(corrected) - margin(uncorrected). CI: 95% bootstrap over the 21 test classes.
Control: --n_perm fits with the class pairing deranged (sketch of c -> photo of pi(c)), same r.

DECISION RULE, fixed before running (best checkpoints):
    D4 has room at block l   gain > 0 with CI above 0 AND gain > max perm gain, in all 3 seeds
    D4 worth a training run  some block 1-11 has room
    D4 dropped               no block 1-11 has room in at least 2 of the 3 seeds
Class means average out the per-image noise, so 'room' here is necessary, not sufficient, for D4.
CLIP is a positive control: M6 found the correction predictable there at the output.
"""
import argparse
import csv

import numpy as np
import torch

from tools.domain_token_probe import SIDES, ClassBootstrap, ci
from tools.learned_correction_probe import ridge, r2
from tools.shared_subspace_probe import norm

RATIOS = (1e-3, 1e-2, 1e-1, 1, 10, 100, 1000)


def scores(q, g):
    """q, g: [n, 2, D] centred (class, half) means. Per class: margin and top1, averaged over halves."""
    m, t = 0, 0
    for h in (0, 1):
        sim = norm(q[:, h]) @ norm(g[:, 1 - h]).t()
        own = sim.diag()
        other = sim - 1e9 * torch.eye(len(sim), dtype=sim.dtype)
        m = m + (own - other.max(1).values) / 2
        t = t + (sim.argmax(1) == torch.arange(len(sim))).double() / 2
    return m.numpy(), t.numpy()


def fit(s, p, r, perm=None):
    """s, p: [n, 2, D] seen means. Target = class photo mean (of class perm[c]) - sketch mean."""
    pm = p.mean(1)
    if perm is not None:
        pm = pm[perm]
    x = s.reshape(-1, s.shape[-1])
    t = (pm[:, None] - s).reshape(-1, s.shape[-1])
    return ridge(x, t, r)


def apply(s, w):
    return s + (s.reshape(-1, s.shape[-1]) @ w).view_as(s)


def derangement(n, rng):
    while True:
        p = rng.permutation(n)
        if (p != np.arange(n)).all():
            return torch.as_tensor(p)


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', default='r1_features.pt')
    ap.add_argument('--out', default='layer_correction.csv')
    ap.add_argument('--n_perm', type=int, default=5)
    a = ap.parse_args()
    d = torch.load(a.features, map_location='cpu', weights_only=True)
    n_seen, n_cls = d['n_seen'], len(d['classes'])
    n_test = n_cls - n_seen
    models = sorted({k[0] for k in d['layer']}, key=lambda t: (t != 'clip', t))
    boot = ClassBootstrap(n_test)
    yb = np.arange(n_test)
    rng = np.random.default_rng(0)
    fold = torch.as_tensor(rng.permutation(n_seen) % 5)
    rows = []
    for tag in models:
        blocks = {}
        for s in SIDES:
            x = d['layer'][tag, s].double()
            blocks[s] = x.view(n_cls, 2, x.shape[1], x.shape[2])
        own = {s: norm(d['feat'][tag, s, 'own']) for s in SIDES}
        outm = {}
        for s in SIDES:
            y, hf = d['y'][s], d['half'][s]
            outm[s] = torch.stack([torch.stack([own[s][(y == c) & (hf == h)].mean(0) for h in (0, 1)])
                                   for c in range(n_cls)])
        for layer in [*range(1, blocks['photo'].shape[2] + 1), 'out']:
            m = {s: (outm[s] if layer == 'out' else blocks[s][:, :, layer - 1]) for s in SIDES}
            sv = {s: m[s][:n_seen] - m[s][:n_seen].mean((0, 1)) for s in SIDES}
            tv = {s: m[s][n_seen:] - m[s][n_seen:].mean((0, 1)) for s in SIDES}
            # cross-validated choice of r on seen classes
            cv = []
            for r in RATIOS:
                v = []
                for f in range(5):
                    tr, te = fold != f, fold == f
                    w = fit(sv['sketch'][tr], sv['photo'][tr], r)
                    v.append(scores(apply(sv['sketch'][te], w), sv['photo'][te])[0].mean())
                cv.append(np.mean(v))
            r = RATIOS[int(np.argmax(cv))]
            w = fit(sv['sketch'], sv['photo'], r)
            base_m, base_t = scores(tv['sketch'], tv['photo'])
            corr = apply(tv['sketch'], w)
            cor_m, cor_t = scores(corr, tv['photo'])
            target = (tv['photo'].mean(1)[:, None] - tv['sketch']).reshape(-1, w.shape[0])
            pred = (tv['sketch'].reshape(-1, w.shape[0]) @ w)
            perm = []
            for _ in range(a.n_perm):
                wp = fit(sv['sketch'], sv['photo'], r, derangement(n_seen, rng))
                perm.append(scores(apply(tv['sketch'], wp), tv['photo'])[0].mean() - base_m.mean())
            gain = cor_m - base_m
            lo, hi = ci(boot(gain, yb))
            rows.append(dict(model=tag, layer=layer, r=r, base_margin=base_m.mean(), margin=cor_m.mean(),
                             gain=gain.mean(), gain_lo=lo, gain_hi=hi, perm_max=max(perm), perm_mean=np.mean(perm),
                             base_top1=base_t.mean(), top1=cor_t.mean(), r2_test=r2(pred, target),
                             cv_gain_best=max(cv), cv_gain_r0=cv[0]))
        print(tag, 'done', flush=True)

    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('\nmodel            layer      r | margin base -> corr | gain [95% CI]          | perm max | top1 base -> corr | R2 test')
    for x in rows:
        print(f"{x['model'][-16:]:16s} {x['layer']!s:>5} {x['r']:6g} | {x['base_margin']:+.4f} -> {x['margin']:+.4f} | "
              f"{x['gain']:+.4f} [{x['gain_lo']:+.4f},{x['gain_hi']:+.4f}] | {x['perm_max']:+.4f} | "
              f"{x['base_top1']:.3f} -> {x['top1']:.3f} | {x['r2_test']:+.3f}")
    print('\nDECISION (best checkpoints, blocks 1-11):')
    best = [mdl for mdl in models if mdl.endswith('_best')]
    room = {}
    for mdl in best:
        room[mdl] = [x['layer'] for x in rows if x['model'] == mdl and x['layer'] != 'out'
                     and x['gain_lo'] > 0 and x['gain'] > x['perm_max']]
        print(f'  {mdl}: blocks with room {room[mdl]}')
    common = set.intersection(*(set(v) for v in room.values())) if room else set()
    n_without = sum(len(v) == 0 for v in room.values())
    verdict = ('D4 worth a training run (blocks %s)' % sorted(common) if common
               else 'D4 dropped' if n_without >= 2 else 'undecided')
    print(f'  -> {verdict}')
    print(f'Saved {a.out}')


if __name__ == '__main__':
    main()
