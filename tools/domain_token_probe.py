"""Do the visual prompt tokens inserted at each layer carry their domain (photo / sketch)?
And at which layer most clearly? Inference only, nothing is trained except a linear probe.

What is measured, per layer l (tokens = the EFFECTIVE ones the encoder receives, i.e. after the Mapper):

A. PROBE (correlational). In vanilla CLIP (no prompts, so no circularity) fit an LDA
   photo-vs-sketch on image patch tokens at the input of block l, on seen classes. Then
   score the prompt tokens with it: -1 = average photo patch, +1 = average sketch patch.
       gap_l = (score(sketch tokens) - score(photo tokens)) / 2     (1 = as far apart as real patches)

B. SWAP (causal). In the trained encoder of one domain, replace ONLY the tokens of layer l by
   the other domain's tokens of the same layer, then measure
       shift  = displacement of the output feature toward the other domain,
                as a fraction of the distance between the two domain centroids
       dmAP   = mAP(original) - mAP(swapped)
   `drop` removes the tokens of layer l entirely: how much does the layer matter at all?

Control for both: tokens from UNTRAINED prompt learners built with the same flags. Photo and
sketch tokens are initialised independently (and only sketch goes through the Mapper), so
they differ from each other even before training; a raw distance between them proves nothing.
Every score is therefore compared with its distribution over --n_null untrained learners: the
random unit is the token initialisation, not the image, so more images do not shrink this null.
Beating untrained tokens is not enough for the swap: a trained token of the other domain can simply
do no harm (shift ~ 0) where an untrained one pushes the feature AWAY (shift < 0). So a swap test
counts as evidence only if the shift itself is also > 0 (class bootstrap).

C. OTHER SEED (needs >= 2 checkpoints). Untrained tokens differ from trained ones in more than
   domain, so also replace layer l by the tokens of ANOTHER SEED, once of the same domain and once
   of the other domain. Both are trained, both foreign to the host; only the domain differs.

Usage -- pass the SAME architecture flags as training; everything the script does not know
goes to experiments/options.py. Several checkpoints (seeds) can be given at once:

    python -m tools.domain_token_probe --ckpts s42.ckpt s1.ckpt s2.ckpt --out domain_tokens.csv \
        --dataset sketchy_2 --data_dir /path/to/Sketchy --n_ctx 3 --prompt_depth 12 \
        --cross_layer 12 --aug_shared_encoder --exchange_detach_source

Check the printed baseline mAP against the value in the checkpoint's file name first: if it
differs, the flags are wrong and nothing below it can be trusted.
"""
import argparse
import copy
import csv
import math
import os
import sys

import numpy as np
import torch

SIDES = ('photo', 'sketch')
OTHER = {'photo': 'sketch', 'sketch': 'photo'}


# ---------------------------------------------------------------- ViT, one layer at a time
def embed(vit, img):
    """CLS + patches after ln_pre, [1 + grid^2, B, dim]. Same as VisionTransformer_HiCroPL."""
    x = vit.conv1(img.type(vit.conv1.weight.dtype))
    x = x.flatten(2).permute(0, 2, 1)
    cls = vit.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
    x = torch.cat([cls, x], dim=1) + vit.positional_embedding.to(x.dtype)
    return vit.ln_pre(x).permute(1, 0, 2)


def run(vit, body, tokens, start=0, keep=False):
    """Blocks start..end. `tokens[l]` ([n, dim], or None = no token) replaces whatever the
    previous layer left in the prompt slots, exactly like ResidualAttentionBlock_HiCroPL.
    Beyond len(tokens) the previous outputs are carried on. Returns (feature, body per layer)."""
    n_body, cur, bodies = body.shape[0], None, []
    for i, blk in enumerate(vit.transformer.resblocks):
        if i < start:
            continue
        if keep:
            bodies.append(body)
        if i < len(tokens):
            cur = tokens[i]
            if cur is not None:
                cur = cur.half().to(body.dtype)  # the repo casts prompts to half on insertion
                cur = (vit.ln_pre(cur) if i == 0 else cur).unsqueeze(1).expand(-1, body.shape[1], -1)
        x = body if cur is None else torch.cat([body, cur], dim=0)
        x = x + blk.attention(blk.ln_1(x))
        x = x + blk.mlp(blk.ln_2(x))
        body, cur = x[:n_body], (None if cur is None else x[n_body:])
    f = vit.ln_post(body[0]) @ vit.proj
    return f / f.norm(dim=-1, keepdim=True), bodies


def get_tokens(learner):
    learner.eval()
    ps, ss, pd, sd = learner()
    return {'photo': [t.detach().float() for t in [ps] + list(pd)],
            'sketch': [t.detach().float() for t in [ss] + list(sd)]}


# ---------------------------------------------------------------- statistics
def retrieval(q, g, yq, yg, map_k, p_k, chunk=256):
    """Per-query AP and P@k, same definition as torchmetrics (which the repo's validation uses)."""
    aps, ps = [], []
    n = min(map_k or len(g), len(g))
    pos = torch.arange(1, n + 1, device=q.device, dtype=torch.float32)
    for i in range(0, len(q), chunk):
        val, idx = (q[i:i + chunk] @ g.t()).topk(max(n, min(p_k, len(g))), dim=1)
        rel = ((yg[idx] == yq[i:i + chunk, None]) & (val > 0)).float()
        r = rel[:, :n]
        aps.append((r.cumsum(1) / pos * r).sum(1) / r.sum(1).clamp(min=1))
        ps.append(rel[:, :p_k].sum(1) / p_k)
    return torch.cat(aps).cpu().numpy(), torch.cat(ps).cpu().numpy()


class ClassBootstrap:
    """Mean of per-image values with whole classes resampled (images of one class are not
    independent). The same draws are reused for every quantity, so differences are paired."""

    def __init__(self, n_cls, n_boot=10000, seed=0):
        self.w = np.random.default_rng(seed).multinomial(n_cls, np.full(n_cls, 1 / n_cls), size=n_boot)

    def __call__(self, v, y):
        n_cls = self.w.shape[1]
        s = np.bincount(y, weights=v, minlength=n_cls)
        c = np.bincount(y, minlength=n_cls)
        return (self.w @ s) / (self.w @ c)


def ci(b):
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def class_subset(y, n_cls, per_class):
    """Indices of `per_class` evenly spaced images of every class."""
    return np.concatenate([ix[np.unique(np.linspace(0, len(ix) - 1, min(per_class, len(ix))).astype(int))]
                           for ix in (np.where(y == c)[0] for c in range(n_cls))])


def null_test(x, null):
    """(z, one-sided p) of x against draws of the null along axis 0. Normal approximation with
    the prediction-interval correction: probe scores are linear in the tokens and shifts are
    averages of many small terms, and an empirical p could not survive Holm at 50 draws."""
    n = len(null)
    z = (np.asarray(x) - null.mean(0)) / (null.std(0, ddof=1) * math.sqrt(1 + 1 / n))
    return z, np.vectorize(lambda v: 0.5 * math.erfc(v / math.sqrt(2)))(z)


def holm(p):
    p = np.asarray(p, float)
    order, out, run_max = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run_max = max(run_max, (len(p) - k) * p[i])
        out[i] = min(1.0, run_max)
    return out


def fit_lda(xp, xs, shrink=0.1):
    """Photo-vs-sketch direction, scaled so that mean photo = -1 and mean sketch = +1."""
    xp, xs = xp.double(), xs.double()
    mp, ms = xp.mean(0), xs.mean(0)
    c = torch.cat([xp - mp, xs - ms])
    cov = c.t() @ c / len(c)
    cov += shrink * cov.diagonal().mean() * torch.eye(len(cov), dtype=cov.dtype, device=cov.device)
    w = torch.linalg.solve(cov, ms - mp)
    w = w / (w @ (ms - mp) / 2)
    return w, (mp + ms) / 2


# ---------------------------------------------------------------- data
class Images(torch.utils.data.Dataset):
    def __init__(self, paths, labels):
        from src.dataset_retrieval import normal_transform
        self.paths, self.labels, self.tf = paths, labels, normal_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        return self.tf(Image.open(self.paths[i]).convert('RGB')), self.labels[i]


def subsample(ds, per_class):
    """Evenly spaced `per_class` images of every class of a ValidDataset (0 = keep all)."""
    if per_class <= 0:
        return
    by = {}
    for p in ds.paths:
        by.setdefault(p.split(os.path.sep)[-2], []).append(p)
    ds.paths = [v[i] for v in by.values()
                for i in np.unique(np.linspace(0, len(v) - 1, min(per_class, len(v))).astype(int))]


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpts', nargs='+', required=True)
    ap.add_argument('--out', default='domain_tokens.csv')
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--n_null', type=int, default=49, help='untrained learners forming the null distribution')
    ap.add_argument('--null_per_class', type=int, default=20,
                    help='test images per class and domain on which the swap null is evaluated')
    ap.add_argument('--probe_per_class', type=int, default=20, help='seen-class images per class and domain')
    ap.add_argument('--max_per_class', type=int, default=0,
                    help='subsample the test set (0 = all; use e.g. 100 for quickdraw, or for a quick look)')
    a, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    from experiments.options import opts
    from src.dataset_retrieval import Sketchy, ValidDataset
    from src.hicropl import VisualVisualPromptLearner
    from src.model_hicropl import CustomCLIP, HiCroPL_SBIR, active_domain
    from src.utils import load_clip_to_cpu

    if (opts.no_prompt_learning or opts.use_text_visual_exchange or opts.enable_text_to_visual
            or opts.prompt_branch == 'text' or opts.cross_dataset_eval):
        raise SystemExit('Only the photo/sketch visual prompt learner is supported (no --no_prompt_learning, '
                         '--use_text_visual_exchange, --enable_text_to_visual, --prompt_branch text, '
                         '--cross_dataset_eval).')
    assert a.n_null >= 10
    donor_out = os.path.splitext(a.out)[0] + '_other_seed.csv'
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)  # fail now, not after an hour
    for path in (a.out, donor_out):
        open(path, 'a').close()
    opts.backbone = 'ViT-B/32'
    if opts.prompt_branch == 'image':
        opts.language_depth = 0  # as in experiments/hicropl_prompt.py
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_grad_enabled(False)
    rng = np.random.default_rng(0)
    loader = lambda ds: torch.utils.data.DataLoader(ds, batch_size=a.bs, num_workers=opts.workers)
    # Same metric per dataset as HiCroPL_SBIR._on_validation_epoch_end_category
    map_k, p_k = {'sketchy_2': (200, 200), 'quickdraw': (0, 200)}.get(opts.dataset, (0, 100))

    # ---- data
    train = Sketchy(opts, Sketchy.data_transform(opts), mode='train')
    seen = list(train.all_categories)
    val = {s: ValidDataset(opts, mode=s) for s in SIDES}
    assert val['photo'].all_categories == val['sketch'].all_categories
    n_unseen = len(val['photo'].all_categories)
    for s in SIDES:
        subsample(val[s], a.max_per_class)
    sketches = {}
    for path in train.all_sketches_path:
        sketches.setdefault(path.split(os.path.sep)[-2], []).append(path)
    pools = {'photo': train.all_photos_path, 'sketch': sketches}
    probe = {}
    for s in SIDES:
        paths, labels = [], []
        for c, name in enumerate(seen):
            pick = rng.permutation(len(pools[s][name]))[:a.probe_per_class]
            paths += [pools[s][name][i] for i in pick]
            labels += [c] * len(pick)
        probe[s] = Images(paths, labels)

    # ---- models
    clip_model = load_clip_to_cpu(opts).float().to(device)
    custom = CustomCLIP(opts, clip_model, classnames=seen)
    model = HiCroPL_SBIR(cfg=opts, args=opts, classnames=seen, model=custom).to(device).eval()
    vopts = copy.copy(opts)
    vopts.clip_trainer, vopts.vision_depth, vopts.language_depth = 'CoOp', 0, 0
    vanilla = load_clip_to_cpu(vopts).float().to(device).visual
    depth = opts.prompt_depth

    # ---- untrained tokens (null). Same k-means init of layer 1 as training.
    km = {}
    for s in SIDES:
        lab = np.array(probe[s].labels)
        first = [i for c in range(len(seen)) for i in np.where(lab == c)[0][:opts.kmeans_min_per_category]]
        km[s] = torch.stack([probe[s][i][0] for i in first])
    print(f'[null] building {a.n_null} untrained prompt learners ...', flush=True)
    null = []
    for j in range(a.n_null):
        torch.manual_seed(1000 + j)
        null.append(get_tokens(VisualVisualPromptLearner(
            opts, custom.clip, custom.clip, sample_photo_images=km['photo'],
            sample_sketch_images=km['sketch']).to(device)))

    # ---- A. probe on vanilla CLIP patch tokens
    print('[probe] vanilla CLIP patch features of seen classes ...', flush=True)
    cls_perm = rng.permutation(len(seen))
    fit_cls = torch.zeros(len(seen), dtype=torch.bool)
    fit_cls[torch.as_tensor(cls_perm[:int(0.8 * len(seen))])] = True  # 80% classes fit, 20% held out
    X, is_fit = {s: [[] for _ in range(depth)] for s in SIDES}, {s: [] for s in SIDES}
    blocks, n_patch = vanilla.transformer.resblocks, 5
    gen = torch.Generator().manual_seed(0)
    for s in SIDES:
        for img, y in loader(probe[s]):
            _, bodies = run(vanilla, embed(vanilla, img.to(device)), [], keep=True)
            idx = 1 + torch.rand(len(y), bodies[0].shape[0] - 1, generator=gen).argsort(1)[:, :n_patch]
            b = torch.arange(len(y))[:, None]
            for l in range(depth):
                X[s][l].append(blocks[l].ln_1(bodies[l][idx.to(device), b.to(device)]).flatten(0, 1))
            is_fit[s].append(fit_cls[y].repeat_interleave(n_patch))
        X[s] = [torch.cat(v) for v in X[s]]
        is_fit[s] = torch.cat(is_fit[s]).to(device)
    lda, probe_acc = [], []
    for l in range(depth):
        w, mid = fit_lda(X['photo'][l][is_fit['photo']], X['sketch'][l][is_fit['sketch']])
        lda.append((w, mid))
        hp = (X['photo'][l][~is_fit['photo']].double() - mid) @ w < 0
        hs = (X['sketch'][l][~is_fit['sketch']].double() - mid) @ w > 0
        probe_acc.append(((hp.double().mean() + hs.double().mean()) / 2).item())
    del X

    def token_scores(toks):
        """[depth, 2] mean LDA score of the (photo, sketch) tokens, seen the way attention sees them."""
        out = np.empty((depth, 2))
        for l, (w, mid) in enumerate(lda):
            for k, s in enumerate(SIDES):
                t = vanilla.ln_pre(toks[s][l]) if l == 0 else toks[s][l]
                out[l, k] = ((blocks[l].ln_1(t).double() - mid) @ w).mean().item()
        return out

    null_scores = np.stack([token_scores(t) for t in null])
    null_gap = (null_scores[:, :, 1] - null_scores[:, :, 0]) / 2  # [n_null, depth]

    # ---- B. swap, per checkpoint
    boot = ClassBootstrap(n_unseen)
    rows, tops, donor_rows = [], [], []

    def load(ckpt):
        state = torch.load(ckpt, map_location='cpu', weights_only=False)
        model.load_state_dict(state['state_dict'], strict=True)
        model.eval()
        return {s: [t.clone() for t in v] for s, v in get_tokens(custom.visual_visual_learner).items()}

    trained = [load(c) for c in a.ckpts]
    for ck_i, ckpt in enumerate(a.ckpts):
        tag = os.path.basename(ckpt)
        toks, vit = load(ckpt), custom.clip.visual
        donors = [j for j in range(len(a.ckpts)) if j != ck_i]
        assert len(toks['photo']) == len(toks['sketch']) == depth
        sc = token_scores(toks)
        gap = (sc[:, 1] - sc[:, 0]) / 2
        gap_z, gap_p = null_test(gap, null_gap)
        gap_p = holm(gap_p)

        feats, labels = {}, {}
        for s in SIDES:
            o = OTHER[s]
            conds = {('base', -1): None, ('swap', 'all'): toks[o], ('drop', 'all'): [None] * depth}
            for l in range(depth):
                conds[('swap', l)] = toks[o][l]
                conds[('drop', l)] = None
            out, ys = {k: [] for k in conds}, []
            with active_domain(s):
                for b_i, (img, y) in enumerate(loader(val[s])):
                    img = img.to(device)
                    base, bodies = run(vit, embed(vit, img), toks[s], keep=True)
                    if b_i == 0:  # this file's forward must equal the one used for validation
                        err = (base - model.extract_eval_features(img, modality=s)).abs().max().item()
                        assert err < 1e-4, f'{s}: forward differs from extract_eval_features by {err:.2e}'
                    for k, rep in conds.items():
                        if k[0] == 'base':
                            f = base
                        elif k[1] == 'all':
                            f = run(vit, bodies[0], rep)[0]
                        else:
                            t = list(toks[s])
                            t[k[1]] = rep
                            f = run(vit, bodies[k[1]], t, start=k[1])[0]
                        out[k].append(f.cpu())
                    ys.append(y)
                    if b_i % 10 == 0:
                        print(f'  {tag} {s} {min((b_i + 1) * a.bs, len(val[s]))}/{len(val[s])}', flush=True)
            feats[s] = {k: torch.cat(v) for k, v in out.items()}
            labels[s] = torch.cat(ys)

        yq, yg = labels['sketch'].to(device), labels['photo'].to(device)
        base = {s: feats[s][('base', -1)] for s in SIDES}
        ap0, p0 = retrieval(base['sketch'].to(device), base['photo'].to(device), yq, yg, map_k, p_k)
        print(f"\n=== {tag} | baseline mAP@{map_k or 'all'} = {ap0.mean():.4f}, P@{p_k} = {p0.mean():.4f}"
              f"{'  (SUBSAMPLED test set, not comparable to the file name)' if a.max_per_class else ''}")

        centroid = {s: torch.stack([base[s][labels[s] == c].mean(0) for c in range(n_unseen)]).mean(0)
                    for s in SIDES}
        res = {}
        for s in SIDES:
            d = centroid[OTHER[s]] - centroid[s]
            y = labels[s].numpy()
            for k, f in feats[s].items():
                if k[0] == 'base':
                    continue
                shift = ((f - base[s]) @ d / (d @ d)).numpy()
                q, g = (base['sketch'], f) if s == 'photo' else (f, base['photo'])
                ap_k, _ = retrieval(q.to(device), g.to(device), yq, yg, map_k, p_k)
                res[(s,) + k] = (shift, ap0 - ap_k, y)
            for c in ('swap', 'drop'):
                sh, dm, _ = res[(s, c, 'all')]
                print(f'    {s:6s} encoder, {c} ALL layers: shift {sh.mean():+.3f}, dmAP {100 * dm.mean():+.2f}')
        del feats
        subs = {s: class_subset(labels[s].numpy(), n_unseen, a.null_per_class) for s in SIDES}
        ap_sub = retrieval(base['sketch'][subs['sketch']].to(device), base['photo'][subs['photo']].to(device),
                           yq[subs['sketch']], yg[subs['photo']], 0, 1)[0].mean()

        # Swap null: the same swap, but with the other domain's tokens of untrained learners
        spec, null_shift, z, p_raw = {}, {}, {}, []
        for s in SIDES:
            y_all, o, sub = labels[s].numpy(), OTHER[s], subs[s]
            d = centroid[OTHER[s]] - centroid[s]
            d = (d / (d @ d)).to(device)
            acc = np.zeros((a.n_null, depth))
            ctrl = np.zeros((depth, len(sub)))  # per image, averaged over the null draws
            at = 0
            foreign = {(l, j, dom): [] for l in [*range(depth), 'all'] for j in donors for dom in SIDES}
            with active_domain(s):
                for img, _ in loader(torch.utils.data.Subset(val[s], sub.tolist())):
                    f0, bodies = run(vit, embed(vit, img.to(device)), toks[s], keep=True)
                    for l in range(depth):
                        for j in range(a.n_null):
                            t = list(toks[s])
                            t[l] = null[j][o][l]
                            v = ((run(vit, bodies[l], t, start=l)[0] - f0) @ d).cpu().numpy()
                            acc[j, l] += v.sum() / len(sub)
                            ctrl[l, at:at + len(v)] += v / a.n_null
                    for (l, j, dom), v in foreign.items():
                        t = list(trained[j][dom])
                        if l != 'all':
                            t = toks[s][:l] + [t[l]] + toks[s][l + 1:]
                        k = 0 if l == 'all' else l
                        v.append(run(vit, bodies[k], t, start=k)[0].cpu())
                    at += len(img)
                    print(f'  {tag} {s} null {at}/{len(sub)}', flush=True)
            for (l, j, dom), v in foreign.items():
                f = torch.cat(v)
                fo = base[o][subs[o]]
                q, g = (fo, f) if s == 'photo' else (f, fo)
                ap_f = retrieval(q.to(device), g.to(device), yq[subs['sketch']], yg[subs['photo']], 0, 1)[0].mean()
                donor_rows.append(dict(encoder=s, layer=l if l == 'all' else l + 1, host=tag, host_id=ck_i, donor_id=j,
                                       donor=os.path.basename(a.ckpts[j]), donor_domain=dom,
                                       shift=((f - base[s][sub]) @ d.cpu()).mean().item(),
                                       dmap=100 * (ap_sub - ap_f),
                                       init_sd='' if l == 'all' else acc[:, l].std(ddof=1)))
            swap = np.stack([res[(s, 'swap', l)][0][sub] for l in range(depth)])
            z[s], p = null_test(swap.mean(1), acc)
            positive = [ci(boot(res[(s, 'swap', l)][0], y_all))[0] > 0 for l in range(depth)]
            p_raw.append(np.where(positive, p, 1.0))
            null_shift[s] = acc
            for l in range(depth):
                # the part of the shift that exceeds BOTH untrained tokens and no change at all
                spec[s, l] = np.minimum(boot(swap[l] - ctrl[l], y_all[sub]), boot(swap[l], y_all[sub]))
        p_adj = dict(zip(SIDES, holm(np.concatenate(p_raw)).reshape(2, depth)))

        y_ap = labels['sketch'].numpy()
        ck_rows = []
        for l in range(depth):
            r = dict(ckpt=tag, layer=l + 1, probe_acc=probe_acc[l], score_photo=sc[l, 0], score_sketch=sc[l, 1],
                     gap=gap[l], gap_init=null_gap[:, l].mean(), gap_init_sd=null_gap[:, l].std(ddof=1),
                     gap_z=gap_z[l], gap_p=gap_p[l],
                     std_photo=toks['photo'][l].std().item(), std_sketch=toks['sketch'][l].std().item())
            for s in SIDES:
                sw, dm, _ = res[(s, 'swap', l)]
                dlo, dhi = ci(boot(dm, y_ap))
                m = null_shift[s][:, l].mean()
                r.update({f'{s}_shift_swap': sw.mean(), f'{s}_shift_init': m,
                          f'{s}_shift_init_sd': null_shift[s][:, l].std(ddof=1),
                          f'{s}_shift_drop': res[(s, 'drop', l)][0].mean(),
                          f'{s}_spec': spec[s, l].mean(), f'{s}_z': z[s][l], f'{s}_p': p_adj[s][l],
                          f'{s}_dmap_swap': 100 * dm.mean(), f'{s}_dmap_lo': 100 * dlo, f'{s}_dmap_hi': 100 * dhi,
                          f'{s}_dmap_drop': 100 * res[(s, 'drop', l)][1].mean()})
            r['spec_mean'] = (r['photo_spec'] + r['sketch_spec']) / 2
            r['dmap_mean'] = (r['photo_dmap_swap'] + r['sketch_dmap_swap']) / 2
            ck_rows.append(r)
        joint = np.stack([(spec['photo', l] + spec['sketch', l]) / 2 for l in range(depth)])  # [depth, B]
        p_top = np.bincount(joint.argmax(0), minlength=depth) / joint.shape[1]
        for l, r in enumerate(ck_rows):
            r['p_top1'] = p_top[l]
            r['n_evidence'] = sum(int(r[k] < 0.05) for k in ('gap_p', 'photo_p', 'sketch_p'))
        print_table(ck_rows)
        rows += ck_rows
        # Only layers with at least 2 of 3 significant tests compete: argmax over noise always has a winner
        ok = [r for r in ck_rows if r['n_evidence'] >= 2]
        tops.append({k: max(ok, key=lambda r: r[k])['layer'] if ok else '-' for k in ('gap', 'spec_mean', 'dmap_mean')})

        for path, table in ((a.out, rows), (donor_out, donor_rows)):  # rewritten after each checkpoint
            if table:
                with open(path, 'w', newline='') as fh:
                    wr = csv.DictWriter(fh, fieldnames=list(table[0]))
                    wr.writeheader()
                    wr.writerows(table)

    print('\n=== Most domain-specific layer per checkpoint (by probe gap / specific shift / dmAP of swap;\n'
          '    only layers with >= 2/3 significant tests compete, "-" = no such layer)')
    for c, t in zip(a.ckpts, tops):
        print(f"  {os.path.basename(c)}: {t['gap']} / {t['spec_mean']} / {t['dmap_mean']}")
    if len(a.ckpts) > 1:
        print('\n=== Mean +- SD over checkpoints')
        print('layer        gap       spec.shift      dmAP swap    evidence (of 3), per checkpoint')
        for l in range(depth):
            rs = [r for r in rows if r['layer'] == l + 1]
            cell = lambda k: f"{np.mean([r[k] for r in rs]):+7.3f}+-{np.std([r[k] for r in rs], ddof=1):.3f}"
            print(f"{l + 1:5d} {cell('gap')} {cell('spec_mean')} {cell('dmap_mean')}    "
                  f"{[r['n_evidence'] for r in rs]}")
        print_donors(donor_rows, a.null_per_class)
    print(f'\nSaved {a.out}' + (f' and {donor_out}' if donor_rows else ''))


def print_donors(rows, per_class):
    """Other-domain minus same-domain token, both from another seed. The pairs share seeds, so they
    are not independent and k/n alone reaches n/n on pure noise. z = diff over its SD if tokens
    varied between seeds as much as untrained ones do (2 tokens, averaged over n seeds)."""
    n_seeds = len({r['host_id'] for r in rows})
    print(f'\n=== C. Tokens of another seed: same domain vs other domain (dmAP on {per_class} images per class, mAP@all)\n'
          '    carries its domain beyond being "a trained token": shift diff > 0 in ALL pairs AND z >= 3')
    print('encoder layer | shift: same   other    diff  pairs>0 | dmAP: same   other    diff  pairs>0 |  z (shift)')
    val = {(r['encoder'], r['layer'], r['host_id'], r['donor_id'], r['donor_domain']): r for r in rows}
    for s in SIDES:
        for l in dict.fromkeys(r['layer'] for r in rows):
            pairs = [k[2:4] for k in val if k[0] == s and k[1] == l and k[4] == s]
            line = f'{s:7s} {l!s:>5} |'
            for m, fmt in (('shift', '+8.3f'), ('dmap', '+8.2f')):
                same, other = (np.array([val[(s, l) + p + (dom,)][m] for p in pairs]) for dom in (s, OTHER[s]))
                line += (f'  {same.mean():{fmt}}{other.mean():{fmt}}{(other - same).mean():{fmt}}'
                         f'   {(other > same).sum()}/{len(pairs)}   |')
                if m == 'shift' and l != 'all':
                    sd = np.mean([val[(s, l) + p + (s,)]['init_sd'] for p in pairs])
                    z = f'{(other - same).mean() / (sd * math.sqrt(2 / n_seeds)):+7.1f}'
            print(line + ('      -' if l == 'all' else z))


def print_table(rows):
    """z: distance from the untrained-token null in SDs; * = p < 0.05 after Holm correction
    and, for the swaps, a shift that is itself > 0."""
    star = lambda p: '*' if p < 0.05 else ' '
    side_head = '| {:<49}'
    print('layer | A. probe: acc    gap  untrained      z   '
          + ''.join(side_head.format(f'B. {s} encoder: shift  untrained     z') for s in SIDES) + '|')
    print('      |' + ' ' * 41 + side_head.format('   ... then dmAP of swap, dmAP of drop') * 2 + '| P(top1) evidence')
    for r in rows:
        side = lambda s: (f"{r[s + '_shift_swap']:+.3f} {r[s + '_shift_init']:+.3f}+-{r[s + '_shift_init_sd']:.3f} "
                          f"{r[s + '_z']:+6.1f}{star(r[s + '_p'])} {r[s + '_dmap_swap']:+7.2f} {r[s + '_dmap_drop']:+7.2f}")
        print(f"{r['layer']:5d} | {r['probe_acc']:.3f} {r['gap']:+7.3f} {r['gap_init']:+.3f}+-{r['gap_init_sd']:.3f} "
              f"{r['gap_z']:+6.1f}{star(r['gap_p'])}     | {side('photo'):<48}| {side('sketch'):<48}"
              f"| {r['p_top1']:.2f}    {r['n_evidence']}/3")


if __name__ == '__main__':
    main()
