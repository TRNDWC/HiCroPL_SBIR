"""What does the sketch side lack, and what does the photo side have to give? Inference only.

Run it on a baseline trained WITHOUT any photo<->sketch coupling, with the same flags as training
(--dev_split included, so that no design decision is taken on the test classes):

    python -m tools.domain_gap_probe --ckpts best_s42.ckpt best_s1.ckpt --out gap \
        --dataset sketchy_2 --data_dir /path/to/Sketchy --dev_split 20 --n_ctx 3 \
        --prompt_depth 12 --cross_layer 12 --disable_exchange --disable_aug_branch

A. GAP DECOMPOSITION, at every layer, for frozen CLIP and for each checkpoint. Images of each
   class are split in halves; class prototypes come from one half, the other half is classified:
       PP  photo  prototypes -> photo  queries      SS  sketch prototypes -> sketch queries
       PS  photo  prototypes -> sketch queries, each domain centred on its own mean
       PS0 the same on the raw features (plain cosine, what retrieval uses)
   The whole photo-sketch gap splits exactly into three parts that call for different remedies:
       PP - PS0 = (PP - SS) + (SS - PS) + (PS - PS0)
         INFO   = PP - SS : sketches do not contain the class information photos have
         STRUCT = SS - PS : sketches do contain it, but organised differently from photos
         SHIFT  = PS - PS0: removed by a constant offset and scale, the same for every image
   STRUCT < 0 means that photo prototypes classify sketches better than sketch prototypes do.
   A photo and the sketches drawn from it always fall in the same half (no instance leak).

B. CONCEPTS. Along CLIP text directions (shape, parts, colour, material, scene, category), how
   well does the score separate classes (eta^2, share of variance between classes) in photos
   and in sketches, and do the two domains order the classes alike (r)? High in photos and low in
   sketches = something photos have and sketches lack.

C. The classes with the largest INFO gap, and what their sketches are mistaken for.

Intervals: 95% bootstrap over classes. They do not cover the variation between training seeds.
"""
import argparse
import copy
import csv
import hashlib
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

from tools.domain_token_probe import SIDES, ClassBootstrap, ci, embed, get_tokens, retrieval, run

CONCEPTS = {
    'shape': ('a {} object', 'round square long thin flat pointed curved cylindrical triangular tall'),
    'part': ('an object with {}', 'wheels legs wings handles tails ears blades leaves strings buttons'),
    'color': ('a {} object', 'red green blue yellow brown black white gray orange pink'),
    'material': ('a {} object', 'metal wooden furry feathered glass plastic leather stone fabric shiny'),
    'scene': ('an object in a scene with {}', 'sky water grass forest street kitchen farm beach snow sand'),
    'category': ('a kind of {}', 'animal bird vehicle tool furniture food building plant instrument clothing'),
}


def half(path):
    """0/1 from the source-photo id: n02691156_10151-3.png and n02691156_10151.jpg agree."""
    stem = re.sub(r'-\d+$', '', os.path.splitext(os.path.basename(path))[0])
    return int(hashlib.md5(stem.encode()).hexdigest(), 16) % 2


def pick(paths, per_half):
    """Up to per_half evenly spaced images of every (class, half): (indices, half of each)."""
    groups = {}
    for i, p in enumerate(paths):
        groups.setdefault((p.split(os.path.sep)[-2], half(p)), []).append(i)
    idx = [np.array(v)[np.unique(np.linspace(0, len(v) - 1, min(per_half, len(v))).astype(int))]
           for _, v in sorted(groups.items())]
    idx = np.sort(np.concatenate(idx))
    return idx, np.array([half(paths[i]) for i in idx])


def class_means(x, y, n_cls):
    return torch.stack([x[y == c].mean(0) for c in range(n_cls)])


def decompose(x, y, h, n_cls):
    """x/y/h: dicts per domain. Returns {PP, SS, PS, PS0: per-class accuracy} and SS confusions."""
    x = {s: v.double() for s, v in x.items()}
    # Everything that is estimated (means, scale, prototypes) comes from the support half, h == 0
    sup = {s: (x[s][h[s] == 0], y[s][h[s] == 0]) for s in SIDES}
    qry = {s: (x[s][h[s] == 1], y[s][h[s] == 1]) for s in SIDES}
    proto = {s: class_means(*sup[s], n_cls) for s in SIDES}
    mean = {s: proto[s].mean(0) for s in SIDES}  # class-balanced
    scale = torch.stack([(sup[s][0] - mean[s]).pow(2).mean(0) for s in SIDES]).mean(0).sqrt().clamp(min=1e-6)

    def classify(q_side, p_side, centred):
        (q, yq), p = qry[q_side], proto[p_side]
        if centred:
            q, p = (q - mean[q_side]) / scale, (p - mean[p_side]) / scale
        pred = (F.normalize(q, dim=1) @ F.normalize(p, dim=1).t()).argmax(1)
        conf = torch.zeros(n_cls, n_cls, dtype=torch.float64)
        conf.index_put_((yq, pred), torch.ones(len(yq), dtype=torch.float64), accumulate=True)
        return conf / conf.sum(1, keepdim=True)

    conf = {'PP': classify('photo', 'photo', True), 'SS': classify('sketch', 'sketch', True),
            'PS': classify('sketch', 'photo', True), 'PS0': classify('sketch', 'photo', False)}
    return {k: v.diagonal().numpy() for k, v in conf.items()}, conf['SS'].numpy()


def eta2(score, y, n_cls):
    """[words]: between-class share of the variance, every class weighing the same."""
    m = class_means(score, y, n_cls)
    within = torch.stack([(score[y == c] - m[c]).pow(2).mean(0) for c in range(n_cls)])
    return m, within


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpts', nargs='*', default=[], help='none = frozen CLIP only')
    ap.add_argument('--names', nargs='*', default=None, help='one short label per checkpoint')
    ap.add_argument('--out', default='domain_gap', help='prefix of the CSV files')
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--per_class', type=int, default=100, help='images per class and domain for A-C')
    a, rest = ap.parse_known_args()
    names = a.names or [os.path.join(*c.split(os.path.sep)[-2:]) for c in a.ckpts]
    if len(names) != len(a.ckpts):
        raise SystemExit('--names needs exactly one label per checkpoint')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sys.argv = [sys.argv[0]] + rest
    from experiments.options import opts
    from src.clip import clip
    from src.dataset_retrieval import Sketchy, ValidDataset
    from src.model_hicropl import CustomCLIP, HiCroPL_SBIR, active_domain
    from src.utils import load_clip_to_cpu

    if (opts.no_prompt_learning or opts.use_text_visual_exchange or opts.enable_text_to_visual
            or opts.prompt_branch == 'text' or opts.cross_dataset_eval):
        raise SystemExit('Only the photo/sketch visual prompt learner is supported.')
    if not opts.dev_split:
        print('[WARNING] no --dev_split: measuring on the TEST classes. Do not design the method from this.')
    if not opts.disable_exchange:
        print('[WARNING] the checkpoint already couples photo and sketch; the baseline should not.')
    opts.backbone = 'ViT-B/32'
    if opts.prompt_branch == 'image':
        opts.language_depth = 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_grad_enabled(False)
    map_k, p_k = {'sketchy_2': (200, 200), 'quickdraw': (0, 200)}.get(opts.dataset, (0, 100))

    val = {s: ValidDataset(opts, mode=s) for s in SIDES}
    classes = val['photo'].all_categories
    assert classes == val['sketch'].all_categories
    n_cls = len(classes)
    sel, h = {}, {}
    for s in SIDES:
        sel[s], h[s] = pick(val[s].paths, a.per_class // 2)
        h[s] = torch.as_tensor(h[s])
        lab = [val[s].paths[i].split(os.path.sep)[-2] for i in sel[s]]
        for c in classes:
            for k in (0, 1):
                n = sum(l == c and int(hh) == k for l, hh in zip(lab, h[s]))
                assert n >= 2, f'{s}/{c}: only {n} images in half {k}'

    vopts = copy.copy(opts)
    vopts.clip_trainer, vopts.vision_depth, vopts.language_depth = 'CoOp', 0, 0
    vanilla = load_clip_to_cpu(vopts).float().to(device)

    def text(sentences):
        return F.normalize(vanilla.encode_text(clip.tokenize(sentences).to(device)).float(), dim=1).cpu()

    name = [c.replace('_', ' ') for c in classes]
    class_text = {'photo': text([f'a photo of a {c}' for c in name]),
                  'sketch': text([f'a sketch of a {c}' for c in name])}
    words = [(g, w, t.format(w)) for g, (t, ws) in CONCEPTS.items() for w in ws.split()]
    word_text = text([w[2] for w in words])
    group = np.array([w[0] for w in words])

    model = None
    if a.ckpts:
        clip_model = load_clip_to_cpu(opts).float().to(device)
        seen = list(Sketchy(opts, Sketchy.data_transform(opts), mode='train').all_categories)
        assert not set(seen) & set(classes), 'validation classes were trained on'
        custom = CustomCLIP(opts, clip_model, classnames=seen)
        model = HiCroPL_SBIR(cfg=opts, args=opts, classnames=seen, model=custom).to(device).eval()

    def encode(tag, vit, toks, domain_ctx, check=None):
        """Final features of ALL images; per-layer [CLS | mean patch] of the selected ones."""
        full, labels, layers = {}, {}, {}
        for s in SIDES:
            keep = torch.zeros(len(val[s]), dtype=torch.bool)
            keep[torch.as_tensor(sel[s])] = True
            fs, ys, ls, at = [], [], [], 0
            with domain_ctx(s):
                for b, (img, y) in enumerate(torch.utils.data.DataLoader(
                        val[s], batch_size=a.bs, num_workers=opts.workers)):
                    img = img.to(device)
                    f, bodies = run(vit, embed(vit, img), toks[s], keep=True)
                    if b == 0 and check is not None:
                        err = (f - check(img, s)).abs().max().item()
                        assert err < 1e-4, f'{s}: forward differs from extract_eval_features by {err:.2e}'
                    k = keep[at:at + len(y)]
                    if k.any():
                        kd = k.to(device)
                        ls.append(torch.stack([torch.cat([F.normalize(x[0][kd].float(), dim=1),
                                                          F.normalize(x[1:, kd].float().mean(0), dim=1)], 1)
                                               for x in bodies[1:]]).half().cpu())
                    fs.append(f.float().cpu())
                    ys.append(y)
                    at += len(y)
                    if b % 10 == 0:
                        print(f'  {tag} {s} {at}/{len(val[s])}', flush=True)
            full[s], labels[s], layers[s] = torch.cat(fs), torch.cat(ys), torch.cat(ls, 1).float()
        return full, labels, layers

    boot = ClassBootstrap(n_cls)
    ycls = np.arange(n_cls)
    rows, concept_rows, class_rows = [], [], []

    def analyse(tag, full, labels, layers):
        ap_, p_ = retrieval(full['sketch'].to(device), full['photo'].to(device),
                            labels['sketch'].to(device), labels['photo'].to(device), map_k, p_k)
        txt = {}
        for s in SIDES:
            ok = ((full[s] @ class_text[s].t()).argmax(1) == labels[s]).double()
            txt[s] = np.mean([ok[labels[s] == c].mean().item() for c in range(n_cls)])
        print(f"\n=== {tag} | mAP@{map_k or 'all'} = {ap_.mean():.4f}, P@{p_k} = {p_.mean():.4f} | "
              f"accuracy with frozen CLIP text: photo {txt['photo']:.3f}, sketch {txt['sketch']:.3f}")
        y = {s: labels[s][torch.as_tensor(sel[s])] for s in SIDES}
        out = {s: full[s][torch.as_tensor(sel[s])] for s in SIDES}

        print('A. layer |    PP    SS    PS   PS0 |  INFO [95% CI]          STRUCT [95% CI]        SHIFT [95% CI]')
        for l in range(len(layers['photo']) + 1):
            last = l == len(layers['photo'])
            x = out if last else {s: layers[s][l] for s in SIDES}
            acc, conf = decompose(x, y, h, n_cls)
            r = dict(model=tag, layer='out' if last else l + 1, map=ap_.mean(), text_photo=txt['photo'],
                     text_sketch=txt['sketch'], **{k: v.mean() for k, v in acc.items()})
            line = f"{r['layer']!s:>8} | " + ' '.join(f'{acc[k].mean():5.3f}' for k in ('PP', 'SS', 'PS', 'PS0')) + ' |'
            for k, d in (('INFO', acc['PP'] - acc['SS']), ('STRUCT', acc['SS'] - acc['PS']),
                         ('SHIFT', acc['PS'] - acc['PS0'])):
                lo, hi = ci(boot(d, ycls))
                r.update({k: d.mean(), k + '_lo': lo, k + '_hi': hi})
                line += f' {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] '
            print(line)
            rows.append(r)

        score, m, within = {}, {}, {}
        for s in SIDES:
            score[s] = (out[s] @ word_text.t()).double()
            score[s] = score[s] - score[s].mean(1, keepdim=True)  # drop what is common to all words
            m[s], within[s] = eta2(score[s], y[s], n_cls)
        w = torch.as_tensor(boot.w, dtype=torch.float64) / n_cls  # [draws, classes]
        w = torch.cat([torch.full((1, n_cls), 1 / n_cls, dtype=torch.float64), w[:2000]])  # row 0 = estimate

        def eta(s):
            between = w @ m[s].pow(2) - (w @ m[s]).pow(2)
            return between / (between + w @ within[s])

        def corr():
            mp, ms = w @ m['photo'], w @ m['sketch']
            cov = w @ (m['photo'] * m['sketch']) - mp * ms
            vp, vs = w @ m['photo'].pow(2) - mp.pow(2), w @ m['sketch'].pow(2) - ms.pow(2)
            return cov / (vp * vs).clamp(min=1e-24).sqrt()

        ep, es, rr = eta('photo').numpy(), eta('sketch').numpy(), corr().numpy()
        print('B. concept   | eta2 photo  sketch   photo-sketch [95% CI]  |  r between domains [95% CI]')
        for g in CONCEPTS:
            k = group == g
            d, c = (ep - es)[:, k].mean(1), rr[:, k].mean(1)
            print(f'  {g:10s} |     {ep[0, k].mean():.3f}   {es[0, k].mean():.3f}   {d[0]:+.3f} '
                  f'[{ci(d[1:])[0]:+.3f},{ci(d[1:])[1]:+.3f}]   |  {c[0]:+.3f} [{ci(c[1:])[0]:+.3f},{ci(c[1:])[1]:+.3f}]')
        for i, (g, wd, _) in enumerate(words):
            concept_rows.append(dict(model=tag, group=g, word=wd, eta2_photo=ep[0, i], eta2_sketch=es[0, i], r=rr[0, i]))

        # acc / conf still hold the last layer of the loop above, i.e. the output
        gap = acc['PP'] - acc['SS']
        print('C. classes with the largest INFO gap at the output (photo acc / sketch acc, mistaken for)')
        for rank, c in enumerate(np.argsort(-gap)):
            wrong = conf[c].copy()
            wrong[c] = -1
            j = int(wrong.argmax())
            class_rows.append(dict(model=tag, cls=classes[c], PP=acc['PP'][c], SS=acc['SS'][c], PS=acc['PS'][c],
                                   PS0=acc['PS0'][c], confused_with=classes[j], confused_share=wrong[j]))
            if rank < 6:
                print(f"  {classes[c]:16s} {acc['PP'][c]:.2f} / {acc['SS'][c]:.2f}   {classes[j]} ({wrong[j]:.0%})")
        for suffix, table in (('layers', rows), ('concepts', concept_rows), ('classes', class_rows)):
            with open(f'{a.out}_{suffix}.csv', 'w', newline='') as fh:  # rewritten after each model
                wr = csv.DictWriter(fh, fieldnames=list(table[0]))
                wr.writeheader()
                wr.writerows(table)

    from contextlib import nullcontext
    analyse('frozen CLIP', *encode('frozen', vanilla.visual, {s: [] for s in SIDES}, lambda s: nullcontext()))
    for path, tag in zip(a.ckpts, names):
        state = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(state['state_dict'], strict=True)
        model.eval()
        analyse(tag, *encode(tag, custom.clip.visual, get_tokens(custom.visual_visual_learner), active_domain,
                             lambda img, s: model.extract_eval_features(img, modality=s)))

    print('\n=== Output layer, all models')
    print(f"{'model':28s}   mAP  | text acc p/s  |   PP    SS    PS   PS0 |  INFO  STRUCT  SHIFT")
    for r in rows:
        if r['layer'] == 'out':
            print(f"{r['model'][-28:]:28s} {r['map']:.4f} | {r['text_photo']:.3f} / {r['text_sketch']:.3f} | "
                  f"{r['PP']:.3f} {r['SS']:.3f} {r['PS']:.3f} {r['PS0']:.3f} | "
                  f"{r['INFO']:+.3f}  {r['STRUCT']:+.3f} {r['SHIFT']:+.3f}")
    print(f'\nSaved {a.out}_layers.csv, {a.out}_concepts.csv, {a.out}_classes.csv')


if __name__ == '__main__':
    main()
