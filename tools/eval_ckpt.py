"""Evaluate one trained checkpoint (no training).

Modes:
  dist   on the unseen test classes of --dataset: cosine distance d = 1 - cos between
         sketch and photo features, averaged over ALL (sketch, photo) pairs of the same
         class (d_same) and of different classes (d_diff), plus d_same / d_diff. Also
         recomputes mAP / P@k with the training-time convention as a flag sanity check.
  gzs    refused: the requested protocol (extra seen-class photos NOT used for training)
         is not implemented -- every GZS flag in the repo uses training photos.
  cross  refused: no ZSE / SpLIP class list for a sketchy_2 source is in the repo.

Pass the SAME architecture flags as training after `--`:
    python -m tools.eval_ckpt --mode dist --ckpt runs/.../final.ckpt --out dist.json -- \
        --dataset sketchy_2 --data_dir /workspace/sketchy/Sketchy --n_ctx 3 ...
The pair averages use class sums: sum_{i in c, j in c'} s_i . p_j = S_c . P_c', so no
N_sketch x N_photo matrix is built.
"""
import argparse
import json
import sys

REFUSE = {
    'gzs': ("gzs: not implemented. The task asks for a gallery with seen-class photos that were "
            "NOT used for training; --eval_mode_gzs / --eval_mode_gzs_ocean / --eval_mode_gzs_drclip "
            "all draw those photos from the training set. A held-out split would change the training "
            "data, so the protocol has to be decided first."),
    'cross': ("cross: not implemented. The repo has CROSS_DATASET_CLASSES only for a sketchy_1 "
              "source (src/dataset_retrieval.py), with no reference to ZSE or SpLIP, and none for a "
              "sketchy_2 checkpoint. The class lists of that protocol are needed."),
}


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--mode', required=True, choices=['dist', 'gzs', 'cross'])
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--bs', type=int, default=256)
    a, rest = ap.parse_known_args()
    if a.mode in REFUSE:
        sys.exit(REFUSE[a.mode])
    if rest and rest[0] == '--':
        rest = rest[1:]
    sys.argv = [sys.argv[0]] + rest

    import torch
    from experiments.options import opts
    from src.dataset_retrieval import Sketchy, ValidDataset
    from src.model_hicropl import CustomCLIP, HiCroPL_SBIR
    from src.utils import load_clip_to_cpu
    from tools.domain_token_probe import retrieval

    opts.backbone = 'ViT-B/32'
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_grad_enabled(False)
    seen = list(Sketchy(opts, Sketchy.data_transform(opts), mode='train').all_categories)
    clip_model = load_clip_to_cpu(opts).float().to(dev)
    custom = CustomCLIP(opts, clip_model, classnames=seen)
    model = HiCroPL_SBIR(cfg=opts, args=opts, classnames=seen, model=custom).to(dev).eval()
    state = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    missing, unexpected = model.load_state_dict(state.get('state_dict', state), strict=False)
    if missing or unexpected:
        sys.exit(f"checkpoint does not match the flags: missing={missing[:5]} unexpected={unexpected[:5]}")

    feats, labels = {}, {}
    for dom in ('sketch', 'photo'):
        ds = ValidDataset(opts, mode=dom)
        fs, ys = [], []
        for x, y in torch.utils.data.DataLoader(ds, batch_size=a.bs, num_workers=opts.workers):
            fs.append(model.extract_eval_features(x.to(dev), modality=dom).float())
            ys.append(y.to(dev))
        feats[dom] = torch.nn.functional.normalize(torch.cat(fs), dim=-1)
        labels[dom] = torch.cat(ys)
    n_cls = int(max(labels['sketch'].max(), labels['photo'].max())) + 1

    def class_sums(dom):
        s = torch.zeros(n_cls, feats[dom].shape[1], device=dev).index_add_(0, labels[dom], feats[dom])
        return s, torch.bincount(labels[dom], minlength=n_cls).double()

    S, ns = class_sums('sketch')
    P, npc = class_sums('photo')
    M = (S.double() @ P.double().t())
    same_pairs = (ns * npc).sum()
    all_pairs = ns.sum() * npc.sum()
    cos_same = M.diag().sum() / same_pairs
    cos_diff = (M.sum() - M.diag().sum()) / (all_pairs - same_pairs)
    d_same, d_diff = 1 - cos_same.item(), 1 - cos_diff.item()

    map_k, p_k = {'sketchy_2': (200, 200), 'quickdraw': (0, 200)}.get(opts.dataset, (0, 100))
    ap_, p_ = retrieval(feats['sketch'], feats['photo'], labels['sketch'], labels['photo'], map_k, p_k)
    out = {'d_same': d_same, 'd_diff': d_diff, 'ratio': d_same / d_diff,
           f"mAP@{map_k or 'all'}": float(ap_.mean()), f'P@{p_k}': float(p_.mean()),
           'n_sketch': int(ns.sum()), 'n_photo': int(npc.sum()), 'n_classes': n_cls,
           'ckpt': a.ckpt, 'argv': rest}
    print('DIST ' + ' | '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                               for k, v in out.items() if k not in ('argv',)))
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
