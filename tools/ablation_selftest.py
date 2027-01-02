"""Model-level self-test of one ablation config: real CLIP weights, random images.

Builds CustomCLIP exactly like training (same flags, no k-means sample images),
runs ONE forward/backward/Adam step on a fixed synthetic batch and prints:
  LOSS       the total loss and its terms (deterministic: CPU, fixed seeds)
  GRAD       |grad| summed over the visual prompts, main LayerNorm, exchange, clip_aug
  CLIP_AUG   trainable count, any grad, max |change| of its weights after the step
  CHECK      PASS/FAIL lines for the FROZEN / gradient requirements

Usage (run from the repo root; flags after the script's own go to experiments/options.py):
    python tools/ablation_selftest.py --dump s0_new.json -- \
        --n_ctx 3 --prompt_depth 12 --cross_layer 12 --exchange_query_from_target --disable_aug_branch

Old-vs-new loss comparison: run the SAME command with --code_root pointing at a
checkout of the old commit (e.g. a `git worktree`), then compare the two dumps:
    python tools/ablation_selftest.py --compare s0_old.json s0_new.json
"""
import argparse
import json
import os
import sys


def _compare(a, b, tol):
    A, B = json.load(open(a)), json.load(open(b))
    ok = True
    for k in sorted(set(A['loss']) | set(B['loss'])):
        x, y = A['loss'].get(k), B['loss'].get(k)
        same = x is not None and y is not None and abs(x - y) <= tol
        ok &= same
        print(f"    {k:18s} {x!s:>22s} {y!s:>22s}  {'OK' if same else 'DIFF'}")
    print(f"CHECK loss identical (tol {tol:g}): {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--dump', default=None, help='write the loss terms to this JSON')
    ap.add_argument('--code_root', default=None, help='import src/ and experiments/ from here')
    ap.add_argument('--compare', nargs=2, default=None, metavar=('OLD', 'NEW'))
    ap.add_argument('--tol', type=float, default=1e-5)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default='cpu')
    a, rest = ap.parse_known_args()
    if a.compare:
        sys.exit(0 if _compare(*a.compare, a.tol) else 1)
    if rest and rest[0] == '--':
        rest = rest[1:]
    root = os.path.abspath(a.code_root or os.getcwd())
    sys.path.insert(0, root)
    sys.argv = [sys.argv[0]] + rest

    import torch
    from experiments.options import opts
    from src.model_hicropl import CustomCLIP
    from src.losses_hicropl import loss_fn_hicropl
    from src.utils import load_clip_to_cpu

    opts.backbone = 'ViT-B/32'
    dev = torch.device(a.device)
    torch.manual_seed(0)
    clip_model = load_clip_to_cpu(opts).float().to(dev)
    classnames = [f'class {i}' for i in range(104)]
    torch.manual_seed(0)
    model = CustomCLIP(opts, clip_model, classnames=classnames).to(dev)
    model.train()

    g = torch.Generator().manual_seed(123)
    img = lambda: torch.randn(a.batch, 3, 224, 224, generator=g).to(dev)
    label = torch.arange(a.batch, device=dev) // 2            # 2 images per class
    sk, ph, neg = img(), img(), img()
    x = (sk, ph, neg, label, ['f'] * a.batch)
    if not opts.disable_aug_branch:
        x = x + (img(), img())                                 # sk_aug, photo_aug

    feats = model(x, classnames)
    total, parts = loss_fn_hicropl(opts, feats, return_components=True)
    loss = {'total': float(total)}
    loss.update({k: float(v) for k, v in parts.items()})
    print('LOSS ' + ' | '.join(f'{k}={v:.8f}' for k, v in loss.items()))
    if a.dump:
        json.dump({'loss': loss, 'argv': rest, 'code_root': root}, open(a.dump, 'w'), indent=1)

    total.backward()

    def gsum(pred):
        return sum(p.grad.abs().sum().item() for n, p in model.named_parameters()
                   if pred(n) and p.grad is not None)

    vl = 'visual_visual_learner.'
    grads = {
        'prompt_photo': gsum(lambda n: n.startswith(vl + 'cross_prompts_photo')),
        'prompt_sketch': gsum(lambda n: n.startswith(vl + 'cross_prompts_sketch')),
        # The backbone is reachable under several names (clip., visual_encoder_*.);
        # named_parameters() keeps one, so match the LayerNorm part of the name.
        'ln_main': gsum(lambda n: ('.ln_' in n or 'ln_final' in n)
                        and not n.startswith(('clip_aug.', 'clip_anchor.', vl))),
        'exchange': gsum(lambda n: n.startswith(vl) and 'cross_prompts' not in n),
        'clip_aug': gsum(lambda n: n.startswith('clip_aug.')),
    }
    print('GRAD ' + ' | '.join(f'{k}={v:.3e}' for k, v in grads.items()))

    aug = getattr(model, 'clip_aug', None)
    before = None
    if aug is not None:
        before = {n: p.detach().clone() for n, p in aug.named_parameters()}
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    opt.step()

    checks = [('loss finite', bool(torch.isfinite(total)))]
    if aug is not None:
        n_tr = sum(p.numel() for p in aug.parameters() if p.requires_grad)
        any_grad = any(p.grad is not None for p in aug.parameters())
        moved = max((p.detach() - before[n]).abs().max().item() for n, p in aug.named_parameters())
        print(f'CLIP_AUG trainable={n_tr:,} | any_grad={any_grad} | max_change_after_step={moved:.3e}')
        if getattr(opts, 'aug_frozen_target', False):
            checks += [('FROZEN: clip_aug has 0 trainable params', n_tr == 0),
                       ('FROZEN: clip_aug received no gradient', not any_grad),
                       ('FROZEN: clip_aug weights unchanged after the step', moved == 0.0),
                       ('FROZEN: photo prompt still gets gradient', grads['prompt_photo'] > 0),
                       ('FROZEN: sketch prompt still gets gradient', grads['prompt_sketch'] > 0),
                       ('FROZEN: main LayerNorm still gets gradient', grads['ln_main'] > 0)]
    else:
        print('CLIP_AUG absent')
    for name, ok in checks:
        print(f"CHECK {name}: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == '__main__':
    main()
