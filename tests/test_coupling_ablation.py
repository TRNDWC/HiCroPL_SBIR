"""Coupling ablation configs at the prompt-learner level (no CLIP weights, no image forward).

The learner only needs CLIP's widths and dtype to be built; without sample images
the k-means init is skipped. Every check below is on prompt tensors.
Run: python -m pytest -q tests/test_coupling_ablation.py
     python -m tests.test_coupling_ablation        # also prints the param table
"""

import sys
import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

_argv, sys.argv = sys.argv, ['x']
from experiments import options as O  # noqa: E402  (options parses sys.argv at import)
sys.argv = _argv
from src.hicropl import VisualVisualPromptLearner  # noqa: E402

CL_BIDIR = 6  # BIDIR: layers [0, 6) photo->sketch, [6, 12) sketch->photo
BASE = ['--n_ctx', '3', '--prompt_depth', '12', '--cross_layer', '12', '--seed', '42']
QFT = ['--exchange_query_from_target']
CONFIGS = {
    'N0': ['--disable_exchange'],
    'S0': QFT,
    'NOISE': QFT + ['--lkp_input_source', 'param'],
    'TEXT2SK': QFT + ['--lkp_input_source', 'text_sketch'],
    'TEXT2VIS': QFT + ['--lkp_input_source', 'text_sketch', '--exchange_text_to_photo'],
    'SK2PH': QFT + ['--cross_layer', '0'],
    'BIDIR': QFT + ['--cross_layer', str(CL_BIDIR)],  # split by layer, as in HiCroPL T->I / I->T
    'NOSG': QFT + ['--exchange_query_from_target_no_detach'],
    'LIN1': ['--exchange_linear_projection', '--linear_projection_layers', 'first',
             '--linear_projection_detach'],
    'LINALL': ['--exchange_linear_projection', '--linear_projection_detach'],
}
DEPTH, N_CTX = 12, 3


def _fake_clip():
    return SimpleNamespace(dtype=torch.float32,
                           visual=SimpleNamespace(conv1=SimpleNamespace(weight=torch.zeros(768, 3, 32, 32))),
                           ln_final=SimpleNamespace(weight=torch.zeros(512)))


def build(name):
    torch.manual_seed(0)
    cfg = O.parser.parse_args(BASE + CONFIGS[name])
    clip = _fake_clip()
    lrn = VisualVisualPromptLearner(cfg, clip, clip)
    texts = {}
    for dom in ('photo', 'sketch'):
        g = torch.Generator().manual_seed(7 if dom == 'photo' else 8)
        texts[dom] = nn.ParameterList([nn.Parameter(0.02 * torch.randn(N_CTX, 512, generator=g))
                                       for _ in range(DEPTH)])
    if name in ('TEXT2SK', 'TEXT2VIS'):
        lrn.set_lkp_text_source(lambda: texts['sketch'])
    if name == 'TEXT2VIS':
        lrn.set_photo_text_source(lambda: texts['photo'])
    lrn.train()
    return lrn, texts


def outs(lrn):
    p0, s0, pd, sd = lrn()
    return [p0] + list(pd), [s0] + list(sd)


def _grad_norm(params):
    return sum(0.0 if p.grad is None else p.grad.abs().sum().item() for p in params)


def trainable(lrn):
    return sum(p.numel() for p in lrn.parameters() if p.requires_grad)


class TestCoupling(unittest.TestCase):
    def test_all_build_and_forward(self):
        for name in CONFIGS:
            lrn, _ = build(name)
            ph, sk = outs(lrn)
            self.assertEqual(len(ph), DEPTH, name)
            self.assertEqual(len(sk), DEPTH, name)
            self.assertTrue(all(t.shape == (N_CTX, 768) for t in ph + sk), name)

    def test_N0_keeps_own_prompts(self):
        lrn, _ = build('N0')
        ph, sk = outs(lrn)
        for i in range(DEPTH):
            self.assertTrue(torch.equal(ph[i], lrn.cross_prompts_photo[i]))
            self.assertTrue(torch.equal(sk[i], lrn.cross_prompts_sketch[i]))

    def test_S0_sg_on_source_only(self):
        """S0: the sketch-side loss trains the sketch prompt, the LKP and the mapper,
        never the photo prompt. NOSG: it does reach the photo prompt."""
        for name, photo_gets_grad in (('S0', False), ('NOSG', True)):
            lrn, _ = build(name)
            _, sk = outs(lrn)
            sum((t ** 2).sum() for t in sk).backward()
            self.assertGreater(_grad_norm(lrn.cross_prompts_sketch), 0.0, name)
            self.assertGreater(_grad_norm(lrn.photo2sketch_net.parameters()), 0.0, name)
            self.assertGreater(_grad_norm(lrn.attn_pooling_photo_nets.parameters()), 0.0, name)
            self.assertGreater(_grad_norm(lrn.sketch_query_proj.parameters()), 0.0, name)
            g_photo = _grad_norm(lrn.cross_prompts_photo)
            self.assertEqual(g_photo > 0.0, photo_gets_grad, (name, g_photo))

    def _changes(self, name, perturb, read):
        lrn, texts = build(name)
        before = [t.detach().clone() for t in read(outs(lrn))]
        with torch.no_grad():
            for p in perturb(lrn, texts):
                p.add_(0.5 * torch.randn_like(p))
        after = [t.detach() for t in read(outs(lrn))]
        return max((a - b).abs().max().item() for a, b in zip(after, before))

    def test_target_follows_source(self):
        photo = lambda l, t: list(l.cross_prompts_photo)
        sketch = lambda l, t: list(l.cross_prompts_sketch)
        cases = [  # (config, what is perturbed, which output is read, must change?)
            ('S0', photo, lambda o: o[1], True),
            ('NOSG', photo, lambda o: o[1], True),
            ('SK2PH', sketch, lambda o: o[0], True),
            ('BIDIR', photo, lambda o: o[1][:CL_BIDIR], True),
            ('BIDIR', sketch, lambda o: o[0][CL_BIDIR:], True),
            ('TEXT2SK', lambda l, t: list(t['sketch']), lambda o: o[1], True),
            ('TEXT2VIS', lambda l, t: list(t['sketch']), lambda o: o[1], True),
            ('TEXT2VIS', lambda l, t: list(t['photo']), lambda o: o[0], True),
            ('LIN1', photo, lambda o: o[1][:1], True),
            ('LINALL', photo, lambda o: o[1], True),
            # controls: the source must NOT matter here
            ('NOISE', photo, lambda o: o[1], False),
            ('TEXT2SK', photo, lambda o: o[1], False),
            ('LIN1', photo, lambda o: o[1][1:], False),
            ('N0', photo, lambda o: o[1], False),
            ('BIDIR', photo, lambda o: o[1][CL_BIDIR:], False),   # deep sketch = own prompt
            ('BIDIR', sketch, lambda o: o[0][:CL_BIDIR], False),  # shallow photo = own prompt
        ]
        for name, pert, read, must in cases:
            d = self._changes(name, pert, read)
            self.assertEqual(d > 1e-6, must, (name, d))

    def test_NOISE_source_fixed_after_step(self):
        lrn, _ = build('NOISE')
        self.assertFalse(any(n.startswith('lkp_input') for n, _ in lrn.named_parameters()))
        before = lrn.lkp_input_const.clone()
        opt = torch.optim.Adam([p for p in lrn.parameters() if p.requires_grad], lr=1e-2)
        _, sk = outs(lrn)
        sum((t ** 2).sum() for t in sk).backward()
        opt.step()
        self.assertTrue(torch.equal(before, lrn.lkp_input_const))
        self.assertGreater(_grad_norm(lrn.photo2sketch_net.parameters()), 0.0)

    def test_BIDIR_split_by_cross_layer(self):
        """BIDIR: photo->sketch on layers [0, c), sketch->photo on [c, 12), each with its
        own LKP, query projection and mapper; sg at each LKP input, so the sketch-side
        loss never reaches the photo prompt and the photo-side loss never reaches the sketch prompt."""
        lrn, _ = build('BIDIR')
        self.assertEqual(lrn.cross_layer, CL_BIDIR)
        self.assertEqual(len(lrn.attn_pooling_photo_nets), CL_BIDIR)
        self.assertEqual(len(lrn.sketch_query_proj), CL_BIDIR)
        self.assertEqual(len(lrn.attn_pooling_sketch_nets), DEPTH - CL_BIDIR)
        self.assertEqual(len(lrn.photo_query_proj), DEPTH - CL_BIDIR)
        ph, sk = outs(lrn)
        for i in range(DEPTH):
            if i < CL_BIDIR:
                self.assertTrue(torch.equal(ph[i], lrn.cross_prompts_photo[i]), i)
            else:
                self.assertTrue(torch.equal(sk[i], lrn.cross_prompts_sketch[i]), i)
        for side, other, src in ((sk, 'photo2sketch_net', 'cross_prompts_photo'),
                                 (ph, 'sketch2photo_net', 'cross_prompts_sketch')):
            lrn.zero_grad()
            ph, sk = outs(lrn)
            out = sk if src == 'cross_prompts_photo' else ph
            sum((t ** 2).sum() for t in out).backward()
            self.assertEqual(_grad_norm(getattr(lrn, src)), 0.0, src)
            self.assertGreater(_grad_norm(getattr(lrn, other).parameters()), 0.0, other)

    def test_LIN_sg_and_layers(self):
        for name, n_lin in (('LIN1', 1), ('LINALL', DEPTH)):
            lrn, _ = build(name)
            self.assertEqual(len(lrn.linear_proj), n_lin)
            ph, sk = outs(lrn)
            for i in range(DEPTH):
                if i < n_lin:
                    self.assertFalse(lrn.cross_prompts_sketch[i].requires_grad, (name, i))
                else:
                    self.assertTrue(torch.equal(sk[i], lrn.cross_prompts_sketch[i]), (name, i))
            sum((t ** 2).sum() for t in sk).backward()
            self.assertEqual(_grad_norm(lrn.cross_prompts_photo), 0.0, name)
            self.assertGreater(_grad_norm(lrn.linear_proj.parameters()), 0.0, name)

    def test_existing_linear_projection_unchanged(self):
        """--exchange_linear_projection without the new flags keeps its old behaviour."""
        torch.manual_seed(0)
        cfg = O.parser.parse_args(BASE + ['--exchange_linear_projection'])
        clip = _fake_clip()
        lrn = VisualVisualPromptLearner(cfg, clip, clip)
        self.assertEqual(len(lrn.linear_proj), DEPTH)
        _, sk = outs(lrn)
        sum((t ** 2).sum() for t in sk).backward()
        self.assertGreater(_grad_norm(lrn.cross_prompts_photo), 0.0)


def param_table():
    ref = trainable(build('S0')[0])
    print(f"{'config':9s} {'learner trainable':>18s} {'vs S0':>12s}")
    for name in CONFIGS:
        n = trainable(build(name)[0])
        print(f"{name:9s} {n:18,d} {n - ref:+12,d}")


if __name__ == '__main__':
    param_table()
    unittest.main(argv=[sys.argv[0]])
