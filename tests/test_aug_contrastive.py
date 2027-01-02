"""L_aug (in-domain NT-Xent of the aug branch) and its AUG_SPLIT log.

Random tensors only -- no model forward, no CLIP load.
Run: python -m pytest -q tests/test_aug_contrastive.py
"""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from src.losses_hicropl import (aug_softmax_split, cross_loss, loss_fn_hicropl,
                                 supcon_in_domain)

TAU = 0.07


def _feats(b, d=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = F.normalize(torch.randn(b, d, generator=g), dim=1)
    fa = F.normalize(f + 0.3 * torch.randn(b, d, generator=g), dim=1)
    return f, fa


def _row_nll(f, fa, labels, mask):
    """-log p_pos per row, straight from the spec formula (independent of cross_loss)."""
    b = f.shape[0]
    z = torch.cat([f, fa], 0)
    cls = torch.cat([labels, labels])
    e = torch.exp(z @ z.t() / TAU)
    out = []
    for i in range(2 * b):
        ip = (i + b) % (2 * b)
        den = e[i, ip]
        for j in range(2 * b):
            if j in (i, ip):
                continue
            if mask and cls[j] == cls[i]:
                continue
            den = den + e[i, j]
        out.append(-torch.log(e[i, ip] / den))
    return torch.stack(out)


class TestAugContrastive(unittest.TestCase):
    def setUp(self):
        self.labels = torch.tensor([0, 1, 0, 2, 1, 3, 0, 4])
        self.f, self.fa = _feats(len(self.labels))

    def test_loss_matches_spec_formula(self):
        for mask in (False, True):
            cl = self.labels if mask else None
            got = cross_loss(self.f, self.fa, TAU, class_labels=cl)
            want = _row_nll(self.f, self.fa, self.labels, mask).mean()
            self.assertTrue(torch.allclose(got, want, atol=1e-5), (mask, got, want))

    def test_split_sums_to_one_and_matches_loss(self):
        for mask in (False, True):
            s = aug_softmax_split(self.f, self.fa, TAU, self.labels, mask)
            total = s['p_pos'] + s['p_same_neg'] + s['p_diff_neg']
            self.assertAlmostEqual(total.item(), 1.0, places=5)
            # p_pos per row is exp(-l_i): its log must reproduce the row losses.
            nll = _row_nll(self.f, self.fa, self.labels, mask)
            self.assertAlmostEqual(s['p_pos'].item(), torch.exp(-nll).mean().item(), places=5)

    def test_mask_zeroes_same_class_keeps_positive(self):
        s0 = aug_softmax_split(self.f, self.fa, TAU, self.labels, False)
        s1 = aug_softmax_split(self.f, self.fa, TAU, self.labels, True)
        self.assertGreater(s0['p_same_neg'].item(), 0.0)
        self.assertEqual(s1['p_same_neg'].item(), 0.0)
        self.assertGreater(s1['p_pos'].item(), s0['p_pos'].item())
        # Counting is independent of masking: 3 rows of class 0 -> 2 images x 2 views.
        self.assertEqual(s0['n_same_neg'].item(), s1['n_same_neg'].item())
        self.assertGreater(s1['n_same_neg'].item(), 0.0)

    def test_all_same_class_masked_is_finite(self):
        b = 6
        f = F.normalize(torch.randn(b, 16), dim=1).requires_grad_(True)
        fa = F.normalize(torch.randn(b, 16), dim=1).requires_grad_(True)
        labels = torch.zeros(b, dtype=torch.long)
        loss = cross_loss(f, fa, TAU, class_labels=labels)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(f.grad).all() and torch.isfinite(fa.grad).all())
        s = aug_softmax_split(f, fa, TAU, labels, True)
        self.assertAlmostEqual(s['p_pos'].item(), 1.0, places=6)
        self.assertEqual(s['p_same_neg'].item(), 0.0)

    def test_gradient_reaches_both_views(self):
        f = self.f.clone().requires_grad_(True)
        fa = self.fa.clone().requires_grad_(True)
        cross_loss(f, fa, TAU).backward()
        self.assertGreater(f.grad.norm().item(), 0.0)
        self.assertGreater(fa.grad.norm().item(), 0.0)

    def test_split_has_no_graph(self):
        f = self.f.clone().requires_grad_(True)
        s = aug_softmax_split(f, self.fa, TAU, self.labels, False)
        self.assertFalse(any(v.requires_grad for v in s.values()))

    def test_loss_fn_total_is_sum_of_terms(self):
        """L_total = L_cross + CE + lambda_aug * (photo + sketch); aug off -> no aug term."""
        b, c = len(self.labels), 5
        p, pa = _feats(b, seed=1)
        s, sa = _feats(b, seed=2)
        lp, ls = torch.randn(b, c), torch.randn(b, c)
        for aug_on in (False, True):
            for mask in (False, True):
                args = SimpleNamespace(temperature=TAU, lambda_cross_modal=1.0, lambda_ce=1.0,
                                       lambda_aug=1.0, cross_modal_loss='bidirectional',
                                       aug_loss_fn='infonce', aug_mask_same_class=mask)
                feats = (p, lp, s, ls, p, self.labels, None, None,
                         pa if aug_on else None, sa if aug_on else None, None, None)
                total, parts = loss_fn_hicropl(args, feats, return_components=True)
                want_aug = 0.0
                if aug_on:
                    cl = self.labels if mask else None
                    want_aug = (cross_loss(p, pa, TAU, class_labels=cl)
                                + cross_loss(s, sa, TAU, class_labels=cl))
                want = (parts['loss_cross_modal']
                        + F.cross_entropy(lp, self.labels) + F.cross_entropy(ls, self.labels)
                        + want_aug)
                self.assertTrue(torch.allclose(total, want, atol=1e-6), (aug_on, mask))
                self.assertEqual(torch.is_tensor(parts['loss_aug']), aug_on)



def _supcon_loop(f, fa, labels):
    """--aug_pull_same_class by plain loops, straight from the spec formula."""
    b = f.shape[0]
    z = torch.cat([F.normalize(f, dim=1), F.normalize(fa, dim=1)], 0)
    cls = torch.cat([labels, labels])
    e = torch.exp(z @ z.t() / TAU)
    out = []
    for i in range(2 * b):
        den = sum(e[i, k] for k in range(2 * b) if k != i)
        ps = [p for p in range(2 * b) if p != i and cls[p] == cls[i]]
        out.append(-sum(torch.log(e[i, p] / den) for p in ps) / len(ps))
    return torch.stack(out).mean()


class TestAugPullSameClass(unittest.TestCase):
    def test_matches_loop(self):
        labels = torch.tensor([0, 1, 0, 2, 1, 3, 0, 4])
        f, fa = _feats(len(labels), seed=3)
        got = supcon_in_domain(f, fa, TAU, labels)
        self.assertTrue(torch.allclose(got, _supcon_loop(f, fa, labels), atol=1e-5))

    def test_one_image_per_class_equals_ntxent(self):
        labels = torch.arange(8)
        f, fa = _feats(8, seed=4)
        self.assertTrue(torch.allclose(supcon_in_domain(f, fa, TAU, labels),
                                       cross_loss(f, fa, TAU), atol=1e-6))

    def test_all_same_class_finite(self):
        f = F.normalize(torch.randn(6, 16), dim=1).requires_grad_(True)
        fa = F.normalize(torch.randn(6, 16), dim=1).requires_grad_(True)
        loss = supcon_in_domain(f, fa, TAU, torch.zeros(6, dtype=torch.long))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(f.grad).all() and torch.isfinite(fa.grad).all())
        self.assertGreater(fa.grad.norm().item(), 0.0)

    def test_loss_fn_routes_pull(self):
        labels = torch.tensor([0, 1, 0, 2, 1, 3, 0, 4])
        b, c = len(labels), 5
        p, pa = _feats(b, seed=5)
        s, sa = _feats(b, seed=6)
        lp, ls = torch.randn(b, c), torch.randn(b, c)
        args = SimpleNamespace(temperature=TAU, lambda_cross_modal=1.0, lambda_ce=1.0,
                               lambda_aug=1.0, cross_modal_loss='bidirectional',
                               aug_loss_fn='infonce', aug_mask_same_class=False,
                               aug_pull_same_class=True)
        feats = (p, lp, s, ls, p, labels, None, None, pa, sa, None, None)
        _, parts = loss_fn_hicropl(args, feats, return_components=True)
        want = supcon_in_domain(p, pa, TAU, labels) + supcon_in_domain(s, sa, TAU, labels)
        self.assertTrue(torch.allclose(parts['loss_aug'], want, atol=1e-6))



class TestAugAsData(unittest.TestCase):
    """AUGONLY (--aug_as_data): L = 0.5 * base(clean) + 0.5 * base(aug), no loss_aug."""

    def test_half_half_no_laug(self):
        labels = torch.tensor([0, 1, 0, 2, 1, 3, 0, 4])
        b, c = len(labels), 5
        p, pa = _feats(b, seed=7)
        s, sa = _feats(b, seed=8)
        lp, ls, lpa, lsa = (torch.randn(b, c) for _ in range(4))
        args = SimpleNamespace(temperature=TAU, lambda_cross_modal=1.0, lambda_ce=1.0,
                               lambda_aug=1.0, cross_modal_loss='bidirectional',
                               aug_loss_fn='infonce', aug_as_data=True)
        feats = (p, lp, s, ls, p, labels, None, None, pa, sa, None, None, None, None, lpa, lsa)
        total, parts = loss_fn_hicropl(args, feats, return_components=True)
        args_base = SimpleNamespace(**{**vars(args), 'aug_as_data': False})
        clean = loss_fn_hicropl(args_base, (p, lp, s, ls, p, labels, None, None,
                                            None, None, None, None))
        aug = loss_fn_hicropl(args_base, (pa, lpa, sa, lsa, pa, labels, None, None,
                                          None, None, None, None))
        self.assertTrue(torch.allclose(total, 0.5 * (clean + aug), atol=1e-6))
        self.assertFalse(torch.is_tensor(parts['loss_aug']))


if __name__ == '__main__':
    unittest.main()
