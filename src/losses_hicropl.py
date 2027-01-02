import torch
import torch.nn as nn
import torch.nn.functional as F


def aug_pair_loss(f_clean, f_aug, temperature, kind='infonce', class_labels=None,
                  pull_same_class=False):
    """The agreement term between a clean view and its augmented view.

    Both inputs arrive ALREADY L2-normalized from CustomCLIP.forward, so every
    variant below operates on unit vectors and the four are directly swappable.

    'infonce' (default) is the original cross_loss and the only variant with a
    NEGATIVE term: it pushes non-matching pairs in the batch apart as well as
    pulling matching ones together. 'mse'/'l1'/'cosine' are positive-pair only
    -- that asymmetry IS the ablation, not an oversight.

    Note the variants live on very different scales (see --aug_loss_fn help):
    on unit vectors MSE is ~1e-3 while InfoNCE is ~1e0, so the same
    --lambda_aug means a very different effective weight.
    """
    if kind == 'infonce':
        if pull_same_class:
            return supcon_in_domain(f_clean, f_aug, temperature, class_labels)
        return cross_loss(f_clean, f_aug, temperature, class_labels=class_labels)
    if kind == 'cosine_uniform':
        # Positive side identical to 'cosine'; the ONLY addition is a negative
        # side, the Wang & Isola uniformity term over the same 2B vectors InfoNCE
        # takes its negatives from. t and the weight are fixed (no sweep).
        positive = (1.0 - F.cosine_similarity(f_clean, f_aug, dim=-1)).mean()
        return positive + UNIFORM_WEIGHT * uniformity_loss(torch.cat([f_clean, f_aug], dim=0), UNIFORM_T)
    if kind == 'mse':
        return F.mse_loss(f_clean, f_aug)
    if kind == 'l1':
        return F.l1_loss(f_clean, f_aug)
    if kind == 'cosine':
        return (1.0 - F.cosine_similarity(f_clean, f_aug, dim=-1)).mean()
    raise ValueError(f"unknown aug_loss_fn: {kind!r}")


# --aug_loss_fn cosine_uniform: Wang & Isola (ICML 2020) defaults, fixed by
# decision -- no CLI flag, no sweep (sweeping on the evaluation gallery would be
# selecting on test).
UNIFORM_T = 2.0
UNIFORM_WEIGHT = 1.0
# --anchor_reg: same value the former lambda_cons was fixed to.
LAMBDA_ANCHOR = 1.0


def uniformity_loss(f, t=UNIFORM_T):
    """log E_{i<j} exp(-t ||f_i - f_j||^2) for L2-normalized rows of f.

    Squared distances come from 2 - 2<f_i, f_j> rather than torch.pdist: pdist
    takes a sqrt, whose gradient is infinite at distance 0 (identical rows, e.g.
    a duplicated image in the batch), which would turn the step into NaN.
    """
    sq = (2.0 - 2.0 * f @ f.t()).clamp_min(0.0)
    iu = torch.triu_indices(f.shape[0], f.shape[0], offset=1, device=f.device)
    return torch.logsumexp(-t * sq[iu[0], iu[1]], dim=0) - torch.log(
        torch.tensor(float(iu.shape[1]), device=f.device, dtype=f.dtype))


def supcon_in_domain(f_clean, f_aug, temperature, class_labels):
    """--aug_pull_same_class: in-domain InfoNCE whose positives are the paired
    view AND every other same-class row of [f_clean; f_aug].

    l_i = -1/|P(i)| * sum_{p in P(i)} log( e(i,p) / sum_{k != i} e(i,k) ),
    e(i,j) = exp(z_i . z_j / temperature), P(i) = {j != i : y_j = y_i}. The
    denominator is the same one cross_loss uses (every row but i), so with one
    image per class P(i) = {i+-B} and the value equals cross_loss. P(i) always
    holds the paired view, so |P(i)| >= 1.
    """
    b = f_clean.shape[0]
    z = torch.cat((F.normalize(f_clean, dim=1), F.normalize(f_aug, dim=1)), dim=0)
    n = 2 * b
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    cls = class_labels.to(z.device).reshape(-1)
    cls = torch.cat([cls, cls], dim=0)
    pos = (cls.unsqueeze(0) == cls.unsqueeze(1)) & ~eye
    logits = (z @ z.t() / temperature).masked_fill(eye, float('-inf'))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    # torch.where (not multiply) so the -inf on the diagonal never meets a 0.
    pos_sum = torch.where(pos, log_prob, torch.zeros_like(log_prob)).sum(dim=1)
    return (-pos_sum / pos.sum(dim=1)).mean()


@torch.no_grad()
def aug_softmax_split(f_clean, f_aug, temperature, class_labels, mask_same_class=False):
    """LOGGING ONLY: where the softmax of the aug NT-Xent puts its mass.

    Rebuilds exactly the row softmax cross_loss takes its cross-entropy over
    (2B rows of [f_clean; f_aug], self excluded, same-class non-positives set to
    -inf iff mask_same_class) and splits each row into:
      p_pos      -- the paired view (i+-B); mean over rows, exp(-loss) per row
      p_same_neg -- every other row of the same class (0 when masked)
      p_diff_neg -- every row of another class
    n_same_neg is how many same-class negatives a row HAS in the batch,
    counted whether or not they are masked. Runs under no_grad on its own
    matmul, so the loss and its graph are untouched.
    """
    b = f_clean.shape[0]
    z = torch.cat((F.normalize(f_clean.detach(), dim=1),
                   F.normalize(f_aug.detach(), dim=1)), dim=0)
    n = 2 * b
    idx = torch.arange(n, device=z.device)
    pos = (idx + b) % n
    cls = class_labels.to(z.device).reshape(-1)
    cls = torch.cat([cls, cls], dim=0)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    is_pos = torch.zeros(n, n, dtype=torch.bool, device=z.device)
    is_pos[idx, pos] = True
    same = cls.unsqueeze(0) == cls.unsqueeze(1)
    same_neg = same & ~eye & ~is_pos
    diff_neg = ~same
    logits = (z @ z.t()).masked_fill(eye, float('-inf'))
    if mask_same_class:
        logits = logits.masked_fill(same_neg, float('-inf'))
    p = torch.softmax(logits / temperature, dim=1)
    return {
        'p_pos': p[idx, pos].mean(),
        'p_same_neg': (p * same_neg).sum(dim=1).mean(),
        'p_diff_neg': (p * diff_neg).sum(dim=1).mean(),
        'n_same_neg': same_neg.sum(dim=1).float().mean(),
    }


def cross_loss(feature_1, feature_2, temperature, class_labels=None):
    """NT-Xent over the 2B rows of [feature_1; feature_2]; row i's positive is i+-B.

    class_labels (optional, [B], the class of pair i): when given, every OTHER
    row of the same class is removed from the softmax denominator (logit set to
    -inf), so same-class instances are no longer pushed apart. The positive is
    never masked, so each row keeps at least one finite logit. With no
    same-class pair in the batch the result equals the unmasked loss exactly.
    """
    device = feature_1.device
    labels = torch.cat([torch.arange(len(feature_1)) for _ in range(2)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    labels = labels.to(device)

    feature_1 = F.normalize(feature_1, dim=1)
    feature_2 = F.normalize(feature_2, dim=1)
    features = torch.cat((feature_1, feature_2), dim=0)  # (2*B, Feat_dim)

    similarity_matrix = torch.matmul(features, features.T)  # (2*B, 2*B)
    if class_labels is not None:
        cls = class_labels.to(device).reshape(-1)
        cls = torch.cat([cls, cls], dim=0)
        same_class_not_positive = (cls.unsqueeze(0) == cls.unsqueeze(1)) & ~labels.bool()
        # `labels` is True on the diagonal and on the paired positive, so neither
        # is masked here; the diagonal is dropped below by `mask` as before.
        similarity_matrix = similarity_matrix.masked_fill(same_class_not_positive, float('-inf'))

    # discard the main diagonal from both: labels and similarities matrix
    mask = torch.eye(labels.shape[0], dtype=torch.bool).to(device)
    labels = labels[~mask].view(labels.shape[0], -1)
    similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)  # (2*B, 2*B - 1)

    # select and combine multiple positives
    positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)  # (2*B, 1)

    negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)  # (2*B, 2*(B - 1))

    logits = torch.cat([positives, negatives], dim=1)
    labels_target = torch.zeros(logits.shape[0], dtype=torch.long).to(device)

    logits = logits / temperature

    return F.cross_entropy(logits, labels_target)

def cross_loss_bidirectional(sketch, photo, temperature, class_labels=None):
    """NT-Xent as in SeCo-SBIR (arXiv 2608.03120, Eq. 13-15).

    Mean of the sketch->photo and photo->sketch cross-entropies over the B x B similarity
    matrix. Unlike cross_loss, negatives come from the OTHER domain only: no
    sketch-sketch or photo-photo pair is pushed apart. class_labels: as in cross_loss,
    drops same-class non-matching pairs (not part of the paper).
    """
    sim = F.normalize(sketch, dim=1) @ F.normalize(photo, dim=1).t() / temperature
    target = torch.arange(len(sim), device=sim.device)
    if class_labels is not None:
        cls = class_labels.to(sim.device).reshape(-1)
        same = (cls.unsqueeze(0) == cls.unsqueeze(1)) & ~torch.eye(len(sim), dtype=torch.bool, device=sim.device)
        sim = sim.masked_fill(same, float('-inf'))
    return (F.cross_entropy(sim, target) + F.cross_entropy(sim.t(), target)) / 2


def loss_fn_hicropl(args, features, return_components=False):
    """
    Combined Loss Function for HiCroPL-SBIR.

    Loss Components:
    L1: InfoNCE Loss (sketch - positive_photo) - Cross-modal alignment
    L4: Cross-Entropy Loss (text - photo) + (text - sketch) - Classification

    return_components is REPORTING ONLY: it changes the return type, never the
    arithmetic. The three terms handed back are the exact tensors that were
    summed (post-lambda), so logging them cannot drift from the loss that is
    actually backpropagated. Needed to read the aug term's share over training:
    under --aug_shared_encoder both views come from one encoder, which makes the
    InfoNCE term intrinsically easier, and a term that saturates near 0 is a
    different explanation of a result than a missing second encoder.
    """
    (
        photo_feat, logits_photo,
        sketch_feat, logits_sketch,
        neg_feat, label,
        text_feat_photo, text_feat_sketch,
        photo_aug_feat, sketch_aug_feat,
        text_desc_feat_photo, text_desc_feat_sketch,
    ) = features[:12]
    # --anchor_reg appends the frozen-CLIP features of the clean views; every
    # other run returns exactly the 12 entries above.
    anchor_photo_feat, anchor_sketch_feat = features[12:14] if len(features) >= 14 else (None, None)

    device = logits_photo.device
    label = label.to(device)

    # Get hyperparameters
    temperature = getattr(args, 'temperature', 0.07)
    lambda_cross_modal = getattr(args, 'lambda_cross_modal', 1.0)
    lambda_ce = getattr(args, 'lambda_ce', 1.0)
    lambda_aug = getattr(args, 'lambda_aug', 1.0)
    triplet_margin = getattr(args, 'triplet_margin', 0.3)
    use_triplet_l1 = getattr(args, 'eval_mode', 'category') == 'fine_grained' or getattr(args, 'use_triplet_l1', False)

    # --- L1: cross-modal alignment ---
    # Category mode keeps the original InfoNCE objective.
    # Fine-grained mode can replace it with triplet loss using the paired negative photo.
    if use_triplet_l1:
        dist_pos = 1.0 - F.cosine_similarity(sketch_feat, photo_feat)
        dist_neg = 1.0 - F.cosine_similarity(sketch_feat, neg_feat)
        loss_cross_modal = lambda_cross_modal * F.relu(dist_pos - dist_neg + triplet_margin).mean()
    else:
        align_labels = label if getattr(args, 'align_mask_same_class', False) else None
        align_fn = {'joint': cross_loss, 'bidirectional': cross_loss_bidirectional}[
            getattr(args, 'cross_modal_loss', 'joint')]
        loss_cross_modal = lambda_cross_modal * align_fn(sketch_feat, photo_feat, temperature,
                                                         class_labels=align_labels)

    # --- L4: Cross-Entropy Loss (text - photo) + (text - sketch) ---
    loss_ce_photo = F.cross_entropy(logits_photo, label)
    loss_ce_sketch = F.cross_entropy(logits_sketch, label)
    loss_ce = lambda_ce * (loss_ce_photo + loss_ce_sketch)

    # --- AUGONLY (--aug_as_data): the augmented views are extra DATA for the same
    # base loss, no loss_aug. L = 0.5 * base(clean) + 0.5 * base(augmented), each
    # base = L_cross + CE with the usual lambdas. The aug logits come from the
    # model as features[14:16] (same text prototypes and logit scale).
    aug_as_data = getattr(args, 'aug_as_data', False)
    if aug_as_data:
        assert not use_triplet_l1, "--aug_as_data is defined for the category loss only"
        assert photo_aug_feat is not None and sketch_aug_feat is not None and len(features) >= 16, \
            "--aug_as_data: the model must return both augmented views and their logits"
        logits_photo_aug, logits_sketch_aug = features[14:16]
        loss_cross_modal_aug = lambda_cross_modal * align_fn(
            sketch_aug_feat, photo_aug_feat, temperature, class_labels=align_labels)
        loss_ce_aug = lambda_ce * (F.cross_entropy(logits_photo_aug, label)
                                   + F.cross_entropy(logits_sketch_aug, label))
        loss_cross_modal = 0.5 * (loss_cross_modal + loss_cross_modal_aug)
        loss_ce = 0.5 * (loss_ce + loss_ce_aug)

    # --- L5: augmentation branch, InfoNCE(view goc, view augmented) ---
    # photo_feat / sketch_feat come from the trainable prompted branch.
    # *_aug_feat come from clip_aug by default -- or, under --aug_shared_encoder
    # (Run A), from the SAME main encoder with the same prompts, in which case
    # this term becomes a plain siamese consistency loss on two views. Either
    # way the structure below is identical; only where the features came from
    # differs. clip_aug is frozen by freeze_all_but_bn --
    # its LayerNorm IS trainable and CustomCLIP.forward deliberately does not
    # wrap that encoder in no_grad, so gradient flows into BOTH arguments here.
    # cross_loss is symmetric (it concatenates the two views), so the aug
    # backbone's LayerNorm is trained by these terms rather than acting as a
    # fixed target.
    #
    # --lambda_aug scales BOTH terms together. It only scales: at 0.0 the branch
    # is still built and still runs two ViT forwards per step, and its params
    # stay in the optimizer with zero gradient. --disable_aug_branch is the
    # clean removal (features arrive as None, nothing is constructed).
    #
    # --aug_side photo/sketch drops one side: CustomCLIP.forward hands back None
    # for the view it did not encode, so exactly that term disappears. With
    # 'both' (default) the sum below is identical to the original expression.
    #
    # --aug_loss_fn swaps the agreement term itself (infonce/mse/l1/cosine)
    # without touching anything else -- same views, same lambda, same sides.
    aug_loss_fn = getattr(args, 'aug_loss_fn', 'infonce')
    loss_aug = 0.0
    aug_terms = []
    # A clean view and its augmented view share the class of the pair.
    aug_pull = getattr(args, 'aug_pull_same_class', False)
    aug_labels = label if (getattr(args, 'aug_mask_same_class', False) or aug_pull) else None
    if photo_aug_feat is not None and not aug_as_data:
        aug_terms.append(aug_pair_loss(photo_feat, photo_aug_feat, temperature, aug_loss_fn,
                                       class_labels=aug_labels, pull_same_class=aug_pull))
    if sketch_aug_feat is not None and not aug_as_data:
        aug_terms.append(aug_pair_loss(sketch_feat, sketch_aug_feat, temperature, aug_loss_fn,
                                       class_labels=aug_labels, pull_same_class=aug_pull))
    if aug_terms and not aug_as_data:
        loss_aug = lambda_aug * sum(aug_terms)

    # --- L6: L_ce sequence <-> auxiliary description sequence, InfoNCE ---
    # Same construction as loss_aug on the image side: two views of the same
    # class through one encoder, pulled together. The template view carries the
    # learnable context; the description view carries VLM-written content and
    # rides the same context. Scaled by --lambda_text; the term exists only for
    # --text_variant desc_sep / desc_shared.
    lambda_text = getattr(args, 'lambda_text', 1.0)
    loss_text = 0.0
    if text_desc_feat_photo is not None:
        loss_text = lambda_text * (cross_loss(text_feat_photo, text_desc_feat_photo, temperature)
                                   + cross_loss(text_feat_sketch, text_desc_feat_sketch, temperature))

    # Absent terms stay python floats and are never added: 'template' and
    # 'desc_only' must not carry a zero tensor with a grad_fn into total.
    loss_anchor = 0.0
    if anchor_photo_feat is not None:
        # Ported from the consistency loss of commit aa462fc (image-only).
        loss_anchor = LAMBDA_ANCHOR * (
            (1.0 - F.cosine_similarity(photo_feat, anchor_photo_feat, dim=-1)).mean()
            + (1.0 - F.cosine_similarity(sketch_feat, anchor_sketch_feat, dim=-1)).mean())

    total = loss_cross_modal + loss_ce
    if torch.is_tensor(loss_aug):
        total = total + loss_aug
    if torch.is_tensor(loss_anchor):
        total = total + loss_anchor
    if torch.is_tensor(loss_text):
        total = total + loss_text
    if return_components:
        return total, {
            'loss_cross_modal': loss_cross_modal,
            'loss_ce': loss_ce,
            'loss_aug': loss_aug,
            'loss_text': loss_text,
            **({'loss_anchor': loss_anchor} if torch.is_tensor(loss_anchor) else {}),
        }
    return total
