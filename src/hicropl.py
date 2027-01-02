"""
HiCroPL - Hierarchical Cross-modal Prompt Learning components.
Adapted from https://github.com/zzeoZheng/HiCroPL for ZS-SBIR task.

Components:
    - AttentionPooling: Layer-specific Knowledge Proxy (LKP)
    - CrossPromptAttention: Multi-scale Knowledge Mapper
    - TextEncoder: CLIP text encoder with deep prompt injection
    - VisualEncoder: CLIP ViT encoder with deep prompt injection
    - CrossModalPromptLearner: Bidirectional knowledge flow (text <-> visual)
"""

import copy
import torch
import torch.nn as nn
from torch.nn import functional as F
from collections import OrderedDict

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


class QuickGELU(nn.Module):
    """Fast GELU approximation (same as in CLIP)."""
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


def _get_clones(module, N):
    """Create N deep copies of a module."""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


def _kmeans(x, k, n_iters=25):
    """Minimal Lloyd's-algorithm k-means (pure torch, no new dependency).

    Used for data-driven prompt initialization (SPT / VIPAMIN-style): cluster
    real patch embeddings instead of drawing the prompt from pure Gaussian
    noise. x: [N, D]. Returns centroids [k, D].
    """
    n = x.shape[0]
    k = min(k, n)
    idx = torch.randperm(n, device=x.device)[:k]
    centroids = x[idx].clone()
    for _ in range(n_iters):
        dists = torch.cdist(x, centroids)  # [N, k]
        assign = dists.argmin(dim=1)  # [N]
        new_centroids = centroids.clone()
        for c in range(k):
            mask = assign == c
            if mask.any():
                new_centroids[c] = x[mask].mean(dim=0)
        centroids = new_centroids
    return centroids


def _make_proxy_tokens(proxy_init, n_proxy, dim, dtype, source_layers):
    """Build one nn.Parameter [n_proxy, dim] per entry in source_layers -- the
    LKP query tokens (photo_proxy_token / sketch_proxy_token).

    'randn' replicates the original code path exactly: ONE torch.randn(1, dim)
    draw, cloned across layers (not one independent draw per layer) -- so
    --proxy_init randn --n_proxy 1 (the default) is bit-for-bit identical to
    the pre-ablation code under the same seed. 'small' and 'mean' draw/derive
    independently per layer, matching how every other std=0.02 tensor in this
    file is initialized (see cross_prompts_photo[1:]/cross_prompts_sketch[1:]).
    """
    num_layers = len(source_layers)
    if proxy_init == 'randn':
        base = torch.randn(n_proxy, dim, dtype=dtype)
        return nn.ParameterList([nn.Parameter(base.clone()) for _ in range(num_layers)])
    tokens = []
    for src in source_layers:
        if proxy_init == 'small':
            t = torch.empty(n_proxy, dim, dtype=dtype)
            nn.init.normal_(t, std=0.02)
        elif proxy_init == 'mean':
            mean_vec = src.mean(dim=0, keepdim=True).detach()  # [1, dim], this layer's own cross_prompts
            t = mean_vec.expand(n_proxy, dim).clone()  # independent storage, all n_proxy rows equal at init
        else:
            raise ValueError(f"Unknown --proxy_init: {proxy_init!r}")
        tokens.append(nn.Parameter(t))
    return nn.ParameterList(tokens)

class TextEncoder(nn.Module):
    # GIỮ NGUYÊN 100% TỪ BẢN GỐC HICROPL
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, cross_prompts_text_deeper):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        combined = [x, cross_prompts_text_deeper] # <-- cái này là cải tiến của HiCroPL
        outputs = self.transformer(combined) # <-- cái transformer coi như hộp đen của pretrained model
        x = outputs[0]
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x


class AttentionPooling(nn.Module):
    # GIỮ NGUYÊN 100% TỪ BẢN GỐC HICROPL
    def __init__(self, hidden_size, num_attention_heads):
        super(AttentionPooling, self).__init__()
        self.attn = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_attention_heads)
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.ln_2 = nn.LayerNorm(hidden_size)

    def forward(self, token_query, sequence_key, sequence_value):
        token_query = token_query + self.attn(self.ln_1(token_query), self.ln_1(sequence_key), self.ln_1(sequence_value), need_weights=False)[0]
        token_query = self.ln_2(token_query)
        return token_query


class LowRankQueryProj(nn.Module):
    """q = B(Q x) + b with Q a FROZEN random matrix with orthonormal rows (r x d_in),
    only B (d_out x r) and its bias train -- "freeze A, train B" of Zhu et al.,
    Asymmetry in Low-Rank Adapters of Foundation Models (ICML 2024, Lemma 4.1 /
    Lemma 4.5). Drop-in for nn.Linear(d_in, d_out) under --lkp_query_rank r.
    nn.Linear's default init for B gives the same output variance as a full
    nn.Linear(d_in, d_out) on isotropic input (both ~ Var(x)/3 per coordinate).
    """

    def __init__(self, d_in, d_out, rank):
        super().__init__()
        q, _ = torch.linalg.qr(torch.randn(d_in, rank))  # [d_in, r], orthonormal columns
        self.register_buffer('Q', q.t().contiguous())     # [r, d_in], orthonormal rows
        self.B = nn.Linear(rank, d_out)

    def forward(self, x):
        return self.B(x @ self.Q.t().to(x.dtype))


class CrossPromptAttention(nn.Module):
    # GIỮ NGUYÊN 100% TỪ BẢN GỐC HICROPL
    def __init__(self, hidden_size, encoder_hidden_size, num_attention_heads):
        super(CrossPromptAttention, self).__init__()
        self.attn = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_attention_heads)
        self.linear_q = nn.Linear(hidden_size, hidden_size) 
        self.linear_k = nn.Linear(encoder_hidden_size, hidden_size) 
        self.linear_v = nn.Linear(encoder_hidden_size, hidden_size) 
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(hidden_size, hidden_size * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(hidden_size * 4, hidden_size))
        ]))
        self.ln_2 = nn.LayerNorm(hidden_size)

    def forward(self, q, k, v):
        q_proj = self.linear_q(q)
        k_proj = self.linear_k(k)
        v_proj = self.linear_v(v)
        q_proj = q_proj + self.attn(self.ln_1(q_proj), self.ln_1(k_proj), self.ln_1(v_proj), need_weights=False)[0]
        q_proj = q_proj + self.ffn(self.ln_2(q_proj))
        return q_proj

    def forward_delta(self, q, k, v):
        """forward() WITHOUT the query residual -- returns the UPDATE only.

        Used by --exchange_sketch_driven, where the caller applies its own gated
        residual `Z + tanh(gamma) * delta`. Keeping `linear_q(q) +` here would
        put a copy of the query inside delta and count it twice.

        forward() above is left byte-identical, so every existing run is
        unaffected by the presence of this method.
        """
        q_proj = self.linear_q(q)
        k_proj = self.linear_k(k)
        v_proj = self.linear_v(v)
        a = self.attn(self.ln_1(q_proj), self.ln_1(k_proj), self.ln_1(v_proj), need_weights=False)[0]
        return a + self.ffn(self.ln_2(a))


class TokenSelfRefine(nn.Module):
    """LKP pre-processing stage for --lkp_perceiver_refine (Perceiver-style).

    One standard pre-LN self-attention + FFN block applied to the RAW source
    tokens (e.g. cross_prompts_photo[i], shape [n_ctx, dim]) BEFORE they are
    fed as key/value into the existing AttentionPooling query. Lets the n_ctx
    tokens exchange information with each other (suppress redundancy, surface
    what is distinctive) prior to being compressed by the fixed/derived query,
    instead of the query having to distill directly from raw, un-mixed tokens.
    Does not touch the pooling step itself (AttentionPooling is reused as-is).
    """
    def __init__(self, hidden_size, num_attention_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_attention_heads)
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(hidden_size, hidden_size * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(hidden_size * 4, hidden_size))
        ]))
        self.ln_2 = nn.LayerNorm(hidden_size)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x), self.ln_1(x), self.ln_1(x), need_weights=False)[0]
        x = x + self.ffn(self.ln_2(x))
        return x


class QFormerPooling(nn.Module):
    """LKP replacement for --lkp_qformer (BLIP-2 Q-Former-style pooling).

    Same call signature as AttentionPooling (token_query, sequence_key,
    sequence_value) so it is a drop-in replacement at the construction site --
    forward() elsewhere in this file does not need to know which variant it
    holds. Two cross-attention rounds into the source tokens, with one
    self-attention round over the queries themselves in between so multiple
    proxy tokens (--n_proxy > 1) can specialize/de-duplicate against each
    other instead of independently reading the same source. With --n_proxy 1
    the middle self-attention step is a no-op on a single token (still valid,
    just does not do anything useful) -- --n_proxy > 1 is where this variant
    is expected to matter.
    """
    def __init__(self, hidden_size, num_attention_heads):
        super().__init__()
        self.cross1 = AttentionPooling(hidden_size, num_attention_heads)
        self.self_attn = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_attention_heads)
        self.ln_self = nn.LayerNorm(hidden_size)
        self.cross2 = AttentionPooling(hidden_size, num_attention_heads)

    def forward(self, token_query, sequence_key, sequence_value):
        q = self.cross1(token_query, sequence_key, sequence_value)
        q = q + self.self_attn(self.ln_self(q), self.ln_self(q), self.ln_self(q), need_weights=False)[0]
        q = self.cross2(q, sequence_key, sequence_value)
        return q


class SlotAttentionPooling(nn.Module):
    """LKP replacement for --lkp_slot_attention (Locatello et al. 2020).

    Same call signature as AttentionPooling. Key difference from ordinary
    (cross-)attention: the attention weights are normalized ACROSS THE SLOTS
    (softmax over the n_proxy/query dimension for each source token, dim=0
    below) instead of across the source tokens -- slots COMPETE for each
    source token instead of each slot independently averaging over all of
    them. Combined with a GRU update over `--lkp_slot_iters` iterations
    (default 3, matching the original paper), this is meant to encourage
    multiple proxy tokens (--n_proxy > 1) to specialize on disjoint parts of
    the source instead of collapsing to near-duplicate summaries. With
    --n_proxy 1 there is only one slot so the competitive softmax has nothing
    to compete against (reduces to a plain normalized average) -- --n_proxy > 1
    is where this variant is expected to matter, same caveat as QFormerPooling.
    token_query is used only as the slots' initial value (replacing the
    original paper's random slot init with our existing learned/derived query
    tokens, so --proxy_init and --exchange_query_from_target still apply).
    """
    def __init__(self, hidden_size, num_iters=3):
        super().__init__()
        self.num_iters = num_iters
        self.norm_input = nn.LayerNorm(hidden_size)
        self.norm_slots = nn.LayerNorm(hidden_size)
        self.norm_mlp = nn.LayerNorm(hidden_size)
        self.to_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.to_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.to_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gru = nn.GRUCell(hidden_size, hidden_size)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(hidden_size, hidden_size * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(hidden_size * 4, hidden_size))
        ]))
        self.scale = hidden_size ** -0.5

    def forward(self, token_query, sequence_key, sequence_value):
        # sequence_key/sequence_value are the same tensor everywhere this is
        # called in this file (both always receive src_i) -- only
        # sequence_key is used, matching the original Slot Attention's single
        # "inputs" tensor.
        slots = token_query
        inputs = self.norm_input(sequence_key)
        k = self.to_k(inputs)
        v = self.to_v(inputs)
        for _ in range(self.num_iters):
            slots_prev = slots
            q = self.to_q(self.norm_slots(slots))
            attn_logits = torch.matmul(q, k.transpose(-1, -2)) * self.scale   # [n_proxy, n_ctx]
            attn = attn_logits.softmax(dim=0)                                 # compete across slots
            attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)             # normalize per slot
            updates = torch.matmul(attn, v)                                   # [n_proxy, dim]
            slots = self.gru(updates, slots_prev)
            slots = slots + self.mlp(self.norm_mlp(slots))
        return slots


class CrossModalPromptLearner(nn.Module):
    """Bidirectional text<->visual prompt exchange for ONE branch (photo OR
    sketch) -- faithful port of the original HiCroPL T<->I mapping
    (github.com/zzeoZheng/HiCroPL/blob/main/trainers/hicropl.py), instantiated
    once per branch by CustomCLIP when `use_text_visual_exchange=True`
    (separate weights, no coupling between the two instances -- the
    photo<->sketch case is a different, mutually-exclusive architecture, see
    VisualVisualPromptLearner).

    Update rule matches VisualVisualPromptLearner's fix for the same bug:
    plain REPLACEMENT on a local Python list (`current_x[i] = updated[i]`),
    never `.data.copy_()` on the stored nn.Parameter (that breaks autograd).
    No gate/additive-residual -- kept consistent with
    VisualVisualPromptLearner's actual current behavior on this branch (no
    gate there either), so the two architectures differ ONLY in exchange
    topology (photo<->sketch vs text<->visual-per-branch), not in update rule.
    """

    def __init__(self, cfg, classnames, clip_model, sample_images=None):
        super().__init__()

        n_cls = len(classnames)
        self.prompt_depth = getattr(cfg, 'prompt_depth', 9)
        cross_layer = getattr(cfg, 'cross_layer', -1)
        self.cross_layer = self.prompt_depth // 2 if cross_layer < 0 else cross_layer
        n_ctx = getattr(cfg, 'n_ctx', 4)
        ctx_init = getattr(cfg, 'ctx_init', "a photo of a")
        prec = getattr(cfg, 'prec', "fp32")

        assert self.prompt_depth >= 1, "Language prompt depth should be >=1"
        assert 0 <= self.cross_layer <= self.prompt_depth, "cross_layer must be in [0, prompt_depth]"

        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        v_dim = 768

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.dtype = dtype
        self.token_embedding = clip_model.token_embedding

        ######## cross-modal text token initialization ########
        if ctx_init and (n_ctx) <= 4:
            ctx_init_clean = ctx_init.replace("_", " ")
            from src.clip import clip as _clip
            prompt = _clip.tokenize(ctx_init_clean)
            text_device = clip_model.token_embedding.weight.device
            prompt = prompt.to(text_device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init_clean
        else:
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        self.ctx = nn.Parameter(ctx_vectors)
        cross_prompts_text = nn.ParameterList([self.ctx] + [nn.Parameter(torch.empty(n_ctx, 512, dtype=dtype)) for _ in range(self.prompt_depth - 1)])
        for single_para in cross_prompts_text[1:]:
            nn.init.normal_(single_para, std=0.02)
        self.cross_prompts_text = cross_prompts_text

        ######## cross-modal visual token initialization ########
        # Layer-0 ONLY data-driven init (SPT/VIPAMIN-style, same technique as
        # VisualVisualPromptLearner): k-means over this branch's own real
        # patch embeddings (conv1 output, frozen) when sample images are
        # given; deeper layers always stay plain Gaussian. Falls back to
        # plain Gaussian for layer 0 too when no sample images are provided.
        self.has_visual_anchor = sample_images is not None
        if self.has_visual_anchor:
            with torch.no_grad():
                sample_images = sample_images.to(
                    device=clip_model.visual.conv1.weight.device, dtype=dtype
                )
                patches = clip_model.visual.conv1(sample_images)  # [B, v_dim, grid, grid]
                patches = patches.reshape(patches.shape[0], patches.shape[1], -1)  # [B, v_dim, grid*grid]
                patches = patches.permute(0, 2, 1).reshape(-1, patches.shape[1])   # [B*grid*grid, v_dim]
                visual_centroids = _kmeans(patches.float(), n_ctx).to(dtype)
            visual_layer0 = visual_centroids.clone()
        else:
            visual_layer0 = torch.empty(n_ctx, v_dim, dtype=dtype)
            nn.init.normal_(visual_layer0, std=0.02)

        cross_prompts_visual = nn.ParameterList(
            [nn.Parameter(visual_layer0)] +
            [nn.Parameter(torch.empty(n_ctx, v_dim, dtype=dtype)) for _ in range(self.prompt_depth - 1)]
        )
        for single_para in cross_prompts_visual[1:]:
            nn.init.normal_(single_para, std=0.02)
        self.cross_prompts_visual = cross_prompts_visual

        ######## knowledge mapper network and LKP ########
        self.text2visual_net = CrossPromptAttention(hidden_size=v_dim, encoder_hidden_size=ctx_dim, num_attention_heads=8)
        self.visual2text_net = CrossPromptAttention(hidden_size=ctx_dim, encoder_hidden_size=v_dim, num_attention_heads=8)
        if prec == "fp16":
            self.text2visual_net, self.visual2text_net = self.text2visual_net.half(), self.visual2text_net.half()

        attn_pooling_text = AttentionPooling(hidden_size=ctx_dim, num_attention_heads=8)
        self.attn_pooling_text_nets = _get_clones(attn_pooling_text, self.cross_layer)
        attn_pooling_visual = AttentionPooling(hidden_size=v_dim, num_attention_heads=8)
        self.attn_pooling_visual_nets = _get_clones(attn_pooling_visual, self.prompt_depth - self.cross_layer)

        text_proxy_token = torch.randn(1, ctx_dim, dtype=dtype)
        self.text_proxy_tokens = nn.ParameterList([nn.Parameter(text_proxy_token) for _ in range(self.cross_layer)])
        visual_proxy_token = torch.randn(1, v_dim, dtype=dtype)
        self.visual_proxy_tokens = nn.ParameterList([nn.Parameter(visual_proxy_token) for _ in range(self.cross_layer, self.prompt_depth)])

        if prec == "fp16":
            self.attn_pooling_text_nets, self.attn_pooling_visual_nets = self.attn_pooling_text_nets.half(), self.attn_pooling_visual_nets.half()

        ######## Initialize prompts for all classes ########
        classnames = [name.replace("_", " ") for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        
        from src.clip import clip as _clip
        tokenized_prompts = torch.cat([_clip.tokenize(p) for p in prompts]).to(clip_model.token_embedding.weight.device)
        
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)
        
        # Register as buffers so they move with the model
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])
        self.register_buffer("tokenized_prompts", tokenized_prompts)

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]
        return torch.cat([prefix, ctx, suffix], dim=1)

    def forward(self):
        # Local mutable copies -- entries get REPLACED here, never the stored
        # nn.Parameter itself, so gradients flow correctly into the mapper/LKP
        # networks (fix for the original `.data.copy_()` bug; matches
        # VisualVisualPromptLearner's plain-replacement style -- no gate).
        current_text_prompts = list(self.cross_prompts_text)
        current_visual_prompts = list(self.cross_prompts_visual)

        ctx = current_text_prompts[0]
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        # Construct text input prompts
        text_input = self.construct_prompts(ctx, self.token_prefix, self.token_suffix)

        ######## T->I mapping (shallow layers [0, cross_layer)) ########
        if self.cross_layer > 0:
            proxy_text_tokens = []
            for i in range(self.cross_layer):
                text_proxy_token = self.attn_pooling_text_nets[i](
                    token_query=self.text_proxy_tokens[i],
                    sequence_key=current_text_prompts[i],
                    sequence_value=current_text_prompts[i]
                )
                proxy_text_tokens.append(text_proxy_token)
            proxy_text_prompts = torch.cat(proxy_text_tokens, dim=0)

            visual_prompts_range = torch.cat(
                [current_visual_prompts[i].unsqueeze(0) for i in range(self.cross_layer)], dim=0
            )
            visual_prompts_flat = visual_prompts_range.view(-1, visual_prompts_range.shape[-1])
            proxy_text_flat = proxy_text_prompts.view(-1, proxy_text_prompts.shape[-1])

            updated_visual_prompts = self.text2visual_net(visual_prompts_flat, proxy_text_flat, proxy_text_flat)
            updated_visual_prompts = updated_visual_prompts.view(
                self.cross_layer, -1, updated_visual_prompts.shape[-1]
            )
            for i in range(self.cross_layer):
                current_visual_prompts[i] = updated_visual_prompts[i]
        ######## T->I end ########

        ######## I->T mapping (deep layers [cross_layer, prompt_depth)) ########
        n_deep = self.prompt_depth - self.cross_layer
        if n_deep > 0:
            proxy_visual_tokens = []
            for i in range(self.cross_layer, self.prompt_depth):
                visual_proxy_token = self.attn_pooling_visual_nets[i - self.cross_layer](
                    token_query=self.visual_proxy_tokens[i - self.cross_layer],
                    sequence_key=current_visual_prompts[i],
                    sequence_value=current_visual_prompts[i]
                )
                proxy_visual_tokens.append(visual_proxy_token)
            proxy_visual_prompts = torch.cat(proxy_visual_tokens, dim=0)

            text_prompts_range = torch.cat(
                [current_text_prompts[i].unsqueeze(0) for i in range(self.cross_layer, self.prompt_depth)], dim=0
            )
            text_prompts_flat = text_prompts_range.view(-1, text_prompts_range.shape[-1])
            proxy_visual_flat = proxy_visual_prompts.view(-1, proxy_visual_prompts.shape[-1])

            updated_text_prompts = self.visual2text_net(text_prompts_flat, proxy_visual_flat, proxy_visual_flat)
            updated_text_prompts = updated_text_prompts.view(n_deep, -1, updated_text_prompts.shape[-1])
            for i in range(self.cross_layer, self.prompt_depth):
                current_text_prompts[i] = updated_text_prompts[i - self.cross_layer]
        ######## I->T end ########

        cross_prompts_text_deeper = [current_text_prompts[i] for i in range(1, len(current_text_prompts))]
        cross_prompts_visual_deeper = [current_visual_prompts[i] for i in range(1, len(current_visual_prompts))]

        return text_input, current_visual_prompts[0], cross_prompts_text_deeper, cross_prompts_visual_deeper


class VisualVisualPromptLearner(nn.Module):
    """Bidirectional cross-domain prompt exchange between photo and sketch.

    Faithful port of the original HiCroPL CrossModalPromptLearner's T<->I
    mapping mechanics (github.com/zzeoZheng/HiCroPL/blob/main/trainers/hicropl.py),
    adapted from text<->visual to photo<->sketch:
      - Photo plays the "text" role (source, shallow layers [0, cross_layer)):
        LKP compresses each shallow-layer photo prompt into one proxy token;
        all proxies in the range are concatenated and fed through ONE joint
        CrossPromptAttention (Mapper) call that produces the new sketch
        prompts for that same range.
      - Sketch plays the "visual" role (source, deep layers
        [cross_layer, prompt_depth)): symmetric direction, updates photo.

    Update rule matches the ORIGINAL HiCroPL exactly: plain REPLACEMENT, no
    gate, no additive residual -- `current_x_prompts[i] = updated[i]` on a
    local Python list, never `.data.copy_()` on the stored nn.Parameter (that
    breaks autograd; see CrossModalPromptLearner above, which has that bug
    from a faulty port and is otherwise unused/dead code).

    Note: this joint-per-range Mapper call (not a per-layer causal proxy
    accumulation) is what the actual original repo does, which differs from
    the "Option 1 refactored" design note's pseudocode -- going with the real
    original mechanics here per explicit request.

    Ablation: `disable_exchange=True` (cfg.disable_exchange) skips both
    mapping blocks in forward() while leaving everything else in this class
    (k-means layer-0 init, mapper/LKP construction) untouched --
    cross_prompts_photo/sketch then train as fully independent per-branch
    prompts, isolating the exchange itself as the only variable between a
    paired ON/OFF comparison.
    """

    def __init__(self, cfg, clip_model_photo, clip_model_sketch, sample_photo_images=None, sample_sketch_images=None):
        super().__init__()

        self.prompt_depth = getattr(cfg, 'prompt_depth', 9)
        n_ctx = getattr(cfg, 'n_ctx', 4)
        cross_layer = getattr(cfg, 'cross_layer', -1)
        self.cross_layer = self.prompt_depth // 2 if cross_layer < 0 else cross_layer
        # Clean on/off switch for the exchange itself, for ablation against
        # the exact same codebase (same k-means init, same prompt_depth,
        # same LR) -- everything below still gets constructed identically
        # either way; only forward()
        # skips the two mapping blocks when disabled, so
        # cross_prompts_photo/sketch just stay as their own independently
        # -trained values (matches ducta/baseline's no-exchange design).
        self.disable_exchange = getattr(cfg, 'disable_exchange', False)
        # Branch A: cut the gradient path from the sketch-side loss back into
        # ctx_photo/attn_pooling_photo through the Mapper, without changing
        # any numeric value (P~_photo.detach() as k/v). Isolates whether that
        # gradient feedback matters for the photo branch.
        self.exchange_detach_source = getattr(cfg, 'exchange_detach_source', False)
        # Branch B: replace P~_photo itself (the k/v fed to photo2sketch_net)
        # with an independent learned nn.Parameter unrelated to photo -- see
        # self.free_source below. Isolates whether photo-derived content is
        # what matters, or any learnable source into the Mapper suffices.
        self.exchange_free_source = getattr(cfg, 'exchange_free_source', False)
        # Control experiment: same pipeline as --exchange_detach_source
        # (same LKP module attn_pooling_photo_nets[i], same Mapper, same
        # detach before the Mapper) but the tensor fed into the LKP is
        # cross_prompts_sketch[i] instead of cross_prompts_photo[i] -- no
        # photo tensor participates in the Photo->Sketch block at all.
        # Isolates whether the block's benefit comes from the source being
        # PHOTO specifically, vs. any same-shape (detached) source flowing
        # through this exact pipeline. Adds/removes no parameters relative
        # to --exchange_detach_source.
        self.exchange_self_source = getattr(cfg, 'exchange_self_source', False)
        assert sum([self.exchange_detach_source, self.exchange_free_source, self.exchange_self_source]) <= 1, \
            "--exchange_detach_source, --exchange_free_source, and --exchange_self_source are mutually exclusive"
        # Rebuttal controls (full combination guards live in experiments/options.py;
        # the asserts here only protect direct construction, e.g. from a notebook).
        #   noise_source : k/v = LayerNorm(N(0,1)) -- fresh per step in train,
        #                  one fixed buffer in eval. LKP skipped (like free_source).
        #   init_source  : LKP pools a frozen snapshot of the photo prompts at init.
        #   lkp_mean     : per-layer proxy = mean of the n_ctx photo tokens.
        #   lkp_seed     : re-draw only the P->S LKP init, global RNG untouched.
        self.exchange_noise_source = getattr(cfg, 'exchange_noise_source', False)
        self.exchange_init_source = getattr(cfg, 'exchange_init_source', False)
        self.lkp_mean = getattr(cfg, 'lkp_mean', False)
        self.lkp_seed = getattr(cfg, 'lkp_seed', None)
        assert sum([self.exchange_detach_source, self.exchange_free_source, self.exchange_self_source,
                    self.exchange_noise_source, self.exchange_init_source]) <= 1, \
            "--exchange_detach_source/--exchange_free_source/--exchange_self_source/" \
            "--exchange_noise_source/--exchange_init_source are mutually exclusive"
        assert not (self.lkp_mean and (self.exchange_free_source or self.exchange_self_source
                                       or self.exchange_noise_source or self.exchange_init_source)), \
            "--lkp_mean is not combinable with the source-replacing flags"
        # --lkp_input_source: keep the --exchange_detach_source pipeline
        #   photo prompts -> LKP (frozen) -> proxy -> sg -> Mapper -> sketch prompts
        # and replace ONLY the LKP input (the photo prompts) by
        #   noise : N(0,1), fresh per step in train, one fixed buffer in eval;
        #   param : N(0, 0.02) tensor attached to no encoder. A constant buffer by
        #           default (the sg after the LKP would leave it gradientless);
        #           --lkp_input_learn makes it a Parameter and drops that sg, so
        #           the sketch loss trains it through the frozen LKP.
        # LKP, query, Mapper and the global RNG stream are the same as the A1 run.
        self.lkp_input_source = getattr(cfg, 'lkp_input_source', 'photo') or 'photo'
        self.lkp_input_learn = getattr(cfg, 'lkp_input_learn', False)
        #   zeros : an all-zero buffer (any constant token c*1 is the same input:
        #           LayerNorm maps it to its bias).
        #   text_sketch : text_prompt_sketch.cross_prompts_text (set from
        #           CustomCLIP via set_lkp_text_source), 512-d; see the build.
        # Host pipeline: A1 (--exchange_detach_source) or B4
        # (--exchange_query_from_target; the LKP input is detached there anyway).
        # exchange_query_from_target is read from cfg: self.exchange_query_from_target
        # is only assigned further down in __init__.
        _qft_cfg = getattr(cfg, 'exchange_query_from_target', False)
        if self.lkp_input_source != 'photo':
            assert (self.exchange_detach_source or _qft_cfg) \
                and not self.disable_exchange, \
                "--lkp_input_source requires --exchange_detach_source or " \
                "--exchange_query_from_target (and no --disable_exchange)"
        if self.lkp_input_source == 'text_sketch':
            assert _qft_cfg and not self.exchange_detach_source, \
                "--lkp_input_source text_sketch requires --exchange_query_from_target"
        self._lkp_text_source_fn = None
        assert not self.lkp_input_learn or self.lkp_input_source == 'param', \
            "--lkp_input_learn requires --lkp_input_source param"
        # Control experiment (paper Table 6, single-scale vs multi-scale):
        # restricts photo2sketch_net's key/value at layer i to only that
        # layer's own proxy p~^i instead of the full concatenated proxy set.
        # Orthogonal to the exchange_* flags above -- freely combinable.
        self.mapper_single_scale = getattr(cfg, 'mapper_single_scale', False)
        # Capacity-matched no-exchange control (Run C): reuses photo2sketch_net
        # as a per-layer self-attention refine on cross_prompts_sketch[i] --
        # q=sk (full gradient), k=v=sk.detach() (no LKP, no proxy, no photo
        # tensor, no normalization on k/v, k/v detached). Only meaningful
        # when the exchange itself is off.
        self.sketch_self_refine = getattr(cfg, 'sketch_self_refine', False)
        assert not self.sketch_self_refine or self.disable_exchange, \
            "--sketch_self_refine requires --disable_exchange"
        # Run D: same as Run C but k/v = LayerNorm(sk).detach() -- adds
        # normalization on the k/v side only, still detached, still no
        # compression (no LKP/proxy). Mutually exclusive with Run C (both
        # reuse the same forward slot -- pick exactly one self-refine scheme).
        self.sketch_self_refine_ln = getattr(cfg, 'sketch_self_refine_ln', False)
        assert not self.sketch_self_refine_ln or self.disable_exchange, \
            "--sketch_self_refine_ln requires --disable_exchange"
        assert not (self.sketch_self_refine and self.sketch_self_refine_ln), \
            "--sketch_self_refine and --sketch_self_refine_ln are mutually exclusive"

        # --prompt_reparam: coupling through a SHARED FUNCTION instead of
        # through transferred prompt VALUES. Every prompt goes through a
        # self-refine block Phi(x) = photo2sketch_net(x, x.detach(), x.detach())
        # (the same block --sketch_self_refine uses), shared across layers.
        #   sketch   : sketch prompts only (identical to --sketch_self_refine)
        #   separate : sketch -> Phi_s, photo -> Phi_p (two independent blocks)
        #   shared   : sketch AND photo -> the same Phi, trained by both domains
        # --reparam_block_photo_grad (shared only): photo still goes through Phi
        # but the photo loss does not update Phi's weights.
        self.prompt_reparam = getattr(cfg, 'prompt_reparam', 'none') or 'none'
        self.reparam_block_photo_grad = getattr(cfg, 'reparam_block_photo_grad', False)
        if self.prompt_reparam != 'none':
            assert self.disable_exchange, "--prompt_reparam requires --disable_exchange"
            assert not (self.sketch_self_refine or self.sketch_self_refine_ln), \
                "--prompt_reparam replaces --sketch_self_refine(_ln); pass only one"
        assert not self.reparam_block_photo_grad or self.prompt_reparam == 'shared', \
            "--reparam_block_photo_grad requires --prompt_reparam shared"
        # L1: init scheme for photo_proxy_token/sketch_proxy_token (the LKP
        # query). 'randn' = std=1.0 (original code, kept as default for exact
        # backward compat), 'small' = std=0.02 (matches every other tensor in
        # this file), 'mean' = per-layer mean of that layer's own cross_prompts
        # at init time (see _make_proxy_tokens).
        self.proxy_init = getattr(cfg, 'proxy_init', 'randn')
        assert self.proxy_init in ('randn', 'small', 'mean'), \
            f"--proxy_init must be one of randn/small/mean, got {self.proxy_init!r}"
        # L2': number of proxy tokens produced per layer by the LKP (default 1
        # = original behavior). Mapper then sees cross_layer * n_proxy tokens
        # as k/v instead of cross_layer. Orthogonal to proxy_init.
        self.n_proxy = getattr(cfg, 'n_proxy', 1)
        assert self.n_proxy >= 1, "--n_proxy must be >= 1"
        # LKP variants: alternative pooling/compression mechanisms, each a
        # drop-in replacement for AttentionPooling at the Photo->Sketch LKP
        # call site only (the Sketch->Photo block, when n_deep > 0, always
        # keeps plain AttentionPooling -- these are scoped to the direction
        # the exchange has actually been validated on). Mutually exclusive
        # with each other (each replaces the same call site) and require the
        # DEFAULT LKP call path to exist, so incompatible with flags that skip
        # or redefine it entirely. Freely combinable with
        # exchange_detach_source/exchange_detach_lkp_input/
        # exchange_query_from_target/mapper_single_scale/n_proxy/proxy_init --
        # those affect WHERE the gradient is cut, WHAT the query is derived
        # from, or WHAT the Mapper's k/v scope is, all orthogonal to HOW the
        # LKP itself pools.
        self.lkp_perceiver_refine = getattr(cfg, 'lkp_perceiver_refine', False)
        self.lkp_qformer = getattr(cfg, 'lkp_qformer', False)
        self.lkp_slot_attention = getattr(cfg, 'lkp_slot_attention', False)
        self.lkp_slot_iters = getattr(cfg, 'lkp_slot_iters', 3)
        assert self.lkp_slot_iters >= 1, "--lkp_slot_iters must be >= 1"
        assert sum([self.lkp_perceiver_refine, self.lkp_qformer, self.lkp_slot_attention]) <= 1, \
            "--lkp_perceiver_refine, --lkp_qformer, and --lkp_slot_attention are mutually exclusive " \
            "(each replaces the same LKP call site with a different mechanism)"
        # Component ablation of the Photo->Sketch block: which of the two
        # modules (LKP, Mapper) actually participates.
        #   --exchange_no_mapper : LKP only. The per-layer proxy is broadcast
        #       over the n_ctx positions and REPLACES that layer's sketch
        #       prompt, instead of being mixed in by photo2sketch_net. Update
        #       rule stays REPLACEMENT, matching the full mechanism. Since
        #       nothing then reads cross_prompts_sketch[0:cross_layer], those
        #       entries are frozen (see _freeze_gradientless_params) and the
        #       sketch prompts at those layers cease to be learnable at all --
        #       state this when reporting.
        #   --exchange_no_lkp    : Mapper only. The RAW photo prompts of every
        #       layer are concatenated and fed to photo2sketch_net as k/v
        #       (cross_layer * n_ctx tokens instead of cross_layer proxies), so
        #       no compression happens. Update rule stays REPLACEMENT.
        self.exchange_no_mapper = getattr(cfg, 'exchange_no_mapper', False)
        self.exchange_no_lkp = getattr(cfg, 'exchange_no_lkp', False)
        # Where the photo branch is cut off from the sketch-side gradient.
        #   --exchange_detach_source    : detach the LKP OUTPUT (the proxy).
        #       Cuts the path to cross_prompts_photo AND to the LKP's own
        #       weights, which therefore get frozen -- the compression becomes a
        #       fixed random projection.
        #   --exchange_detach_lkp_input : detach the LKP INPUT instead. The path
        #       to cross_prompts_photo is cut just the same (photo stays
        #       read-only), but the LKP sits BELOW the cut and keeps learning
        #       how to compress. Isolates "photo must not move" from "the
        #       compressor must not learn", which the output-side variant
        #       conflates.
        # Sketch-driven extraction + zero-init depth gate. Two coupled changes:
        #   (a) the LKP query stops being a free parameter (photo_proxy_token)
        #       and becomes W_q^l . mean(Z_l), i.e. derived from the SKETCH
        #       prompt of that layer -- photo only supplies knowledge, sketch
        #       decides what to take. Also gives cross_prompts_sketch a second
        #       gradient path (it was ~45x weaker than the photo side).
        #   (b) the Mapper's query residual is dropped (forward_delta) and its
        #       output is injected as P_hat = Z + tanh(gamma_l) . delta with
        #       gamma init 0, so at step 0 the sketch prompt is preserved
        #       EXACTLY instead of being overwritten by a randomly initialised
        #       projection (measured cos with the k-means init: -0.034).
        # The photo prompts are detached at the LKP input (built in, matching
        # the proposed `Pp[l].detach()`), so photo stays read-only while the LKP
        # keeps learning.
        self.exchange_sketch_driven = getattr(cfg, 'exchange_sketch_driven', False)
        self.exchange_detach_lkp_input = getattr(cfg, 'exchange_detach_lkp_input', False)
        if self.exchange_sketch_driven:
            for other, why in (
                ('exchange_detach_source', 'it detaches the proxy, but this design needs gradient '
                                           'to flow through the proxy back into W_q and the LKP'),
                ('exchange_detach_lkp_input', 'redundant -- this design already detaches the photo '
                                              'prompts at the LKP input'),
                ('exchange_no_lkp', 'there is no LKP left to query from the sketch side'),
                ('exchange_no_mapper', 'there is no Mapper output to gate'),
                ('exchange_free_source', 'it replaces the proxy the sketch query is supposed to produce'),
                ('exchange_self_source', 'it redefines the LKP source'),
                ('mapper_single_scale', 'not implemented for the gated delta path'),
                ('lkp_perceiver_refine', 'not yet validated together -- keep scope minimal for now, pick one'),
                ('lkp_qformer', 'not yet validated together -- keep scope minimal for now, pick one'),
                ('lkp_slot_attention', 'not yet validated together -- keep scope minimal for now, pick one'),
            ):
                assert not getattr(self, other), f"--exchange_sketch_driven is not combinable with --{other}: {why}"
        assert not (self.exchange_detach_lkp_input and self.exchange_detach_source), \
            "--exchange_detach_lkp_input and --exchange_detach_source are two placements of the " \
            "same cut -- pick one"
        assert not (self.exchange_detach_lkp_input and self.exchange_no_lkp), \
            "--exchange_detach_lkp_input needs an LKP to detach the input of; under " \
            "--exchange_no_lkp it would be identical to --exchange_detach_source"
        assert not (self.exchange_detach_lkp_input
                    and (self.exchange_free_source or self.exchange_self_source)), \
            "--exchange_detach_lkp_input is not combinable with --exchange_free_source/" \
            "--exchange_self_source (those already redefine or detach the LKP source)"
        assert not (self.exchange_no_mapper and self.exchange_no_lkp), \
            "--exchange_no_mapper and --exchange_no_lkp are mutually exclusive " \
            "(removing both leaves no Photo->Sketch path at all -- use --disable_exchange)"
        assert not (self.exchange_no_mapper and self.n_proxy != 1), \
            "--exchange_no_mapper requires --n_proxy 1: the proxy is broadcast-added to the " \
            "sketch prompt, which is only defined for a single proxy token per layer"
        assert not (self.exchange_no_mapper and self.mapper_single_scale), \
            "--mapper_single_scale has no meaning under --exchange_no_mapper (no Mapper to scope)"
        assert not (self.exchange_no_lkp and self.mapper_single_scale), \
            "--mapper_single_scale has no meaning under --exchange_no_lkp (no per-layer proxy to " \
            "restrict the Mapper's k/v to)"
        assert not (self.exchange_no_lkp and (self.exchange_free_source or self.exchange_self_source)), \
            "--exchange_free_source/--exchange_self_source replace the LKP's proxy, which does not " \
            "exist under --exchange_no_lkp"
        if self.lkp_perceiver_refine or self.lkp_qformer or self.lkp_slot_attention:
            for other, why in (
                ('exchange_no_lkp', 'there is no LKP call site left to replace'),
                ('exchange_free_source', 'the LKP is skipped entirely under this flag'),
                ('exchange_self_source', 'reuses the LKP call site but redefines its source -- keep '
                                         'that control experiment on the plain AttentionPooling'),
                ('exchange_no_mapper', 'the proxy is broadcast-replaced with no Mapper downstream -- '
                                       'changing how the LKP pools is moot without a Mapper to feed'),
            ):
                assert not getattr(self, other), \
                    f"--lkp_perceiver_refine/--lkp_qformer/--lkp_slot_attention are not combinable " \
                    f"with --{other}: {why}"

        # Single flag governing BOTH directions: "the LKP query comes from the
        # domain being updated (the target of that block), not a free
        # parameter." Applies to whichever cross-domain block(s) currently
        # exist, per --cross_layer:
        #   - Photo->Sketch (cross_layer > 0): query = W_q^l . mean(cross_prompts_sketch[i]),
        #     replacing the free parameter photo_proxy_token. Reuses
        #     photo2sketch_net.forward() UNCHANGED (full replacement, keeps its
        #     own internal linear_q(Q) residual -- no forward_delta, no
        #     external gate, unlike --exchange_sketch_driven).
        #   - Sketch->Photo (n_deep = prompt_depth - cross_layer > 0): query =
        #     W_q^l . mean(cross_prompts_photo[i]), replacing the free
        #     parameter sketch_proxy_token. Reuses sketch2photo_net.forward()
        #     the same way.
        # A run with cross_layer == prompt_depth or cross_layer == 0 only ever
        # exercises one of the two halves; both halves are active together
        # when 0 < cross_layer < prompt_depth. BY DEFAULT the cut is at each
        # active block's LKP INPUT (the source domain's prompt is detached
        # before entering the LKP), so the LKP keeps learning instead of being
        # frozen. Combinable with --exchange_detach_source (already
        # direction-symmetric, see its own docstring): doing so moves the cut
        # back to the LKP OUTPUT and freezes both the LKP and the query
        # projection in whichever block(s) it applies to, reproducing
        # --exchange_detach_source's original freeze/read-only semantics while
        # keeping the target-derived query. See also
        # --exchange_query_from_target_no_detach (removes the cut entirely)
        # and --exchange_bottleneck_rank (Photo->Sketch side only).
        self.exchange_query_from_target = getattr(cfg, 'exchange_query_from_target', False)
        if self.exchange_query_from_target:
            for other, why in (
                ('exchange_sketch_driven', 'a different (gated, forward_delta) variant of the same idea -- pick one'),
                ('exchange_no_lkp', 'there is no LKP left to query from the target side'),
                ('exchange_no_mapper', 'there is no Mapper output to replace with'),
                ('exchange_free_source', 'it replaces the proxy the target-derived query is supposed to produce'),
                ('exchange_self_source', 'it redefines the LKP source'),
            ):
                assert not getattr(self, other), \
                    f"--exchange_query_from_target is not combinable with --{other}: {why}"
            # --exchange_detach_source is DELIBERATELY allowed together with
            # --exchange_query_from_target (no longer in the exclusion list
            # above): see the docstring above for what it does when combined.

        # --exchange_query_from_target always detaches the SOURCE domain's
        # prompt at the LKP input in whichever block is active (source stays
        # read-only) -- this override removes that cut, letting the target
        # domain's loss flow all the way back into the source through the LKP,
        # exactly like the plain no-flag baseline does for the
        # free-parameter-query mechanism, but now for the target-queried one.
        # No effect and no meaning without --exchange_query_from_target.
        self.exchange_query_from_target_no_detach = getattr(
            cfg, 'exchange_query_from_target_no_detach', False)
        if self.exchange_query_from_target_no_detach:
            assert self.exchange_query_from_target, \
                "--exchange_query_from_target_no_detach has no effect without " \
                "--exchange_query_from_target"
            assert not self.exchange_detach_source, \
                "--exchange_query_from_target_no_detach and --exchange_detach_source contradict " \
                "each other (no cut anywhere vs. cut at the LKP output) -- pick one"

        # Fallback capacity control (Part 2 of the sketch-driven redesign):
        # route R (the concatenated LKP output, the k/v fed to the Mapper)
        # through a rank-r bottleneck W_down.W_up before it reaches
        # photo2sketch_net. Restricts the photo->sketch information channel to
        # r dimensions instead of the full 768, on the hypothesis that a
        # smaller search space is easier for the Mapper to learn to use well
        # within a short (10-epoch) budget. Currently scoped to the
        # Photo->Sketch half of --exchange_query_from_target only (the variant
        # that already showed a real improvement, 80.17 mAP@200 vs 79.44 for
        # the gated --exchange_sketch_driven) -- not --exchange_sketch_driven,
        # where the zero-init gate already provides its own (different) answer
        # to the same short-budget problem; combining the two was not
        # requested, and not wired up for the Sketch->Photo half either.
        self.exchange_bottleneck_rank = getattr(cfg, 'exchange_bottleneck_rank', 0)
        assert self.exchange_bottleneck_rank >= 0, "--exchange_bottleneck_rank must be >= 0"
        if self.exchange_bottleneck_rank > 0:
            assert self.exchange_query_from_target, \
                "--exchange_bottleneck_rank > 0 currently requires --exchange_query_from_target " \
                "(the only variant it has been wired up for)"

        # Asymmetric LKP (Zhu et al., ICML 2024): keep the LKP's own projections
        # (MHA W_Q/W_K/W_V/W_O and both LayerNorms) frozen at their random init and
        # train only the sketch-derived query projection sketch_query_proj.
        # --lkp_query_rank r additionally makes that projection B.Q with Q frozen
        # random. Both are scoped to the Photo->Sketch half of
        # --exchange_query_from_target (options.py enforces cross_layer ==
        # prompt_depth and rules out --exchange_detach_source, which already
        # freezes the query projection too).
        self.lkp_freeze_projections = getattr(cfg, 'lkp_freeze_projections', False)
        self.lkp_query_rank = getattr(cfg, 'lkp_query_rank', 0)
        assert self.lkp_query_rank >= 0, "--lkp_query_rank must be >= 0"
        for _flag, _on in (('lkp_freeze_projections', self.lkp_freeze_projections),
                           ('lkp_query_rank', self.lkp_query_rank > 0)):
            if _on:
                assert self.exchange_query_from_target, \
                    f"--{_flag} requires --exchange_query_from_target"
                assert not self.exchange_detach_source, \
                    f"--{_flag} is not combinable with --exchange_detach_source (that flag " \
                    "already freezes the LKP AND the query projection)"

        # Per-token RETRIEVAL instead of per-layer COMPRESSION. In every other
        # Photo->Sketch variant above, the LKP squashes n_ctx photo tokens down
        # to a single proxy [1, dim] (or, under --exchange_query_from_target, a
        # single query derived from mean(sketch)). Here the LKP query is
        # cross_prompts_sketch[i] ITSELF -- all n_ctx rows, no projection, no
        # averaging -- so AttentionPooling's own built-in residual
        # (`token_query + attn(...)`) means each of the n_ctx sketch tokens
        # independently pulls whatever it needs from photo and keeps its own
        # identity blended in. Output shape stays [n_ctx, dim]: NO compression
        # at any layer. attn_pooling_photo_nets and photo2sketch_net are the
        # SAME existing modules (embed_dim already matches, since p_dim ==
        # s_dim) -- no new nn.Module, no sketch_query_proj, hence FEWER
        # trainable params than --exchange_query_from_target (no ~7M
        # projection layer).
        #
        # Mapper call: query = cross_prompts_sketch RAW (not the LKP output),
        # key/value = R (concat of the n_ctx-wide LKP outputs across all
        # cross_layer layers, i.e. cross_layer*n_ctx rows instead of
        # cross_layer). Sketch therefore appears TWICE on the path to the
        # final output -- once as the LKP's own residual (baked into R), once
        # as the Mapper's linear_q(Q) residual -- versus once for
        # --exchange_query_from_target and zero times for
        # --exchange_detach_source.
        self.exchange_sketch_retrieval = getattr(cfg, 'exchange_sketch_retrieval', False)
        if self.exchange_sketch_retrieval:
            for other, why in (
                ('exchange_sketch_driven', 'a different (gated) variant -- pick one'),
                ('exchange_query_from_target', 'a different (compressing) variant of the sketch-driven '
                                               'idea -- pick one'),
                ('exchange_detach_source', 'that cuts the LKP OUTPUT and freezes the LKP; this design '
                                           'cuts the INPUT (built in) and keeps the LKP trainable'),
                ('exchange_detach_lkp_input', 'redundant -- this design already detaches the photo '
                                              'prompts at the LKP input'),
                ('exchange_no_lkp', 'there is no LKP left to retrieve through'),
                ('exchange_no_mapper', 'there is no Mapper output to replace with'),
                ('exchange_free_source', 'it replaces the proxy this design derives from sketch+photo'),
                ('exchange_self_source', 'the query is already sketch itself; feeding sketch back in as '
                                         'the source too is degenerate'),
                ('mapper_single_scale', "assumes 1 row per layer in proxy_photo_flat; breaks under "
                                        "this design's n_ctx rows per layer"),
            ):
                assert not getattr(self, other), \
                    f"--exchange_sketch_retrieval is not combinable with --{other}: {why}"
            assert self.n_proxy == 1, \
                "--n_proxy is not used by --exchange_sketch_retrieval (no proxy compression happens); " \
                "leave it at the default 1"

        # New, fully separate propagator (--propagator_sketch_queried). Own
        # modules (q_proj/pool/mapper_update), no sharing with
        # attn_pooling_photo_nets/photo2sketch_net or any --exchange_* variant
        # above. Constructs NOTHING and changes NOTHING when off -- see the
        # `if self.propagator_sketch_queried:` guard around every new
        # nn.Module below and the new forward() branch.
        self.propagator_sketch_queried = getattr(cfg, 'propagator_sketch_queried', False)
        self.propagator_gate_mode = getattr(cfg, 'propagator_gate_mode', 'none')
        self.propagator_bottleneck_rank = getattr(cfg, 'propagator_bottleneck_rank', 0)
        assert self.propagator_gate_mode in ('none', 'zero_init', 'learned'), \
            f"--propagator_gate_mode must be one of none/zero_init/learned, got {self.propagator_gate_mode!r}"
        if not self.propagator_sketch_queried:
            assert self.propagator_gate_mode == 'none', \
                "--propagator_gate_mode has no effect without --propagator_sketch_queried"
            assert self.propagator_bottleneck_rank == 0, \
                "--propagator_bottleneck_rank has no effect without --propagator_sketch_queried"
        if self.propagator_sketch_queried:
            for other in ('exchange_detach_source', 'exchange_detach_lkp_input', 'exchange_free_source',
                          'exchange_self_source', 'mapper_single_scale', 'sketch_self_refine',
                          'sketch_self_refine_ln'):
                assert not getattr(self, other), \
                    f"--propagator_sketch_queried is not combinable with --{other}: that flag " \
                    f"belongs to the OLD LKP/Mapper architecture, which this propagator does not use"
            assert not self.disable_exchange, \
                "--propagator_sketch_queried is not combinable with --disable_exchange: the new " \
                "propagator IS the Photo->Sketch mechanism, replacing the old one -- " \
                "--disable_exchange only gates the OLD mechanism and is meaningless here"

        # --exchange_photo_generated (PGT): the sketch prompt of every layer
        # i < cross_layer is GENERATED from that layer's photo prompt by one
        # network shared across layers, plus a small sketch-specific residual:
        #     P_s,i = Phi(sg(P_p,i)) + Delta_i
        # There is no free full-width sketch prompt left (cross_prompts_sketch
        # [0:cross_layer] is frozen and unused), so the sketch branch cannot
        # compensate for the source the way it can through the Mapper's
        # linear_q(Z_s) residual. --pgt_source swaps the source for controls
        # (const: learnable constant trained by the sketch loss; init: photo
        # prompts as initialised, never trained; perm: photo prompt of layer
        # cross_layer-1-i). --pgt_residual_rank: r > 0 -> Delta_i = A_i B with
        # B [r, d] shared across layers (A zero-init); -1 -> full free Delta_i
        # (zero-init); 0 -> no Delta.
        self.exchange_photo_generated = getattr(cfg, 'exchange_photo_generated', False)
        self.pgt_source = getattr(cfg, 'pgt_source', 'photo') or 'photo'
        self.pgt_residual_rank = getattr(cfg, 'pgt_residual_rank', 4)
        if self.exchange_photo_generated:
            assert self.disable_exchange, \
                "--exchange_photo_generated requires --disable_exchange (it replaces the old " \
                "Photo->Sketch block)"
            assert self.cross_layer == self.prompt_depth, \
                "--exchange_photo_generated requires --cross_layer == --prompt_depth"
            assert self.pgt_source in ('photo', 'const', 'init', 'perm'), \
                f"--pgt_source must be photo/const/init/perm, got {self.pgt_source!r}"
            assert self.pgt_residual_rank >= -1, "--pgt_residual_rank must be >= -1"
            for other in ('sketch_self_refine', 'sketch_self_refine_ln', 'exchange_linear_projection',
                          'propagator_sketch_queried'):
                assert not getattr(self, other, False), \
                    f"--exchange_photo_generated is not combinable with --{other}"
            assert getattr(self, 'prompt_reparam', 'none') == 'none', \
                "--exchange_photo_generated is not combinable with --prompt_reparam"

        # Simplest possible baseline for the ablation table's "Linear
        # projection theo từng layer (kiểu MaPLe/CLIP-AT)" row: one
        # nn.Linear(768, 768) per layer, applied directly to the photo
        # prompt, REPLACING the sketch prompt at that layer -- no LKP, no
        # attention, no compression, no query of any kind. nn.Linear operates
        # on the last dim, so it is applied per-token (same weight across the
        # n_ctx tokens of a layer), matching MaPLe's coupling function. NO
        # detach -- gradient flows both ways, matching MaPLe/CLIP-AT's own
        # coupling (a design choice, not a bug; flag it if a read-only
        # variant is wanted instead).
        self.exchange_linear_projection = getattr(cfg, 'exchange_linear_projection', False)
        # LIN1 / LINALL: which coupling layers get a Linear, and sg on P_photo.
        # Defaults ('all', False) are the original behaviour.
        self.linear_projection_layers = getattr(cfg, 'linear_projection_layers', 'all') or 'all'
        self.linear_projection_detach = getattr(cfg, 'linear_projection_detach', False)
        # BIDIR: a Sketch->Photo block over the SAME layers as Photo->Sketch.
        self.exchange_bidir_same_layers = getattr(cfg, 'exchange_bidir_same_layers', False)
        # TEXT2VIS: photo <- photo text prompts, mirror of --lkp_input_source text_sketch.
        self.exchange_text_to_photo = getattr(cfg, 'exchange_text_to_photo', False)
        self._photo_text_source_fn = None
        if self.exchange_linear_projection:
            for other in ('exchange_detach_source', 'exchange_detach_lkp_input', 'exchange_free_source',
                          'exchange_self_source', 'exchange_no_mapper', 'exchange_no_lkp',
                          'mapper_single_scale', 'sketch_self_refine', 'sketch_self_refine_ln',
                          'exchange_sketch_driven', 'exchange_query_from_target',
                          'exchange_sketch_retrieval', 'propagator_sketch_queried'):
                assert not getattr(self, other), \
                    f"--exchange_linear_projection is not combinable with --{other}: it replaces " \
                    f"the WHOLE Photo->Sketch block with a single Linear per layer, no LKP/Mapper " \
                    f"of any kind is built, so flags governing the old mechanism have no target"
            assert not self.disable_exchange, \
                "--exchange_linear_projection is not combinable with --disable_exchange: this flag " \
                "IS the Photo->Sketch mechanism, replacing the old one"

        assert self.prompt_depth >= 1
        assert 0 <= self.cross_layer <= self.prompt_depth, "cross_layer must be in [0, prompt_depth]"

        dtype = clip_model_photo.dtype
        p_dim = clip_model_photo.visual.conv1.weight.shape[0]   # 768
        s_dim = clip_model_sketch.visual.conv1.weight.shape[0]  # 768
        assert p_dim == s_dim, "Both branches must have same embedding dimension"

        self.dtype = dtype
        self.n_ctx = n_ctx

        ######## photo prompt initialization (base, per layer) ########
        # Data-driven init for layer 0 ONLY (SPT/VIPAMIN-style): k-means over
        # real photo patch embeddings (conv1 output, frozen, in-distribution
        # for CLIP's own pretraining). Deeper layers (1..depth-1) stay plain
        # Gaussian.
        #
        # Reverted from a broader "reuse centroids for every layer" variant
        # (both photo and sketch) after checking MaPLe's own ablation (Table
        # 8, arXiv:2210.03117): "informed init at ALL layers" scored WORSE
        # (HM 77.88) than plain random at all layers (HM 78.52), and best was
        # informed init at layer 0 only, random elsewhere (HM 78.55) -- the
        # opposite of what extending our k-means init to every layer does.
        # DA-VPT (arXiv:2505.23694, Sec 5.3.2) independently found the same
        # pattern: per-layer mean/data-derived init "impedes effectiveness"
        # due to homogeneous content across layers hurting discriminative
        # learning. Both ablate on base->novel-class generalization, which is
        # the same axis ZS-SBIR evaluates on (unseen categories), so the
        # caution transfers directly. Layer-0-only grounding matches both
        # papers' best config and is also what our own A/B/C/D ablation
        # actually validated (mAP 0.7799); the all-layers variant's +0.0024
        # was 1-2 epoch noise, not a confirmed gain.
        #
        # One-time init value only -- no persistent regularization loss pulls
        # the prompt back toward this anchor during training (removed; loss
        # was gradient-negligible at any practical weight, see git history).
        # Gradient is free to move ctx_photo/ctx_sketch away from this
        # starting point. Sketch gets the same layer-0-only k-means init as
        # photo below (own conv1).
        self.has_photo_anchor = sample_photo_images is not None
        if self.has_photo_anchor:
            with torch.no_grad():
                sample_photo_images = sample_photo_images.to(
                    device=clip_model_photo.visual.conv1.weight.device, dtype=dtype
                )
                patches = clip_model_photo.visual.conv1(sample_photo_images)  # [B, p_dim, grid, grid]
                patches = patches.reshape(patches.shape[0], patches.shape[1], -1)  # [B, p_dim, grid*grid]
                patches = patches.permute(0, 2, 1).reshape(-1, patches.shape[1])   # [B*grid*grid, p_dim]
                photo_centroids = _kmeans(patches.float(), n_ctx).to(dtype)
            photo_vectors = photo_centroids.clone()
        else:
            photo_vectors = torch.empty(n_ctx, p_dim, dtype=dtype)
            nn.init.normal_(photo_vectors, std=0.02)

        self.ctx_photo = nn.Parameter(photo_vectors)
        cross_prompts_photo = nn.ParameterList(
            [self.ctx_photo] +
            [nn.Parameter(torch.empty(n_ctx, p_dim, dtype=dtype))
             for _ in range(self.prompt_depth - 1)]
        )
        for single_para in cross_prompts_photo[1:]:
            nn.init.normal_(single_para, std=0.02)
        self.cross_prompts_photo = cross_prompts_photo
        ######## photo prompt initialization end ########

        ######## sketch prompt initialization (base, per layer) ########
        # Same technique as photo, layer-0 only: k-means over sketch's own
        # conv1 patches. Layers 1..depth-1 stay plain Gaussian, matching the
        # photo branch exactly (MaPLe/DA-VPT: only ground layer 0, see note
        # above).
        self.has_sketch_anchor = sample_sketch_images is not None
        if self.has_sketch_anchor:
            with torch.no_grad():
                sample_sketch_images = sample_sketch_images.to(
                    device=clip_model_sketch.visual.conv1.weight.device, dtype=dtype
                )
                s_patches = clip_model_sketch.visual.conv1(sample_sketch_images)  # [B, s_dim, grid, grid]
                s_patches = s_patches.reshape(s_patches.shape[0], s_patches.shape[1], -1)
                s_patches = s_patches.permute(0, 2, 1).reshape(-1, s_patches.shape[1])  # [B*grid*grid, s_dim]
                sketch_centroids = _kmeans(s_patches.float(), n_ctx).to(dtype)
            sketch_vectors = sketch_centroids.clone()
        else:
            sketch_vectors = torch.empty(n_ctx, s_dim, dtype=dtype)
            nn.init.normal_(sketch_vectors, std=0.02)

        self.ctx_sketch = nn.Parameter(sketch_vectors)
        cross_prompts_sketch = nn.ParameterList(
            [self.ctx_sketch] +
            [nn.Parameter(torch.empty(n_ctx, s_dim, dtype=dtype))
             for _ in range(self.prompt_depth - 1)]
        )
        for single_para in cross_prompts_sketch[1:]:
            nn.init.normal_(single_para, std=0.02)
        self.cross_prompts_sketch = cross_prompts_sketch
        ######## sketch prompt initialization end ########

        ######## Knowledge mapper networks (orig: text2visual_net / visual2text_net) ########
        # --disable_exchange is a CLEAN ablation: the exchange modules are not
        # built at all, so they never reach the optimizer and never appear in
        # the checkpoint. Building-but-not-calling them (the old behaviour) left
        # ~39M params with .grad permanently None -- they inflated every
        # "trainable params" count while contributing nothing, and Adam still
        # allocated moment buffers for them.
        #
        # The only exception is photo2sketch_net under the self-refine runs:
        # forward() still calls it there (see the sketch_self_refine branches),
        # so it must exist even though disable_exchange is set.
        build_exchange = not self.disable_exchange
        needs_selfrefine_mapper = (self.sketch_self_refine or self.sketch_self_refine_ln
                                   or self.prompt_reparam != 'none')
        # BUG FIX: --propagator_sketch_queried and --exchange_linear_projection
        # both require disable_exchange=False (asserted above), so
        # build_exchange alone was True for them too -- the OLD P->S modules
        # (photo2sketch_net/attn_pooling_photo_nets/photo_proxy_token) were
        # being built AND ASSIGNED even though neither is ever called in
        # forward() under these flags, silently adding ~37M genuinely idle
        # params to the optimizer (declared trainable != actually trained,
        # exactly what log_param_breakdown's EFFECTIVE column exists to catch
        # -- it did not catch this because _is_idle() does not know about
        # these two flags either). Scoped to the P->S assignments ONLY (the
        # two lines below); the S->P block (n_deep>0) is untouched since
        # neither new flag governs that direction.
        build_old_p2s = build_exchange and not self.propagator_sketch_queried \
            and not self.exchange_linear_projection

        # BUILD-THEN-DISCARD. Every module below is CONSTRUCTED unconditionally,
        # in the original order, but only ASSIGNED to self when this run really
        # uses it. Two properties must hold at once and they pull against each
        # other:
        #
        #   clean ablation -- an unassigned module is not an attribute, so it
        #       never reaches named_parameters(), the optimizer, or the
        #       checkpoint. --disable_exchange really does train 0 exchange
        #       params, not "39M params that happen to get no gradient".
        #
        #   seed parity -- construction consumes the global RNG (Linear /
        #       MultiheadAttention init, _make_proxy_tokens' randn). Skipping it
        #       would shift the stream for everything built afterwards, and
        #       text_prompt_photo / text_prompt_sketch are built AFTER this
        #       learner: their cross_prompts_text[1:] (32,768 params) would get
        #       a different draw. --disable_exchange would then differ from its
        #       baseline by BOTH the ablation and a reroll of 20% of the
        #       trainable params -- a confounded comparison. Constructing and
        #       dropping costs a few ms and keeps the two runs seed-identical.
        #
        # _get_clones uses deepcopy, so only the prototype draws from the RNG.
        if self.cross_layer > 0:
            photo2sketch_net = CrossPromptAttention(hidden_size=s_dim, encoder_hidden_size=p_dim, num_attention_heads=8)

            # LKP variant selection: QFormerPooling/SlotAttentionPooling are
            # drop-in replacements for AttentionPooling (same forward(token_query,
            # sequence_key, sequence_value) signature), so no other code path
            # needs to know which one it is calling.
            def _build_photo_lkp():
                if self.lkp_qformer:
                    proto = QFormerPooling(hidden_size=p_dim, num_attention_heads=8)
                elif self.lkp_slot_attention:
                    proto = SlotAttentionPooling(hidden_size=p_dim, num_iters=self.lkp_slot_iters)
                else:
                    proto = AttentionPooling(hidden_size=p_dim, num_attention_heads=8)
                nets = _get_clones(proto, self.cross_layer)
                tokens = _make_proxy_tokens(
                    self.proxy_init, self.n_proxy, p_dim, dtype,
                    [self.cross_prompts_photo[i] for i in range(self.cross_layer)],
                )
                return nets, tokens

            # Same draws, same order as before this was a helper.
            attn_pooling_photo_nets, photo_proxy_token = _build_photo_lkp()

            if self.lkp_seed is not None:
                # --lkp_seed: the build above has ALREADY consumed its share of
                # the global stream, so every module built after this point is
                # unchanged. The re-draw happens inside fork_rng (CPU stream
                # restored on exit; modules are built on CPU here), so the only
                # thing that differs between two --lkp_seed values is the LKP.
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(self.lkp_seed)
                    attn_pooling_photo_nets, photo_proxy_token = _build_photo_lkp()
                print(f"[CONFIG] --lkp_seed {self.lkp_seed}: Photo->Sketch LKP "
                      f"(attn_pooling_photo_nets + photo_proxy_token) re-drawn; global RNG untouched.")

            free_source = None
            if self.exchange_free_source:
                # Same shape as proxy_photo_prompts (P~_photo) after torch.cat:
                # (cross_layer, p_dim). Independent of ctx_photo/attn_pooling_photo
                # -- Mapper param count (photo2sketch_net) is unaffected.
                free_source_init = torch.empty(self.cross_layer, p_dim, dtype=dtype)
                nn.init.normal_(free_source_init, std=0.02)
                free_source = nn.Parameter(free_source_init)

            # forward() still calls photo2sketch_net in the self-refine branches,
            # so it survives --disable_exchange there.
            #
            # --exchange_no_mapper / --exchange_no_lkp drop one module each.
            # Both are still CONSTRUCTED above and merely not assigned, so the
            # RNG stream -- and therefore the init of every other parameter --
            # is identical across all four component ablations. Only the
            # trainable set differs.
            if (build_old_p2s and not self.exchange_no_mapper) or needs_selfrefine_mapper:
                self.photo2sketch_net = photo2sketch_net
            # --lkp_mean replaces the pooling call by a plain mean, so neither the
            # pooling modules nor their query is ever called: built above (RNG
            # parity), not assigned here (no idle params in the optimizer).
            if build_old_p2s and not self.exchange_no_lkp and not self.lkp_mean:
                self.attn_pooling_photo_nets = attn_pooling_photo_nets
                # Under --exchange_sketch_driven / --exchange_query_from_target /
                # --exchange_sketch_retrieval the LKP query is derived from the
                # sketch prompt, so the free query token is unused and must not
                # sit in the optimizer. It is still CONSTRUCTED above (build
                # -then-discard) to keep this block's RNG draw unchanged.
                if not (self.exchange_sketch_driven or self.exchange_query_from_target
                        or self.exchange_sketch_retrieval):
                    self.photo_proxy_token = photo_proxy_token
                if free_source is not None:
                    self.free_source = free_source

            # Rebuttal controls. Buffers only -- no global RNG is consumed (the
            # noise uses its own generator), so every module built after this
            # block keeps its init.
            if build_old_p2s and self.exchange_noise_source:
                # One generator, seeded from --seed, drives both the fixed eval
                # draw (taken first, here) and the per-step train draws.
                self._noise_gen = torch.Generator().manual_seed(int(getattr(cfg, 'seed', 42)) + 1)
                self._noise_dim = p_dim
                self.register_buffer('noise_source_eval', self._draw_noise_source())
            if build_old_p2s and self.exchange_init_source:
                # Snapshot right after init (k-means layer 0 + N(0, 0.02) layers
                # 1..cross_layer-1). Stored stacked, [cross_layer, n_ctx, dim];
                # a buffer, so it follows .to(device) and never trains. At this
                # point layer 0 sits on CLIP's device (k-means centroids) while
                # layers 1.. are still on CPU, hence the .cpu() before stacking.
                self.register_buffer('photo_init_snapshot', torch.stack(
                    [self.cross_prompts_photo[i].detach().cpu().clone() for i in range(self.cross_layer)]))
            if build_old_p2s and self.lkp_input_source not in ('photo', 'text_sketch'):
                # Own generator (never the global stream), so every other module
                # keeps the exact init of the matching --exchange_detach_source run.
                self._lkp_in_gen = torch.Generator().manual_seed(int(getattr(cfg, 'seed', 42)) + 2)
                self._lkp_in_shape = (self.cross_layer,) + tuple(self.cross_prompts_photo[0].shape)
                if self.lkp_input_source == 'noise':
                    self.register_buffer('lkp_input_noise_eval', torch.randn(
                        self._lkp_in_shape, generator=self._lkp_in_gen, dtype=self.dtype))
                elif self.lkp_input_source == 'zeros':
                    self.register_buffer('lkp_input_zeros', torch.zeros(
                        self._lkp_in_shape, dtype=self.dtype))
                else:  # 'param'
                    z = 0.02 * torch.randn(self._lkp_in_shape, generator=self._lkp_in_gen,
                                           dtype=self.dtype)
                    if self.lkp_input_learn:
                        self.lkp_input_param = nn.Parameter(z)
                    else:
                        self.register_buffer('lkp_input_const', z)

            # Built LAST inside this block and only when a flag needing it is
            # on, so a run without either keeps every parameter bit-identical
            # to before this feature existed. NOTE: turning either ON does
            # shift the global RNG stream for modules built afterwards (the
            # text prompt learners), so an ON/OFF pair is not seed-identical --
            # unavoidable without perturbing every existing run, and minor next
            # to the ~7M params this adds. The two flags share sketch_query_proj
            # (mutually exclusive, so no ambiguity); only --exchange_sketch_driven
            # also needs the gate.
            if build_exchange and (self.exchange_sketch_driven or self.exchange_query_from_target):
                if self.lkp_query_rank > 0:
                    assert self.lkp_query_rank < s_dim, \
                        f"--lkp_query_rank must be < {s_dim} (the sketch prompt width)"
                    self.sketch_query_proj = nn.ModuleList(
                        [LowRankQueryProj(s_dim, p_dim, self.lkp_query_rank)
                         for _ in range(self.cross_layer)]
                    )
                else:
                    self.sketch_query_proj = nn.ModuleList(
                        [nn.Linear(s_dim, p_dim) for _ in range(self.cross_layer)]
                    )
                if self.exchange_sketch_driven:
                    self.exchange_gamma = nn.Parameter(torch.zeros(self.cross_layer, dtype=dtype))
                if self.exchange_bottleneck_rank > 0:
                    r = self.exchange_bottleneck_rank
                    self.exchange_bottleneck_down = nn.Linear(p_dim, r, bias=False)
                    self.exchange_bottleneck_up = nn.Linear(r, p_dim, bias=False)

            if build_old_p2s and self.lkp_input_source == 'text_sketch':
                # --lkp_input_source text_sketch (B4 host): the source is the
                # sketch-domain TEXT prompt (512-d), so the three modules that
                # touch the source are rebuilt in text width, the way the
                # HiCroPL text->visual block (and Mechanism B here) does it:
                #   LKP    : AttentionPooling(512) per layer, trainable;
                #   query  : Linear(768 -> 512) of mean(sketch prompt_i);
                #   Mapper : CrossPromptAttention(768, encoder_hidden_size=512),
                #            its linear_k/linear_v project 512 -> 768.
                # The 768-d versions above were already built (and are dropped
                # here), and these are drawn inside fork_rng from their own
                # seed, so the global stream -- hence every other module, the
                # text prompts included -- is identical to the matching photo
                # (B4) run. Same attribute names, so the forward path, the
                # optimizer groups and the param report need no new cases.
                t_dim = clip_model_sketch.ln_final.weight.shape[0]   # text width (512)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(int(getattr(cfg, 'seed', 42)) + 3)
                    self.attn_pooling_photo_nets = _get_clones(
                        AttentionPooling(hidden_size=t_dim, num_attention_heads=8), self.cross_layer)
                    self.sketch_query_proj = nn.ModuleList(
                        [nn.Linear(s_dim, t_dim) for _ in range(self.cross_layer)])
                    self.photo2sketch_net = CrossPromptAttention(
                        hidden_size=s_dim, encoder_hidden_size=t_dim, num_attention_heads=8)
                print(f"[CONFIG] --lkp_input_source text_sketch: LKP AttentionPooling({t_dim}), "
                      f"query Linear({s_dim}->{t_dim}), Mapper k/v {t_dim}->{s_dim}; "
                      "source = text_prompt_sketch.cross_prompts_text (detached).")
                if self.exchange_text_to_photo:
                    # TEXT2VIS: the mirror block photo <- photo text, own weights,
                    # its own forked stream so the sketch-side modules above keep
                    # the init of the TEXT2SK run.
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(int(getattr(cfg, 'seed', 42)) + 4)
                        self.attn_pooling_textp_nets = _get_clones(
                            AttentionPooling(hidden_size=t_dim, num_attention_heads=8), self.prompt_depth)
                        self.photo_query_proj_text = nn.ModuleList(
                            [nn.Linear(p_dim, t_dim) for _ in range(self.prompt_depth)])
                        self.text2photo_net = CrossPromptAttention(
                            hidden_size=p_dim, encoder_hidden_size=t_dim, num_attention_heads=8)
                    print(f"[CONFIG] --exchange_text_to_photo: photo <- text_prompt_photo, LKP "
                          f"AttentionPooling({t_dim}) x {self.prompt_depth}, query Linear({p_dim}->{t_dim}), "
                          f"Mapper k/v {t_dim}->{p_dim}.")

            if self.sketch_self_refine_ln:
                # Run D: LayerNorm applied to the k/v side only, standard init
                # (weight=1, bias=0 -- nn.LayerNorm default, no custom init).
                self.ln_selfrefine = nn.LayerNorm(s_dim)

            if build_exchange and self.lkp_perceiver_refine:
                # Built LAST and only when the flag is on, same rationale as
                # sketch_query_proj above -- a run without this flag stays
                # bit-identical to before it existed; ON/OFF is not
                # seed-identical for modules built afterwards, which is
                # accepted practice throughout this file.
                lkp_refine_photo = TokenSelfRefine(hidden_size=p_dim, num_attention_heads=8)
                self.lkp_refine_photo_nets = _get_clones(lkp_refine_photo, self.cross_layer)

        # First layer of the Sketch->Photo block: cross_layer normally; 0 under
        # --exchange_bidir_same_layers (both directions over every layer). With the
        # flag off this is exactly the old n_deep, so every other run is unchanged.
        s2p_lo = 0 if self.exchange_bidir_same_layers else self.cross_layer
        n_deep = self.prompt_depth - s2p_lo
        if n_deep > 0:
            sketch2photo_net = CrossPromptAttention(hidden_size=p_dim, encoder_hidden_size=s_dim, num_attention_heads=8)

            attn_pooling_sketch = AttentionPooling(hidden_size=s_dim, num_attention_heads=8)
            attn_pooling_sketch_nets = _get_clones(attn_pooling_sketch, n_deep)

            # Built regardless of --exchange_query_from_target (build-then-discard,
            # same rationale as photo_proxy_token under --exchange_query_from_target)
            # so the RNG stream -- and therefore every module built afterwards --
            # stays identical whether or not the flag is on.
            sketch_proxy_token = _make_proxy_tokens(
                self.proxy_init, self.n_proxy, s_dim, dtype,
                [self.cross_prompts_sketch[i] for i in range(s2p_lo, self.prompt_depth)],
            )

            if build_exchange:
                self.sketch2photo_net = sketch2photo_net
                self.attn_pooling_sketch_nets = attn_pooling_sketch_nets
                # Under --exchange_query_from_target the query is derived from
                # cross_prompts_photo instead, so the free query token is
                # unused and must not sit in the optimizer (mirrors
                # photo_proxy_token's handling under --exchange_query_from_target).
                if not self.exchange_query_from_target:
                    self.sketch_proxy_token = sketch_proxy_token

            # Built LAST inside this block and only when the flag is on, same
            # rationale as sketch_query_proj above -- a run without it stays
            # bit-identical to before this feature existed.
            if build_exchange and self.exchange_query_from_target:
                self.photo_query_proj = nn.ModuleList(
                    [nn.Linear(p_dim, s_dim) for _ in range(n_deep)]
                )
        ######## Knowledge mapper end ########

        ######## NEW propagator (--propagator_sketch_queried), fully separate ########
        # Own instances only -- q_proj/pool/mapper_update never alias
        # attn_pooling_photo_nets/photo_proxy_token/photo2sketch_net above.
        # Nothing here is built (and no RNG is consumed) unless the flag is on.
        if self.propagator_sketch_queried and self.cross_layer > 0:
            L = self.cross_layer
            self.q_proj = nn.ModuleList([nn.Linear(p_dim, p_dim) for _ in range(L)])
            pool_proto = AttentionPooling(hidden_size=p_dim, num_attention_heads=8)
            self.pool = _get_clones(pool_proto, L)
            self.mapper_update = CrossPromptAttention(
                hidden_size=p_dim, encoder_hidden_size=p_dim, num_attention_heads=8)

            if self.propagator_gate_mode == 'zero_init':
                # See class-level design note: forward_delta() returns
                # `a + ffn(ln_2(a))`, two ADDITIVE branches, not one chain
                # ending in a single linear. Zeroing only ffn.c_proj leaves
                # `a` (the raw attn output, via nn.MultiheadAttention's own
                # internal out_proj) nonzero -- delta would NOT be exactly 0.
                # Zeroing BOTH attn.out_proj and ffn.c_proj makes delta == 0
                # for ANY input, exactly, regardless of q_proj/k_proj/v_proj/
                # c_fc's (still-random) init -- verified by
                # scripts/check_propagator_identity.py.
                nn.init.zeros_(self.mapper_update.attn.out_proj.weight)
                nn.init.zeros_(self.mapper_update.attn.out_proj.bias)
                nn.init.zeros_(self.mapper_update.ffn.c_proj.weight)
                nn.init.zeros_(self.mapper_update.ffn.c_proj.bias)
            elif self.propagator_gate_mode == 'learned':
                self.gamma = nn.Parameter(torch.zeros(L, dtype=dtype))

            if self.propagator_bottleneck_rank > 0:
                r = self.propagator_bottleneck_rank
                self.bottleneck_down = nn.Linear(p_dim, r, bias=False)
                self.bottleneck_up = nn.Linear(r, p_dim, bias=False)
        ######## NEW propagator end ########

        ######## PGT (--exchange_photo_generated) ########
        # Built only when the flag is on, so every other run keeps its RNG stream.
        if self.exchange_photo_generated:
            L = self.cross_layer
            pdt = self.cross_prompts_photo[0].dtype
            self.pgt_net = CrossPromptAttention(
                hidden_size=s_dim, encoder_hidden_size=p_dim, num_attention_heads=8)
            if self.pgt_source == 'const':
                pgt_const = torch.empty(L, n_ctx, p_dim, dtype=pdt)
                nn.init.normal_(pgt_const, std=0.02)
                self.pgt_const = nn.Parameter(pgt_const)
            elif self.pgt_source == 'init':
                # Layer 0 sits on CLIP's device (k-means centroids), the rest on
                # CPU at this point -- hence .cpu() before stacking.
                self.register_buffer('pgt_init_src', torch.stack(
                    [self.cross_prompts_photo[i].detach().cpu().clone() for i in range(L)]))
            r = self.pgt_residual_rank
            if r == -1:
                self.pgt_delta = nn.Parameter(torch.zeros(L, n_ctx, s_dim, dtype=pdt))
            elif r > 0:
                self.pgt_delta_a = nn.Parameter(torch.zeros(L, n_ctx, r, dtype=pdt))
                pgt_delta_b = torch.empty(r, s_dim, dtype=pdt)
                nn.init.normal_(pgt_delta_b, std=0.02)
                self.pgt_delta_b = nn.Parameter(pgt_delta_b)
            # The free sketch prompts of these layers are replaced in forward()
            # and would receive no gradient -- keep them out of the optimizer.
            for i in range(L):
                self.cross_prompts_sketch[i].requires_grad_(False)
        ######## PGT end ########

        ######## Linear-projection baseline (--exchange_linear_projection) ########
        if self.exchange_linear_projection and self.cross_layer > 0:
            # 'first' (LIN1): one Linear for layer 0 only; later layers keep their
            # own sketch prompt. 'all' (default): one per coupling layer.
            n_lin = 1 if self.linear_projection_layers == 'first' else self.cross_layer
            self.linear_proj = nn.ModuleList(
                [nn.Linear(p_dim, s_dim) for _ in range(n_lin)])
        ######## Linear-projection baseline end ########

        # --prompt_reparam separate: the photo branch gets its OWN block, built
        # last so every module above keeps the RNG stream of a run without it.
        if self.prompt_reparam == 'separate':
            self.photo_reparam_net = CrossPromptAttention(
                hidden_size=p_dim, encoder_hidden_size=p_dim, num_attention_heads=8)

        self._freeze_gradientless_params()

    def _draw_noise_source(self, device=None):
        """--exchange_noise_source: one [cross_layer, dim] draw, LayerNorm'd per row.

        Drawn on CPU from the dedicated generator (never the global stream), then
        moved. The parameter-free LayerNorm gives every row mean 0 / variance 1
        over the feature dim -- exactly the statistics of the real proxy, which
        is the output of AttentionPooling's ln_2 frozen at weight=1, bias=0.
        """
        z = torch.randn(self.cross_layer, self._noise_dim, generator=self._noise_gen, dtype=self.dtype)
        z = F.layer_norm(z, (self._noise_dim,))
        return z if device is None else z.to(device)

    def set_photo_text_source(self, fn):
        """--exchange_text_to_photo: callable returning text_prompt_photo.cross_prompts_text."""
        self._photo_text_source_fn = fn

    def set_lkp_text_source(self, fn):
        """--lkp_input_source text_sketch: fn() returns the per-layer text prompts
        (CustomCLIP's text_prompt_sketch.cross_prompts_text). Kept as a plain
        callable, NOT a submodule, so those parameters stay registered only
        under text_prompt_sketch (no duplicate names, no second optimizer slot)."""
        assert self.lkp_input_source == 'text_sketch'
        self._lkp_text_source_fn = fn

    def _freeze_gradientless_params(self):
        """Mark every parameter that provably cannot receive gradient as frozen.

        Companion to the --disable_exchange "clean ablation" above, for the flags
        where the module CANNOT simply be dropped: --exchange_detach_source /
        --exchange_self_source still CALL attn_pooling_photo_nets and feed its
        output into the Mapper (only .detach() cuts the gradient), and
        --sketch_self_refine_ln still applies ln_selfrefine to the k/v side.
        Deleting those modules would change the numerics, i.e. a different
        experiment -- so they stay in the graph, but requires_grad=False keeps
        them out of the optimizer and out of every "trainable params" count.

        Net effect across all flags: declared trainable == actually trained.
        """
        dead = []
        # --lkp_mean: the pooling modules are never assigned, nothing to freeze.
        # --exchange_noise_source behaves like --exchange_free_source (LKP not
        # called) and --exchange_init_source like --exchange_self_source (LKP
        # called on a constant, output detached).
        if (not self.disable_exchange) and self.cross_layer > 0 and not self.exchange_no_lkp \
                and not self.lkp_mean \
                and (self.exchange_detach_source
                                     or self.exchange_self_source
                                     or self.exchange_free_source
                                     or self.exchange_noise_source
                                     or self.exchange_init_source):
            # Output detached before the Mapper (src/hicropl.py:644-647), or the
            # module is bypassed entirely under --exchange_free_source. Guarded
            # by `not self.disable_exchange` to match the Sketch->Photo block
            # below: under --disable_exchange, attn_pooling_photo_nets/
            # photo_proxy_token are never ASSIGNED (build_exchange=False in
            # __init__), so referencing them here would raise AttributeError --
            # this combination is reachable via Mechanism B
            # (--enable_text_to_visual requires --disable_exchange) combined
            # with --exchange_detach_source, which is now a supported run.
            dead.append(self.attn_pooling_photo_nets)
            # photo_proxy_token (the free-parameter query) does not exist under
            # --exchange_query_from_target / --exchange_sketch_driven (the
            # query is derived from sketch instead) -- referencing it
            # unconditionally would raise AttributeError. sketch_query_proj is
            # its replacement there and must be frozen instead: it sits
            # strictly BEFORE the LKP output that --exchange_detach_source
            # detaches, so it provably cannot receive gradient either.
            if hasattr(self, 'photo_proxy_token'):
                dead.append(self.photo_proxy_token)
            if hasattr(self, 'sketch_query_proj'):
                dead.append(self.sketch_query_proj)
            if self.lkp_perceiver_refine:
                # Sits upstream of attn_pooling_photo_nets in the same chain --
                # --exchange_detach_source cuts the proxy AFTER both have run,
                # so neither can receive gradient. (--exchange_free_source
                # bypasses this whole chain and --exchange_self_source is not
                # combinable with --lkp_perceiver_refine, so this only fires
                # for --exchange_detach_source in practice.)
                dead.append(self.lkp_refine_photo_nets)
        if (not self.disable_exchange) and self.cross_layer > 0 and self.lkp_freeze_projections:
            # Asymmetric LKP: the pooling module stays in the graph (gradient still
            # flows THROUGH it into sketch_query_proj and the sketch prompt), only
            # its own weights stop training.
            dead.append(self.attn_pooling_photo_nets)
        n_deep = self.prompt_depth - (0 if self.exchange_bidir_same_layers else self.cross_layer)
        if (not self.disable_exchange) and n_deep > 0 and self.exchange_detach_source:
            # Same reasoning as the photo side: the sketch proxy is detached
            # before sketch2photo_net, so attn_pooling_sketch_nets and its
            # query source can never receive gradient. sketch_proxy_token does
            # not exist under --exchange_query_from_target (photo_query_proj
            # is its replacement there, same reasoning as sketch_query_proj on
            # the photo side).
            dead.append(self.attn_pooling_sketch_nets)
            if hasattr(self, 'sketch_proxy_token'):
                dead.append(self.sketch_proxy_token)
            if hasattr(self, 'photo_query_proj'):
                dead.append(self.photo_query_proj)
        if self.sketch_self_refine_ln:
            # Applied only on the k/v side, which is detached.
            dead.append(self.ln_selfrefine)
        if (not self.disable_exchange) and self.exchange_no_mapper:
            # Every layer in [0, cross_layer) has its sketch prompt REPLACED by
            # the broadcast photo proxy, and without a Mapper there is no query
            # path through which the replaced tensor could still receive
            # gradient -- unlike the full mechanism, where cross_prompts_sketch
            # is the Mapper's query. Those entries are therefore dead weight.
            for i in range(self.cross_layer):
                self.cross_prompts_sketch[i].requires_grad_(False)

        if self.exchange_linear_projection and self.linear_projection_detach and self.cross_layer > 0:
            # LIN1 / LINALL: the sketch prompt of every layer that has a Linear is
            # REPLACED by Linear(sg(P_photo)), so it never reaches the encoder.
            # Freezing it changes no number (it gets no gradient either way), it
            # only keeps declared == effective in the param log.
            for i in range(len(self.linear_proj)):
                self.cross_prompts_sketch[i].requires_grad_(False)

        for module in dead:
            for p in module.parameters():
                p.requires_grad_(False)

    def forward(self):
        # Local mutable copies -- entries get REPLACED here, never the stored
        # nn.Parameter itself, so gradients flow correctly into the mapper/LKP
        # networks (matches the original HiCroPL exactly; see class docstring).
        current_photo_prompts = list(self.cross_prompts_photo)
        current_sketch_prompts = list(self.cross_prompts_sketch)

        ######## Photo -> Sketch mapping (shallow layers [0, cross_layer)) ########
        if self.propagator_sketch_queried and self.cross_layer > 0:
            # NEW propagator -- fully separate from the block below (own
            # modules: q_proj/pool/mapper_update, no sharing with
            # attn_pooling_photo_nets/photo2sketch_net). __init__ asserts
            # --propagator_sketch_queried requires --disable_exchange False,
            # so without this `if`/`elif` split both this block and the old
            # one below would fire; `elif` is what keeps them mutually
            # exclusive at runtime.
            L = self.cross_layer
            Z = [current_sketch_prompts[l] for l in range(L)]   # list of [n_ctx, dim]
            Pp = [current_photo_prompts[l] for l in range(L)]

            r = []
            for l in range(L):
                q_l = self.q_proj[l](Z[l].mean(dim=0, keepdim=True))      # [1, dim]
                src_l = Pp[l].detach()                                     # read-only photo
                r.append(self.pool[l](q_l, src_l, src_l))                  # [1, dim]
            R = torch.cat(r, dim=0)                                        # [L, dim]

            if self.propagator_bottleneck_rank > 0:
                R = self.bottleneck_up(self.bottleneck_down(R))

            Q = torch.cat(Z, dim=0)                                        # [L*n_ctx, dim]
            delta = self.mapper_update.forward_delta(Q, R, R)              # no query residual

            if self.propagator_gate_mode == 'learned':
                gate = torch.tanh(self.gamma).repeat_interleave(self.n_ctx)[:, None]
                P_hat = Q + gate * delta
            else:
                # 'none' and 'zero_init' both use this formula -- they differ
                # only in mapper_update's init (see __init__), not in the
                # forward-time expression.
                P_hat = Q + delta

            updated_sketch_prompts = P_hat.view(L, self.n_ctx, -1)
            for i in range(L):
                current_sketch_prompts[i] = updated_sketch_prompts[i]
            # current_photo_prompts intentionally left untouched -- photo stays
            # read-only, exactly as documented for this propagator.
        elif self.exchange_linear_projection and self.cross_layer > 0:
            # MaPLe/CLIP-AT-style coupling: one Linear per layer, applied
            # per-token (nn.Linear broadcasts over n_ctx), REPLACES the
            # sketch prompt directly. No LKP, no attention, no query,
            # undetached (gradient flows both ways).
            # LIN1 builds a single Linear (layer 0); LINALL / default one per layer.
            for i in range(len(self.linear_proj)):
                src_i = current_photo_prompts[i]
                if self.linear_projection_detach:
                    src_i = src_i.detach()
                current_sketch_prompts[i] = self.linear_proj[i](src_i)
        elif not self.disable_exchange and self.cross_layer > 0:
            if self.exchange_sketch_driven:
                # (a) sketch-queried extraction: q_l = W_q^l . mean(Z_l), and
                # the photo prompts enter detached so photo stays read-only.
                proxy_tokens = []
                for i in range(self.cross_layer):
                    seed = current_sketch_prompts[i].mean(dim=0, keepdim=True)   # [1, d]
                    src_i = current_photo_prompts[i].detach()
                    proxy_tokens.append(self.attn_pooling_photo_nets[i](
                        token_query=self.sketch_query_proj[i](seed),
                        sequence_key=src_i,
                        sequence_value=src_i,
                    ))
                proxy_photo_flat = torch.cat(proxy_tokens, dim=0)                # [L, d]

                # (b) gated delta injection. forward_delta drops the Mapper's
                # own query residual, so `delta` is a pure update and
                # tanh(gamma)=0 at init makes this an exact identity.
                sketch_flat = torch.cat(
                    [current_sketch_prompts[i] for i in range(self.cross_layer)], dim=0
                )                                                                # [L*n_ctx, d]
                delta = self.photo2sketch_net.forward_delta(
                    sketch_flat, proxy_photo_flat, proxy_photo_flat)
                gate = torch.tanh(self.exchange_gamma).repeat_interleave(self.n_ctx)[:, None]
                updated_sketch_prompts = (sketch_flat + gate * delta).view(
                    self.cross_layer, self.n_ctx, -1)
                for i in range(self.cross_layer):
                    current_sketch_prompts[i] = updated_sketch_prompts[i]
            elif self.exchange_sketch_retrieval:
                # Per-token retrieval, no compression: query = the sketch
                # prompt of this layer ITSELF (all n_ctx rows), not a single
                # proxy summary. AttentionPooling's own residual
                # (token_query + attn(...)) means each output row already
                # blends this token's own identity with whatever it pulled
                # from photo -- output shape stays [n_ctx, dim] per layer.
                proxy_tokens = []
                for i in range(self.cross_layer):
                    src_i = current_photo_prompts[i].detach()
                    proxy_tokens.append(self.attn_pooling_photo_nets[i](
                        token_query=current_sketch_prompts[i],
                        sequence_key=src_i,
                        sequence_value=src_i,
                    ))
                proxy_photo_flat = torch.cat(proxy_tokens, dim=0)   # [cross_layer*n_ctx, dim]
            elif self.exchange_no_lkp:
                # Mapper-only ablation: NO compression. The raw photo prompts of
                # every layer in the range go to photo2sketch_net as k/v, so the
                # Mapper sees cross_layer * n_ctx tokens instead of cross_layer
                # proxies. Isolates what the LKP's per-layer compression buys.
                proxy_photo_flat = torch.cat(
                    [current_photo_prompts[i] for i in range(self.cross_layer)], dim=0
                )
                if self.exchange_detach_source:
                    proxy_photo_flat = proxy_photo_flat.detach()
            elif self.exchange_free_source:
                # Branch B: source k/v is an independent learned parameter,
                # unrelated to photo -- attn_pooling_photo is skipped entirely
                # (its output would be discarded anyway).
                proxy_photo_flat = self.free_source
            elif self.exchange_noise_source:
                # c4cc Q1 / Bmg8 Q1: k/v = noise with the real proxy's per-row
                # statistics. Fresh draw per training step; the fixed buffer in
                # eval, so the sketch prompts are still computed once.
                if self.training:
                    proxy_photo_flat = self._draw_noise_source(
                        device=self.cross_prompts_photo[0].device)
                else:
                    proxy_photo_flat = self.noise_source_eval
            else:
                # Control experiment: same LKP module (attn_pooling_photo_nets),
                # same photo_proxy_token query, but the sequence fed in is
                # cross_prompts_sketch[i] instead of cross_prompts_photo[i] --
                # no photo tensor enters this block at all when self_source is on.
                if self.exchange_self_source:
                    pooling_source = current_sketch_prompts
                elif self.exchange_init_source:
                    # Frozen snapshot of the photo prompts at init (buffer).
                    pooling_source = list(self.photo_init_snapshot)
                elif self.lkp_input_source == 'noise':
                    if self.training:
                        z = torch.randn(self._lkp_in_shape, generator=self._lkp_in_gen,
                                        dtype=self.dtype).to(self.cross_prompts_photo[0].device)
                    else:
                        z = self.lkp_input_noise_eval
                    pooling_source = list(z)
                elif self.lkp_input_source == 'param':
                    pooling_source = list(self.lkp_input_param if self.lkp_input_learn
                                          else self.lkp_input_const)
                elif self.lkp_input_source == 'zeros':
                    pooling_source = list(self.lkp_input_zeros)
                elif self.lkp_input_source == 'text_sketch':
                    assert self._lkp_text_source_fn is not None, \
                        "--lkp_input_source text_sketch: set_lkp_text_source() was never called"
                    pooling_source = list(self._lkp_text_source_fn())
                    assert len(pooling_source) >= self.cross_layer \
                        and pooling_source[0].dim() == 2, \
                        f"text prompts: need >= {self.cross_layer} layers of [n_ctx, dim], got " \
                        f"{len(pooling_source)} x {tuple(pooling_source[0].shape)}"
                else:
                    pooling_source = current_photo_prompts
                # --exchange_query_from_target cuts at the LKP INPUT by default
                # (photo stays read-only, LKP keeps learning) -- same placement
                # as --exchange_detach_lkp_input, just implied rather than
                # requiring the user to also pass that flag. Overridden off by
                # --exchange_query_from_target_no_detach (photo becomes NOT
                # read-only: sketch-side loss reaches cross_prompts_photo) OR
                # by --exchange_detach_source, which moves the cut to the LKP
                # OUTPUT instead (below) and freezes the LKP -- reproducing the
                # original --exchange_detach_source semantics with a
                # sketch-derived query.
                detach_input = self.exchange_detach_lkp_input or (
                    self.exchange_query_from_target and not self.exchange_query_from_target_no_detach
                    and not self.exchange_detach_source)
                proxy_photo_tokens = []
                for i in range(self.cross_layer):
                    # Input-side cut: the LKP still sits in the graph and still
                    # receives gradient; only the path further back into
                    # cross_prompts_photo is severed.
                    src_i = pooling_source[i].detach() if detach_input else pooling_source[i]
                    if self.lkp_perceiver_refine:
                        # Perceiver-style: let the n_ctx raw tokens attend to
                        # each other (de-duplicate/surface distinctive content)
                        # BEFORE the query compresses them, instead of the
                        # query distilling directly from raw, un-mixed tokens.
                        src_i = self.lkp_refine_photo_nets[i](src_i)
                    if self.lkp_mean:
                        # 5QT2 Q1: plain mean over the n_ctx tokens, [1, dim].
                        # (options.py rules out every flag that would also need
                        # a query below, so skipping it here is safe.)
                        proxy_photo_tokens.append(src_i.mean(dim=0, keepdim=True))
                        continue
                    if self.exchange_query_from_target:
                        # Sketch decides what to pull from photo: query is
                        # derived from THIS layer's own current sketch prompt,
                        # not a free parameter.
                        query_i = self.sketch_query_proj[i](
                            current_sketch_prompts[i].mean(dim=0, keepdim=True))
                    else:
                        query_i = self.photo_proxy_token[i]
                    photo_proxy_token = self.attn_pooling_photo_nets[i](
                        token_query=query_i,
                        sequence_key=src_i,
                        sequence_value=src_i,
                    )
                    proxy_photo_tokens.append(photo_proxy_token)
                proxy_photo_prompts = torch.cat(proxy_photo_tokens, dim=0)
                proxy_photo_flat = proxy_photo_prompts.view(-1, proxy_photo_prompts.shape[-1])
                if (self.exchange_detach_source and not self.lkp_input_learn) \
                        or self.exchange_self_source or self.exchange_init_source:
                    # Branch A (or self_source / init_source control): same
                    # numeric value, gradient cut before the Mapper.
                    # --lkp_input_learn skips the cut: the LKP stays frozen (see
                    # _freeze_gradientless_params), only lkp_input_param trains.
                    proxy_photo_flat = proxy_photo_flat.detach()
                if self.exchange_bottleneck_rank > 0:
                    # R -> W_down -> W_up -> R_hat, replacing R as the Mapper's
                    # k/v. No gate protects this (--exchange_query_from_target
                    # has none), but none is needed: identity at step 0 is
                    # already not preserved on this path (photo2sketch_net's
                    # own linear_q is randomly initialised regardless), so this
                    # bottleneck does not newly break anything that was intact.
                    proxy_photo_flat = self.exchange_bottleneck_up(
                        self.exchange_bottleneck_down(proxy_photo_flat))

            if self.exchange_sketch_driven:
                # Already applied its own gated update above; the Mapper-call
                # block below must not run a second time.
                pass
            elif self.exchange_no_mapper:
                # LKP-only ablation: no photo2sketch_net at all. Layer i's proxy
                # (shape [1, dim], n_proxy==1 is asserted in __init__) is
                # broadcast to the layer's n_ctx positions and REPLACES the
                # sketch prompt there -- the same update rule as the full
                # mechanism, so the two are directly comparable.
                #
                # Consequence: cross_prompts_sketch[0:cross_layer] no longer
                # reaches the encoder and can receive no gradient (there is no
                # Mapper query path left to carry one). __init__ freezes exactly
                # those entries so declared trainable == actually trained.
                updated_sketch_prompts = [
                    proxy_photo_flat[i:i + 1].expand(self.n_ctx, -1)
                    for i in range(self.cross_layer)
                ]
            elif self.mapper_single_scale:
                # Single-scale: same photo2sketch_net module, same query per
                # layer, but key/value restricted to that layer's own proxy
                # p~^i only (shape [1, dim]) -- no cross-layer proxy scope.
                updated_sketch_prompts = []
                for i in range(self.cross_layer):
                    layer_kv = proxy_photo_flat[i:i + 1]  # [1, dim]
                    updated_sketch_prompts.append(
                        self.photo2sketch_net(current_sketch_prompts[i], layer_kv, layer_kv)
                    )
            else:
                sketch_prompts_range = torch.cat(
                    [current_sketch_prompts[i].unsqueeze(0) for i in range(self.cross_layer)], dim=0
                )
                sketch_prompts_flat = sketch_prompts_range.view(-1, sketch_prompts_range.shape[-1])

                updated_sketch_prompts = self.photo2sketch_net(sketch_prompts_flat, proxy_photo_flat, proxy_photo_flat)
                updated_sketch_prompts = updated_sketch_prompts.view(
                    self.cross_layer, -1, updated_sketch_prompts.shape[-1]
                )
            if not self.exchange_sketch_driven:
                for i in range(self.cross_layer):
                    current_sketch_prompts[i] = updated_sketch_prompts[i]
        elif self.sketch_self_refine and self.cross_layer > 0:
            # Run C: photo2sketch_net as a per-layer self-attention refine,
            # q=sk (undetached), k=v=sk.detach() -- no LKP, no proxy, no
            # normalization, nothing from photo. photo2sketch_net still sits
            # in the forward graph and receives real gradient (via q), unlike
            # plain --disable_exchange where it is idle/dead weight.
            for i in range(self.cross_layer):
                sk = current_sketch_prompts[i]
                current_sketch_prompts[i] = self.photo2sketch_net(sk, sk.detach(), sk.detach())
        elif self.sketch_self_refine_ln and self.cross_layer > 0:
            # Run D: same as Run C, but k/v = LayerNorm(sk).detach() --
            # normalization added on the k/v side only, still detached, still
            # no compression (no LKP/proxy).
            for i in range(self.cross_layer):
                sk = current_sketch_prompts[i]
                sk_kv = self.ln_selfrefine(sk).detach()
                current_sketch_prompts[i] = self.photo2sketch_net(sk, sk_kv, sk_kv)
        elif self.prompt_reparam != 'none' and self.cross_layer > 0:
            # --prompt_reparam: Phi(x) = net(x, x.detach(), x.detach()) per layer,
            # one net shared across layers (and across domains under 'shared').
            for i in range(self.cross_layer):
                sk = current_sketch_prompts[i]
                current_sketch_prompts[i] = self.photo2sketch_net(sk, sk.detach(), sk.detach())
            if self.prompt_reparam in ('separate', 'shared'):
                for i in range(self.cross_layer):
                    ph = current_photo_prompts[i]
                    if self.prompt_reparam == 'separate':
                        current_photo_prompts[i] = self.photo_reparam_net(ph, ph.detach(), ph.detach())
                    elif self.reparam_block_photo_grad:
                        # Same Phi, but its weights are detached on the photo path:
                        # the photo loss still trains the photo prompt, never Phi.
                        frozen = {n: p.detach() for n, p in self.photo2sketch_net.named_parameters()}
                        current_photo_prompts[i] = torch.func.functional_call(
                            self.photo2sketch_net, frozen, (ph, ph.detach(), ph.detach()))
                    else:
                        current_photo_prompts[i] = self.photo2sketch_net(ph, ph.detach(), ph.detach())
        ######## Photo -> Sketch end ########

        ######## TEXT2VIS photo side (--exchange_text_to_photo) ########
        if self.exchange_text_to_photo:
            assert self._photo_text_source_fn is not None, \
                "--exchange_text_to_photo: set_photo_text_source() was never called"
            text_src = list(self._photo_text_source_fn())
            proxy_tp = []
            for i in range(self.prompt_depth):
                # Query from the TARGET (photo), k/v = photo text prompt, sg at the
                # LKP input -- same rule as the sketch side (text_sketch under B4).
                q_i = self.photo_query_proj_text[i](current_photo_prompts[i].mean(dim=0, keepdim=True))
                src_i = text_src[i].detach()
                proxy_tp.append(self.attn_pooling_textp_nets[i](
                    token_query=q_i, sequence_key=src_i, sequence_value=src_i))
            proxy_tp = torch.cat(proxy_tp, dim=0)
            photo_flat = torch.cat([current_photo_prompts[i] for i in range(self.prompt_depth)], dim=0)
            upd = self.text2photo_net(photo_flat, proxy_tp, proxy_tp).view(self.prompt_depth, self.n_ctx, -1)
            for i in range(self.prompt_depth):
                current_photo_prompts[i] = upd[i]
        ######## TEXT2VIS photo side end ########

        ######## Sketch -> Photo mapping (deep layers [cross_layer, prompt_depth)) ########
        # --exchange_bidir_same_layers: this block covers [0, prompt_depth) too, and
        # reads the sketch prompts as they were BEFORE the Photo->Sketch update
        # (self.cross_prompts_sketch), so neither direction sees the other's output.
        s2p_lo = 0 if self.exchange_bidir_same_layers else self.cross_layer
        n_deep = self.prompt_depth - s2p_lo
        if not self.disable_exchange and n_deep > 0:
            # Mirror of the --exchange_query_from_target input-side cut on the
            # Photo->Sketch side: by default the LKP INPUT is detached (sketch
            # stays read-only, LKP keeps learning), overridden off by
            # --exchange_query_from_target_no_detach, or moved to the LKP
            # OUTPUT (below, existing --exchange_detach_source handling) which
            # freezes both the LKP and photo_query_proj instead.
            target_detach_input = self.exchange_query_from_target and (
                self.exchange_detach_lkp_input or (
                    not self.exchange_query_from_target_no_detach
                    and not self.exchange_detach_source))
            proxy_sketch_tokens = []
            for i in range(s2p_lo, self.prompt_depth):
                j = i - s2p_lo
                sk_src = self.cross_prompts_sketch[i] if self.exchange_bidir_same_layers \
                    else current_sketch_prompts[i]
                if self.exchange_query_from_target:
                    # Symmetric to --exchange_query_from_target: the LKP query
                    # comes from the domain being updated (photo here) instead
                    # of the free parameter sketch_proxy_token.
                    seed = current_photo_prompts[i].mean(dim=0, keepdim=True)
                    query_j = self.photo_query_proj[j](seed)
                    key_val = sk_src.detach() if target_detach_input else sk_src
                else:
                    query_j = self.sketch_proxy_token[j]
                    key_val = current_sketch_prompts[i]
                sketch_proxy_token = self.attn_pooling_sketch_nets[j](
                    token_query=query_j,
                    sequence_key=key_val,
                    sequence_value=key_val,
                )
                proxy_sketch_tokens.append(sketch_proxy_token)
            proxy_sketch_prompts = torch.cat(proxy_sketch_tokens, dim=0)

            photo_prompts_range = torch.cat(
                [current_photo_prompts[i].unsqueeze(0) for i in range(s2p_lo, self.prompt_depth)], dim=0
            )
            photo_prompts_flat = photo_prompts_range.view(-1, photo_prompts_range.shape[-1])
            proxy_sketch_flat = proxy_sketch_prompts.view(-1, proxy_sketch_prompts.shape[-1])
            if self.exchange_detach_source:
                # Mirror of the Photo->Sketch block above. --exchange_detach_source
                # means "cut the gradient into whichever branch is acting as the
                # SOURCE", so it has to fire here too -- otherwise the flag would
                # silently mean different things at different --cross_layer values
                # and the three direction variants (P->S at cross_layer=depth,
                # S->P at 0, both in between) would differ in trainable capacity
                # by the whole sketch-side LKP rather than in direction alone.
                proxy_sketch_flat = proxy_sketch_flat.detach()

            updated_photo_prompts = self.sketch2photo_net(photo_prompts_flat, proxy_sketch_flat, proxy_sketch_flat)
            updated_photo_prompts = updated_photo_prompts.view(
                n_deep, -1, updated_photo_prompts.shape[-1]
            )
            for i in range(s2p_lo, self.prompt_depth):
                current_photo_prompts[i] = updated_photo_prompts[i - s2p_lo]
        ######## Sketch -> Photo end ########

        ######## PGT: sketch prompts generated from photo prompts ########
        if self.exchange_photo_generated:
            L = self.cross_layer
            for i in range(L):
                if self.pgt_source == 'photo':
                    src = current_photo_prompts[i].detach()
                elif self.pgt_source == 'perm':
                    src = current_photo_prompts[L - 1 - i].detach()
                elif self.pgt_source == 'init':
                    src = self.pgt_init_src[i]
                else:  # const
                    src = self.pgt_const[i]
                out = self.pgt_net(src, src, src)
                if self.pgt_residual_rank == -1:
                    out = out + self.pgt_delta[i]
                elif self.pgt_residual_rank > 0:
                    out = out + self.pgt_delta_a[i] @ self.pgt_delta_b
                current_sketch_prompts[i] = out
        ######## PGT end ########

        cross_prompts_photo_deeper = [current_photo_prompts[i] for i in range(1, len(current_photo_prompts))]
        cross_prompts_sketch_deeper = [current_sketch_prompts[i] for i in range(1, len(current_sketch_prompts))]

        return (
            current_photo_prompts[0],
            current_sketch_prompts[0],
            cross_prompts_photo_deeper,
            cross_prompts_sketch_deeper,
        )


def _build_description_prompts(raw_names, clean_names, descriptions, desc_pos, n_ctx,
                               with_placeholder=True):
    """Assemble the description prompt string for every class, budget-checked.

    With `with_placeholder=True` the string starts with `n_ctx` "X" tokens. They
    are LOAD-BEARING, not decoration: SimpleTextPromptLearner drops
    embedding[:, 1:1+n_ctx] and puts the learnable ctx there, so whatever sits in
    that window is deleted. Without the padding, ctx would erase the first words
    of the description instead.

    With `with_placeholder=False` the same sentence is built WITHOUT them, for
    the prompt-free tower (clip_aug.encode_text): no ctx is ever substituted
    there, so literal "x x x" would be fed to the encoder as content.

    Budget: 1(SOS) + n_ctx + L_d + L_cls + 1(EOT) <= 77 (the placeholder term
    drops out in the prompt-free variant). Checked with the raw tokenizer (no
    length cap) BEFORE clip.tokenize is called, because
    clip.tokenize(truncate=False) raises a bare RuntimeError naming no class.
    """
    from src.clip.clip import _tokenizer

    if desc_pos not in ('V1', 'V2'):
        raise ValueError(f"desc_pos must be 'V1' or 'V2', got {desc_pos!r}")
    placeholder = (" ".join(["X"] * n_ctx) + " ") if with_placeholder else ""

    prompts, offenders = [], []
    for raw, clean in zip(raw_names, clean_names):
        d = descriptions[raw].strip().rstrip(".").lower()
        if desc_pos == 'V1':
            prompt = f"{placeholder}{d}, a {clean}."
        else:
            prompt = f"{placeholder}a {clean}, {d}."
        n_total = 2 + len(_tokenizer.encode(prompt))   # + SOS + EOT
        if n_total > 77:
            offenders.append((raw, len(_tokenizer.encode(d)),
                              len(_tokenizer.encode(f"a {clean}.")), n_total))
        prompts.append(prompt)

    if offenders:
        rows = "\n".join(
            f"    {name}: L_d={ld} L_cls={lc} -> 1 + {n_ctx} + L_d + L_cls + 1 = {tot} > 77"
            for name, ld, lc, tot in offenders
        )
        raise ValueError(
            f"{len(offenders)} class(es) do not fit CLIP's 77-token context at "
            f"n_ctx={n_ctx}, desc_pos={desc_pos}:\n{rows}\n"
            f"Shorten those descriptions or lower n_ctx."
        )
    return prompts


class SimpleTextPromptLearner(nn.Module):
    """Minimal text-only prompt learner: prepares tokenized prompts and text prompt tensors.

    Matches the outputs needed by TextEncoder but does not perform cross-modal mapping.
    """

    def __init__(self, cfg, classnames, clip_model, descriptions=None, desc_pos="V1",
                 text_variant="template"):
        super().__init__()
        n_cls = len(classnames)
        self.prompt_depth = getattr(cfg, 'prompt_depth', 9)
        n_ctx = getattr(cfg, 'n_ctx', 4)
        ctx_init = getattr(cfg, 'ctx_init', "a photo of a")
        dtype = clip_model.dtype

        ctx_dim = clip_model.ln_final.weight.shape[0]

        # initialize context vectors
        if ctx_init and (n_ctx) <= 4:
            from src.clip import clip as _clip
            prompt = _clip.tokenize(ctx_init.replace("_", " "))
            prompt = prompt.to(clip_model.token_embedding.weight.device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init.replace("_", " ")
        else:
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        self.ctx = nn.Parameter(ctx_vectors)
        cross_prompts_text = nn.ParameterList([self.ctx] + [nn.Parameter(torch.empty(n_ctx, ctx_dim, dtype=dtype)) for _ in range(self.prompt_depth - 1)])
        for p in cross_prompts_text[1:]:
            nn.init.normal_(p, std=0.02)
        self.cross_prompts_text = cross_prompts_text

        # P2: the branch above drops ctx_init SILENTLY when n_ctx > 4 (see the
        # `if ctx_init and (n_ctx) <= 4` condition earlier in this __init__).
        # Warn only -- behaviour deliberately left as it is.
        if ctx_init and n_ctx > 4:
            print(f"[WARN] SimpleTextPromptLearner: ctx_init={ctx_init!r} is IGNORED because "
                  f"n_ctx={n_ctx} > 4. ctx falls back to normal(std=0.02) init and the prompt "
                  f"prefix becomes {' '.join(['X'] * n_ctx)!r}. Behaviour unchanged.")

        # register token prefix/suffix buffers for class prompts
        #
        # All THREE buffers below are derived from the same `prompts` list. They
        # must stay in sync: token_prefix/token_suffix feed the embedding that
        # goes into the encoder, while tokenized_prompts is what TextEncoder
        # runs argmax over to locate EOT for pooling. Regenerating one without
        # the others produces a valid-shaped tensor pooled at the wrong
        # position -- no exception, just a wrong feature (see the P1 assert).
        raw_names = list(classnames)   # keys exactly as they appear in the JSON
        classnames = [name.replace("_", " ") for name in classnames]
        from src.clip import clip as _clip

        def _register(prompts, tag):
            """Build the three co-dependent buffers for one prompt sequence."""
            tokenized = torch.cat([_clip.tokenize(p, truncate=True) for p in prompts]).to(
                clip_model.token_embedding.weight.device)
            with torch.no_grad():
                emb = clip_model.token_embedding(tokenized).type(dtype)
            self.register_buffer(f"token_prefix{tag}", emb[:, :1, :])
            self.register_buffer(f"token_suffix{tag}", emb[:, 1 + n_ctx:, :])
            self.register_buffer(f"tokenized_prompts{tag}", tokenized)
            # P1: EOT must be the last real token, because TextEncoder pools at
            # tokenized_prompts.argmax(-1) and that index is only the EOT
            # position while this holds. A stale buffer fails here instead of
            # silently pooling mid-sentence.
            eot_idx = tokenized.argmax(dim=-1)
            n_real = (tokenized != 0).sum(dim=-1) - 1
            assert torch.equal(eot_idx, n_real), (
                f"P1{tag}: tokenized_prompts.argmax(-1) is not the last non-pad position -- the "
                f"buffer does not describe the strings it was built from. "
                f"argmax={eot_idx[:5].tolist()} vs last-real={n_real[:5].tolist()}"
            )
            return tokenized

        def _check_placeholder_window(tokenized, tag):
            """P8: positions 1..n_ctx must be placeholders, never real content.

            That slice is dropped and replaced by ctx, so anything meaningful
            sitting there is silently deleted -- no shape check would notice.
            """
            from src.clip.clip import _tokenizer
            x_id = _tokenizer.encode("X")[0]
            window = tokenized[:, 1:1 + n_ctx]
            bad = (window != x_id).any(dim=-1).nonzero().flatten()
            assert bad.numel() == 0, (
                f"P8{tag}: {bad.numel()} prompt(s) do not start with {n_ctx} 'X' placeholders, "
                f"so ctx would overwrite real content. First offender: "
                f"{raw_names[int(bad[0])]!r} -> window ids {window[int(bad[0])].tolist()} "
                f"(expected all {x_id})"
            )

        # -- Two sequences, chosen by --text_variant --------------------------
        #   ce  : the sequence whose feature feeds L_ce. Always carries ctx.
        #   aux : the optional second sequence, target of loss_text.
        #
        #   template     ce = "T C."                       aux = none
        #   desc_only    ce = "P D, a C."                  aux = none
        #   desc_sep     ce = "T C."                       aux = "D, a C."   (no P: the
        #                                                   vanilla tower has no ctx to
        #                                                   overwrite it, so literal
        #                                                   "x x x" would be read as text)
        #   desc_shared  ce = "T C."                       aux = "P D, a C."
        self.text_variant = text_variant
        self.has_descriptions = descriptions is not None
        template_prompts = [prompt_prefix + " " + name + "." for name in classnames]

        if text_variant == 'desc_only':
            if descriptions is None:
                raise ValueError("text_variant='desc_only' requires descriptions")
            ce_tokenized = _register(
                _build_description_prompts(raw_names, classnames, descriptions, desc_pos, n_ctx),
                "")
            _check_placeholder_window(ce_tokenized, "/ce")
        else:
            _register(template_prompts, "")

        self.has_aux = text_variant in ('desc_sep', 'desc_shared')
        if self.has_aux:
            if descriptions is None:
                raise ValueError(f"text_variant={text_variant!r} requires descriptions")
            # desc_shared rides the main encoder (ctx substituted) -> needs the
            # placeholders; desc_sep rides a prompt-free tower -> must not have them.
            with_ph = (text_variant == 'desc_shared')
            aux_tokenized = _register(
                _build_description_prompts(raw_names, classnames, descriptions, desc_pos, n_ctx,
                                           with_placeholder=with_ph),
                "_aux")
            if with_ph:
                _check_placeholder_window(aux_tokenized, "/aux")

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]
            ctx = ctx[label]  # Select ctx by label to match batch dimension
        return torch.cat([prefix, ctx, suffix], dim=1)

    def _expanded_ctx(self, n_rows):
        ctx = self.cross_prompts_text[0]
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(n_rows, -1, -1)
        return ctx

    def forward(self, label=None):
        ctx = self._expanded_ctx(self.tokenized_prompts.shape[0])
        text_input = self.construct_prompts(ctx, self.token_prefix, self.token_suffix, label=label)
        cross_prompts_text_deeper = [self.cross_prompts_text[i] for i in range(1, len(self.cross_prompts_text))]
        return text_input, cross_prompts_text_deeper

    def forward_aux(self, label=None):
        """Embedding sequence for the auxiliary branch, or None if unused.

        Only meaningful for text_variant='desc_shared', where the sequence rides
        the MAIN encoder: it reuses `self.cross_prompts_text[0]` -- the SAME
        learnable context tensor the L_ce sequence gets, not a copy -- and the
        caller passes the deep prompts it already has from forward(), so the
        learner is never invoked twice.

        For 'desc_sep' the auxiliary sequence goes through a prompt-free tower,
        which consumes `tokenized_prompts_aux` directly and never calls this.
        """
        if not self.has_aux or self.text_variant != 'desc_shared':
            return None
        ctx = self._expanded_ctx(self.tokenized_prompts_aux.shape[0])
        return self.construct_prompts(ctx, self.token_prefix_aux, self.token_suffix_aux,
                                      label=label)


class VisualEncoder(nn.Module):
    """Wraps CLIP VisionTransformer_HiCroPL for deep prompt injection.
    
    Delegates directly to VisionTransformer_HiCroPL.forward(x, img_prompts,
    cross_prompts_visual_deeper).
    """

    def __init__(self, clip_model):
        super().__init__()
        self.vit = clip_model.visual  # VisionTransformer_HiCroPL
        self.dtype = clip_model.dtype

    def forward(self, image, first_visual_prompt, deeper_visual_prompts):
        """
        Args:
            image: [B, 3, 224, 224]
            first_visual_prompt: [n_ctx, v_dim] - shallow prompt for layer 0
            deeper_visual_prompts: list of L-1 tensors [n_ctx, v_dim] for layers 1..L-1
        Returns:
            [B, embed_dim] - image features
        """
        return self.vit(image.type(self.dtype), first_visual_prompt, deeper_visual_prompts)

    