import argparse

parser = argparse.ArgumentParser(description='Sketch-based OD')

parser.add_argument('--exp_name', type=str, default='LN_prompt')
parser.add_argument('--seed', type=int, default=42,
                    help='Global seed (pl.seed_everything + the DataLoader generator). Default 42 = '
                         'the value that used to be hard-coded, so a run without this flag is '
                         'bit-identical to before. Any other value appends "_s<seed>" to --exp_name '
                         '(unless it already ends with it), so runs that differ only in seed never '
                         'share a saved_models/ or tb_logs/ directory -- the trainer resumes from '
                         'saved_models/<exp_name>/last.ckpt when it exists.')

# --------------------
# DataLoader Options
# --------------------

# Path to 'Sketchy' folder holding Sketch_extended dataset. It should have 2 folders named 'sketch' and 'photo'.
parser.add_argument('--dataset', type=str, default='sketchy_1',
                    choices=['sketchy_1', 'sketchy_2', 'tuberlin', 'quickdraw'],
                    help='Dataset name: sketchy_1, sketchy_2, tuberlin, or quickdraw')
parser.add_argument('--data_dir', type=str, default='/isize2/sain/data/Sketchy/')
parser.add_argument('--max_size', type=int, default=224)
parser.add_argument('--nclass', type=int, default=10)
parser.add_argument('--data_split', type=float, default=-1.0)
parser.add_argument('--dev_split', type=int, default=0,
                    help='Hold out this many SEEN classes (fixed choice, independent of --seed) as '
                         'pseudo-unseen validation classes: training excludes them and validation / '
                         'checkpoint selection runs on them INSTEAD of the test classes. For design '
                         'decisions; its numbers are not comparable to the ZS-SBIR benchmark. '
                         '0 (default) = off.')
parser.add_argument('--save_final', action='store_true',
                    help='Also save the weights after the last epoch to '
                         'saved_models/<exp_name>/final/ (default: best epoch only).')
parser.add_argument('--gzs_eval', action='store_true',
                    help='NON-STANDARD GZS eval (kept for backward compat, prefer --eval_mode_gzs): '
                         'mix a fixed, hand-picked SEEN-class subset '
                         '(GENERALIZED_CLASSES in src/dataset_retrieval.py, keyed by --dataset) '
                         'into the ValidDataset (sketch AND photo) gallery/query on top of the '
                         'unseen classes. Mutually exclusive with --eval_mode_gzs.')
parser.add_argument('--eval_mode_gzs', action='store_true',
                    help='Standard GZS-SBIR protocol: gallery = P^s (ALL seen-class train photos, '
                         'no subsampling) union P^u_test (the existing unseen-class photo gallery, '
                         'unchanged). Query stays S^u_test (unseen sketches only, unchanged) -- only '
                         'the photo gallery grows. Seen-class gallery images share no label with any '
                         'query, so they only ever act as distractors, never positives. Off by '
                         'default (identical to plain ZS-SBIR). Mutually exclusive with --gzs_eval '
                         'and --cross_dataset_eval.')
parser.add_argument('--eval_mode_gzs_ocean', action='store_true',
                    help='OCEAN (Zhu et al., ICME 2020, "Ocean: A Dual Learning Approach For '
                         'Generalized Zero-Shot Sketch-Based Image Retrieval") GZS-SBIR protocol -- '
                         'reproduces Table 1\'s "Test classes (GZS-SBIR)" counts exactly (Sketchy 30, '
                         'TU-Berlin 36). C^g = C^u union round(0.2 * |C^u|) randomly chosen WHOLE seen '
                         'classes (fixed seed 42, identical pick shared by the sketch and photo '
                         'instances); the test set D^g = {X^g, Y^g} is drawn from C^g for BOTH query '
                         '(sketch) and gallery (photo) -- unlike --eval_mode_gzs, seen-class sketches '
                         'ARE part of the query here, not just distractors in the gallery. Every image '
                         'of the selected extra seen classes is included (no per-image sampling). '
                         'Mutually exclusive with --eval_mode_gzs, --gzs_eval and --cross_dataset_eval.')
parser.add_argument('--eval_mode_gzs_drclip', action='store_true',
                    help='Dr. CLIP (Li et al., ACM MM 2024, "Dr. CLIP: CLIP-Driven Universal '
                         'Framework for Zero-Shot Sketch Image Retrieval") GZS-SBIR protocol -- '
                         'reproduces its Table 1 "Testing classes" exactly (Sketchy-G 42, '
                         'TU-Berlin-G 74). Same mechanism as --eval_mode_gzs_ocean (whole extra SEEN '
                         'classes join C^g; both query and gallery drawn from C^g) but the 20% is a '
                         'fraction of |C^s| (seen classes) instead of |C^u|: "the images of 20%% of '
                         'the seen categories in the training set were augmented into the test set". '
                         'Mutually exclusive with --eval_mode_gzs_ocean, --eval_mode_gzs, --gzs_eval '
                         'and --cross_dataset_eval.')
parser.add_argument('--gzs_seen_frac', type=float, default=1.0,
                    help='DEBUG ONLY, no effect unless --eval_mode_gzs is set. Fraction of P^s '
                         '(seen-class gallery photos) to actually load, sampled deterministically '
                         '(fixed seed) per seen class. Default 1.0 = full P^s, the correct GZS-SBIR '
                         'protocol -- this is the only setting whose numbers are valid to report or '
                         'compare. A value < 1.0 (e.g. 0.2) exists purely to speed up smoke-testing '
                         'the eval loop before a real run; mAP/P@k from such a run are NOT comparable '
                         'to any full-P^s result and must not be reported as GZS-SBIR numbers.')
parser.add_argument('--cross_dataset_eval', action='store_true',
                    help='Across-dataset ZS-SBIR: train on --dataset (e.g. sketchy) using ALL of '
                         'its categories (no within-dataset unseen holdout), and evaluate on a '
                         'different dataset entirely (--eval_dataset / --eval_data_dir), which is '
                         'fully unseen since its categories never appeared during training. '
                         'Mutually exclusive with --gzs_eval.')
parser.add_argument('--eval_dataset', type=str, default=None, choices=['tuberlin', 'quickdraw'],
                    help='Target dataset for --cross_dataset_eval. Selects the map_k/P@k '
                         'convention used for that dataset in on_validation_epoch_end.')
parser.add_argument('--eval_data_dir', type=str, default=None,
                    help='Root directory of --eval_dataset for --cross_dataset_eval (must contain '
                         '"sketch" and "photo" subfolders). Required when --cross_dataset_eval is set.')

# ----------------------
# Training Params
# ----------------------

parser.add_argument('--clip_lr', type=float, default=1e-4)
parser.add_argument('--clip_LN_lr', type=float, default=1e-5)
parser.add_argument('--prompt_lr', type=float, default=1e-5)
parser.add_argument('--linear_lr', type=float, default=1e-4)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--test_batch_size', type=int, default=1024)
parser.add_argument('--epochs', type=int, default=60)
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--backbone', type=str, default='ViT-B/32', 
                    choices=['ViT-B/32'], 
                    help='CLIP backbone name')
parser.add_argument('--num_trainable_ln', type=int, default=-1, 
                    help='Number of LayerNorm layers to train (counting from the end). -1 means all.')

# ----------------------
# ViT & HiCroPL Prompt Parameters
# ----------------------
parser.add_argument('--prompt_dim', type=int, default=768)
parser.add_argument('--n_prompts', type=int, default=3)

# HiCroPL Params
parser.add_argument('--n_ctx', type=int, default=4, help='Number of context tokens for prompts')
parser.add_argument('--prompt_depth', type=int, default=9, help='Depth of deep prompts')
parser.add_argument('--cross_layer', type=int, default=-1, help='Layer boundary k for the photo<->sketch exchange (shallow=Photo->Sketch, deep=Sketch->Photo); -1 means prompt_depth // 2')
parser.add_argument('--disable_exchange', action='store_true', help='Ablation: disable the photo<->sketch cross-domain exchange (LKP+Mapper) while keeping everything else (k-means init, n_ctx, prompt_depth, LR) identical, so cross_prompts_photo/sketch train as fully independent per-branch prompts. Isolates the exchange mechanism as the only variable between paired ON/OFF runs.')
parser.add_argument('--exchange_detach_source', action='store_true', help='Ablation (branch A): detach the SOURCE proxy tokens before they are fed as k/v to the Mapper, in whichever direction is active -- P~_photo before photo2sketch_net in the Photo->Sketch block, and P~_sketch before sketch2photo_net in the Sketch->Photo block. Symmetric on purpose: --cross_layer selects the direction (=prompt_depth for Photo->Sketch only, 0 for Sketch->Photo only, in between for both), and the flag must mean the same thing at every setting, otherwise the direction variants would differ by a whole LKP worth of trainable capacity instead of by direction. Numeric values are unchanged; only the gradient path from the sketch-side loss back into ctx_photo/attn_pooling_photo_nets is cut. Isolates whether the cross-exchange gradient feedback into the photo branch matters. Mutually exclusive with --exchange_free_source. Also applies to Mechanism B (--enable_text_to_visual, mutually exclusive architecture): when both flags are set, LKP_B (attn_pooling_text_b_photo/sketch_nets) and its proxy tokens are frozen and detached before mapper_b_photo/sketch the same way, so a fair-capacity comparison between the two mechanisms is possible (Mechanism A itself is completely unaffected by this extension). Has no effect on Mechanism A\'s own behavior beyond what is already documented above.')
parser.add_argument('--exchange_free_source', action='store_true', help='Ablation (branch B): in the Photo->Sketch mapping block, replace the photo proxy tokens (P~_photo) fed as k/v to photo2sketch_net with an independent nn.Parameter (same shape, normal std=0.02 init, no k-means, unrelated to any photo feature). Mapper param count is unchanged. Isolates whether photo-derived content in the proxy matters, or any learnable source suffices. Mutually exclusive with --exchange_detach_source and --exchange_self_source.')
parser.add_argument('--exchange_self_source', action='store_true', help='Ablation (control experiment): in the Photo->Sketch mapping block, feed cross_prompts_sketch[i] (not cross_prompts_photo[i]) into attn_pooling_photo_nets[i] -- same LKP module, same photo2sketch_net Mapper, same query, same overwrite of current_sketch_prompts[i], proxy detached before the Mapper exactly like --exchange_detach_source. No photo tensor participates in this block at all; sketch self-refines through the identical pipeline. Isolates whether Photo->Sketch benefit comes from the source being PHOTO specifically, vs. just having a (detached) same-shape source flow through this pipeline. No parameters added or removed vs. --exchange_detach_source. Mutually exclusive with --exchange_detach_source and --exchange_free_source.')
parser.add_argument('--mapper_single_scale', action='store_true', help='Ablation (control experiment, reproduces the original HiCroPL paper\'s Table 6 single-scale vs multi-scale comparison): in the Photo->Sketch mapping block, the proxy computation (LKP over cross_layer layers, same attn_pooling_photo_nets, same detach behavior of the other exchange_* flags) is unchanged, but photo2sketch_net at layer i is restricted to key/value = only that layer\'s own proxy p~^i (shape [1, dim]) instead of the full concatenated set of all cross_layer proxies (shape [cross_layer, dim]). Isolates whether the block\'s benefit comes from each layer seeing every other layer\'s proxy (multi-scale/hierarchical), or just from passing through one more learned module. Orthogonal to --exchange_self_source/--exchange_detach_source/--exchange_free_source (freely combinable, no mutual exclusion). Adds/removes no parameters or modules.')
parser.add_argument('--sketch_self_refine', action='store_true', help='Ablation (capacity-matched no-exchange control, Run C): requires --disable_exchange. cross_prompts_sketch[i] passed through the existing photo2sketch_net module: query=cross_prompts_sketch[i] (full gradient), key=value=cross_prompts_sketch[i].detach() (no LKP, no proxy, no normalization, k/v detached, nothing from photo at all), overwrites current_sketch_prompts[i], for i in range(cross_layer). Unlike --exchange_self_source (which still routes through the LKP/attn_pooling_photo_nets and a multi-layer proxy set), this skips both entirely -- photo2sketch_net becomes just one extra learned refinement block on sketch prompts, receiving real gradient via the query path (unlike plain --disable_exchange alone, where it is idle/dead weight). Adds/removes no parameters or modules. Mutually exclusive with --sketch_self_refine_ln.')
parser.add_argument('--sketch_self_refine_ln', action='store_true', help='Ablation (capacity-matched no-exchange control, Run D): requires --disable_exchange. Same pipeline as --sketch_self_refine (Run C) but adds one new LayerNorm module (self.ln_selfrefine, standard init) applied to the k/v side only before detaching: query=cross_prompts_sketch[i] (full gradient), key=value=LayerNorm(cross_prompts_sketch[i]).detach() (normalized, still no LKP/proxy/compression, still detached). Isolates whether normalizing the self-refine k/v matters on top of Run C. Adds exactly one nn.LayerNorm(s_dim) module/param set relative to --sketch_self_refine. Mutually exclusive with --sketch_self_refine.')
parser.add_argument('--prompt_reparam', type=str, default='none', choices=['none', 'sketch', 'separate', 'shared'], help='Coupling through a SHARED FUNCTION instead of transferred prompt values. Every visual prompt of layer i < --cross_layer goes through Phi(x) = net(x, x.detach(), x.detach()), the same self-refine block (photo2sketch_net) that --sketch_self_refine uses, one net shared across layers. sketch: sketch prompts only (identical to --sketch_self_refine). separate: sketch -> Phi_s, photo -> a second, independent Phi_p (photo_reparam_net, +1 block of params). shared: sketch AND photo -> the same Phi, so Phi is trained by the losses of both domains. Requires --disable_exchange and --cross_layer == --prompt_depth; not combinable with --sketch_self_refine(_ln) or any other Photo->Sketch mechanism.')
parser.add_argument('--reparam_block_photo_grad', action='store_true', help='Control for --prompt_reparam shared: the photo prompts still go through the shared Phi, but Phi\'s weights are detached on the photo path (torch.func.functional_call with detached parameters), so the photo loss still trains the photo prompts and never Phi. Isolates whether photo data training the shared Phi is what helps. Requires --prompt_reparam shared.')
parser.add_argument('--exchange_query_from_target', action='store_true', help='Single flag governing BOTH directions: the LKP query in whichever cross-domain block currently exists comes from the domain being updated (the target of that block), not a free parameter. Photo->Sketch (--cross_layer > 0): query = W_q^l . mean(cross_prompts_sketch[i]), replacing the free parameter photo_proxy_token -- reuses photo2sketch_net.forward() UNCHANGED (full replacement, keeps its own internal linear_q(Q) residual -- no forward_delta, no external gate, unlike --exchange_sketch_driven). Sketch->Photo (--cross_layer < --prompt_depth, i.e. n_deep > 0): query = W_q^l . mean(cross_prompts_photo[i]), replacing the free parameter sketch_proxy_token -- reuses sketch2photo_net.forward() the same way. Both halves are active together whenever 0 < cross_layer < prompt_depth; only one is at cross_layer in {0, prompt_depth}. BY DEFAULT the cut is at each active block\'s LKP INPUT (the source domain\'s prompt is detached before entering the LKP), so the LKP keeps learning instead of being frozen. Combinable with --exchange_detach_source (already direction-symmetric): doing so moves the cut back to the LKP OUTPUT and freezes both the LKP and the query projection in whichever block(s) it applies to, reproducing --exchange_detach_source\'s original freeze/read-only semantics while keeping the target-derived query. See also --exchange_query_from_target_no_detach (removes the cut entirely) and --exchange_bottleneck_rank (Photo->Sketch half only). Adds one Linear(768,768) per active layer (~7M params for cross_layer=12, i.e. Photo->Sketch only); NO gate, so the source prompt is NOT protected at step 0 the way --exchange_sketch_driven protects it. Mutually exclusive with --exchange_sketch_driven, --exchange_no_lkp, --exchange_no_mapper, --exchange_free_source and --exchange_self_source.')
parser.add_argument('--exchange_query_from_target_no_detach', action='store_true', help='Override for --exchange_query_from_target (no effect and an error without it): removes the built-in detach at each active block\'s LKP input, so the source domain\'s prompt is NO LONGER read-only -- the target domain\'s loss flows all the way back into it through the LKP, same as the plain no-flag baseline does for the free-parameter-query mechanism, but now for the target-queried one. Isolates whether letting that gradient feedback reach the source helps or hurts, holding the target-queried extraction itself fixed.')
parser.add_argument('--lkp_freeze_projections', action='store_true', help='Asymmetric LKP (Zhu et al., Asymmetry in Low-Rank Adapters of Foundation Models, ICML 2024): under --exchange_query_from_target, freeze the Photo->Sketch LKP modules (attn_pooling_photo_nets: MHA W_Q/W_K/W_V/W_O and both LayerNorms) at their random init, and train ONLY the sketch-derived query projection sketch_query_proj. The LKP stays in the graph, so gradient still flows through it into sketch_query_proj and the sketch prompt; photo still enters the LKP detached (the default cut of --exchange_query_from_target). Sits between --exchange_query_from_target (everything trains) and --exchange_query_from_target --exchange_detach_source (LKP AND query projection frozen). Requires --exchange_query_from_target and --cross_layer == --prompt_depth; not combinable with --exchange_detach_source, --exchange_query_from_target_no_detach or the LKP variants.')
parser.add_argument('--lkp_query_rank', type=int, default=0, help='Low-rank sketch query for --exchange_query_from_target: replace each sketch_query_proj Linear(768,768) by B.Q, Q a frozen random r x 768 matrix with orthonormal rows (a buffer), only B (768 x r, with bias) trains -- "freeze A, train B" of Zhu et al. (ICML 2024). Default 0 = off (full Linear, unchanged). Usually combined with --lkp_freeze_projections. Same requirements and exclusions as --lkp_freeze_projections.')
parser.add_argument('--exchange_photo_generated', action='store_true', help='PGT: the sketch prompt of every layer is GENERATED from that layer\'s photo prompt, P_s,i = Phi(sg(P_p,i)) + Delta_i, with Phi = one CrossPromptAttention block (pgt_net) shared across layers (query = key = value = the detached photo prompt). The free sketch prompts are frozen and unused, so the sketch branch has no full-width free path to compensate for the source. Requires --disable_exchange (replaces the old Photo->Sketch block) and --cross_layer == --prompt_depth.')
parser.add_argument('--pgt_source', type=str, default='photo', choices=['photo', 'const', 'init', 'perm'], help='Source fed to Phi under --exchange_photo_generated. photo: trained photo prompt of the same layer (detached). const: a learnable constant [L, n_ctx, d] (std 0.02) trained by the sketch loss. init: photo prompts as initialised, never trained (buffer). perm: trained photo prompt of layer cross_layer-1-i (layer correspondence broken).')
parser.add_argument('--pgt_residual_rank', type=int, default=4, help='Sketch-specific residual Delta_i under --exchange_photo_generated. r > 0: Delta_i = A_i B, B [r, 768] shared across layers, A_i [n_ctx, r] zero-init. -1: full free Delta_i [n_ctx, 768] (zero-init), i.e. a free sketch prompt again. 0: no residual.')
parser.add_argument('--exchange_bottleneck_rank', type=int, default=0, help='Fallback capacity control for the Photo->Sketch half of --exchange_query_from_target: route R (the concatenated LKP output, i.e. the k/v fed to photo2sketch_net) through a rank-r bottleneck W_down.W_up (Linear(768,r) -> Linear(r,768), no bias) before it reaches the Mapper. Restricts the photo->sketch information channel to r dimensions instead of 768, on the hypothesis that a smaller search space is easier for the Mapper to learn to use well within a short training budget. Default 0 = off (no bottleneck, R passes through unchanged -- bit-identical to not having this flag). Currently requires --exchange_query_from_target (not wired up for --exchange_sketch_driven, and not for the Sketch->Photo half either). Adds 2*768*r params (e.g. ~49K for r=32) -- negligible next to the ~44M the base mechanism already trains.')
parser.add_argument('--propagator_sketch_queried', action='store_true', help='NEW, fully separate Photo->Sketch propagator -- a completely independent code path from the existing LKP/Mapper (attn_pooling_photo_nets/photo2sketch_net and every --exchange_* variant), with its OWN modules (q_proj, pool, mapper_update). Sketch queries photo layer-by-layer: q_l = W_q^l . mean(Z_l), photo enters detached (read-only) as key/value into a per-layer AttentionPooling (self.pool), the results are concatenated across layers into R, and mapper_update (a fresh CrossPromptAttention, called WITHOUT its own query residual) maps R into delta -- P_hat = Q + delta (or the gated variants below). Off by default: constructs NO new module and changes NOTHING when unset. Mutually exclusive with --exchange_detach_source, --exchange_detach_input, --exchange_free_source, --exchange_self_source, --mapper_single_scale, --sketch_self_refine, --sketch_self_refine_ln and --disable_exchange (the old architecture this replaces).')
parser.add_argument('--propagator_gate_mode', type=str, default='none', choices=['none', 'zero_init', 'learned'], help='Magnitude control for --propagator_sketch_queried (no effect otherwise; passing a non-default value without the flag is an error). "none" = P_hat = Q + delta, unconstrained. "zero_init" = same formula, but mapper_update\'s two residual-branch output projections (attn.out_proj and ffn.c_proj) are explicitly zero-initialised, so delta == 0 and P_hat == Q EXACTLY at step 0 -- no learnable gate. "learned" = P_hat = Q + tanh(gamma_l) * delta with gamma a per-layer nn.Parameter initialised to 0 (ReZero-style), so delta is scaled to 0 at step 0 but the scale itself is learned.')
parser.add_argument('--propagator_bottleneck_rank', type=int, default=0, help='Low-rank bottleneck for --propagator_sketch_queried (no effect otherwise; a nonzero value without the flag is an error). 0 = off. >0 (e.g. 16/32/64/128): R (the concatenated per-layer LKP output, [cross_layer, 768]) is routed through W_down (768->rank, no bias) then W_up (rank->768, no bias) before reaching mapper_update, restricting the photo->sketch information channel to `rank` dimensions.')
parser.add_argument('--linear_projection_layers', type=str, default='all', choices=['all', 'first'],
                    help='With --exchange_linear_projection: "all" (default, unchanged) = one Linear per '
                         'coupling layer; "first" = only layer 0 is P_sketch = Linear(P_photo), every later '
                         'layer keeps its own independent sketch prompt (LIN1).')
parser.add_argument('--linear_projection_detach', action='store_true',
                    help='With --exchange_linear_projection: stop-gradient on P_photo, i.e. '
                         'P_sketch = Linear(sg(P_photo)); the sketch-side loss no longer reaches the photo '
                         'prompt (LIN1 / LINALL). Off by default = unchanged (gradient both ways).')
parser.add_argument('--exchange_bidir_same_layers', action='store_true',
                    help='BIDIR: with --exchange_query_from_target and --cross_layer == --prompt_depth, add a '
                         'Sketch->Photo block over the SAME layers [0, prompt_depth): its own LKP, photo query '
                         'projection and mapper (sketch2photo_net). Both blocks read the prompts as they are '
                         'BEFORE either update; sg at each LKP input as in --exchange_query_from_target.')
parser.add_argument('--exchange_text_to_photo', action='store_true',
                    help='TEXT2VIS: with --lkp_input_source text_sketch (sketch <- sketch text prompts), add '
                         'the mirror block photo <- photo text prompts (text_prompt_photo.cross_prompts_text, '
                         'detached): own LKP AttentionPooling(512), query Linear(768->512) of mean(photo '
                         'prompt_i), mapper CrossPromptAttention(768, encoder_hidden_size=512) that replaces '
                         'the photo prompts. Built in a forked RNG stream.')
parser.add_argument('--exchange_linear_projection', action='store_true', help='Simplest baseline for the ablation table (MaPLe/CLIP-AT-style coupling): one nn.Linear(768,768) per cross_layer layer, applied directly to the photo prompt and REPLACING the sketch prompt at that layer. nn.Linear operates on the last dim, so it is applied per-token (same weight across the n_ctx tokens of a layer). No LKP, no attention, no query mechanism, no detach (gradient flows both ways between photo and sketch through the Linear, matching how MaPLe/CLIP-AT\'s own coupling function works). Replaces the WHOLE Photo->Sketch block; mutually exclusive with every other --exchange_*/--propagator_* flag and with --disable_exchange (this flag IS the mechanism).')
parser.add_argument('--exchange_sketch_retrieval', action='store_true', help='Per-token retrieval variant: the LKP query is cross_prompts_sketch[i] ITSELF (all n_ctx rows, no projection, no averaging) instead of a single compressed proxy, so AttentionPooling\'s own built-in residual (token_query + attn(...)) lets each sketch token independently pull what it needs from photo while keeping its own identity -- output shape stays [n_ctx, dim] per layer, NO compression to 1 token. Reuses the SAME attn_pooling_photo_nets and photo2sketch_net modules unmodified (no new nn.Module, no sketch_query_proj -- fewer trainable params than --exchange_query_from_target). Mapper is then called with query=cross_prompts_sketch RAW, key/value=R (concat of the n_ctx-wide LKP outputs across all cross_layer layers, cross_layer*n_ctx rows instead of cross_layer) -- sketch appears twice on the path to the output (once via the LKP residual, once via the Mapper\'s own linear_q(Q) residual). Photo always enters the LKP detached (built in, read-only, LKP stays trainable). Mutually exclusive with --exchange_sketch_driven, --exchange_query_from_target, --exchange_detach_source, --exchange_detach_lkp_input, --exchange_no_lkp, --exchange_no_mapper, --exchange_free_source, --exchange_self_source and --mapper_single_scale (the last because it assumes 1 row per layer in the k/v, which breaks under this design\'s n_ctx rows per layer). Requires default --n_proxy 1 (unused by this path).')
parser.add_argument('--exchange_sketch_driven', action='store_true', help='Redesign of the Photo->Sketch block around "photo only supplies knowledge, sketch decides what to take". Two coupled changes. (a) Sketch-queried extraction: the LKP query stops being a free parameter (photo_proxy_token is no longer assigned) and becomes W_q^l . mean(Z_l), a per-layer Linear over the mean of that layer\'s SKETCH prompt, so the sketch side chooses what to pull out of photo -- and cross_prompts_sketch gains a second gradient path (it is otherwise ~45x weaker than the photo side). The photo prompts enter the LKP detached, so photo stays read-only while the LKP still learns. (b) Gated delta injection: the Mapper is called through forward_delta (its own query residual removed) and the result is injected as P_hat_l = Z_l + tanh(gamma_l) . delta_l with a per-layer gamma initialised to ZERO, so at step 0 the sketch prompt is preserved exactly instead of being overwritten by a randomly initialised projection. Expect gamma to move first and the Mapper/LKP to start learning only once it leaves zero (ReZero behaviour, not a bug). Adds one Linear per layer plus one scalar per layer. Mutually exclusive with --exchange_detach_source, --exchange_detach_lkp_input, --exchange_no_lkp, --exchange_no_mapper, --exchange_free_source, --exchange_self_source and --mapper_single_scale.')
parser.add_argument('--exchange_detach_lkp_input', action='store_true', help='Variant of --exchange_detach_source that moves the gradient cut from the LKP OUTPUT to the LKP INPUT: cross_prompts_photo[i] is detached before being fed as key/value to attn_pooling_photo_nets[i]. The photo branch stays read-only exactly as with --exchange_detach_source (no sketch-side gradient reaches cross_prompts_photo), but the LKP and its proxy tokens now sit BELOW the cut and keep receiving gradient, so the compression is learned instead of being a frozen random projection. Isolates "the photo prompts must not move" from "the compressor must not learn", which the output-side cut conflates. Mutually exclusive with --exchange_detach_source, --exchange_no_lkp, --exchange_free_source and --exchange_self_source.')
parser.add_argument('--exchange_no_mapper', action='store_true', help='Component ablation of the Photo->Sketch block: keep the LKP, DROP the Knowledge Mapper. Layer i\'s photo proxy (shape [1, dim]) is broadcast over the n_ctx positions and REPLACES that layer\'s sketch prompt, instead of being mixed in by photo2sketch_net, which is not assigned and therefore contributes no trainable parameters. The update rule stays replacement, matching the full mechanism. Two consequences to state when reporting: (a) all n_ctx prompt tokens of a layer become identical (a single proxy vector), and (b) cross_prompts_sketch[0:cross_layer] no longer reaches the encoder and has no gradient path left, so it is frozen -- the sketch prompts at those layers are no longer learnable, and the photo proxy alone defines them. Requires --n_proxy 1. Mutually exclusive with --exchange_no_lkp and --mapper_single_scale.')
parser.add_argument('--exchange_no_lkp', action='store_true', help='Component ablation of the Photo->Sketch block: keep the Knowledge Mapper, DROP the LKP. The RAW photo prompts of every layer in the range are concatenated and fed to photo2sketch_net as key/value (cross_layer * n_ctx tokens instead of cross_layer compressed proxies), so no per-layer compression happens; attn_pooling_photo_nets and photo_proxy_token are not assigned and contribute no trainable parameters. Update rule stays replacement, so this is directly comparable to the full mechanism. Isolates what the LKP\'s compression buys. Mutually exclusive with --exchange_no_mapper, --mapper_single_scale, --exchange_free_source and --exchange_self_source.')
parser.add_argument('--proxy_init', type=str, default='randn', choices=['randn', 'small', 'mean'], help='Ablation (L1): init scheme for photo_proxy_token/sketch_proxy_token (the LKP query, AttentionPooling). Applies to both branches, every layer. "randn" (default) = torch.randn(1, dim) std~1.0, the pre-ablation behavior, kept as default for exact backward compat. "small" = nn.init.normal_(std=0.02), syncing scale with every other tensor in the system (independent draw per layer). "mean" = proxy token for layer l initialized to cross_prompts_photo[l].mean(dim=0, keepdim=True).clone() (resp. sketch) at init time -- data-derived from that layer\'s own prompt content, independent nn.Parameter (no shared storage/grad coupling). Does not change tensor shape by itself (still [1, dim] unless combined with --n_proxy). Orthogonal to --n_proxy.')
parser.add_argument('--n_proxy', type=int, default=1, help='Ablation (L2\'): number of proxy tokens the LKP (AttentionPooling) produces per layer (default 1 = original behavior). photo_proxy_token/sketch_proxy_token shape becomes [n_proxy, dim]; photo2sketch_net/sketch2photo_net then receive cross_layer * n_proxy tokens as k/v instead of cross_layer. n_ctx is unchanged. n_proxy == n_ctx means 1:1 (no compression) by design, not a bug. New proxy rows follow --proxy_init (for "mean", all n_proxy rows start equal, by design). Orthogonal to --proxy_init.')
parser.add_argument('--lkp_perceiver_refine', action='store_true', help='LKP variant (Perceiver-style, arXiv:2103.03206): before attn_pooling_photo_nets[i] pools the layer\'s n_ctx raw photo prompt tokens with its query, run them through ONE extra self-attention + FFN block (new module TokenSelfRefine, src/hicropl.py) so the tokens exchange information with each other first -- de-duplicate, surface distinctive content -- instead of the query distilling directly from raw, un-mixed tokens. Does not change attn_pooling_photo_nets, photo2sketch_net, or any gate/injection logic; only the sequence fed into the existing pooling query is pre-processed. Adds one TokenSelfRefine per cross_layer layer (~2.4M params for hidden_size=768). Scoped to the Photo->Sketch block only (the Sketch->Photo block, when n_deep > 0, is unaffected). Mutually exclusive with --lkp_qformer/--lkp_slot_attention (each replaces the same call site differently) and with --exchange_no_lkp/--exchange_free_source/--exchange_self_source/--exchange_no_mapper/--exchange_sketch_driven (those skip, redefine, or bypass the call site this refines). Freely combinable with --exchange_detach_source/--exchange_detach_lkp_input/--exchange_query_from_target/--mapper_single_scale/--n_proxy/--proxy_init.')
parser.add_argument('--lkp_qformer', action='store_true', help='LKP variant (Q-Former-style, BLIP-2/arXiv:2301.12597): replaces AttentionPooling with QFormerPooling (src/hicropl.py) at the Photo->Sketch LKP call site -- same forward(token_query, sequence_key, sequence_value) signature, so no other code changes. Two cross-attention rounds into the layer\'s raw photo tokens, with one self-attention round over the query/proxy tokens themselves in between, so multiple proxy tokens (--n_proxy > 1) can specialize against each other instead of independently reading the same source; with --n_proxy 1 (default) the middle self-attention step is a no-op on a single token, so this variant is expected to matter mainly combined with --n_proxy > 1. Adds roughly 2x an AttentionPooling\'s params per layer plus one extra self-attention. Mutually exclusive with --lkp_perceiver_refine/--lkp_slot_attention and with the same --exchange_* flags as --lkp_perceiver_refine (see its help). Freely combinable with --exchange_detach_source/--exchange_detach_lkp_input/--exchange_query_from_target/--mapper_single_scale/--n_proxy/--proxy_init.')
parser.add_argument('--lkp_slot_attention', action='store_true', help='LKP variant (Slot Attention, Locatello et al. 2020/arXiv:2006.15055): replaces AttentionPooling with SlotAttentionPooling (src/hicropl.py) at the Photo->Sketch LKP call site -- same call signature. Key difference from ordinary attention: weights are normalized ACROSS the proxy/slot dimension (slots COMPETE for each source token) instead of across the source tokens, combined with a --lkp_slot_iters-step GRU-based iterative refinement (paper default 3). token_query seeds the slots\' initial value (so --proxy_init/--exchange_query_from_target still apply) instead of the paper\'s random init. With --n_proxy 1 (default) there is only one slot so the competitive softmax has nothing to compete against (reduces to a plain normalized average) -- expected to matter mainly combined with --n_proxy > 1, same caveat as --lkp_qformer. Mutually exclusive with --lkp_perceiver_refine/--lkp_qformer and with the same --exchange_* flags as --lkp_perceiver_refine (see its help). Freely combinable with --exchange_detach_source/--exchange_detach_lkp_input/--exchange_query_from_target/--mapper_single_scale/--n_proxy/--proxy_init.')
parser.add_argument('--lkp_slot_iters', type=int, default=3, help='Number of iterative slot-attention refinement steps for --lkp_slot_attention (default 3, matches the original paper). No effect without --lkp_slot_attention.')
# ---- Rebuttal controls (WWW'27 submission 5974) --------------------------------
parser.add_argument('--exchange_noise_source', action='store_true', help='Control (reviewer c4cc Q1, Bmg8 Q1): in the Photo->Sketch block, the proxy set fed as key/value to photo2sketch_net is replaced by Gaussian NOISE instead of the LKP output over the photo prompts. TRAIN: a fresh N(0,1) draw at every forward, from a dedicated CPU torch.Generator (seeded from --seed), so the global RNG stream is untouched. EVAL: one fixed draw, stored as a buffer at construction, so the sketch prompts are still "computed once" as in the paper. Each row is passed through a parameter-free LayerNorm so its per-token mean/variance match the real proxy exactly (the real proxy is the output of the frozen ln_2 of AttentionPooling, weight=1/bias=0 under --exchange_detach_source). The LKP is skipped entirely (still constructed, then frozen -- same treatment as --exchange_free_source). Mapper param count unchanged. Mutually exclusive with every other source-replacing flag and every LKP variant.')
parser.add_argument('--exchange_init_source', action='store_true', help='Control (reviewer c4cc / Bmg8 Q1): the LKP pools a SNAPSHOT of the photo prompts taken right after initialization (registered as a buffer, never updated) instead of the live, trained photo prompts. Same LKP module, same query, same Mapper, proxy detached before the Mapper exactly like --exchange_detach_source, LKP frozen. Isolates whether what the photo branch has LEARNED matters, vs. any fixed structured input. Interpretation caveat: layer 0 of the snapshot is the k-means centroid of real photo patch embeddings (it already carries photo content), layers 1..cross_layer-1 are fixed N(0, 0.02) draws. Mutually exclusive with --exchange_detach_source (implied), --exchange_free_source, --exchange_self_source, --exchange_noise_source and every LKP variant.')
parser.add_argument('--lkp_input_source', type=str, default='photo', choices=['photo', 'noise', 'param', 'zeros', 'text_sketch'], help='Also valid with --exchange_query_from_target (the B4 pipeline: photo prompts -> sg -> LKP (trainable, query from sketch) -> Mapper -> sketch prompts), where it replaces the same LKP input. zeros: an all-zero buffer of the photo-prompt shape (equivalent to any constant token c*1: LayerNorm maps every constant token to its bias). text_sketch (only with --exchange_query_from_target, --cross_layer == --prompt_depth): the LKP input is text_prompt_sketch.cross_prompts_text (the learned sketch-domain text prompts, 512-d), detached; the LKP becomes AttentionPooling(512), the sketch query projection Linear(768,512) and the Mapper CrossPromptAttention(768, encoder_hidden_size=512) (its linear_k/linear_v project 512->768, as in the HiCroPL text->visual block), all built in a forked RNG stream so every other module keeps the init of the matching photo run. Source control that keeps the --exchange_detach_source (A1) pipeline photo prompts -> LKP (frozen) -> proxy -> sg -> Mapper -> sketch prompts and replaces ONLY the LKP input. noise: N(0,1) of the photo-prompt shape [cross_layer, n_ctx, dim], fresh per step in train (dedicated generator, global RNG untouched), one fixed buffer in eval. param: an N(0, 0.02) tensor of the same shape attached to no encoder; a constant buffer unless --lkp_input_learn. Same LKP, query, Mapper, sg and init of every other module as the matching A1 run. Requires --exchange_detach_source.')
parser.add_argument('--lkp_input_learn', action='store_true', help='With --lkp_input_source param: make the LKP input a Parameter and drop the sg after the LKP, so the sketch loss trains it through the frozen LKP (LKP and its query stay frozen). Without this flag the sg would leave it gradientless, i.e. a constant.')
parser.add_argument('--lkp_mean', action='store_true', help='Control (reviewer 5QT2 Q1): replace the attention pooling of the Photo->Sketch LKP with a plain MEAN over the n_ctx photo prompt tokens of each layer (no LayerNorm added -- the Mapper already applies ln_1 after linear_k/linear_v). attn_pooling_photo_nets and photo_proxy_token are still constructed (RNG stream unchanged) but not assigned, so they contribute no params. Combine with --exchange_detach_source for the paper configuration. Requires --n_proxy 1. Mutually exclusive with --exchange_no_lkp, the LKP variants, the source-replacing flags, --exchange_query_from_target, --exchange_sketch_driven, --exchange_sketch_retrieval, --exchange_detach_lkp_input and --lkp_seed.')
parser.add_argument('--lkp_seed', type=int, default=None, help='Control (reviewer QSff Q2): re-draw ONLY the Photo->Sketch LKP init (attn_pooling_photo_nets + photo_proxy_token) from this seed, keeping every other parameter, the data order and the k-means init exactly as under --seed. Implemented with torch.random.fork_rng, so the global RNG stream is untouched: with --lkp_seed unset the run is bit-identical to before, and two runs differing only in --lkp_seed differ only in the LKP. The original semantics are kept (one prototype deep-copied to every layer; --proxy_init randn = one draw cloned across layers). Default None = off. The Sketch->Photo LKP (only built when cross_layer < prompt_depth) is not affected.')
parser.add_argument('--prompt_branch', type=str, default='both', choices=['both', 'text', 'image'],
                    help='Ablation of the prompt design -- which modality keeps LEARNABLE prompts. '
                         '"both" (default) = unchanged. "text" = text prompts only: vision_depth is '
                         'forced to 0 so the visual towers run genuinely prompt-free (no shallow VPT '
                         'tokens, no deep visual prompts) and VisualVisualPromptLearner is frozen, '
                         'which also makes the photo<->sketch exchange inert. "image" = image prompts '
                         'only: language_depth is forced to 0 (no deep text prompts) and the text '
                         'learners are frozen, so ctx stays at its ctx_init value -- which IS the '
                         'plain "a photo of a" template embedding -- reducing the text tower to '
                         'vanilla CLIP. Both learners are still CONSTRUCTED in every mode so the RNG '
                         'stream (and thus every other module init) is bit-identical across the three '
                         'settings; the frozen side is dropped from the optimizer by the requires_grad '
                         'filter, so no idle params appear. Combine with --disable_exchange for the '
                         '"Text/Image Prompt (w/o exchange)" cell.')
parser.add_argument('--aug_loss_fn', type=str, default='infonce',
                    choices=['infonce', 'mse', 'l1', 'cosine', 'cosine_uniform'],
                    help='Which agreement term loss_aug uses between a clean view and its '
                         'augmented view. Both features are already L2-normalized, so the four are '
                         'directly swappable. "infonce" (default) = the original cross_loss, the '
                         'ONLY variant with a negative term (it also pushes non-matching pairs in '
                         'the batch apart). "mse"/"l1"/"cosine" are positive-pair only. SCALE '
                         'WARNING: on unit vectors these live on very different scales -- measured '
                         'at cos(clean,aug)~0.3 with B=64,D=512: infonce~1.21, cosine~0.70, '
                         'l1~0.042, mse~0.0028. With an unchanged --lambda_aug 1.0 the mse variant '
                         'contributes ~400x less than infonce, i.e. it is close to no aug at all. '
                         'Use the LOSS_FP aug_share log line to pick a --lambda_aug that matches '
                         'the share infonce gets, if the goal is comparing loss SHAPES rather than '
                         'loss magnitudes. No effect under --disable_aug_branch. '
                         '"cosine_uniform" (reviewer 5QT2 W1) = the cosine positive term PLUS the '
                         'uniformity loss of Wang & Isola (ICML 2020), '
                         'log E_{i<j} exp(-t ||f_i - f_j||^2) over the 2B clean+augmented vectors '
                         '(the same set InfoNCE draws its negatives from), with t=2 and weight 1 '
                         'fixed in src/losses_hicropl.py (no flag, no sweep). Changes ONLY the '
                         'negative side relative to "cosine".')
parser.add_argument('--align_mask_same_class', action='store_true',
                    help='Control (reviewer 5QT2 Q2, eq. 10): in the sketch-photo InfoNCE '
                         '(loss_cross_modal), drop every same-class pair except the paired '
                         'positive from the softmax denominator, so other photos/sketches of the '
                         'anchor\'s class are no longer pushed away. The positive and every '
                         'other-class negative are unchanged; with no same-class pair in the batch '
                         'the loss is identical to the default. Not available with the triplet '
                         'loss (--eval_mode fine_grained / --use_triplet_l1).')
parser.add_argument('--aug_mask_same_class', action='store_true',
                    help='Control (reviewers QSff W1, Bmg8 Q2): same masking as '
                         '--align_mask_same_class, applied to the augmentation-branch InfoNCE '
                         '(loss_aug). Requires --aug_loss_fn infonce.')
parser.add_argument('--aug_pull_same_class', action='store_true',
                    help='Augmentation-branch InfoNCE (loss_aug) with same-class PULL, in-domain: '
                         'for anchor i of [f; f_aug], the positives are its paired view plus every '
                         'other row of the same class in the same domain; the denominator is every '
                         'row but i. l_i = -mean over positives of log softmax. With one image per '
                         'class in the batch this is exactly the default loss_aug. Requires '
                         '--aug_shared_encoder and --aug_loss_fn infonce; not combinable with '
                         '--aug_mask_same_class.')
parser.add_argument('--aug_frozen_target', action='store_true',
                    help='FROZEN: the augmented views go through clip_aug kept FULLY frozen -- vanilla CLIP, '
                         'no prompt, pre-trained LayerNorm (not reopened), forward under torch.no_grad(). The '
                         'clean views still go through the encoder being trained; loss_aug is unchanged. '
                         'Not combinable with --aug_shared_encoder or --disable_aug_branch.')
parser.add_argument('--aug_as_data', action='store_true',
                    help='AUGONLY: no loss_aug. The augmented views (through the encoder being trained, '
                         'requires --aug_shared_encoder) are used as extra data for the base loss: '
                         'L = 0.5 * (L_cross + CE on clean views) + 0.5 * (L_cross + CE on augmented views). '
                         '--lambda_aug, --aug_mask_same_class and --aug_pull_same_class do not apply.')
parser.add_argument('--smoke_steps', type=int, default=0,
                    help='Smoke test only: if > 0, train 1 epoch of this many batches and validate on 2 '
                         'batches per loader. 0 (default) = normal training, nothing changes.')
parser.add_argument('--anchor_reg', action='store_true',
                    help='Control (reviewer Bmg8 Q2): anchor regularizer instead of the '
                         'uniformity regularizer. A separate, fully frozen vanilla CLIP '
                         '(clip_trainer=CoOp, vision_depth=0, no prompts, no trainable param) '
                         'encodes the clean photo and sketch; loss_anchor = '
                         '(1 - cos(photo_feat, frozen_photo_feat)) + '
                         '(1 - cos(sketch_feat, frozen_sketch_feat)), batch-averaged, weight 1.0 '
                         'fixed in src/losses_hicropl.py (same value as the former lambda_cons). '
                         'Images only, mirroring loss_aug, which is image-only. Ported from the '
                         'consistency loss of commit aa462fc. REPLACES the augmentation branch, so '
                         'it requires --disable_aug_branch.')
parser.add_argument('--aug_side', type=str, default='both', choices=['both', 'photo', 'sketch'],
                    help='Ablation of the augmentation branch -- which side keeps its InfoNCE term. '
                         '"both" (default) = unchanged, loss_aug = cross_loss(photo, photo_aug) + '
                         'cross_loss(sketch, sketch_aug). "photo"/"sketch" keep only that side: the '
                         'other augmented view is never encoded (one full ViT forward saved) and its '
                         'term is absent from the loss, not zero-weighted. The dataset still emits '
                         'both augmented tensors either way -- dropping one there would shift the '
                         'torch RNG stream and silently change the clean views. No effect under '
                         '--disable_aug_branch (nothing to take a side of).')
parser.add_argument('--no_prompt_learning', action='store_true', help='Ablation: disable ALL prompt learning (no visual or text prompt tokens at all -- forces clip_trainer to a vanilla, non-prompted CLIP). Only LayerNorm stays trainable (CLIP-AT-style baseline), text uses the fixed ctx_init/ctx_init_sketch template with no learnable context. Mutually exclusive in spirit with --disable_exchange (this is a strictly more minimal baseline).')
parser.add_argument('--use_text_visual_exchange', action='store_true', help='Alternative architecture: per-branch bidirectional text<->visual prompt exchange (LKP+Mapper), one independent pair for photo and one for sketch -- NO photo<->sketch coupling at all (mutually exclusive with the default photo<->sketch VisualVisualPromptLearner architecture). --disable_exchange has NO effect when this is set (it only applies to the photo<->sketch architecture); use the disable_exchange=True baseline as the shared no-exchange reference for comparing both architectures.')
parser.add_argument('--enable_text_to_visual', action='store_true', help='New mechanism (Mechanism B): same-domain text->visual deep-prompt injection using NEW, dedicated LKP+Mapper instances (AttentionPooling/CrossPromptAttention, same classes as the photo<->sketch exchange but separate weights). Matches the ORIGINAL HiCroPL CrossModalPromptLearner\'s T->I block at cross_layer=prompt_depth exactly (github.com/zzeoZheng/HiCroPL, trainers/hicropl.py): ALL prompt_depth layers of text_prompt_photo/text_prompt_sketch (the existing SimpleTextPromptLearner instances, also feeding L_ce) -- including layer 0 (self.ctx) -- are compressed by a per-domain LKP into proxy tokens, then a per-domain Mapper mixes them with that domain\'s own current visual prompt at every layer (query, including layer 0 / ctx_photo / ctx_sketch) to produce the new visual values for that SAME domain (text_photo->photo, text_sketch->sketch). No layer is left untouched, and no I->T (visual->text) reverse mapping exists -- text_prompt_photo/sketch keep training only through L_ce, same as always. Mutually exclusive with the photo<->sketch exchange: requires --disable_exchange, and only applies within the default architecture (--no_prompt_learning / --use_text_visual_exchange must be off). Model construction raises immediately if both this flag and the photo<->sketch exchange (i.e. NOT --disable_exchange) are active at once.')
parser.add_argument('--text_to_visual_photo_only', action='store_true', help='Mechanism B restricted to the PHOTO domain: only text_prompt_photo -> photo visual prompts is applied; sketch visual prompts stay as their own independently trained cross_prompts_sketch (as under --disable_exchange alone). Requires --enable_text_to_visual. Mutually exclusive with --text_to_visual_sketch_only. The sketch-side Mapper_B/LKP_B is still constructed (so the photo side gets the exact same init as in the both-domains run) but never assigned, so it adds no trainable params.')
parser.add_argument('--text_to_visual_sketch_only', action='store_true', help='Mechanism B restricted to the SKETCH domain: only text_prompt_sketch -> sketch visual prompts is applied; photo visual prompts stay as their own independently trained cross_prompts_photo (as under --disable_exchange alone). Requires --enable_text_to_visual. Mutually exclusive with --text_to_visual_photo_only. The photo-side Mapper_B/LKP_B is still constructed (so the sketch side gets the exact same init as in the both-domains run) but never assigned, so it adds no trainable params.')
parser.add_argument('--ctx_init', type=str, default='a photo of a', help='Initial text context for photo prompt learner')
parser.add_argument('--ctx_init_sketch', type=str, default='a sketch of a', help='Initial text context for sketch prompt learner')
parser.add_argument('--temperature', type=float, default=0.07, help='Temperature for InfoNCE Loss')
parser.add_argument('--cross_modal_loss', type=str, default='joint', choices=['joint', 'bidirectional'],
                    help='Sketch-photo alignment term. "joint" (default, unchanged): NT-Xent over the 2B '
                         'rows [sketch; photo], negatives from both domains. "bidirectional": NT-Xent of '
                         'SeCo-SBIR (Eq. 13-15), sketch->photo and photo->sketch averaged, negatives '
                         'from the other domain only.')
parser.add_argument('--lambda_cross_modal', type=float, default=1.0, help='Weight for sketch-photo InfoNCE alignment')
parser.add_argument('--lambda_ce', type=float, default=1.0, help='Weight for prompted visual-text classification loss')
parser.add_argument('--lambda_aug', type=float, default=1.0, help='Weight for the augmentation-branch InfoNCE loss, i.e. lambda_aug * (InfoNCE(photo, photo_aug) + InfoNCE(sketch, sketch_aug)). One weight for both terms. Default 1.0 reproduces the behaviour from before this flag existed. Setting 0.0 zeroes the loss but STILL builds clip_aug, still runs its two forward passes, and still leaves its params in the optimizer receiving zero gradient -- use --disable_aug_branch instead for a clean removal (no second backbone, no augmented tensors from the dataset, no idle params in the log).')
parser.add_argument('--kmeans_min_per_category', type=int, default=3, help='Min photo images per category sampled (stratified) for k-means prompt-init anchor')

# CLIP design_details (CoPrompt-style builder config)
parser.add_argument('--clip_trainer', type=str, default='HiCroPL', help='Trainer key for CLIP block routing')
parser.add_argument('--vision_depth', type=int, default=-1, help='Prompted visual depth; -1 means use prompt_depth')
parser.add_argument('--language_depth', type=int, default=-1, help='Prompted text depth; -1 means use prompt_depth')
parser.add_argument('--vision_ctx', type=int, default=-1, help='Visual prompt token count; -1 means use n_ctx')
parser.add_argument('--language_ctx', type=int, default=-1, help='Text prompt token count; -1 means use n_ctx')

# ----------------------
# Evaluation Mode
# ----------------------
parser.add_argument('--eval_mode', type=str, default='category', 
                    choices=['category', 'fine_grained'],
                    help='Evaluation mode: category-level retrieval or fine-grained instance-level retrieval')

parser.add_argument('--disable_aug_branch', action='store_true', help='Ablation: fully remove the augmentation branch, which is ON by default. The branch is a SECOND CLIP backbone (self.clip_aug), built vanilla (clip_trainer=CoOp, no prompt injection) and frozen except for the LayerNorms of its VISUAL tower (39,936 params, opened at src/model_hicropl.py:456 and trained by the aug InfoNCE terms -- the forward is deliberately not under no_grad). It encodes an augmented view of the photo and of the sketch, and two InfoNCE terms, jointly weighted by --lambda_aug (default 1.0), pull the main prompted features toward those targets. Setting this flag is a CLEAN ablation in the same sense as --disable_exchange: clip_aug is never constructed, the dataset stops emitting the two augmented tensors, and the two loss terms are skipped -- nothing is built-then-idled. Note the branch costs ~605MB VRAM and ~151M params when enabled.')

# ----------------------
# Augmentation-branch decomposition (Run A / Run B)
#
# The default aug branch confounds TWO variables: (i) a second encoder exists
# (clip_aug: its own 151M weights, its own 39,936 trainable visual LayerNorms),
# and (ii) that encoder is fed a PERTURBED view. These two flags separate them,
# one variable each. Both default False -- every pre-existing run reproduces
# bit-identically. They are mutually exclusive (see the check below).
# ----------------------
parser.add_argument('--aug_shared_encoder', action='store_true', help='Run A -- isolates variable (ii), the augmented view, by deleting variable (i). clip_aug is NEVER constructed (no load_clip_to_cpu, so 151M params and ~605MB VRAM are saved and nothing of it can reach the optimizer or the checkpoint). The augmented views instead go through the EXACT main forward path: same backbone (self.clip), same visual_encoder_photo/sketch, same prompt tensors computed once in that same forward, same LayerNorms -- only the input tensor changes to photo_aug/sketch_aug. loss_aug keeps its exact structure and its 1.0 coefficient: cross_loss(photo_feat, photo_aug_feat, T) + cross_loss(sketch_feat, sketch_aug_feat, T). Mutually exclusive with --aug_identity_transform.')
parser.add_argument('--aug_shared_side', type=str, default='both', choices=['both', 'photo', 'sketch'],
                    help='Per-side selector for --aug_shared_encoder. "both" (default) = unchanged: both augmented views ride the main encoder. '
                         '"photo" = only the photo augmented view rides the main encoder; the sketch augmented view goes through clip_aug (separate backbone, sketch LayerNorm set). '
                         '"sketch" = the mirror image. Only meaningful with --aug_shared_encoder; clip_aug is built whenever at least one side is not shared.')
parser.add_argument('--aug_detach_view', action='store_true', help='Sub-flag of --aug_shared_encoder (no effect otherwise): .detach() the augmented-view features before cross_loss, turning the term into a one-way pull of the clean view toward a fixed augmented target. Default OFF = symmetric siamese, which is what the current clip_aug branch actually does (its visual LayerNorms receive gradient from loss_aug -- there is no no_grad on that path, src/model_hicropl.py:542-562), so OFF is the setting that keeps Run A comparable to the 80.13 reference.')
parser.add_argument('--allow_degenerate_aug', action='store_true', help='Run D -- escape hatch that permits --aug_shared_encoder together with --aug_identity_transform, a combination otherwise rejected. It is NOT a no-op: photo_aug_feat comes out bit-identical to photo_feat, so the InfoNCE positive term is saturated (cos=1, nothing left to align), but the NEGATIVE term still pushes the batch apart -- the aug term degenerates into a pure intra-domain uniformity regularizer with the alignment half switched off. That separates the two things loss_aug does at once, which no other flag combination can. Off by default; the ValueError stays exactly as before without it.')
parser.add_argument('--aug_identity_transform', action='store_true', help='Run B -- isolates variable (i), the second encoder, by neutralizing variable (ii). clip_aug is still built, still gets its visual LayerNorms opened, still runs its two forward passes, and loss_aug keeps its exact structure -- but the augmented transform for BOTH photo and sketch is replaced by Sketchy.data_transform (the very transform used for the clean view), so photo_aug is bit-wise equal to photo and sketch_aug to sketch. Verified once on the first batch with torch.allclose (prints IDENTITY TRANSFORM: OK). Any gain that survives here comes from the second encoder itself, not from the perturbation. Mutually exclusive with --aug_shared_encoder.')

# ----------------------
# Class descriptions (VLM-generated, per-domain) -- see gpt_file/*.json
# Both must be supplied together; supplying neither keeps the hard-coded
# ctx_init/ctx_init_sketch template path untouched.
# ----------------------
parser.add_argument('--desc_sketch', type=str, default=None, help='Path to descriptions_sketch.json: {"meta": {...}, "descriptions": {classname: text}}. Replaces the hard-coded sketch template for the text branch. Must be given together with --desc_photo.')
parser.add_argument('--desc_photo', type=str, default=None, help='Path to descriptions_photo.json: {"meta": {...}, "descriptions": {classname: text}}. Replaces the hard-coded photo template for the text branch. Must be given together with --desc_sketch.')
parser.add_argument('--desc_pos', type=str, default='V1', choices=['V1', 'V2'], help='Where the class name sits relative to the description in the text prompt. V1 (default): "X..X <description>, a <class>." -- class last. V2: "X..X a <class>, <description>." -- class first, description last. The leading X tokens are placeholders the learnable ctx overwrites in both cases. V3 (class name inside the description) is not offered: the shipped description files have the class name stripped, so it cannot be built from them. No effect unless --desc_sketch/--desc_photo are given.')
parser.add_argument('--text_variant', type=str, default='template', choices=['template', 'desc_only', 'desc_sep', 'desc_shared'], help='Architecture of the text branch. Fully independent of every aug flag. "template" (default) = current baseline: only "a photo of a <class>." with learnable ctx feeds L_ce, nothing else is built and loss_text does not exist. "desc_only" = the VLM description REPLACES the template in L_ce ("x..x <desc>, a <class>."), still one sequence, still no loss_text -- the cheapest variant. "desc_sep" = template feeds L_ce and the description is a SECOND sequence encoded by a vanilla prompt-free text tower; loss_text pulls the two together. "desc_shared" = same as desc_sep except the description rides the MAIN clip with the same ctx and deep prompts, which doubles the text batch of that encoder. desc_sep and desc_shared differ in exactly one thing: which encoder sees the auxiliary sequence.')
parser.add_argument('--lambda_text', type=float, default=1.0, help='Weight of loss_text, the InfoNCE between the L_ce text feature and the auxiliary description feature. Only used by --text_variant desc_sep / desc_shared; the other two variants have no such term at all (not a zero-weighted one).')

opts = parser.parse_args()

# Guard nonsense combinations rather than letting them degrade into a silent
# no-op that looks like a legitimate run in the logs.
# Descriptions are per-domain and must stay paired: one branch on descriptions
# and the other on the hard-coded template would confound every comparison.
if (opts.desc_sketch is None) != (opts.desc_photo is None):
    missing = '--desc_photo' if opts.desc_photo is None else '--desc_sketch'
    given = '--desc_sketch' if opts.desc_photo is None else '--desc_photo'
    raise ValueError(
        f"{given} was given but {missing} was not. Class descriptions must be supplied for "
        "BOTH branches or neither: running one branch on VLM descriptions while the other "
        "keeps the hard-coded template changes two things at once, so the run would not be "
        f"comparable to any baseline. Pass {missing} as well, or drop {given}."
    )
# Every variant except the baseline needs the description files.
if opts.text_variant != 'template':
    missing = [f for f, v in (('--desc_sketch', opts.desc_sketch),
                              ('--desc_photo', opts.desc_photo)) if v is None]
    if missing:
        raise ValueError(
            f"--text_variant {opts.text_variant} needs class descriptions, but "
            f"{' and '.join(missing)} {'was' if len(missing) == 1 else 'were'} not given. "
            f"Pass both files, or use --text_variant template."
        )

if opts.aug_shared_encoder and opts.aug_identity_transform:
    if not opts.allow_degenerate_aug:
        raise ValueError(
            "--aug_shared_encoder and --aug_identity_transform are mutually exclusive by "
            "default. Run A removes clip_aug entirely, so an identity transform makes the "
            "main encoder see the same tensor twice and loss_aug collapses to InfoNCE(f, f). "
            "Run A and Run B are two separate runs -- pass exactly one of the two flags. "
            "If the collapsed term is the point of the experiment, pass "
            "--allow_degenerate_aug to opt in deliberately."
        )
    print("WARNING: degenerate aug mode -- photo_aug_feat is bit-identical to "
          "photo_feat. loss_aug reduces to InfoNCE(f, f): the positive term is "
          "saturated (cos=1) but the negative term remains active, acting as an "
          "intra-domain uniformity regularizer. This is intentional.")
if opts.aug_detach_view and not opts.aug_shared_encoder:
    print("[WARN] --aug_detach_view has no effect without --aug_shared_encoder: the clip_aug "
          "path does its own normalization and is left symmetric on purpose. Ignored.")
if opts.disable_aug_branch and (opts.aug_shared_encoder or opts.aug_identity_transform):
    flag = '--aug_shared_encoder' if opts.aug_shared_encoder else '--aug_identity_transform'
    raise ValueError(
        f"--disable_aug_branch cannot be combined with {flag}. --disable_aug_branch stops the "
        "dataset from emitting the augmented tensors at all, so loss_aug is skipped and "
        f"{flag} would be a silent no-op -- the run would be identical to a plain "
        "--disable_aug_branch run while its name/log claims otherwise."
    )
if opts.aug_shared_side != 'both' and not opts.aug_shared_encoder:
    raise ValueError(f"--aug_shared_side {opts.aug_shared_side} has no effect without --aug_shared_encoder -- "
                     "the run would silently use separate clip_aug for both sides and be mislabelled.")
if opts.aug_shared_side != 'both' and opts.disable_aug_branch:
    raise ValueError(f"--aug_shared_side {opts.aug_shared_side} cannot be combined with --disable_aug_branch (no augmented view exists).")
if opts.disable_aug_branch and opts.aug_side != 'both':
    raise ValueError(
        f"--disable_aug_branch cannot be combined with --aug_side {opts.aug_side}: there is no "
        "augmentation term left to take a side of, so the run would be a plain "
        "--disable_aug_branch run under a misleading name."
    )
if opts.prompt_branch != 'both' and opts.no_prompt_learning:
    raise ValueError(
        f"--prompt_branch {opts.prompt_branch} cannot be combined with --no_prompt_learning: the "
        "latter already removes every prompt (visual AND text), so the run would be a plain "
        "--no_prompt_learning run under a misleading name."
    )
if opts.exchange_query_from_target_no_detach and not opts.exchange_query_from_target:
    raise ValueError(
        "--exchange_query_from_target_no_detach has no effect without "
        "--exchange_query_from_target -- the run would silently ignore it and be a plain "
        "baseline run under a misleading name. Pass --exchange_query_from_target, or drop "
        "--exchange_query_from_target_no_detach."
    )
if not opts.propagator_sketch_queried:
    if opts.propagator_gate_mode != 'none':
        raise ValueError(
            f"--propagator_gate_mode {opts.propagator_gate_mode!r} has no effect without "
            "--propagator_sketch_queried -- the run would silently ignore it and be a plain "
            "baseline run under a misleading name. Pass --propagator_sketch_queried, or drop "
            "--propagator_gate_mode."
        )
    if opts.propagator_bottleneck_rank != 0:
        raise ValueError(
            f"--propagator_bottleneck_rank {opts.propagator_bottleneck_rank} has no effect without "
            "--propagator_sketch_queried -- same reasoning as --propagator_gate_mode above. Pass "
            "--propagator_sketch_queried, or drop --propagator_bottleneck_rank."
        )
if opts.propagator_sketch_queried:
    for other in ('exchange_detach_source', 'exchange_detach_lkp_input', 'exchange_free_source',
                  'exchange_self_source', 'mapper_single_scale', 'sketch_self_refine',
                  'sketch_self_refine_ln'):
        if getattr(opts, other, False):
            raise ValueError(
                f"--propagator_sketch_queried is not combinable with --{other}: that flag belongs "
                "to the OLD LKP/Mapper architecture (attn_pooling_photo_nets/photo2sketch_net); "
                "the new propagator is a fully separate code path with its own modules and does "
                "not share, and is not affected by, any of the old architecture's ablation flags."
            )
    if opts.disable_exchange:
        raise ValueError(
            "--propagator_sketch_queried is not combinable with --disable_exchange: the new "
            "propagator is the Photo->Sketch mechanism itself, replacing the old "
            "VisualVisualPromptLearner exchange block -- --disable_exchange (which only turns "
            "the OLD mechanism off) is meaningless here and would not do what its name implies."
        )
if opts.exchange_linear_projection:
    for other in ('exchange_detach_source', 'exchange_detach_lkp_input', 'exchange_free_source',
                  'exchange_self_source', 'exchange_no_mapper', 'exchange_no_lkp',
                  'mapper_single_scale', 'sketch_self_refine', 'sketch_self_refine_ln',
                  'exchange_sketch_driven', 'exchange_query_from_target',
                  'exchange_sketch_retrieval', 'propagator_sketch_queried'):
        if getattr(opts, other, False):
            raise ValueError(
                f"--exchange_linear_projection is not combinable with --{other}: it replaces the "
                "WHOLE Photo->Sketch block with a single Linear per layer, no LKP/Mapper of any "
                "kind is built, so flags governing the old mechanism have no target."
            )
    if opts.disable_exchange:
        raise ValueError(
            "--exchange_linear_projection is not combinable with --disable_exchange: this flag "
            "IS the Photo->Sketch mechanism, replacing the old one."
        )

if opts.dev_split:
    for _other in ('gzs_eval', 'eval_mode_gzs', 'eval_mode_gzs_ocean', 'eval_mode_gzs_drclip',
                   'cross_dataset_eval'):
        if getattr(opts, _other, False):
            raise ValueError(f"--dev_split is not combinable with --{_other}: both redefine the "
                             "validation classes.")
    if opts.data_split > 0 or opts.eval_mode == 'fine_grained':
        raise ValueError("--dev_split requires category mode and no --data_split.")

# ---- Rebuttal controls: combination guards -------------------------------------
# Every flag below either REPLACES the Photo->Sketch LKP call site or redefines
# what it pools, so each must be the only one doing so; otherwise the forward()
# if/elif chain would silently honour one and ignore the other while the run
# name claims both.
_LKP_VARIANTS = ('lkp_perceiver_refine', 'lkp_qformer', 'lkp_slot_attention')
_OTHER_P2S_MECHANISMS = ('exchange_query_from_target', 'exchange_sketch_driven',
                         'exchange_sketch_retrieval', 'exchange_linear_projection',
                         'propagator_sketch_queried')
for _flag, _incompatible in (
    ('exchange_noise_source', ('exchange_detach_source', 'exchange_free_source', 'exchange_self_source',
                               'exchange_init_source', 'exchange_no_lkp', 'exchange_detach_lkp_input',
                               'lkp_mean') + _LKP_VARIANTS + _OTHER_P2S_MECHANISMS),
    ('exchange_init_source', ('exchange_detach_source', 'exchange_free_source', 'exchange_self_source',
                              'exchange_noise_source', 'exchange_no_lkp', 'exchange_detach_lkp_input',
                              'lkp_mean') + _LKP_VARIANTS + _OTHER_P2S_MECHANISMS),
    ('lkp_mean', ('exchange_free_source', 'exchange_self_source', 'exchange_noise_source',
                  'exchange_init_source', 'exchange_no_lkp', 'exchange_detach_lkp_input')
                 + _LKP_VARIANTS + _OTHER_P2S_MECHANISMS),
):
    if getattr(opts, _flag):
        for _other in _incompatible:
            if getattr(opts, _other, False):
                raise ValueError(f"--{_flag} is not combinable with --{_other}: both decide what the "
                                 "Photo->Sketch block feeds to the Mapper, only one can take effect.")
        if opts.disable_exchange:
            raise ValueError(f"--{_flag} has no effect under --disable_exchange (the Photo->Sketch "
                             "block never runs).")
        if opts.n_proxy != 1:
            raise ValueError(f"--{_flag} requires --n_proxy 1.")
if opts.lkp_seed is not None:
    if opts.disable_exchange:
        raise ValueError("--lkp_seed has no effect under --disable_exchange (no LKP is built).")
    for _other in ('exchange_no_lkp', 'exchange_free_source', 'exchange_noise_source', 'lkp_mean',
                   'exchange_linear_projection', 'propagator_sketch_queried'):
        if getattr(opts, _other, False):
            raise ValueError(f"--lkp_seed has no effect with --{_other}: the Photo->Sketch LKP is "
                             "not used, so re-seeding it changes nothing while the run name "
                             "claims otherwise.")
if opts.lkp_input_learn and opts.lkp_input_source != 'param':
    raise ValueError("--lkp_input_learn requires --lkp_input_source param.")
if opts.lkp_input_source != 'photo':
    # Two host pipelines: A1 (--exchange_detach_source) or B4
    # (--exchange_query_from_target, without --exchange_detach_source).
    _qft = opts.exchange_query_from_target and not opts.exchange_detach_source
    if not (opts.exchange_detach_source or _qft) or opts.disable_exchange:
        raise ValueError("--lkp_input_source requires --exchange_detach_source (the A1 pipeline) "
                         "or --exchange_query_from_target (the B4 pipeline), and no --disable_exchange.")
    if opts.exchange_detach_source and opts.exchange_query_from_target:
        raise ValueError("--lkp_input_source: pick one host pipeline, --exchange_detach_source (A1) "
                         "or --exchange_query_from_target (B4), not both.")
    if opts.cross_layer <= 0:
        raise ValueError("--lkp_input_source needs a Photo->Sketch block (--cross_layer > 0).")
    for _other in ('exchange_free_source', 'exchange_self_source', 'exchange_noise_source',
                   'exchange_init_source', 'exchange_no_lkp', 'exchange_no_mapper',
                   'exchange_detach_lkp_input', 'lkp_mean',
                   'exchange_query_from_target_no_detach') + _LKP_VARIANTS + tuple(
                       m for m in _OTHER_P2S_MECHANISMS if m != 'exchange_query_from_target'):
        if getattr(opts, _other, False):
            raise ValueError(f"--lkp_input_source is not combinable with --{_other}.")
    if opts.lkp_input_learn and not opts.exchange_detach_source:
        raise ValueError("--lkp_input_learn is defined for the A1 pipeline only "
                         "(--exchange_detach_source): under B4 the LKP input is detached.")
    if opts.lkp_input_source == 'text_sketch':
        if not _qft:
            raise ValueError("--lkp_input_source text_sketch requires --exchange_query_from_target "
                             "(without --exchange_detach_source).")
        if opts.cross_layer != opts.prompt_depth:
            raise ValueError("--lkp_input_source text_sketch requires --cross_layer == --prompt_depth "
                             "(one text prompt per sketch layer, Photo->Sketch block only).")
        for _other in ('lkp_freeze_projections', 'mapper_single_scale',
                       'use_text_visual_exchange', 'enable_text_to_visual', 'no_prompt_learning'):
            if getattr(opts, _other, False):
                raise ValueError(f"--lkp_input_source text_sketch is not combinable with --{_other}.")
        if getattr(opts, 'lkp_seed', None) is not None:
            raise ValueError("--lkp_input_source text_sketch is not combinable with --lkp_seed "
                             "(the 768-d LKP it re-draws is replaced by the 512-d one).")
        for _other in ('lkp_query_rank', 'exchange_bottleneck_rank'):
            if getattr(opts, _other, 0):
                raise ValueError(f"--lkp_input_source text_sketch is not combinable with --{_other} "
                                 "(built for 768-d proxies).")
if opts.reparam_block_photo_grad and opts.prompt_reparam != 'shared':
    raise ValueError("--reparam_block_photo_grad requires --prompt_reparam shared.")
if opts.prompt_reparam != 'none':
    if not opts.disable_exchange:
        raise ValueError("--prompt_reparam requires --disable_exchange (it replaces the "
                         "Photo->Sketch block, which must not run as well).")
    if opts.cross_layer != opts.prompt_depth:
        raise ValueError("--prompt_reparam requires --cross_layer == --prompt_depth (it "
                         "re-parameterizes the prompts of every layer < --cross_layer).")
    for _other in ('sketch_self_refine', 'sketch_self_refine_ln', 'exchange_linear_projection',
                   'propagator_sketch_queried', 'enable_text_to_visual'):
        if getattr(opts, _other, False):
            raise ValueError(f"--prompt_reparam is not combinable with --{_other}.")
if opts.lkp_query_rank < 0:
    raise ValueError("--lkp_query_rank must be >= 0.")
for _flag in ('lkp_freeze_projections', 'lkp_query_rank'):
    if getattr(opts, _flag):
        if not opts.exchange_query_from_target:
            raise ValueError(f"--{_flag} requires --exchange_query_from_target (it changes what "
                             "trains in the sketch-queried LKP).")
        if opts.disable_exchange:
            raise ValueError(f"--{_flag} has no effect under --disable_exchange.")
        if opts.cross_layer != opts.prompt_depth:
            raise ValueError(f"--{_flag} is wired up for the Photo->Sketch half only, so it "
                             "requires --cross_layer == --prompt_depth (no Sketch->Photo block).")
        for _other in ('exchange_detach_source', 'exchange_query_from_target_no_detach') + _LKP_VARIANTS:
            if getattr(opts, _other, False):
                raise ValueError(f"--{_flag} is not combinable with --{_other}.")
if not opts.exchange_photo_generated:
    if opts.pgt_source != 'photo' or opts.pgt_residual_rank != 4:
        raise ValueError("--pgt_source / --pgt_residual_rank have no effect without "
                         "--exchange_photo_generated.")
else:
    if not opts.disable_exchange:
        raise ValueError("--exchange_photo_generated requires --disable_exchange (it replaces "
                         "the old Photo->Sketch block, which must not run as well).")
    if opts.cross_layer != opts.prompt_depth:
        raise ValueError("--exchange_photo_generated requires --cross_layer == --prompt_depth.")
    if opts.pgt_residual_rank < -1:
        raise ValueError("--pgt_residual_rank must be >= -1.")
    for _other in ('sketch_self_refine', 'sketch_self_refine_ln', 'exchange_linear_projection',
                   'propagator_sketch_queried', 'enable_text_to_visual'):
        if getattr(opts, _other, False):
            raise ValueError(f"--exchange_photo_generated is not combinable with --{_other}.")
    if getattr(opts, 'prompt_reparam', 'none') != 'none':
        raise ValueError("--exchange_photo_generated is not combinable with --prompt_reparam.")
if opts.aug_mask_same_class:
    if opts.disable_aug_branch:
        raise ValueError("--aug_mask_same_class has no effect under --disable_aug_branch.")
    if opts.aug_loss_fn != 'infonce':
        raise ValueError(f"--aug_mask_same_class requires --aug_loss_fn infonce (got "
                         f"{opts.aug_loss_fn!r}): only InfoNCE has negatives to mask.")
if opts.aug_pull_same_class:
    if opts.aug_mask_same_class:
        raise ValueError("--aug_pull_same_class and --aug_mask_same_class are mutually exclusive: "
                         "one pulls same-class rows, the other removes them.")
    if opts.disable_aug_branch:
        raise ValueError("--aug_pull_same_class has no effect under --disable_aug_branch.")
    if opts.aug_loss_fn != 'infonce':
        raise ValueError(f"--aug_pull_same_class requires --aug_loss_fn infonce (got "
                         f"{opts.aug_loss_fn!r}).")
    if not (opts.aug_shared_encoder or opts.aug_frozen_target):
        raise ValueError("--aug_pull_same_class requires --aug_shared_encoder or --aug_frozen_target "
                         "(clip_aug with trainable LayerNorm is not a defined target for it).")
if opts.aug_frozen_target:
    if opts.aug_shared_encoder or opts.disable_aug_branch:
        raise ValueError("--aug_frozen_target needs clip_aug: not combinable with --aug_shared_encoder "
                         "or --disable_aug_branch.")
    if opts.text_variant == 'desc_sep':
        raise ValueError("--aug_frozen_target is not combinable with --text_variant desc_sep "
                         "(that variant trains clip_aug's text-tower LayerNorm).")
if opts.aug_as_data:
    if not opts.aug_shared_encoder or opts.disable_aug_branch:
        raise ValueError("--aug_as_data requires --aug_shared_encoder (augmented views through the "
                         "encoder being trained) and no --disable_aug_branch.")
    for _f in ('aug_mask_same_class', 'aug_pull_same_class', 'aug_frozen_target', 'anchor_reg',
               'aug_detach_view'):
        if getattr(opts, _f):
            raise ValueError(f"--aug_as_data is not combinable with --{_f}: there is no loss_aug.")
    if opts.aug_side != 'both' or opts.aug_shared_side != 'both':
        raise ValueError("--aug_as_data needs both augmented views (--aug_side both, --aug_shared_side both).")
    if opts.eval_mode == 'fine_grained':
        raise ValueError("--aug_as_data is defined for the category loss only.")
if (opts.linear_projection_layers != 'all' or opts.linear_projection_detach) \
        and not opts.exchange_linear_projection:
    raise ValueError("--linear_projection_layers / --linear_projection_detach require "
                     "--exchange_linear_projection.")
if opts.exchange_bidir_same_layers:
    if not opts.exchange_query_from_target or opts.disable_exchange:
        raise ValueError("--exchange_bidir_same_layers requires --exchange_query_from_target "
                         "(and no --disable_exchange).")
    if opts.cross_layer != opts.prompt_depth:
        raise ValueError("--exchange_bidir_same_layers requires --cross_layer == --prompt_depth "
                         "(both directions over the same layers).")
    for _f in ('exchange_detach_source', 'exchange_query_from_target_no_detach',
               'exchange_detach_lkp_input', 'mapper_single_scale', 'exchange_text_to_photo',
               'lkp_mean', 'exchange_no_lkp', 'exchange_no_mapper') + _LKP_VARIANTS:
        if getattr(opts, _f, False):
            raise ValueError(f"--exchange_bidir_same_layers is not combinable with --{_f}.")
    if opts.lkp_input_source != 'photo' or opts.exchange_bottleneck_rank > 0 \
            or opts.lkp_query_rank > 0 or opts.lkp_freeze_projections:
        raise ValueError("--exchange_bidir_same_layers: only the plain --exchange_query_from_target "
                         "pipeline is supported.")
if opts.exchange_text_to_photo:
    if opts.lkp_input_source != 'text_sketch':
        raise ValueError("--exchange_text_to_photo requires --lkp_input_source text_sketch "
                         "(TEXT2VIS = sketch <- sketch text AND photo <- photo text).")
if opts.smoke_steps < 0:
    raise ValueError("--smoke_steps must be >= 0.")
if opts.cross_modal_loss != 'joint' and opts.eval_mode == 'fine_grained':
    raise ValueError("--cross_modal_loss has no effect with --eval_mode fine_grained (the alignment "
                     "term is a triplet loss there).")
if opts.align_mask_same_class and opts.eval_mode == 'fine_grained':
    raise ValueError("--align_mask_same_class has no effect with --eval_mode fine_grained (the "
                     "alignment term is a triplet loss there, not InfoNCE).")
if opts.anchor_reg and not opts.disable_aug_branch:
    raise ValueError("--anchor_reg REPLACES the augmentation branch (reviewer Bmg8 Q2: anchoring "
                     "vs. spreading), so it requires --disable_aug_branch. Note that "
                     "--disable_aug_branch is not combinable with --aug_shared_encoder.")
