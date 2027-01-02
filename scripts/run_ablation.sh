#!/usr/bin/env bash
# Train one ablation config.
#   scripts/run_ablation.sh <tuberlin|sketchy2|quickdraw> <config> <seed>
# Environment:
#   SAME_CLASS = push (default) | ignore | pull   -- only for FULL, LAUG, FROZEN
#   DRY_RUN=1   print the command and exit
#   FORCE=1     rerun even if DONE exists (the old run dir is renamed, not deleted)
#   SMOKE=N     smoke test: 1 epoch of N batches (--smoke_steps N), written under
#               runs_smoke/ so it can never be mistaken for a result
#   SKETCHY_DIR / TUBERLIN_DIR / QUICKDRAW_DIR   dataset roots
# Output: runs/<dataset>/<config>_<SAME_CLASS>/seed<seed>/
#   flags.txt (training flags, one line), config.txt (command, git commit/status),
#   train.log, final.ckpt (weights after the last epoch), results.txt, DONE
set -euo pipefail

usage() { echo "usage: $0 <tuberlin|sketchy2|quickdraw> <config> <seed>" >&2; exit 2; }
[ $# -eq 3 ] || usage
DS="$1"; CFG="$2"; SEED="$3"
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "error: seed must be a non-negative integer, got '$SEED'" >&2; exit 2; }
SC="${SAME_CLASS:-push}"

case "$DS" in
  sketchy2) DSFLAG="--dataset sketchy_2 --data_dir ${SKETCHY_DIR:-/workspace/sketchy/Sketchy}" ;;
  tuberlin) DSFLAG="--dataset tuberlin --data_dir ${TUBERLIN_DIR:-/workspace/tuberlin}" ;;
  quickdraw) DSFLAG="--dataset quickdraw --data_dir ${QUICKDRAW_DIR:-/workspace/quickdraw}" ;;
  *) echo "error: dataset must be tuberlin | sketchy2 | quickdraw, got '$DS'" >&2; exit 2 ;;
esac

# Shared by every config (the R16 setting): only the config flags below differ.
BASE="--epochs 10 --batch_size 64 --n_ctx 3 --prompt_depth 12 --cross_layer 12 \
--clip_LN_lr 1e-5 --prompt_lr 1e-3 --lambda_cross_modal 1.0 --lambda_ce 1.0 \
--cross_modal_loss bidirectional --save_final"

QFT="--exchange_query_from_target"
LAUG_FLAGS="--lambda_aug 1.0"
case "$CFG" in
  N0)       F="--disable_exchange --disable_aug_branch" ;;
  S0)       F="$QFT --disable_aug_branch" ;;
  NOISE)    F="$QFT --lkp_input_source param --disable_aug_branch" ;;
  TEXT2SK)  F="$QFT --lkp_input_source text_sketch --disable_aug_branch" ;;
  TEXT2VIS) F="$QFT --lkp_input_source text_sketch --exchange_text_to_photo --disable_aug_branch" ;;
  SK2PH)    F="$QFT --cross_layer 0 --disable_aug_branch" ;;
  BIDIR)    F="$QFT --cross_layer 6 --disable_aug_branch" ;;  # [0,6) photo->sketch, [6,12) sketch->photo
  NOSG)     F="$QFT --exchange_query_from_target_no_detach --disable_aug_branch" ;;
  LIN1)     F="--exchange_linear_projection --linear_projection_layers first --linear_projection_detach --disable_aug_branch" ;;
  LINALL)   F="--exchange_linear_projection --linear_projection_detach --disable_aug_branch" ;;
  FULL)     F="$QFT --aug_shared_encoder $LAUG_FLAGS" ;;
  LAUG)     F="--disable_exchange --aug_shared_encoder $LAUG_FLAGS" ;;
  FROZEN)   F="$QFT --aug_frozen_target $LAUG_FLAGS" ;;
  AUGONLY)  F="$QFT --aug_shared_encoder --aug_as_data" ;;
  *) echo "error: unknown config '$CFG' (N0 S0 NOISE TEXT2SK TEXT2VIS SK2PH BIDIR NOSG LIN1 LINALL FULL LAUG FROZEN AUGONLY)" >&2; exit 2 ;;
esac

case "$SC" in
  push|ignore|pull) ;;
  *) echo "error: SAME_CLASS must be push | ignore | pull, got '$SC'" >&2; exit 2 ;;
esac
case "$CFG" in
  FULL|LAUG|FROZEN)
    [ "$SC" = ignore ] && F="$F --aug_mask_same_class"
    [ "$SC" = pull ] && F="$F --aug_pull_same_class"
    ;;
  *)
    if [ "$SC" != push ]; then
      echo "error: SAME_CLASS=$SC has no meaning for $CFG (it has no L_aug); leave it unset" >&2; exit 2
    fi ;;
esac

ROOT="runs"
SMOKEFLAG=""
if [ -n "${SMOKE:-}" ]; then
  [[ "$SMOKE" =~ ^[1-9][0-9]*$ ]] || { echo "error: SMOKE must be a positive integer" >&2; exit 2; }
  ROOT="runs_smoke"; SMOKEFLAG="--smoke_steps $SMOKE"
fi
OUT="$ROOT/$DS/${CFG}_${SC}/seed$SEED"
EXP="abl_${ROOT}_${DS}_${CFG}_${SC}_s${SEED}"
FLAGS="$DSFLAG $BASE $F"
CMD="python -m experiments.hicropl_prompt --exp_name $EXP --seed $SEED $FLAGS $SMOKEFLAG"

if [ "${DRY_RUN:-0}" = 1 ]; then echo "$CMD"; exit 0; fi

if [ -f "$OUT/DONE" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "skip: $OUT/DONE exists (FORCE=1 to rerun)"; exit 0
fi
if [ -d "$OUT" ]; then
  mv "$OUT" "$OUT.old.$(date +%Y%m%d-%H%M%S)"
  [ -d "saved_models/$EXP" ] && mv "saved_models/$EXP" "saved_models/$EXP.old.$(date +%Y%m%d-%H%M%S)"
fi
mkdir -p "$OUT"
echo "$FLAGS" > "$OUT/flags.txt"
{
  echo "command: $CMD"
  echo "dataset: $DS  config: $CFG  same_class: $SC  seed: $SEED"
  echo "commit: $(git rev-parse HEAD 2>/dev/null || echo 'khong ro')"
  echo "git status:"; git status --short 2>/dev/null || echo "khong ro"
  echo "started: $(date -Iseconds)"
} > "$OUT/config.txt"

set +e
$CMD 2>&1 | tee "$OUT/train.log"
rc=${PIPESTATUS[0]}
set -e
echo "exit: $rc  finished: $(date -Iseconds)" >> "$OUT/config.txt"
[ "$rc" -eq 0 ] || { echo "error: training failed (exit $rc), see $OUT/train.log" >&2; exit "$rc"; }

FINAL=$(ls saved_models/"$EXP"/final/*.ckpt 2>/dev/null | head -1 || true)
[ -n "$FINAL" ] || { echo "error: no final checkpoint under saved_models/$EXP/final" >&2; exit 1; }
mv "$FINAL" "$OUT/final.ckpt"
[ -f "results/$EXP.txt" ] && cp "results/$EXP.txt" "$OUT/results.txt"
touch "$OUT/DONE"
echo "done: $OUT"
