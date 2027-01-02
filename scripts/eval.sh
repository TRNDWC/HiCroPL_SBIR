#!/usr/bin/env bash
# Evaluate a finished ablation run (no training).
#   scripts/eval.sh <gzs|cross|dist> <config> <seed>
# Environment:
#   SAME_CLASS = push (default) | ignore | pull   -- picks runs/<ds>/<config>_<SAME_CLASS>/
#   DATASET    = sketchy2 (default) | tuberlin | quickdraw   -- for dist
#   DRY_RUN=1  print the command(s) and exit
# Writes runs/<ds>/<config>_<SAME_CLASS>/seed<seed>/eval_<mode>.json
set -euo pipefail

[ $# -eq 3 ] || { echo "usage: $0 <gzs|cross|dist> <config> <seed>" >&2; exit 2; }
MODE="$1"; CFG="$2"; SEED="$3"
SC="${SAME_CLASS:-push}"
case "$SC" in push|ignore|pull) ;; *) echo "error: SAME_CLASS must be push | ignore | pull" >&2; exit 2 ;; esac

run_one() {  # <dataset> <mode>
  local ds="$1" mode="$2"
  local dir="runs/$ds/${CFG}_${SC}/seed$SEED"
  local cmd="python -m tools.eval_ckpt --mode $mode --ckpt $dir/final.ckpt --out $dir/eval_${mode}.json -- \$(cat $dir/flags.txt)"
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "$cmd"; return 0; fi
  [ -f "$dir/DONE" ] || { echo "error: $dir/DONE missing -- train it first (scripts/run_ablation.sh $ds $CFG $SEED)" >&2; return 1; }
  # shellcheck disable=SC2046
  python -m tools.eval_ckpt --mode "$mode" --ckpt "$dir/final.ckpt" --out "$dir/eval_${mode}.json" -- $(cat "$dir/flags.txt")
}

case "$MODE" in
  dist)
    ds="${DATASET:-sketchy2}"
    case "$ds" in sketchy2|tuberlin|quickdraw) ;; *) echo "error: DATASET must be sketchy2 | tuberlin | quickdraw" >&2; exit 2 ;; esac
    run_one "$ds" dist ;;
  gzs)
    # Refused inside tools/eval_ckpt.py until the protocol is decided (see its docstring).
    for ds in sketchy2 tuberlin; do run_one "$ds" gzs; done ;;
  cross)
    # Refused inside tools/eval_ckpt.py until the ZSE / SpLIP class lists are provided.
    run_one sketchy2 cross ;;
  *) echo "error: mode must be gzs | cross | dist, got '$MODE'" >&2; exit 2 ;;
esac
