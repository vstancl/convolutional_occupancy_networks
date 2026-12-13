#!/usr/bin/env bash
# H5-F5 seed runs: head A (w_pair 0.03) and occfrac_128 (128^2 planes), seeds 1 and 2, 120000 iterations each, identical
# to the seed-0 runs except the seed (configs/head_a_p128_wpair003_s{1,2}.yaml, configs/occfrac_128_p128_s{1,2}.yaml).
# Runs in six chunks of at most ~8 h each; a resumed segment starts at a validation boundary (multiples of 10000).
#
#   1: head A seed 1, first segment to 80000
#   2: head A seed 1, resume to 120000, then occfrac_128 seed 1, first segment to 40000
#   3: occfrac_128 seed 1, resume to 120000
#   4: head A seed 2, first segment to 80000
#   5: head A seed 2, resume to 120000, then occfrac_128 seed 2, first segment to 40000
#   6: occfrac_128 seed 2, resume to 120000
#
# Usage:  cd ~/PhD/convonet && h5/scripts/f5_seeds.sh CHUNK      (CHUNK = 1..6)
# Runs exactly this chunk, in the foreground, and nothing else. No detaching: start it under nohup/tmux yourself.
#
# Guards: a first segment refuses to run if its out_dir already holds a model_last.pt; a resumed segment refuses to run
# unless model_last.pt exists in its out_dir at the expected iteration (80000 or 40000).
set -euo pipefail

usage() { echo "usage: $0 CHUNK   (CHUNK = 1..6)" >&2; exit 2; }
[[ $# -eq 1 ]] || usage
case "$1" in
  1|2|3|4|5|6) CHUNK="$1" ;;
  *) usage ;;
esac

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$REPO/.venv/bin/python"
TRAIN="$REPO/h5/train.py"
CFG="$REPO/h5/configs"
RUNS="$HOME/PhD/data/csgbox/h5_runs"  # the out_dir of each config (configs expand ~ to this path)

[[ -x "$PY" ]] || { echo "missing $PY (run uv sync first)" >&2; exit 1; }

# iteration stored in an out_dir's model_last.pt
iter_of() {
  "$PY" -c 'import sys, torch; print(torch.load(sys.argv[1], map_location="cpu", weights_only=False)["iteration"])' "$1"
}

# first segment: config name, max_it
first() {
  local name="$1" max="$2" out="$RUNS/$1"
  if [[ -e "$out/model_last.pt" ]]; then
    echo "refusing: $out/model_last.pt exists; a first segment starts a new run" >&2
    exit 1
  fi
  segment "$name" "$max" ""
}

# resumed segment: config name, expected iteration of model_last.pt, max_it
resume() {
  local name="$1" expect="$2" max="$3" out="$RUNS/$1"
  if [[ ! -f "$out/model_last.pt" ]]; then
    echo "refusing: no $out/model_last.pt to resume" >&2
    exit 1
  fi
  local at
  at="$(iter_of "$out/model_last.pt")"
  if [[ "$at" != "$expect" ]]; then
    echo "refusing: $out/model_last.pt is at iteration $at, expected $expect" >&2
    exit 1
  fi
  segment "$name" "$max" "--resume"
}

segment() {
  local name="$1" max="$2" resume_flag="$3" out="$RUNS/$1"
  local start end at
  start="$(date '+%F %T')"
  echo "[chunk $CHUNK] $name ${resume_flag:-first segment} -> max_it $max  start $start"
  if [[ -n "$resume_flag" ]]; then
    "$PY" "$TRAIN" "$CFG/$name.yaml" --resume --max-it "$max"
  else
    "$PY" "$TRAIN" "$CFG/$name.yaml" --max-it "$max"
  fi
  end="$(date '+%F %T')"
  at="$(iter_of "$out/model_last.pt")"
  echo "[chunk $CHUNK] $name  end $end  iteration reached $at"
}

HA_1="head_a_p128_wpair003_s1"
HA_2="head_a_p128_wpair003_s2"
OC_1="occfrac_128_p128_s1"
OC_2="occfrac_128_p128_s2"

case "$CHUNK" in
  1) first "$HA_1" 80000 ;;
  2) resume "$HA_1" 80000 120000; first "$OC_1" 40000 ;;
  3) resume "$OC_1" 40000 120000 ;;
  4) first "$HA_2" 80000 ;;
  5) resume "$HA_2" 80000 120000; first "$OC_2" 40000 ;;
  6) resume "$OC_2" 40000 120000 ;;
esac
