#!/usr/bin/env bash
# H5-K1-128 chain: the two ray decoders hits_8 and occfrac_128 with 128x128 encoder planes (configs/hits_8_p128.yaml,
# configs/occfrac_128_p128.yaml), otherwise identical to the K1-1 runs hits_8 and occfrac_128 (root ~/PhD/runs/k1_1,
# read only). With K2-5 (points_strong, 128 planes) it lets hits_8, occfrac_128 and points_strong be compared at both
# 64^2 (K1-1) and 128^2. Full train split, batch 32, 120000 iterations, learning rate 10x lower (1e-5) from 100000,
# validation every 10000 (first 200 val shapes, 4096 fixed rays, band selection as default.yaml).
#
# After training, checkpoints 40000, 80000 and 120000 of both runs are evaluated on the first 200 val shapes with all
# rays (q0_report.py eval, ROOT/eval/{run}_it{N}.json). The occfrac_128 rows of K1-1 are the grid selection (K1-1b):
# the band selection over the extended grid, which includes `binarize`. So occfrac_128 is evaluated twice: the plain
# eval (as K1-1 hits_8) and the grid eval (--grid, ROOT/eval/{run}_it{N}_grid.json, as K1-1b). No report step yet.
#
# Start it with:
#
#   cd ~/PhD/convonet && h5/scripts/k1_128.sh               # the real chain, root ~/PhD/runs/k1_128, detached
#   cd ~/PhD/convonet && h5/scripts/k1_128.sh --dry-run     # tiny numbers, scratch directory, CPU only, foreground
#
# The real chain re-executes itself under setsid/nohup (output ROOT/nohup.out) and returns at once; follow
# ROOT/chain.log. Each run resumes from model_last.pt if it exists; a finished run is skipped. The chain stops at the
# first failure (set -e). The real chain first checks that the model of each config really builds planes of the
# resolution the config asks for (preflight); this check fails while models.py ignores `model.plane_resolution` for the
# ray decoders (H5RayModel builds 64^2 planes whatever the config says), so the real chain refuses to start.
set -euo pipefail

DRY=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --attached) ;;  # internal: the detached re-execution of the real chain
    *) echo "unknown argument: $arg (use --dry-run)" >&2; exit 2 ;;
  esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="$REPO/.venv/bin/python"
TRAIN="$REPO/h5/train.py"
SCRIPTS="$REPO/h5/scripts"
LR_NEW="1.0e-5"  # YAML needs the dot: 1e-5 would be read as a string
K1_1_ROOT="$HOME/PhD/runs/k1_1"  # read only
REF_ITS="40000,80000,120000"

if (( DRY )); then
  ROOT="${K1_128_DRY_ROOT:-${TMPDIR:-/tmp}/h5_k1_128_dry_$(date +%Y%m%d_%H%M%S)}"
  export CUDA_VISIBLE_DEVICES=""  # the dry run stays on the CPU
  MAX=30; VAL=10; LR_STEP=20; ITS="10,20,30"; N_SHAPES=2
  EXTRA=(--set log_every=10 --set n_rays=64 --set n_points=2000 --set batch_size=2 --set train_subset=4
         --set val_shapes=2 --set val_rays=64 --set num_workers=0)
else
  ROOT="$HOME/PhD/runs/k1_128"
  MAX=120000; VAL=10000; LR_STEP=100000; ITS="40000,80000,120000"; N_SHAPES=200
  EXTRA=()
fi
RUN_HITS="K1_128_hits_8_p128"
RUN_OCC="K1_128_occfrac_128_p128"
mkdir -p "$ROOT"
LOG="$ROOT/chain.log"

if (( ! DRY )) && [[ " $* " != *" --attached "* ]]; then  # detach the real chain from the terminal
  setsid nohup "${BASH_SOURCE[0]}" --attached >> "$ROOT/nohup.out" 2>&1 < /dev/null &
  echo "K1-128 chain started detached (pid $!); log $LOG"
  exit 0
fi

log() { echo "$(date -Is) $*" | tee -a "$LOG"; }

preflight() {  # preflight CONFIG: the planes the model of the config builds have the configured resolution
  local cfg=$1
  local status=0
  (cd "$REPO/h5" && "$PY" -I - "$REPO/h5" "$cfg" <<'EOF') || status=$?
import sys
import torch
import yaml
h5, cfg_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, h5)
from models import build_model
cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
model_cfg = cfg.get("model") or None
want = int((model_cfg or {}).get("plane_resolution", 64))
model = build_model(cfg["target"], model_cfg).eval()
with torch.no_grad():
    planes = model.encode(torch.rand(1, 100, 3) - 0.5)
got = {int(v.shape[-1]) for v in planes.values()}
if got != {want}:
    print(f"preflight FAILED {cfg_path}: config asks for {want}^2 planes, the model builds {sorted(got)}^2 "
          f"(models.py H5RayModel ignores model.plane_resolution)", file=sys.stderr)
    sys.exit(1)
print(f"preflight ok {cfg_path}: planes {want}^2")
EOF
  if (( status != 0 )); then
    if (( DRY )); then
      log "WARNING preflight failed for $cfg (dry run continues; the real chain would stop here)"
    else
      log "ERROR preflight failed for $cfg: the chain does not start (see models.py, H5RayModel)"
      exit 1
    fi
  else
    log "preflight ok for $cfg"
  fi
}

run_train() {  # run_train NAME CONFIG: one run with the K1-1 schedule
  local name=$1 cfg=$2
  local out="$ROOT/$name"
  local resume=()
  if [[ -f "$out/model_last.pt" ]]; then
    resume=(--resume)
  elif [[ -f "$out/log.jsonl" ]]; then
    # a crash before the first validation: train.py refuses to start in a directory with a log and no checkpoint
    log "ERROR $name: $out has log.jsonl but no model_last.pt; move or delete $out and start again"
    exit 1
  fi
  log "START $name (max_it $MAX, val_every $VAL, lr drop $LR_STEP -> $LR_NEW, resume ${#resume[@]})"
  "$PY" "$TRAIN" "$REPO/h5/configs/$cfg.yaml" --out-dir "$out" --max-it "$MAX" "${resume[@]}" \
      --set val_every="$VAL" --set lr_steps="[[${LR_STEP}, ${LR_NEW}]]" "${EXTRA[@]}" 2>&1 | tee -a "$LOG"
  log "END $name"
}

log "K1-128 CHAIN root=$ROOT dry=$DRY"
preflight "$REPO/h5/configs/hits_8_p128.yaml"
preflight "$REPO/h5/configs/occfrac_128_p128.yaml"
run_train "$RUN_HITS" hits_8_p128
run_train "$RUN_OCC" occfrac_128_p128

log "START eval plain (checkpoints $ITS, val split first $N_SHAPES shapes, all rays, setting of training)"
"$PY" "$SCRIPTS/q0_report.py" eval --root "$ROOT" --runs "$RUN_HITS,$RUN_OCC" --its "$ITS" --split val \
    --n-shapes "$N_SHAPES" 2>&1 | tee -a "$LOG"
log "END eval plain"

log "START eval grid (occfrac_128, the K1-1b band selection over the extended grid, checkpoints $ITS)"
"$PY" "$SCRIPTS/q0_report.py" eval --root "$ROOT" --runs "$RUN_OCC" --its "$ITS" --split val \
    --n-shapes "$N_SHAPES" --grid 2>&1 | tee -a "$LOG"
log "END eval grid"
log "K1-128 CHAIN DONE (train and eval; the report is a separate step; K1-1 reference at $REF_ITS in $K1_1_ROOT)"
