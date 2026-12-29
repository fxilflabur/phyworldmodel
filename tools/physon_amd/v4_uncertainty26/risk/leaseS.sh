#!/usr/bin/env bash
# Run a single work queue with a monitored lease, or release the slot on failure.
set -euo pipefail
umask 077
: "${RUN26:?}" "${GPU_LOCK_DIR:?}" "${PY26:?}"
cd "$(dirname "$0")"
here=$(pwd)
job=$1
target=$2
shift 2
[[ "$job" =~ ^[A-Za-z0-9_-]+$ ]]
case "$target" in
  5|6|7) choices=("$target") ;;
  *) exit 67 ;;
esac
[[ "$job" =~ ^s_ ]]
mkdir -p "$RUN26/s_records"
dir=$RUN26/s_records/$job
mkdir "$dir"
exec > "$dir/run.log" 2>&1
export FT_RECEIPT="$dir" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
export XDG_CACHE_HOME="$RUN26/cache" CUDA_CACHE_PATH="$RUN26/cache/cuda" TMPDIR="$RUN26/temp"
date -u +%FT%T.%NZ > "$dir/start"
printf '%s\n' "$@" > "$dir/args"
basename "$here" > "$dir/source"
finish() {
  rc=$?
  if test -n "${mon:-}"; then kill "$mon" 2>/dev/null || :; wait "$mon" 2>/dev/null || :; fi
  if test -n "${held:-}"; then flock -u 9; echo "released GPU $held"; fi
  date -u +%FT%T.%NZ > "$dir/end"
  echo "$rc" > "$dir/rc"
}
trap finish EXIT
idle() {
  local apps info reservations
  reservations=$(find "$GPU_LOCK_DIR" -maxdepth 1 \( -iname "*reserv*$g*" -o -iname "*gpu*$g*reserv*" \) -print -quit) || return 1
  test -z "$reservations" || return 1
  apps=$(nvidia-smi --id="$g" --query-compute-apps=pid --format=csv,noheader) || return 1
  test -z "$apps" || return 1
  info=$(nvidia-smi --id="$g" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) || return 1
  echo "idle check $g $info"
  echo "$info" | awk -F, 'NF==2 && $1+0==0 && $2+0==0{ok=1}END{exit !ok}'
}
for g in "${choices[@]}"; do
  idle || continue
  exec 9<>"$GPU_LOCK_DIR/gpu-$g.lock"
  flock -n 9 || continue
  if idle && sleep 1 && idle; then held="$g"; break; fi
  flock -u 9
done
if [[ -z "${held:-}" ]]; then echo "No idle GPU"; exit 77; fi
echo "$held" > "$dir/gpu"
export CUDA_VISIBLE_DEVICES="$held"
date -u +%FT%T.%NZ > "$dir/acquired"
nvidia-smi --id="$held" --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw --format=csv,nounits -lms 500 > "$dir/samples.csv" 9>&- &
mon=$!
"$PY26" -B -u "$@"
