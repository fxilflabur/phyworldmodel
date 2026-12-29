#!/usr/bin/env bash
# Execute inside a versioned source snapshot. Hold one shared lease for exactly one process.
set -euo pipefail
umask 077
base=/mnt/sfs_turbo/explorations/projects/physon-ft21-23-20261229
py=/opt/explorations/venv/bin/python
locks=/opt/explorations/logs
export FT_ROOT=$base PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
export TMPDIR=$base/temp XDG_CACHE_HOME=$base/cache CUDA_CACHE_PATH=$base/cache/cuda
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
export FT_PARENT=/dev/shm/physon-ft21-23-20261229/physon-followup
test -x "$py" && test -e "$FT_PARENT/recheck.json"
tag="$1"
shift
[[ "$tag" =~ ^[A-Za-z0-9_-]+$ ]]
dir="$base/records/$tag"
mkdir "$dir"
echo "$PWD" > "$dir/source"
exec > >(tee "$dir/run.log") 2>&1
printf '%s\n' "$@" > "$dir/args"
date -u +%FT%TZ > "$dir/start"
finish() {
  rc=$?
  date -u +%FT%TZ > "$dir/end"
  echo "$rc" > "$dir/rc"
  if test -n "${mon:-}"; then kill "$mon" 2>/dev/null || :; wait "$mon" 2>/dev/null || :; fi
  if test -n "${held:-}"; then flock -u 9; echo "released GPU $held" ; fi
}
trap finish EXIT
idle() {
  local p info
  test -z "$(find "$locks" -maxdepth 1 \( -iname "*reserv*$g*" -o -iname "*gpu*$g*reserv*" \) -print -quit)" || return 1
  p=$(nvidia-smi --id="$g" --query-compute-apps=pid --format=csv,noheader) || return 1
  test -z "$p" || return 1
  info=$(nvidia-smi --id="$g" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits) || return 1
  echo "gpu $g: $info"
  echo "$info" | awk -F, 'NF==3 && $2+0<=8 && $3+0==0{ok=1}END{exit !ok}'
}
for g in 6 7 5 4 3 2 1 0; do
  idle || continue
  exec 9<>"$locks/gpu-$g.lock"
  flock -n 9 || continue
  if idle && sleep 1 && idle; then held="$g"; break; fi
  flock -u 9
done
if [[ -z "${held:-}" ]]; then echo 'No idle GPU available'; exit 77; fi
export CUDA_VISIBLE_DEVICES="$held" FT_RECEIPT="$dir"
echo "$held" > "$dir/gpu"
nvidia-smi --id="$held" --query-gpu=timestamp,index,uuid,memory.used,utilization.gpu,power.draw --format=csv,nounits -lms 1000 > "$dir/samples.csv" 9>&- &
mon=$!
"$py" -B -u "$@"
