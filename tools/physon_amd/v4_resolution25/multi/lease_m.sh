#!/usr/bin/env bash
# Scoped batch runner. Absolutes and the reserved GPU ID are supplied by the operator.
set -euo pipefail
umask 077
: "${FT_ROOT:?}" "${FT_PYTHON:?}" "${FT_LOCKS:?}" "${FT_DEVICES:?}"
root="$FT_ROOT"
locks="$FT_LOCKS"
py="$FT_PYTHON"
export FT_PARENT="${FT_PARENT:-$root/physon-followup}"
test -f "$FT_PARENT/recheck.json" && test -x "$py"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$root/temp" CUDA_CACHE_PATH="$root/cache/cuda" XDG_CACHE_HOME="$root/cache"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
tag="$1"; shift
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]]
export FT_RECEIPT="$root/records/$tag"
mkdir "$FT_RECEIPT"
dir="$FT_RECEIPT"
exec > "$dir/run.log" 2>&1
date -u +%FT%TZ > "$dir/start"
basename "$PWD" > "$dir/source"
printf '%s ' "$@" > "$dir/args"
finish() {
    rc=$?
    if test -n "${mon:-}"; then kill "$mon" 2>/dev/null || :; wait "$mon" 2>/dev/null || :; fi
    if test -n "${held:-}"; then flock -u 9; echo "released GPU $held"; fi
    date -u +%FT%TZ > "$dir/end"
    echo "$rc" > "$dir/rc"
}
trap finish EXIT
idle() {
    local info p
    test -z "$(find "$locks" -maxdepth 1 \( -iname "*reserv*$g*" -o -iname "*gpu*$g*reserv*" \) -print -quit)" || return 1
    p=$(nvidia-smi --id="$g" --query-compute-apps=pid --format=csv,noheader) || return 1
    test -z "$p" || return 1
    info=$(nvidia-smi --id="$g" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) || return 1
    echo "precheck GPU $g $info"
    echo "$info" | awk -F, 'NF==2 && $1 ~ /^[ ]*[0-9]+[ ]*$/ && $2 ~ /^[ ]*[0-9]+[ ]*$/ && $1+0<=8 && $2+0==0{ok=1}END{exit !ok}'
}
for g in $FT_DEVICES; do
    [[ "$g" =~ ^7$ ]] || exit 64
    idle || continue
    exec 9<>"$locks/gpu-$g.lock"
    flock -n 9 || continue
    if idle && sleep 1 && idle; then held="$g"; break; fi
    flock -u 9
done
if test -z "${held:-}"; then echo 'No idle GPU'; exit 77; fi
export CUDA_VISIBLE_DEVICES="$held"
echo "$held" > "$dir/gpu"
date -u +%FT%TZ > "$dir/acquired"
nvidia-smi --id="$held" --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw --format=csv,nounits -lms 500 > "$dir/samples.csv" 9>&- &
mon=$!
"$py" -B -u "$@"
