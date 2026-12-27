# Source in the immutable W0/versions/V directory. No system installation.
export W="$PWD"
export W0="$(dirname "$(dirname "$W")")"
export S="/mnt/sfs_turbo/explorations/projects/physon-abc5-a-20261227"
export FT_BASE="$W0/base/physon-ft"
export PYTHONPATH="$W/src:$W0/base/physon-transfer"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PATH="/opt/explorations/venv/bin:$PATH"
export py="/opt/explorations/venv/bin/python"
test -d "$S" && test -f "$FT_BASE/manifest.json" && test -f "$W/src/trial.py"
