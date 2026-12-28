set -eu
export W="$(pwd)"
export PY=/opt/explorations/venv/bin/python
export LEASE=/opt/explorations/runs/wm04-realscene02-pilot-20261225/source/lease.py
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OBJ=/mnt/sfs_turbo/explorations/archives/physon-cup012-20261228
export TMPDIR=$OBJ/tmp
export CK=/mnt/sfs_turbo/impact_m3/runs_impact_t1_v3/qkv_s1.pt
export INIT=/mnt/sfs_turbo/impact_m1/mug_brittle_v20/init_cv_test/G0_init.npz
export SE=$W/vendor/tools/physon_impact
export LD_LIBRARY_PATH=/opt/explorations/deps/blender-lib:${LD_LIBRARY_PATH:-}
umask 077
mkdir -p "$TMPDIR" "$W/logs" "$W/data" "$W/cache"
printf '%s  %s\n' bc3fbcbce67d26921773bd188ba0e0fb85cc5d9cf0d2f5a3baecf3b29905d50a "$LEASE" 70581a65698c04dbc22b5383564ea1e92e23fd0be8995ef2c905ca904689ed8c "$CK" 2d670017032cde9f4acbeaa54070e8042cca68fd0e1080f1f01ad9b2cf8b436b "$INIT" | sha256sum -c --quiet -

