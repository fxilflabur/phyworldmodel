"""Run the v0.4 offline checks in fresh interpreters. Does not use the network or a GPU."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tests",action="store_true",help="also run CPU regressions (PyTorch and SciPy)")
    p.add_argument("--archive",type=Path,help="check seven local ZIPs plus extracted example files and replay")
    a=p.parse_args()
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    def run(file,*args):
        print("Running",file,flush=True)
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE.parent/file),*args],cwd=ROOT,env=env,check=True)
    if not __debug__ or env.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Run this audit without optimization")
    for path in ("v4_ft/verify4.py","v4_window/verify_window.py","v4_confirm/verify_confirm.py",
                 "v4_fast/verify_fast.py","v4_sensor/verify_sensor.py","v4_motion/verify_motion.py"):
        run(path)
    run("v4_runtime/build_review.py","--check")
    if a.archive:
        folder=str(a.archive.resolve(strict=True))
        run("v4_runtime/verify_release.py","--archive",folder)
        run("v4_runtime/build_replay.py",folder,"--check")
    else:
        run("v4_runtime/verify_release.py")
    if a.tests:
        for path in ("v4_ft/test_ft.py","v4_window/test_window.py","v4_sensor/test_observation.py","v4_runtime/test_runtime.py"):
            run(path)
    print("PASS v0.4 offline checks",flush=True)


if __name__=="__main__":
    main()
