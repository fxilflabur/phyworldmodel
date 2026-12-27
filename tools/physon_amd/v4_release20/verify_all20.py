"""One entry point for primary and follow-up acceptance, optional private archives and interface tests."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,help="Directory containing offline archives and the local lab")
    p.add_argument("--tests",action="store_true",help="Run the isolated runtime API contract with PyTorch")
    args=p.parse_args()
    if args.tests and not args.archive:
        p.error("--tests requires --archive")
    opt=["--archive",str(args.archive.resolve())] if args.archive else []
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="-1")
    def run(file,*switches,isolated=False):
        cmd=[sys.executable,*(["-I"] if isolated else []),"-B","-X","utf8",str(HERE/file),*switches]
        subprocess.run(cmd,cwd=ROOT,env=env,check=True)
    run("verify20.py",*opt)
    run("verify_y20.py",*opt)
    run("diagnosis20.py","--check")
    run("board20.py","--check",*opt)
    if args.tests:
        run("contract20.py",str(args.archive.resolve()),isolated=True)
        run("verify_runtime20.py",str(args.archive.resolve()),isolated=True)
    print("PASS FT18–20: both panels, preserved failures, diagnostic counts and source-backed views")


if __name__=="__main__":
    main()
