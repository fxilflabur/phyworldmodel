"""A finite queue. Worker picks the longest remaining unit and rechecks the lease each time."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


def run(label, jobs):
    root = Path(os.environ["FT_ROOT"])
    devices = os.environ["FT_DEVICES"].split()
    assert len(devices) == len(set(devices)) and set(devices) <= {"4","5"}
    assert len(set(job[1] for job in jobs)) == len(jobs)
    todo = sorted(jobs,key=lambda job: -job[0])
    records = []
    mutex = threading.Lock()
    out = root / "records" / (label+".jsonl")
    started = time.time()
    def record(row):
        with out.open("a",encoding="utf8") as file:
            print(json.dumps(row), file=file, flush=True)
        print(json.dumps(row),flush=True)
    with out.open("x"):
        pass
    record(dict(begin=started,workers=len(devices),planned=len(todo),jobs=todo))
    def worker(device):
        while True:
            with mutex:
                if not todo or (root / "pause").exists():
                    return
                job = todo.pop(0)
            _, name, *cmd = job
            begin = time.time()
            rc = subprocess.run(["bash","lease25.sh",name,*cmd],
                                env={**os.environ, "FT_DEVICES":device}).returncode
            with mutex:
                row = dict(device=device,name=name,seconds=time.time()-begin,start=begin,end=time.time(),rc=rc)
                records.append(row)
                record(row)
                if rc == 77:
                    todo.insert(0,[job[0],name+"_retry",*cmd])
                    return
                if rc != 0:
                    return
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(worker, devices))
    succeeded = sum(row["rc"]==0 for row in records)
    record(dict(end=time.time(),seconds=time.time()-started,succeeded=succeeded,pending=len(todo)))
    if succeeded != len(jobs):
        raise SystemExit(1)


if __name__ == "__main__":
    jobs = json.loads((Path(os.environ["FT_ROOT"])/"temp"/(sys.argv[1]+".json")).read_text())
    run(sys.argv[1],jobs)
