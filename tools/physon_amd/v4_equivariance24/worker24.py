"""A worker claims one independent job at a time, with no automatic retries."""
import sys,os,time,json,traceback,gc
from pathlib import Path
from env24 import read,write,runtime,ROOT,clock
import torch


def run_job(item):
    from tasks24 import run
    return run(item)


def main():
    run=Path(sys.argv[1])
    i=int(sys.argv[2])
    plan=read(run/"plan.json")
    assert run.parent==ROOT/"records" and i in plan["devices"]
    assert torch.cuda.device_count()==1 and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
    runtime()
    for ix,item in enumerate(plan["tasks"]):
        if (run/"pause").exists() or (ROOT/"pause").exists():
            print("PAUSED_AT_BOUNDARY",ix,flush=True)
            return 0
        try:
            with (Path(os.environ["TEMP24"])/run.name/str(ix)).open("x") as f:
                f.write(str(i))
        except FileExistsError:
            continue
        t=time.time()
        receipt=dict(item=item,index=ix,device=i,start=t)
        try:
            torch.cuda.reset_peak_memory_stats()
            print("BEGIN",ix,item,flush=True)
            start=clock()
            info=run_job(item)
            dt=clock()-start
            receipt.update(result=info,end=time.time(),seconds=dt,peak=torch.cuda.max_memory_allocated()/1048576,
                           reserved=torch.cuda.max_memory_reserved()/1048576)
            write(run/f"ok-{ix:04d}.json",receipt)
            print("END",ix,round(dt,3),info.get("summary",""),flush=True)
            gc.collect()
        except Exception as e:
            write(run/f"fail-{ix:04d}.json",dict(receipt,end=time.time(),error=repr(e)))
            traceback.print_exc()
            return 1
    return 0
if __name__=="__main__":
    sys.exit(main())
