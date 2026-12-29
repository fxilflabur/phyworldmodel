"""Paired independent t=80 training samples for transfer across material sets."""
import sys
import time
from base_m import (torch,np,SEEDS,ROOM,RECEIPT,START,setup,scene,infer_state,write,sha)


@torch.no_grad()
def build(context,split,offset,n):
    from common import timed
    from fields_m import tokens,mix,physical_scale
    from matter16 import specimen
    key = f"{split}_{offset}"
    with timed("acquire",2*n,key=key):
        g,rig,p,images,perm,true = scene(context,split,"trio",offset,n)
    with timed("reconstruct",2*n,key=key):
        est,w,_ = infer_state(context,g,rig,p,images)
    with timed("prepare",2*n,key=key):
        data = tokens(g,p,est,w)
        axes = g.old.axes(p)
        delta = [specimen(fine[:,:g.bound]-mix(g,coarse),axes)
                 for fine,coarse in ((true.x,w.x),(true.v,w.v))]
        data["target"] = torch.cat(delta,2)/physical_scale(g)
        assert all(v.isfinite().all() for v in data.values())
    with timed("cpu_copy",2*n,key=key):
        tensors = {k:v.cpu() for k,v in data.items()}
    with timed("export",2*n,key=key):
        if split!="bench":
            name = ROOM/(key+".pt")
            with name.open("xb") as f:
                torch.save(tensors,f)
            meta = dict(split=split,seed=context[0].seed,start=START[split]+offset,families=n,
                        sha=sha(name),bytes=name.stat().st_size)
            write(ROOM/(key+".json"),meta)
    return float(data["target"].abs().mean())


def main(mode):
    first = setup(101)
    from common import timed,LOG,sync
    if mode=="bench":
        results = []
        start = 0
        for i,n in enumerate((8,32,64,64,64)):
            sync()
            begin = time.monotonic()
            score = build(first,"bench",start,n)
            sync()
            seconds = time.monotonic()-begin
            row = dict(families=n,batch=2*n,seconds=seconds,rate=2*n/seconds,warmup=i==0,
                       peak_mib=max(q["peak_mib"] for q in LOG[-5:]),score=score)
            print("BENCH",row,flush=True)
            results.append(row)
            start += n
        write(RECEIPT/"baseline.json",dict(batches=results))
        return
    assert mode=="build"
    bench = RECEIPT.parent/"mbench"/"baseline.json"
    assert bench.is_file()
    ROOM.mkdir()
    parents = [first]+[setup(s) for s in SEEDS[1:]]
    for split,count in (("fit",8),("dev",2)):
        for i in range(count):
            value = build(parents[i%len(parents)],split,i*64,64)
            print("COLLECT",split,i,value,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
