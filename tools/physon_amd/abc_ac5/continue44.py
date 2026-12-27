"""Use the sealed C5 demo as a live FT10 state, with no inverse pass or prefix replay.

The starter accepts only the exact published example. It needs the FT18-20
physon-transfer directory, world44.npz and the adjacent world, branches and
trial modules. No original camera packets, training data or case generator.
"""
import argparse,hashlib,io,json,os,sys,time
from pathlib import Path

SAMPLE="d6febe667d36d7db2ba334d66f9716a0fb792ae8bc8c2cdfd797fa181b002f47"
INITIAL="014e91640f3652c1d30b7b323b8449b7e76527dd0f5827a4123dc86fb1fb43c2"
PARENT="732fc50ebf513a539f7405cc6659b971b62870f9321d11102a4f164e3f1fc452"
PAIRS=(("shear","augment"),("oblique","coast"),("bend","brake"))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    if not __debug__:raise RuntimeError("Assertions must be enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release",type=Path,required=True)
    ap.add_argument("--state",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--action",choices=("strike","bend","twist","cycle","oblique","shear"))
    ap.add_argument("--then",choices=("coast","brake","augment"))
    args=ap.parse_args()
    if (args.action is None)!=(args.then is None):ap.error("Supply --action and --then together")
    if args.out.exists():raise FileExistsError(args.out)
    if not args.out.parent.is_dir():raise NotADirectoryError(args.out.parent)
    raw=args.state.read_bytes()
    if sha(raw)!=SAMPLE:raise ValueError("Unexpected demonstration snapshot")
    src=Path(__file__).resolve().parent
    release=args.release.resolve()
    if release.name!="physon-transfer" or not (release/"release.json").is_file():raise ValueError("Expected a verified physon-transfer directory")
    os.environ.setdefault("W",str(src.parent))
    os.environ.setdefault("S",str(src.parent))
    # The existing runtime resolves physon-transfer as a sibling of FT_BASE.
    os.environ["FT_BASE"]=str(release.parent/"physon-ft")
    sys.path.insert(0,str(release))
    start=time.monotonic()
    import torch,numpy as np
    from world import runtime,decode,unpacked,resume,energy,equal,commit,fork
    from branches import precise,response
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Bind one verified free device before starting")
    programs=PAIRS if args.action is None else [(args.action,args.then)]
    info={"sample":SAMPLE,"initial":INITIAL,"parent":PARENT,"seed":101,"step":44,
          "sources":{n:sha((src/n).read_bytes()) for n in ("trial.py","world.py","branches.py","continue44.py")}}
    with np.load(io.BytesIO(raw),allow_pickle=False) as arr,torch.no_grad():
        init=arr["initial"].tobytes()
        if sha(init)!=INITIAL:raise ValueError("Unknown initial state")
        state=unpacked(init)
        assert str(state["digest"])==PARENT
        api=runtime(101)
        info["release"]=api.meta["lock"]
        mesh,pub,_=decode(api,state)
        net=api.parent.parent.network(10)
        info["posterior"]=arr["posterior"].tolist()
        info["batch"]=len(pub["x"])
        assert info["batch"]==8 and tuple(mesh.shape)==(6,5,5)
        output={}
        torch.cuda.synchronize()
        ready=time.monotonic()
        for tag in ("weak","strong"):
            data=torch.load(io.BytesIO(arr[tag].tobytes()),weights_only=True,map_location=mesh.device)
            active=resume(mesh,net,data)
            assert active.step==44 and active.neighbors.shape[2]==4
            check=fork(active)
            energy(mesh,active)
            row={}
            for first,second in programs:
                copy=precise(fork(active))
                assert copy.step==44
                terminal=commit(copy,pub,first,second)
                assert terminal.step==160 and not ((~active.live)&terminal.live).any()
                assert equal(check,active) and active.step==44
                result=response(terminal,pub)
                row[first]=dict(then=second,after44=int(((active.first>0)&(active.first<=44)).sum()),
                                additional=int(((terminal.first>44)&(terminal.first<=160)).sum()),
                                response=result.mean(0).tolist(),per_case=result.tolist(),
                                residual=energy(mesh,terminal))
            output[tag]=row
        torch.cuda.synchronize()
        info.update(continuations=output,work_units=len(programs)*2*info["batch"],
                    setup_s=ready-start,continuation_s=time.monotonic()-ready,
                    peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    with args.out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(info,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print("Loaded step 44. Completed",info["work_units"],"branches at step 160.")


if __name__=="__main__":main()
