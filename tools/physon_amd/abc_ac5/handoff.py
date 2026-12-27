"""Reopen the C5 state without packets, label lookup or a new inverse pass."""
from trial import S,RECORD,read,digest,inherited,now,W,TRANSFER_LOCK
from world import runtime,unpacked,decode,packed,restore,fork,commit,equal,start,energy,LEVELS
from evidence import Reader,prob
from branches import precise,response
import torch
import numpy as np


def check(key):
    item=read(RECORD/f"{key}-receipt.json")
    assert item["mainline"]==TRANSFER_LOCK
    for f in item["shared"]:assert digest(W/"src"/f)==item["program"]["src/"+f],f
    incoming=inherited()
    assert all(incoming[name]==h for name,h in item["weights"].items())
    return item


def reader(seed):
    release=check("c")
    name=f"reader_{seed}.pt"
    data=torch.load(W.parents[1]/"inherited"/name,map_location="cpu",weights_only=True)
    net=Reader()
    net.load_state_dict(data["state"])
    return net.eval().requires_grad_(False).cuda(),release["calibration"]


@torch.no_grad()
def reopen(seed):
    tic=now()
    rec=check("c")
    f=S/"stats"/"world44.npz"
    assert digest(f)==rec["example"]
    api=runtime(seed)
    net=api.parent.parent.network(10)
    model,recipe=reader(seed)
    with np.load(f,allow_pickle=False) as data:
        assert set(data.files)=={"initial","weak","strong","h","context","height","posterior"}
        state=unpacked(data["initial"].tobytes())
        m,p,z=decode(api,state)
        h=torch.tensor(data["height"],device=m.device)
        estimate=prob(model,{k:torch.tensor(data[k],device=m.device) for k in ("h","context")},recipe["temperature"])
        assert np.array_equal(estimate.cpu().numpy(),data["posterior"])
        result={};examples={};maxima=[]
        # Exercise the publicly supported native interface on both ordinary and protected paths.
        for kind in ("side","notch","cycle"):
            row={}
            for protect in (False,True):
                out=api.fork(state,kind,protect=protect)
                assert str(out["parent_digest"])==str(state["digest"])
                assert np.isfinite(out["x"]).all() and np.isfinite(out["v"]).all()
                row[str(int(protect))]=dict(impulse=float(out["impulse"].mean()),finite=True)
            result[kind]=row
        # The known public mesh and network are reattached. No hidden internal realization is available.
        for tag,factor in zip(("weak","strong"),LEVELS):
            control=start(m,p,z,net,factor,h)
            active=restore(control,data[tag].tobytes())
            assert active.step==44 and equal(active,control)
            tasks={}
            for key,second in (("shear","augment"),("oblique","coast"),("bend","brake")):
                a=commit(precise(fork(active)),p,key,second)
                b=commit(precise(fork(control)),p,key,second)
                assert equal(a,b)
                assert not ((~active.live)&a.live).any()
                maxima.append(energy(m,a))
                tasks[key]=dict(after44=int(((active.first>0)&(active.first<=44)).sum()),
                               additional=int(((a.first>44)&(a.first<=160)).sum()),response=response(a,p).mean(0).tolist())
                if tag=="weak":
                    examples[key]=dict(positions=[a.frames[t][0][0].float().tolist() for t in (0,44,80,112,160)],
                            edges=torch.stack([m.a,m.b],1).tolist(),target=m.bound,onset=a.first[0].int().tolist(),
                            times=[0,44,80,112,160])
            assert equal(active,control)
            result[tag]=tasks
    return dict(mainline=TRANSFER_LOCK,source=rec["example"],root=str(state["digest"]),exact=True,
                example=examples,posterior=estimate.cpu().tolist(),verification=result,physics=max(maxima),
                work_units=8*18,wall_s=now()-tic)
