"""Profile the unmodified FT19 public interface and verify a causal resume."""
import torch,numpy as np
from trial import now,S,profile,TRANSFER_LOCK,digest,LINE
from world import runtime,domain,frozen,encode,decode,packed,unpacked,energy,state_bytes,restore,fork,commit,start,equal
from materials import survey,specimens


@torch.no_grad()
def benchmark(seed):
    api=runtime(seed);net=api.parent.parent.network(10)
    m,rig,_=domain(api,"bench")
    stats=[];results=[]
    for n in (4,8,16,32):
        p,d=specimens(m,"bench",64*n,n)
        images=survey(m,rig,p,d,"bench",64*n)
        z,signals=frozen(api,m,rig,p,images)
        empty,clear=signals[...,3].amin(),signals[...,3].amax()
        assert clear>0
        def run(i):
            return api.actions.action(m,p,z,net,("strike","side","twist","cycle")[i])
        d0=profile(run,n*2,2*n,1,3)
        stats.append(d0)
        print(n,round(d0["rate"],3),round(d0["peak_mib"],1),flush=True)
        if n==4:
            state=encode(api,m,p,z,signals)
            x=unpacked(packed(state))
            _,pub,lat=decode(api,x)
            # Direct call into the sealed mainline, including the raw RGB-D parser.
            raw=[(im.step,im.rgb.cpu().numpy().reshape(len(p["x"]),3,3,192,192,3),
                  im.z.cpu().numpy().reshape(len(p["x"]),3,3,192,192)) for im in images]
            direct=api.infer({k:v.cpu().numpy() for k,v in p.items()},m.shape,raw)
            errors={k:float(np.abs(direct[k].astype(float)-x[k].astype(float)).max()) for k in z}
            assert max(errors.values())<1.e-5 and np.array_equal(x["absent"],direct["absent"]),errors
            for key in ("strike","twist"):
                a=api.fork(x,key,protect=False)
                b=api.actions.action(m,pub,lat,net,key)
                for col in ("x","v","first","impulse"):
                    assert np.array_equal(a[col],b[col].cpu().numpy()),col
            w=start(m,p,z,net,None,d["height"])
            b=state_bytes(w)
            cpu=restore(w,b)
            q1=commit(fork(w),p,"twist","brake")
            q2=commit(cpu,p,"twist","brake")
            equal(q1,q2)
            untouched=w.x.clone()
            q3=commit(fork(w),p,"strike","coast")
            assert torch.equal(w.x,untouched) and not torch.equal(q1.x,q3.x)
            changed=dict(x)
            changed["x"]=x["x"].copy();changed["x"][0,0,0]+=1.
            try:decode(api,changed)
            except ValueError:pass
            else:raise AssertionError("Modified state accepted")
            results.append(dict(infer=errors,native=True,bytes=len(b),resume=True,immutable=True,
                                residual=max(energy(m,q) for q in (q1,q2,q3))))
        del images
    return dict(trials=stats,proof=results,transfer=TRANSFER_LOCK,work_units=sum(r["valid_cases"] for r in stats))
