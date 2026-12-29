"""Non-test synthetic scenes, selected to show a success, a failure and a changed future."""
import sys
import torch
import numpy as np
from setup26 import ROOT,HERE,boot,watch,jsonwrite,jsonread,sha


def subset(bank,ix,b):
    take=lambda v:v[ix].clone() if len(v)==b else v.clone()
    def one(s):
        z={name:{k:take(value) for k,value in s[name].items()} for name in ("state","ctrl","z")}
        z["charge"]=take(s["charge"])
        return z
    return [one(s) for s in bank]


def choose(d,e,sharp):
    k=sharp.argmax(1)
    idx=np.arange(len(k))
    selected=lambda field:d[field][idx,k]
    delta=lambda field,c:d[field][:,c]-selected(field)
    sw=k!=1
    live=d["graph_from_center"][idx,k]>0
    success=delta("position",0)*300.+delta("dynamic",0)+selected("tp")-d["tp"][:,0]+3*sw+live
    bad=-delta("position",1)*300.-delta("dynamic",1)+d["tp"][:,1]-selected("tp")+3*sw+live
    load=(e["truth"][:,0]-d["truth"][:,0])*.6+(e["tp"][idx,k]-d["tp"][idx,k])*.1
    damage=delta("leakage",0)+.2*delta("support",0)+2*sw
    picks=[]
    for v in (success,bad,load,damage):
        picks.append(next(int(i) for i in np.argsort(-v) if int(i)//2 not in {j//2 for j in picks}))
    return picks


def optics(shown,ix):
    m,rig,public,survey,g,cam,p,images=shown
    data={k:v[ix] for k,v in public.items()}
    data.update(shape=np.asarray(m.shape),mode=np.array("notch"))
    query=(3*ix[:,None]+torch.arange(3,device=m.device)).flatten()
    for name,packets,indices in (("survey",survey,query),("cam",images,ix)):
        for packet in packets:
            data[f"{name}_{packet.step}_rgb"]=packet.rgb[indices]
            data[f"{name}_{packet.step}_z"]=packet.z[indices]
    return data


@torch.no_grad()
def main():
    with watch("load"):
        policy=jsonread(ROOT/"seal.json")
        assert sha(ROOT/"seal.json")==sys.argv[1]
        for k,h in policy["files"].items():
            assert sha(HERE/k)==h
        app=boot()[101]
        from common import save
        from acquire26 import measure
        from bank26 import modules,forecast,probabilities
        from run26 import split_reference,pulse_reference,same_prefix
        from scores26 import proceed,score
        from state26 import encode
        nets=modules(app,True,policy["weights"])
    n=64
    folder=ROOT/"show"
    with watch("showcase",n*2):
        shown,wref,hidden=measure(app,"show","notch",0,n)
        m,cam,p,images=shown[4:]
        bank=forecast(app,shown,nets,policy["inverse"],show=True)
        sharp=probabilities(bank["costs"],bank["mass"],policy["decision"])
        clone=split_reference(wref)
        ref=[wref.finish(),pulse_reference(m,p,clone)]
        same_prefix(*ref,29)
        paths=[]
        metrics=[]
        for j,action in enumerate(("free","pulse")):
            y,_=proceed(app,m,p,bank,action)
            paths.append(y)
            metrics.append(score(m,y,ref[j],hidden,bank))
        selected=choose(*metrics,sharp.cpu().numpy())
        ix=torch.as_tensor(selected,device=m.device)
        print("SELECT",selected,sharp[ix],flush=True)
        for a,b in zip(*paths):
            same_prefix(a,b,9)
        subset_states=subset(bank["bank"],ix,2*n)
        q={k:v[ix] for k,v in p.items()}
        snapshot=encode(app,m,q,subset_states,bank["weights"][ix])
        data=dict(version=np.array("ft26-show-v1"),index=ix,xyz=m.ref,ids=m.keep,a=m.a,b=m.b,body=np.array(m.bound),
                  hidden=m.mask,axes=m.axes(p)[ix],weights=bank["weights"][ix],sharp=sharp[ix],costs=bank["costs"][ix])
        for j,action in enumerate(("free","pulse")):
            truth=ref[j]["first"][ix]
            steps=torch.arange(96,160,device=m.device)[None,:,None]
            data[action+"_x"]=torch.stack([ref[j]["x"][ix]]+[
                torch.cat((bank["prefix"][k][ix],y["x"][ix]),1) for k,y in enumerate(paths[j][:4])],1)
            data[action+"_first"]=torch.stack([truth]+[y["first"][ix] for y in paths[j][:4]],1)
            wrong=[]
            lost=[]
            for y in paths[j][:4]:
                force=.01*y["pair"][ix]*(truth[:,None]<=steps)*(m.b<m.bound)[None,None]
                loss=y["loss"][ix]*(truth[:,None]>steps)*(m.b<m.bound)[None,None]/64.
                wrong.append(force.reshape(len(ix),16,4,-1).sum(2))
                lost.append(loss.reshape(len(ix),16,4,-1).sum(2))
            data[action+"_wrong"]=torch.stack(wrong,1)
            data[action+"_support"]=torch.stack(lost,1)
            for key in ("leakage","dynamic","initial","earlier","position","support","tp","truth","pred"):
                data[action+"_stat_"+key]=metrics[j][key][selected,:4]
            assert np.allclose(data[action+"_wrong"].cpu().numpy().sum((2,3)),data[action+"_stat_leakage"],rtol=1.e-5)
            assert np.allclose(data[action+"_support"].cpu().numpy().sum((2,3)),data[action+"_stat_support"],rtol=1.e-5)
        assert torch.equal(data["free_first"].clamp_max(113),data["pulse_first"].clamp_max(113))
        info=dict(space=policy["space"],group="show",shape="notch",seed=101,n=n,selected=selected,
                  calibrated=bank["weights"][ix].argmax(1).tolist(),decision=sharp[ix].argmax(1).tolist())
    with watch("archive",len(ix)):
        save(folder/"examples.npz",data)
        save(folder/"inputs.npz",optics(shown,ix))
        save(folder/"bank.npz",snapshot)
        jsonwrite(folder/"selection.json",info)


if __name__=="__main__":
    main()
