"""Post-hoc paired diagnostics only. These results never feed training or acceptance."""
import argparse
import csv
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]/"results"
OUT=ROOT/"amd_v04_delivery/tables/horizon.csv"
STEPS=("post48","pos4","pos8","pos")
BONDS=("lost48","lost255","drag48","drag255","leak48","leak255")
PAIRS=[("revision","FT8",c+"_LATCH",c+"_"+base) for c in ("X","XB") for base in ("HR","ENERGY")]
PAIRS.extend([("wave","FT9","VD",k) for k in ("OPEN","V","A")])
PAIRS.extend([("revision","FT9",a,b) for a,b in (("VDR","VD"),("JV","V"),("JVD","VD"))])


def load(folder,stage,path,fields,group):
    part="primary" if group=="main" else "controls"
    f=ROOT/("amd_v04_"+folder)/"tables"/f"{stage}_{path}_{part}.csv"
    with f.open(encoding="utf8",newline="") as stream:
        header=stream.readline().rstrip().split(",")
    cols=[header.index(k) for k in ("scene","seed","layout",*fields)]
    data=np.loadtxt(f,skiprows=1,delimiter=",",usecols=cols).reshape(-1,8,len(cols))
    if group=="stress":
        data=data[64:]
    start=0 if group=="main" else 320
    assert len(data)==(256 if group=="main" else 128)
    assert (data[:,:,0]==np.arange(start,start+len(data))[:,None]).all()
    assert (data[:,:,1]==np.arange(101,109)[None]).all()
    assert np.isfinite(data).all()
    return data


def compute(group,seed):
    entries=[]
    samples=[]
    for folder,stage,a,b in PAIRS:
        fields=STEPS+BONDS if stage=="FT8" else STEPS
        x=load(folder,stage,a,fields,group)
        y=load(folder,stage,b,fields,group)
        assert np.array_equal(x[:,:,:3],y[:,:,:3])
        for j,field in enumerate(fields,3):
            candidate,base=x[:,:,j],y[:,:,j]
            delta=candidate-base
            entries.append(dict(panel=folder,group=group,stage=stage,left=a,right=b,metric=field,
                          n=len(x),candidate=candidate.mean(),control=base.mean(),change=candidate.mean()/base.mean()-1.,
                          delta=delta.mean(),improved_cases=int((delta.mean(1)<0).sum()),
                          improved_seeds=int((delta.mean(0)<0).sum())))
            samples.append(delta)
    n=len(samples[0])
    # Independently sample scene and training-seed axes. A given draw is shared by all matched contrasts.
    g=np.random.default_rng(seed)
    values=np.stack(samples,axis=-1)
    estimates=[]
    for _ in range(50):
        a=g.multinomial(n,np.full(n,1./n),size=1000)
        b=g.multinomial(8,np.full(8,.125),size=1000)
        weights=(a[:,:,None]*b[:,None,:]).reshape(1000,-1)/(n*8.)
        estimates.append(weights@values.reshape(n*8,-1))
    q=np.quantile(np.vstack(estimates),[.025,.975],axis=0)
    for i,r in enumerate(entries):
        yield dict(r,lo95=q[0,i],hi95=q[1,i])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    args=p.parse_args()
    logs=[*compute("main",2026122791),*compute("stress",2026122792)]
    assert len(logs)==128
    if args.create:
        with OUT.open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(logs[0]),lineterminator="\n")
            w.writeheader()
            for row in logs:
                w.writerow({k:(format(v,".13g") if isinstance(v,float) else v) for k,v in row.items()})
    with OUT.open(encoding="utf8",newline="") as stream:
        saved=list(csv.DictReader(stream))
    assert len(saved)==len(logs)
    for expected,actual in zip(logs,saved):
        assert set(expected)==set(actual)
        for k,v in expected.items():
            if isinstance(v,str):
                assert v==actual[k]
            else:
                assert np.isclose(v,float(actual[k]),rtol=1e-9,atol=1e-12)
    print("PASS post-hoc horizon diagnostics, 128 paired differences, 50000 crossed draws per group")


if __name__=="__main__":
    main()
