"""Final disjoint subset of non-test material numbers. Hard constraints take precedence."""
import numpy as np
from margin20 import grade

GRID=[(2.4,cap,t,.65,.15,4) for cap in (.72,.76,.80,.84) for t in (.105,.130,.16)]
GRID+=[(2.0,b,t,.47,.15,4) for b in (.73,.78) for t in (.115,.14)]


def route(i):
    assert 0<=i<32
    return (103,106)[i//16],8+i%16


def judge(items):
    results=[]
    for i,settings in enumerate(GRID):
        reports={}
        count=0
        total=0.
        residual=0.
        utility=0.
        for mode in ("X","XB"):
            for noisy in (False,True):
                cases=[]
                for j in range(8,24):
                    if (j%3==2)!=noisy:
                        continue
                    same=[z for y in items if y["block"]==j for z in y["observations"] if z["mode"]==mode]
                    assert len(same)==2
                    cases.append([np.mean([z[k] for z in same],0) for k in ("baseline","old","parent")]+
                                 [np.mean([z["scores"][i] for z in same],0)])
                base,old,orig,new=map(np.concatenate,zip(*cases))
                d,b,c=[grade(z,base) for z in (new,old,orig)]
                d.update(gain=d["both"]-b["both"],over_first=d["both"]-c["both"],tail=d["over"]-b["over"])
                reports[mode+str(int(noisy))]=d
                limits=[(d["force"]-.95)/.02,(d["support"]-1.05)/.04,(d["impulse"]-.999999)/.04,
                        (d["lost_window"]-1.05)/.04,(d["pos"]-1.02)/.02,(d["kinetic"]-1.05)/.025,
                        (-.01-d["f1"])/.01,(.10-d["gain"])/.08,(d["tail"]+1.e-8)/.1]
                if not noisy:
                    count+=sum(int(q>0.) for q in limits)
                    total+=sum(max(0.,q)**2 for q in limits)
                    residual+=(max(0.,(d["force"]-.945)/.009)**2+max(0.,(.12-d["gain"])/.08)**2)
                utility+=(.25 if noisy else 1.)*(2*d["both"]-.45*d["over"]-.3*d["force"]-.4*d["support"]
                                        -15.*max(0.,d["pos"]-1.02))
        results.append(dict(index=i,params=settings,results=reports,key=[count,total,residual-utility,i]))
    return sorted(results,key=lambda z:z["key"])


if __name__=="__main__":
    from gate32 import R,read,persist,success
    success("ceiling",32)
    r=judge([read(R/f"ceiling/extraP_{j}.json")["result"] for j in range(32)])
    persist("ceiling-choice",dict(source="fit",ranking=r,settings=r[0]["params"]))
    print("CONSTRAINED",r[0])
