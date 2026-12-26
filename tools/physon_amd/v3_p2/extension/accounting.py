"""Post-hoc paired differences vs all-fine and resource accounting. No fitting or prediction."""
import numpy as np
from common import W,S,SEEDS,digest,save_json,read_json
from downstream import PRIMARY,E
from review_tables import BOOT,RNG,N,job,ci,f1nll,dump
from independent import LABELS,GROUPS

PRIMARY_PHASES=("a-bench","a-fit","fine-bench","fine-bench-r1","fm-bench","fm-fit","fm-resume",
                "p-bench","p-fit","test-first","test-rest")
PHASES=("pair-gen","tbench","tiny","rbench","newpolicy","review-first","review-rest")


def accounting(work,phase):
    q=read_json(work/"records"/phase/"queue.json")
    releases=[v for v in q["leases"] if v["kind"]=="release"]
    sec=sum(x["seconds"] for x in releases)
    success=sum(j["status"]=="done" for j in q["jobs"])
    samples=[]
    checks=[]
    for key in q["codes"]:
        root=work/"state"/key
        source=read_json(root/"samples.json")
        samples.extend(source)
        for p in ("lock","release"):
            expected=next(r for r in q["leases"] if r["kind"]==p and r["worker"]==key)
            assert expected==dict(kind=p,worker=key,**read_json(root/(p+".json")))
        checks.append(digest(root/"samples.json"))
    busy=[float(x[2]) for x in samples]
    return dict(phase=phase,leased_workers=q["workers"],completed=success,
                failed=sum(j["status"]=="failed" for j in q["jobs"]),unclaimed=sum(j["status"]=="pending" for j in q["jobs"]),
                queue_seconds=q["wall_s"],lease_seconds=sec,samples=len(samples),
                peak_MiB=max((x["peak_MiB"] or 0) for x in releases),
                gpu_mean_pct=np.mean(busy) if busy else None,gpu_over80_pct=100*np.mean(np.asarray(busy)>80) if busy else None,
                jobs_per_lease_hour=success*3600/sec,workers_ok=sum(x["code"]==0 for x in releases)),checks


def main():
    import review_tables
    dest=W/"records/additional"
    dest.mkdir(exist_ok=False)
    review_tables.OUT=dest
    summary=[]
    checks={}
    for work,phases in ((PRIMARY,PRIMARY_PHASES),(W,PHASES)):
        for phase in phases:
            r,h=accounting(work,phase)
            summary.append(r)
            checks[phase]=h
    dump("efficiency",summary)
    save_json(dest/"telemetry_digests.json",checks)
    w=np.zeros((BOOT+1,N))
    draw=np.random.default_rng(RNG).integers(0,N,(BOOT,N))
    np.add.at(w,(1+np.arange(BOOT)[:,None],draw),1.)
    w[0]=1.
    rows=[]
    for grp in GROUPS:
        stack=[]
        for s in SEEDS:
            f=E/f"stats/trial_{s}.npz"
            assert digest(f)==job(s,"trial")["stats_sha"]
            with np.load(f) as data:
                a=data[grp+"_b"][1,:,:,1,:]
                values=f1nll((w@a.reshape(N,-1)).reshape(len(w),5,5))
                stack.append(values)
        score=np.array(stack)
        for k,l in enumerate(LABELS[:-1]):
            d=score[:,:,k]-score[:,:,-1]
            f=ci(d.mean(0)[:,0])
            z=ci(d.mean(0)[:,1])
            rows.append(dict(group=grp,budget=l,f1_diff=f[0],f1_lo=f[1],f1_hi=f[2],
                             nll_diff=z[0],nll_lo=z[1],nll_hi=z[2],f1_wins=int((d[:,0,0]>0).sum()),
                             nll_wins=int((d[:,0,1]<0).sum())))
    dump("tiny_vs_full",rows)
    print("leases",sum(x["leased_workers"] for x in summary),"GPU h",sum(x["lease_seconds"] for x in summary)/3600)
    for row in rows:
        print(row)
    reports=read_json(PRIMARY/"records/seal.json")
    other=read_json(W/"records/locked.json")
    for m,base in ((reports,S),(other,E)):
        for file,expected in m["artifacts"].items():
            assert digest(base/"models"/file)==expected
    save_json(dest/"audit.json",dict(lease_count=sum(x["leased_workers"] for x in summary),
              gpu_seconds=sum(x["lease_seconds"] for x in summary),
              checked_files=sum(len(z["artifacts"]) for z in (reports,other)),post_hoc=True,
              all_fine_budget="100%",paired_units=N,bootstrap=BOOT,seed=RNG,
              original_protocol_changed=False,astra_calls=0))


if __name__=="__main__":
    main()
