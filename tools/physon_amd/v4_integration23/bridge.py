"""Controlled, label-blind transfer of frozen FT10C into the FT19R -> FT22 pipeline."""
from pathlib import Path
import os,sys,datetime as dt,time,json
import torch
import numpy as np
base=Path(os.environ["FT_ROOT"])
COVERAGE="98b7023fb3f0a8ea4a0ce65896fcff0f73bf226beca4ad3a6736513ca5cfbe3c"
LOCK_C="1fbb54896575e505919ea86d1082bbc078f244a23fd0b162ee0ec77bfd5a703f"
LOCK="b5557a9a1fab6526526429ae9f450dd948bc74ecd1c9c9b864542a3928627db4"
sys.path.insert(0,str(base/"bundles"/COVERAGE[:16]))
from materials_c import WORK,HERE_C,runtime,solid,network,sha,ROOT,SEEDS,read,write,save,RECEIPT,numpy,timed,VERSION
DIR=Path(__file__).resolve().parent
DEST=ROOT/"private/integration"
SPACE=2026122927
PLAN={"base":64,"cross":64}


def inventory():
    assert sha(HERE_C/"manifest.json")==COVERAGE
    assert sha(WORK/"lock.json")==LOCK_C and sha(ROOT/"private/test/lock.json")==LOCK
    for k,h in read(HERE_C/"manifest.json").items():
        assert sha(HERE_C/k)==h
    files=read(DIR/"manifest.json")
    for k,h in files.items():
        assert sha(DIR/k)==h
    return dict(schema="ft10c-ft22",space=SPACE,seeds=list(SEEDS),panels=PLAN,base=VERSION,coverage=COVERAGE,
                lock_m=LOCK_C,lock_b=LOCK,files=files,code=sha(DIR/"manifest.json"),batch=32)


def freeze():
    meta=inventory()
    meta["created"]=dt.datetime.now(dt.timezone.utc).isoformat()
    DEST.mkdir(exist_ok=False)
    write(DEST/"lock.json",meta)
    print("LOCK",sha(DEST/"lock.json"),flush=True)


def acquire(app,panel,start,n,study=True):
    from scenes import image_seed,population,probe,expose,PULSE,oracle
    from memory22 import sequential,drive,suffix
    m,rig,_=app.primary.domain((6,5,5))
    family=[SPACE,int(study),int(panel=="cross"),0]
    p,h=population(m,family,start,n)
    if panel=="cross":
        drawn=[]
        for i in range(start,start+n):
            g=np.random.default_rng([*family,i,54])
            drawn.append(g.uniform([[.75,.68],[.04,.02]],[[.99,.99],[.24,.20]]))
        p["materials"]=torch.as_tensor(np.array(drawn,np.float32),device=m.device).repeat_interleave(2,0)
    clean,res=probe(m,p,truth=h)
    frames=[expose(rig,clean[:,j].contiguous(),t,image_seed(family,start,320+j),False) for j,t in enumerate(PULSE)]
    truth=oracle(h)
    world=sequential(m,p,truth,None)
    ref=suffix(m,world,drive(m,p))
    return (m,rig,p,frames),(truth,ref,float(res.max()))


def infer(app,visible,net,sort_by_hardness):
    m,rig,p,frames=visible
    u=app.primary
    if sort_by_hardness:
        flip=p["materials"][:,0,0]>p["materials"][:,1,0]
        shell=p["shell"]
        mat=torch.where(flip[:,None,None],p["materials"].flip(1),p["materials"])
        shell=torch.where(flip[:,None]&(shell>=0),1-shell,shell)
        q=dict(p,shell=shell,materials=mat)
    else:
        q=p
    x=u.mgmt.observe(m,rig,q,net,frames,True)
    old=u.reader.estimate(m,u.model("B"),x,q,app.policy["prior"],app.policy["decode"])
    old["uncertain"]=u.aux.supplemental(m,q,net,x,old,u.model("E"))
    final=app.material.correct(m,q,net,x,old,app.model("B"),app.policy["field"])
    if sort_by_hardness:
        final["material"]=torch.where(flip[:,None],1.-final["material"],final["material"])
    return final


def evaluate(app,candidate,panel,raw):
    from memory22 import sequential,suffix,drive
    from run22 import scores
    visible,(truth,ref,probe)=raw
    m,rig,p,frames=visible
    original=solid(app)
    z0=infer(app,visible,original,False)
    z1=infer(app,visible,candidate,False)
    flipped=p["materials"][:,0,0]>p["materials"][:,1,0]
    assert bool(flipped.all()) if panel=="cross" else not bool(flipped.any())
    canonical=infer(app,visible,candidate,True) if flipped.any() else z1
    streams=[("original",z0,original),("forward",z0,candidate),("both",z1,candidate)]
    if panel=="cross":
        streams.append(("canonical",canonical,candidate))
    output={}
    errors=[]
    for key,est,impl in streams:
        w=sequential(m,p,est,impl)
        y=suffix(m,w,drive(m,p))
        q=scores(m,y,ref)
        q.update(material=(truth["material"]-est["material"]).square().mean(1),
                 brier=(truth["absent"].float()-est["prob"]).square().mean(1))
        output.update({key+"_"+k:numpy(v) for k,v in q.items()})
        errors.append(float(y["residual"].max()))
    if panel=="base":
        output.update({k.replace("both_","canonical_",1):v for k,v in output.items() if k.startswith("both_")})
    # No other code sees the true internal field. These two paths only diagnose the material-law error.
    for key,model in (("known_original",original),("known_broad",candidate)):
        w=sequential(m,p,truth,model)
        y=suffix(m,w,drive(m,p))
        q=scores(m,y,ref)
        output.update({key+"_"+k:numpy(v) for k,v in q.items()})
        errors.append(float(y["residual"].max()))
    assert all(np.isfinite(v).all() for v in output.values())
    return output,dict(probe_residual=probe,max_residual=max(errors+[float(ref["residual"].max())]),
                       paths=len(streams)+2,prior_relabel=bool(flipped.any()))


@torch.no_grad()
def execute(mode,digest=None):
    pilot=mode in ("pilot","cpu")
    if not pilot:
        assert sha(DEST/"lock.json")==digest
        h=read(DEST/"lock.json")
        h.pop("created")
        assert h==inventory()
    seeds=(101,) if pilot else SEEDS
    n=1 if mode=="cpu" else 32
    out=RECEIPT/"pilot" if pilot else DEST/"scores"
    out.mkdir()
    apps={s:runtime(s,"cpu" if mode=="cpu" else "cuda") for s in seeds}
    models={s:network(apps[s],"broad",read(WORK/"lock.json")["weights"]) for s in seeds}
    rows=[]
    for panel in PLAN:
        for start in range(0,n if pilot else PLAN[panel],n):
            begin=time.monotonic()
            with timed("probe_and_reference",2*n,panel=panel,start=start):
                shared=acquire(apps[101],panel,start,n,not pilot)
            tests=[]
            meta=[]
            with timed("transfer",2*n*len(seeds),panel=panel,start=start):
                for seed in seeds:
                    data,info=evaluate(apps[seed],models[seed],panel,shared)
                    assert max(info["max_residual"],info["probe_residual"])<=2.e-5
                    tests.append(data)
                    meta.append(dict(seed=seed,**info))
                del shared
            name=f"{panel}_{start:04d}"
            f=out/(name+".npz")
            save(f,{k:np.stack([d[k] for d in tests]) for k in tests[0]})
            row=dict(name=name,sha=sha(f),lock=digest,start=start,panel=panel,families=n,info=meta,
                     seeds=list(seeds),elapsed=time.monotonic()-begin)
            rows.append(row)
            print("TRANSFER",panel,start,row["sha"],flush=True)
    write(out/"index.json",dict(lock=digest,items=rows))


@torch.no_grad()
def render_data():
    from simulate_c import construct
    from glass22 import source,capture,METRICS
    app=runtime(101)
    raw=source()
    alt=network(app,"broad",read(WORK/"lock.json")["weights"])
    m=app.primary.domain((7,7,5))[0]
    spec=[(name,old) for name in ("original","broad","reference") for old in (False,True)]
    n=len(spec)
    x=np.repeat(raw["materials"],n,axis=0)
    height=np.full(n,5.5)
    pattern=np.array([s[1] for s in spec])
    flags=np.array([31 if s[0]=="reference" else 0 for s in spec])
    world,_,_=construct(app,raw,x,height,pattern,solid(app),flags)
    new=alt.encode(torch.as_tensor(x,device=m.device))
    kind=(m.mask[m.a].long()+m.mask[m.b].long())[None].expand(n,-1)
    from bodies10 import gather
    table=gather(new,kind)
    world.mat[2:4]=table[2:4]
    world.spring[2:4]=new[2:4,0,2:3]
    world.damper[2:4]=new[2:4,0,3:4]
    world.last_k[2:4]=alt.response(table,world.history.float())[0][2:4].double()
    before=world.live.clone()
    graph,output=capture(world)
    frames=[world.x.clone()]
    records=[]
    for j in range(600):
        graph.replay()
        frames.append(world.x.clone())
        records.append(output.clone())
    log=torch.stack(records)
    assert torch.isfinite(log).all()
    assert not log[:,:,[METRICS.index(k) for k in ("invalid","dead_force","anchor_shift")]].any()
    fresh=(world.first>0)&before&(m.b<m.bound)
    counts=fresh.sum(1)
    outer=(fresh&~m.mask[m.a]&~m.mask[m.b]).sum(1)
    expected=read(ROOT/"records/c_check/diagnostic.json")["101"]["broad"]["new"][1]
    assert counts.tolist()==[109,296,*expected,347,284]
    f=RECEIPT/"matched_positions.npz"
    save(f,dict(x=torch.stack(frames),a=m.a,b=m.b,core=m.mask,first=world.first,prior=before,names=np.array(METRICS),log=log))
    write(RECEIPT/"positions.json",dict(sha=sha(f),seed=101,counts=counts.tolist(),outside=outer.tolist(),
             height=5.5,branches=spec,material_model=sha(WORK/"broad_101.pt")))
    print("MATCHED",counts.tolist(),outer.tolist(),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    elif sys.argv[1]=="demonstrate":
        render_data()
    elif sys.argv[1] in ("cpu","pilot","score"):
        execute(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
    else:
        raise SystemExit("Expected a mode")
