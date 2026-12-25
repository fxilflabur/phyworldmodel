"""One immutable set of physical sources. No solver or test-outcome access."""
from pathlib import Path
import random,json,hashlib,itertools,sys
from briefs import h,sha,put,read,PAT
R=Path(__file__).resolve().parents[1]
SEEDS=[204131,204137,204143]
SIZES=[96,768];WIDTHS=[96,320];ARMS=['C','K','S']
SPLITS={'fit':(768,4515101),'dev':(96,4515102),'test':(192,4515103)}
STEPS=3072;BATCH=128;ROWS=23;T=144
def job(arm,n,w,sd):return f'{arm}-d{n}-h{w}-{sd}'
def alljobs():
    return [job(a,n,w,s) for w,n,s,a in itertools.product(WIDTHS[::-1],SIZES[::-1],SEEDS,['K','C','S'])]
def make(split):
    count,seed=SPLITS[split];events=[]
    m=random.Random(seed);c=random.Random(seed+1000);d=random.Random(seed+2000)
    def r(g,a,b):return round(g.uniform(a,b),6)
    for i in range(count):
        me=dict(length=r(m,3.52,4.11),width=r(m,1.49,1.85),wheelbase=r(m,1.99,2.61),mass=r(m,715,1160),
          cargo=r(m,32,125),chest=r(m,1.40,1.70),stroke=r(m,.46,.82),lid=r(m,9,20.5),
          layout=list(PAT)[i%6],mount=m.choice(['fixed','rail']),brake=r(c,.67,.97))
        cmds=dict(duration=r(c,.28,.32),unlock=c.choice([None,1.5,1.825,2.,2.25]),
             speeds=[r(c,v-.12,v+.12)for v in [4.1,4.92,5.72,6.50]],slow=r(c,2.55,2.75))
        strengths=[round(1000*r(d,x-16,x+16),2)for x in [235,315,395,475]]
        events.append(dict(spec=me,inputs=cmds,strengths=strengths))
    return events
def specs_sig(q):
    return tuple(round(q[k],2)for k in ('length','width','wheelbase','mass','cargo','chest','stroke','lid'))
if __name__=='__main__':
    previous=R.parent/'wave1';old=read(previous/'deliver/evidence/p0-01/out/frozen.json')['specs']
    old=[*old['fit'],*old['test'],read(previous/'cases/manifest.json')['sources'][0]['manual']]
    seen=set(map(specs_sig,old));assert len(seen)==29
    groups={};roster={}
    for k in SPLITS:
        items=make(k)
        for v in items:
            sig=specs_sig(v['spec']);assert sig not in seen;seen.add(sig)
        groups[k]=items
        roster[k]=dict(n=len(items),digest=h(items),keys=[h(v)for v in items])
    past=read(previous/'deliver/evidence/p0-01/out/export.json')['rows']
    reg=[{k:v[k]for k in ['group','change','tag','L0','L1']}for v in past if v['group'] in [21,25,27]and v['change']in [0,3]]
    assert len(reg)==6
    put(R/'cases/design.json',dict(splits=roster,jobs=alljobs(),version='w15-a',prev=reg,
        archive=sha(previous/'src/dynamics.py'),seed=SEEDS,steps=STEPS,batch=BATCH))
    print([(k,v['n'],v['digest'])for k,v in roster.items()],len(alljobs()))
