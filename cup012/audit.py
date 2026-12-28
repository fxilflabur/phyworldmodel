"""Full offline verification from the measurement and frames packages. No GPU or model needed."""
from pathlib import Path
import json,hashlib,sys,datetime
import numpy as np
def read(f):return json.loads(f.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(path):
 with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def compare(p,q):
 e=np.linalg.norm(p['P'].astype(float)-q['P'],axis=-1)*1000
 return dict(start_max_mm=float(e[0].max()),trajectory_max_mm=float(e.max()),final_mean_mm=float(e[-1].mean()),final_xor=int(np.sum(p['B'][-1]!=q['B'][-1])),passed=bool(e.max()<=.1 and np.array_equal(p['B'],q['B'])))
def checktrack(p):
 assert all(np.isfinite(p[k]).all()for k in ['P','D','imp','imp2'])
 assert np.all(np.diff(p['B'].astype('i'),axis=-2)>=0)
 assert p['D'].min()>=0 and p['D'].max()<=1 and np.all(p['D'][p['B']]==1)
def pieces(n,src,dst,broken):
 parent=list(range(n))
 def find(i):
  while parent[i]!=i:
   parent[i]=parent[parent[i]];i=parent[i]
  return i
 for a,b in zip(src[~broken],dst[~broken]):
  x=find(int(a));y=find(int(b))
  if x!=y:parent[y]=x
 lab=[find(i)for i in range(n)]
 return np.bincount(lab),np.array(lab)
def audit(R,save):
 d=R/'data'
 def bl(k,name):return rows(d/k/name/'track.npz')
 se=rows(d/'se/model_e2e_traj.npz')
 base=read(R/'baseline-check.json')
 assert sha(d/'se/model_e2e_traj.npz')==base['upstream_trajectory']
 assert all(hashlib.sha256(se[k].tobytes()).hexdigest()==h for k,h in base['all'].items())
 assert se['broken_flags'].sum(1)[-1]==1455 and se['positions'].shape==(56,376,3)
 orig=bl('pilot','original')
 for k,v in [('P','positions'),('B','broken_flags'),('D','damage'),('imp','imp_positions')]:assert np.array_equal(orig[k].astype(se[v].dtype),se[v])
 panels={};times={};refs={}
 for phase in ['pilot','topology','ground','single','double','replay','restore']:
  v=read(d/phase/'run.json');m=v['metrics'];times[phase]=dict(batch=m['batch'],wall=m['total'],device_window_s=m['integration'],physics_and_ipc_s=sum(m['physics_io']),network_ms_after_5=float(np.mean(m['model_ms'][5:])),prepare_s=sum(m['prepare']),selection_s=sum(m['decide']),peak_torch_mib=m['torchMiB'])
  panels[phase]={}
  for tag,o in v['outputs'].items():
   p=bl(phase,tag);checktrack(p)
   assert list(p['B'].sum(1))==o['broken']
   n=len(p['L']);b=p['B'][-1];t=o['touch'][1 if phase in ['double','restore','replay']else 0];index=np.where(p['B'].any(1))[0]
   sizes,groups=pieces(n,p['src'],p['dst'],b)
   j=32 if phase in ['replay','double']else 0
   events=p['events'];assert np.array_equal(events[:,3],np.diff(p['B'].sum(1)))
   panels[phase][tag]=dict(nodes=n,bonds=len(b),final=int(b.sum()),at_start=int(p['B'][j].sum()),at_first_contact=t[0] if t else None,
    target=p['L'][int(t[1])].tolist()if t else None,first_record=int(index[0])*2+(64 if phase=='restore'else 0)if len(index)else None,
    n_parts=int((sizes>0).sum()),largest=int(max(sizes)),handle_in_largest=int((groups[p['L'][:,0]>4]==np.argmax(sizes)).sum()),
    com_dx_mm=float((p['P'][-1]-p['P'][0]).mean(0)[0]*1000),all_proposals=int(events[:,1].sum()),after_guard=int(events[:,2].sum()),submitted=int(events[:,3].sum()))
 ref=bl('single','quiet')
 for k in ['wall','rim','handle','flank','fast','low']:
  t=bl('single',k)
  for key in ['q','P','D','B']:assert np.array_equal(t[key][:7],ref[key][:7])
  v=panels['single'][k];assert v['first_record']>v['at_first_contact']
 assert np.all(~ref['B'])
 assert [panels['single'][k]['target']for k in ['rim','wall','handle','flank']]==[[-4,0,10],[-4,0,5],[6,0,5],[4,1,5]]
 lead=bl('double','wall')
 for k in panels['double']:
  t=bl('double',k)
  for key in ['P','q','D','B','imp','imp2']:assert np.array_equal(t[key][:33],lead[key][:33])
 state=rows(d/'S1.npz')
 for key in ['P','q','D','B','imp']:assert np.array_equal(state[key],lead[key][31:33])
 joint=lead['B'][32];w=lead['D'][32]
 dist=float(np.linalg.norm(lead['P'][32]-lead['imp'][32],axis=1).min())
 assert dist>.03+.01551 and joint.sum()==98 and np.sum((w>0)&~joint)==15
 native=dict(prefix9=True,first_ball_minimum_center_distance_m=dist,broken=int(joint.sum()),active_damage=int(np.sum((w>0)&~joint)),damage_sum=float(w[~joint].sum()),replay={},restart={},ablation={})
 for tag in ('wall','rim','handle','flank','stop'):
  s=bl('double',tag);r=bl('replay',tag);q=bl('restore',tag)
  assert all(np.array_equal(s[k],r[k]) for k in ['P','q','D','B','imp','imp2'])
  native['replay'][tag]=compare(s,r)
  native['restart'][tag]=compare({k:s[k][32:]for k in ['P','B']},q)
  if tag!='stop':
   alt=bl('double',dict(wall='wipe',rim='wipeR',handle='wipeH',flank='wipeF')[tag])
   native['ablation'][tag]=compare(s,alt)
 assert not any(z['passed'] for z in native['restart'].values())
 after=lambda v:rows(d/v/'after.npz')
 p=after('live');checktrack(p)
 assert sha(d/'live/after.npz')==sha(d/'restart/after.npz')==sha(R/'island/data/restart/after.npz')
 assert sha(d/'singleLive/after.npz')==sha(d/'oneRestart/after.npz')
 assert sha(d/'live/S1_0.npz')==sha(R/'input/S1.npz')
 assert set(k for k in read(R/'island/inventory.json') if k.endswith('.npz'))=={'input/S1.npz'}
 init=rows(R/'input/S1.npz');active=init['first']<0
 assert int(init['step'])==64 and int((~active).sum())==41 and int(((init['damage']>0)&active).sum())==87
 assert np.min(np.linalg.norm(init['x'][:-2]-init['x'][-2],axis=1))>init['radius']+.475
 assert np.array_equal(p['B'][:,0],np.broadcast_to(~active,(5,len(active))))
 assert np.array_equal(p['D'][:,0],np.broadcast_to(init['damage'],(5,len(active))))
 assert np.array_equal(p['P'][:,0],np.broadcast_to(init['x'][:-2]*init['scale'],(5,374,3)))
 assert np.all(p['touch'][:4,1]>64) and p['touch'][4,1]==-1
 gpu=dict(first=41,active_damage=87,s1_sha256=sha(R/'input/S1.npz'),after_sha256=sha(d/'live/after.npz'),comparisons={},actions=read(d/'live/report.json')['opts']['actions'])
 for v in ['live','restart','reset','reverse','fine','forget']:
  q=after(v);checktrack(q)
  if v=='reverse':q={k:(t[::-1] if k not in ['L','src','dst'] else t)for k,t in q.items()}
  same=all(np.array_equal(p[k],q[k]) for k in p)
  if v in ('live','restart','reverse','forget'):assert same
  if v=='reset':assert not q['D'][:,0][~q['B'][:,0]].any()
  gpu['comparisons'][v]=dict(equal=same,metrics=read(d/v/'report.json'),final=q['B'][:,-1].sum(1).tolist(),
    differences=[compare({k:p[k][i]for k in ['P','B']},{k:q[k][i] for k in ['P','B']}) for i in range(5)])
 leases=[];ids={}
 for f in sorted((R/'state').glob('*/request.json')):
  home=f.parent;l=read(home/'lock.json');r=read(home/'release.json')
  assert l['gpu']==r['gpu'] and all(not l[t]['reserved'] and not l[t]['process'] and l[t]['memory']<512 and l[t]['load']<=10 for t in ['before','after'])
  assert read(f)['at']<=l['at']<r['at']
  ids.setdefault(l['gpu'],[]).append((l['at'],r['at']))
  leases.append(dict(name=home.name,gpu=r['gpu'],code=r['code'],duration=r['seconds'],peak_mib=r['peak_MiB'],samples=len(read(home/'samples.json'))))
 for spans in ids.values():
  spans.sort();assert all(x[1]<=y[0]for x,y in zip(spans,spans[1:]))
 assert len(leases)==28 and {x['name']for x in leases if x['code']}=={'cold','gpuDev'}
 records=[json.loads(line)for x in (R/'frames').glob('render*.jsonl')for line in x.read_text().splitlines()]
 assert len(records)==len({v['path'] for v in records})==1619 and all((R/'frames'/v['path']).stat().st_size>4000 for v in records)
 wide=[json.loads(r) for r in (R/'frames/wide.jsonl').read_text().splitlines()]
 assert len(wide)==56 and all((R/'frames'/v['path']).stat().st_size>4000 for v in wide)
 stats=dict(origin=base,native=native,panels=panels,explicit=gpu,times=times,leases=leases,gpu_hours=sum(x['duration']for x in leases)/3600,
  renders=dict(frames=len(records),wide_replacements=len(wide),gpus=len({v['slot']for v in records}),total_gpu_h=sum(x['duration'] for x in leases if (x['name'].startswith('render')or x['name']=='wide'))/3600))
 save.mkdir(parents=True,exist_ok=True)
 (save/'verification.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
 print('PASS archive consistency | Cup-0 identical | Cup-1 contact: 4/4 | Cup-2 replay: 5/5 | native restore: 0/5 (retained negative) | explicit restore: 5/5 | GPU leases: 28/28 released')
 print('card hours',stats['gpu_hours'],stats['renders'])
if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]))
