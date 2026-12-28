"""Export the frozen numerical records. No training, inference, external request or unpickling."""
from pathlib import Path
import numpy as np, base64, io, json, subprocess as sp, hashlib, sys, itertools
from PIL import Image
here=Path(__file__).resolve().parent
out=here.parent
root=out.parents[1]
assert (root/'phyworldmodel').is_dir()
R=root/'archives/physon-ft18-20-20261227'
P=root/'phyworldmodel/results/amd_v04_transferlab'
A=root/'physon-abc-20261227/a/results'
O=root/'archives/physon-observer-20261227'
check={}
def js(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def b64(v):return base64.b64encode(v).decode()
def packed(x,typ='<i2'):
 return b64(np.asarray(x,dtype=typ).tobytes())
def positions(z):
 v=np.rint(np.array(z,dtype=float)*3000)
 assert np.isfinite(v).all() and abs(v).max()<32767
 return packed(v)
def enc(v):return np.round(np.asarray(v,dtype=float),7).tolist()
def read(f,expected=None):
 h=hashlib.sha256(f.read_bytes()).hexdigest();check[f.relative_to(root).as_posix()]=h
 if expected:assert h==expected,f
 with np.load(f,allow_pickle=False) as z:return {k:z[k] for k in z.files}
replays=js(P/'examples.json')['files']; sample=js(P/'package.json')['meta']['files']
def rp(name):return read(R/'replays'/(name+'.npz'),replays[name+'.npz'])
def track(y,t,n):
 x=y['x'][0];truth=t['x'][0]
 assert x.shape==truth.shape and len(x)==41
 delta=np.linalg.norm(x.astype(float)-truth.astype(float),axis=2)
 f=y['first'][0]; assert np.all(f.astype(int)==f)
 return dict(x=positions(x),f=packed(f),err=enc(delta[:,:n].mean(1)),all=enc(delta.mean(1)),hit=int(y['hit'][0]))
def grid(y,b):
 a,c=y['axis_a'],y['axis_b'];p=y['x'][0,0];assert len(a)==y['first'].shape[1]
 return dict(a=packed(a),b=packed(c),n=len(p),bound=b,wire=packed(np.where(np.linalg.norm(p[a]-p[c],axis=1)<1.12)[0]))
lab={'action':{},'sense':{},'plan':{},'plate':{},'cup':{}}
for typ in ['long','normal']:
 st=rp(typ+'_state');store=lab['action'][typ]={}
 for act in ('strike','side','twist','cycle','notch'):
  d,g,t=[rp(f'{typ}_{act}_{arm}') for arm in ('direct','guarded','truth')]
  for y in [d,g]:assert str(y['parent_digest'])==str(st['digest'])
  assert np.array_equal(g['axis_a'],d['axis_a']) and np.array_equal(g['axis_b'],d['axis_b'])
  b=int(d['body']);assert (d['source'][:b]<len(st['x'][0])-36).all()
  lookup={int(i):j for j,i in enumerate(st['ids'])}
  mix=[round(float(st['material'][0,lookup[int(i)]]),5) if int(i) in lookup else -1 for i in d['source']]
  assert sum(x>=0 for x in mix)==len(st['ids'])
  store[act]={**grid(d,b),'digest':str(st['digest'])[:10],'mix':mix,'realMix':[round(float(t['field'][0,lookup[int(i)]]),5) if int(i) in lookup else -1 for i in d['source']],'d':track(d,t,b),'g':track(g,t,b),'t':track(t,t,b)}
for scene in ['kick','still']:
 t=rp(f'motion_{scene}_truth');d=rp(f'motion_{scene}_online')
 v=lab['sense'][scene]={**grid(d,150),'t':track(t,t,150),'dates':d['dates'].tolist(),'monitor':enc(d['monitor'][0]),'event':int(t['shock'][0,0]),'cameras':[]}
 for arm in ('online','off','always','fixed'): v[arm]=track(rp(f'motion_{scene}_{arm}'),t,150)
 for when in v['dates']:
  fn=f'sample20/motion/{scene}/camera_{when:03d}.npz'
  rgb=read(R/'physon-transfer'/fn,sample[fn])['rgb'][0];assert rgb.shape==(3,192,192,3)
  buf=io.BytesIO(); Image.fromarray(np.concatenate(rgb,axis=1)).save(buf,format='PNG')
  v['cameras'].append('data:image/png;base64,'+b64(buf.getvalue()))
assert lab['sense']['kick']['dates'][next(i for i,z in enumerate(lab['sense']['kick']['monitor'])if z[0])]==56
m=read(O/'physon-observer/mesh.npz');s=read(O/'physon-observer/sample.npz')
pl=lab['plate'];pl.update(a=packed(m['src']),b=packed(m['dst']),seen=[packed(x,'u1')for x in s['seen'][0]],dates=s['times'].reshape(-1).tolist())
r=read(O/'demo/reference.npz')
for name in ['reference','OPEN','X_HR','XB_HR']:
 z=read(O/f'demo/{name}.npz');x=z['x'][0].astype(float)
 pl[name]=dict(x=packed(np.rint(x*1200)),f=packed(z['first'][0]),err=enc(np.linalg.norm(x-r['x'][0],axis=2).mean(1)))
 assert np.max(abs(x))*1200<32767
assert abs(pl['X_HR']['err'][-1]-.01122336)<1e-6
maxdiff=0
d=js(A/'abc_ac5/decision.json');assert d['transfer_pass'] and not d['accepted']
for name,ex in d['demo'].items():
 v=np.array(ex['actual'])
 assert v.shape==(2,18,15)
 moo=v[:,:,[0,6,2,3,4]]/[.26,-.18,.13,-.21,.40];damage=v[:,:,10]
 cost=np.array(ex['truth_cost'])
 for i,(mode,amp,price) in enumerate(itertools.product(range(5),[.55,1.15],[.1,.4])):
  cc=abs(moo[:,:,mode]-amp)+.024*(abs(moo).sum(2)-abs(moo[:,:,mode]))+price*damage/.05
  maxdiff=max(maxdiff,float(abs(cc-cost[:,i,:]).max()))
 lab['plan'][name]={'cost':enc(cost),'response':enc(moo),'fraction':enc(damage),'prob':ex['probability'],'order':{k:ex['order'][k] for k in ['direct','roll','joint','joint_open']}}
assert maxdiff<2e-5
rev='dd929060b0825179db19abbda90e95e3e8be8d9b'
def blob(path,sha=rev):
 return sp.check_output(['git','-C',str(root/'phyworldmodel'),'show',sha+':'+path])
def result(name):return json.loads(blob('results/'+name+'.json'))
cg=lab['cup']
for name in ['model_closed_loop_motion','physon_ref_h264','h3_i2va_only','h3_r2va_physon']:
 raw=blob(f'docs/assets/impact_m1/{name}.mp4')
 if name=='model_closed_loop_motion':
  md=out/'validation/model-demo.mp4'
  if not md.is_file():
   sp.run(['ffmpeg','-loglevel','error','-i','pipe:0','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(md)],input=raw,check=True)
  raw=md.read_bytes()
 cg[name]='data:video/mp4;base64,'+b64(raw)
g=result('impact_m3/summary_impact_rollout_v2')['groups']
cinit=result('impact_m1/init_benchmark_summary')
stats={'revision':rev,'m2':cinit['summary'],'bridge':result('kb_bridge_v1/ablation_summary')['preregistered_verdict'],'m3':{},'validated_planning_costs':2*4*20*18,'max_cost_delta':maxdiff,'m4':result('impact_m1/h3_motion_correlation')}
for tag,q in g.items():
 a=q['cases']
 assert len(a)==8
 for key1,key2 in [('final_iou','mean_final_iou'),('pos_rmse_final','mean_pos_rmse_final')]:assert abs(np.mean([j[key1]for j in a])-q[key2])<.00012
 stats['m3'][tag]={t:dict(iou=float(np.mean([k['final_iou']for k in ss])),rmse=float(np.mean([k['pos_rmse_final']for k in ss])),n=len(ss))for t,ss in [('all',a),('nonelastic',[k for k in a if k['family']!='elastic'])]}
ids0=[k['scene'] for k in g['qkv']['cases']]
for comp in ['no_break','mlp']:
 assert [k['scene'] for k in g[comp]['cases']]==ids0
 stats['m3'][comp]['qkv_motion_wins_ties_losses']=[int(sum(np.sign(a['pos_rmse_final']-b['pos_rmse_final'])==n for a,b in zip(g['qkv']['cases'],g[comp]['cases']))) for n in [-1,0,1]]
stats['inputs']=check
(out/'validation/audit.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
data=json.dumps(lab,separators=(',',':'),ensure_ascii=False)
print('checked',len(check),'data',len(data),'max cost error',maxdiff,stats['m3'])
if (here/'screen.html').is_file():
 html=(here/'screen.html').read_text(encoding='utf-8-sig').replace('<!--STYLES-->',(here/'screen.css').read_text(encoding='utf-8-sig')).replace('/*LOGIC*/',(here/'screen.js').read_text(encoding='utf-8-sig')).replace('/*LABDATA*/',data)
 (out/'Physon-Lab.html').write_text(html,encoding='utf-8')


