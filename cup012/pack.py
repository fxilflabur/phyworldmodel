"""Build data-backed offline replay. Keep the full floating-point tracks separate from display quantization."""
import numpy as np,json,sys,base64,subprocess,zipfile,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).parent.resolve()
R=Path(sys.argv[1]).resolve();D=R/'data';F=R/'frames';Z=H/'results';web=R.parent/'web';web.mkdir(exist_ok=True)
def dr(f):return json.loads(f.read_text(encoding='utf8'))
def sv(f,s):f.write_text(json.dumps(s,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf8')
def z(f):return dict(np.load(f,allow_pickle=False))
def b64(data):return base64.b64encode(data).decode()
def enc(t,fmt='<i2'):return b64(np.asarray(t,dtype=fmt).tobytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def encode(pair):
 name,(lo,hi)=pair
 if all((web/f'{name}_{j:03}.webp').exists()for j in range(lo,hi)):return
 subprocess.run(['ffmpeg','-v','error','-y','-threads','1','-framerate','12','-start_number',str(lo),'-i',str(F/(name+'_%03d.jpg')),'-frames:v',str(hi-lo),'-filter_threads','1','-vf','scale=506:474:flags=lanczos','-c:v','libwebp','-threads','1','-q:v','73','-start_number',str(lo),str(web/(name+'_%03d.webp'))],check=True)
ranges={}
for name,lo,hi in dr(H/'renders.json'):
 a,b=ranges.get(name,(lo,hi));ranges[name]=min(a,lo),max(b,hi)
if 'encode' in sys.argv:
 with ThreadPoolExecutor(4) as e:list(e.map(encode,ranges.items()))
v=dr(Z/'verification.json')
metrics={};data={'tracks':{},'geometry':{},'images':{},'notes':v['native']}
def cup(name,p):
 isg=name.startswith('gpu');off=64 if name.startswith('restore')else 0
 coords=p['P'];L=p['L'];b=p['B'];i,j=p['src'],p['dst']
 n=len(L);key=str(n)
 if key not in data['geometry']:
  l=np.linalg.norm(L[i]-L[j],axis=1)
  data['geometry'][key]=dict(a=enc(i),b=enc(j),wire=enc(np.flatnonzero(l<1.01)),part=[1 if x[0]>4 else 2 if x[2]==10 else 0 for x in L])
 first=np.where(np.any(b,axis=0),2*np.argmax(b,axis=0)+off,999)
 assert len(coords)==(88 if isg or name.startswith('double') else 56)
 assert np.allclose(b,first[None,:]<=(np.arange(len(b))*2+off)[:,None])
 u=np.rint(coords*10000);assert np.max(abs(u))<32767
 a=np.rint(p['imp']*10000).clip(-32760,32760);c=np.rint(p['imp2']*10000).clip(-32760,32760)
 damaged=((p['D']>0)&(~b)).sum(axis=1)
 dist=np.mean(coords,axis=1)
 anchor=p['P'][0].mean(0) if not off else metrics['double_wall']['center'][0]
 stats=dict(fractures=b.sum(1).astype(int).tolist(),active=damaged.tolist(),center=dist.tolist(),offset=off,
            dx=np.round((dist[:,0]-anchor[0])*1000,2).tolist(),nodes=n,bonds=len(i),sha_trajectory=hashlib.sha256(coords.tobytes()).hexdigest())
 if not isg:stats['summary']=v['panels'][name.split('_')[0]][name.split('_')[1]]
 metrics[name]=stats
 data['tracks'][name]=dict(n=n,f=enc(first),xyz=enc(u),a=enc(a),b=enc(c),stats=stats)
for label in ['single','double','restore','pilot','replay']:
 for key in v['panels'][label]:
  if label=='pilot'and key not in ['quiet','original']:continue
  g=z(D/label/key/'track.npz')
  if label=='replay':continue
  cup(label+'_'+key,g)
gpu0=z(D/'live/first.npz')
for exp in ['live','restart','reset']:
 q=z(D/exp/'after.npz')
 for k,tag in enumerate(['wall','rim','handle','flank','stop']):
  g={key:np.concatenate((gpu0[key][0,:-1],q[key][k]),axis=0)for key in ['P','B','D','imp','imp2']}
  g.update({k:q[k] for k in ['L','src','dst']})
  name='gpu_'+exp+'_'+tag
  if exp=='restart':
   assert np.array_equal(q['P'][k],z(D/'live/after.npz')['P'][k]);continue
  cup(name,g)
for a in ['wall','rim','handle','stop','flank']:
 m=metrics['double_'+a];r=z(D/'replay'/a/'track.npz')
 assert hashlib.sha256(r['P'].tobytes()).hexdigest()==m['sha_trajectory']
sv(Z/'series.json',metrics)
stored=0
if 'encode' in sys.argv:encode(('wide_pilot_original',(0,56)))
for name,(lo,hi) in ranges.items():
 used='wide_'+name if name=='pilot_original'else name
 data['images'][name]=[None]*lo+[b64((web/f'{used}_{j:03}.webp').read_bytes())for j in range(lo,hi)]
 stored+=hi-lo
assert stored==1619
sv(web/'web.json',data)
print('tracks',len(metrics),'preview bytes',(web/'web.json').stat().st_size)
archive=Z/'Cup-S1.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as f:
 for path,arc in [(R/'input/S1.npz','input/S1.npz'),(D/'S1.npz','input/Bullet-S1-approx.npz'),(H/'restart.json','restart.json'),(H/'explicit.py','explicit.py'),(H/'upstream.json','upstream.json'),(H/'vendor.py','vendor.py')]:
  f.write(path,arc)
 f.writestr('README.txt','See cup012/REPRODUCE.md. Use input/S1.npz with explicit.py. Bullet-S1-approx.npz is a failed handoff diagnostic, NOT the exact continuation. Frozen SE network weights are separate.')
with zipfile.ZipFile(archive)as f:assert f.testzip() is None
