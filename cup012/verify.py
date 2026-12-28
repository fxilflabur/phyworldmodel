"""Verify the portable deliverables without a GPU. To recompute hashes from raw data see audit.py, proof.py."""
import numpy as np, zipfile,io,base64,hashlib,json,sys,re
from pathlib import Path
p=Path(__file__).resolve().parent
def read(f):return json.loads((p/'results'/f).read_text(encoding='utf-8-sig'))
def sha(f):return hashlib.sha256(f).hexdigest()
def verify():
 assert __debug__,'Run with assertions enabled'
 if (p/'SHA256SUMS').exists():
  for line in (p/'SHA256SUMS').read_text(encoding='utf-8-sig').splitlines():
   h,f=line.split('  ',1);assert sha((p/f).read_bytes())==h,f
 z=read('hashes.json');s=read('series.json');v=read('verification.json')
 for k,blocks in z['blender'].items():
  assert blocks['double']==blocks['replay']
  assert blocks['restore']['P'][1:]!=blocks['double']['P'][33:]
  assert all(bits[:33]==z['blender']['wall']['double'][field][:33]for field,bits in blocks['double'].items())
  assert blocks['restore']['B'][0]==blocks['double']['B'][32]
 for k,o in z['explicit'].items():
  assert o['live']==o['restart']==o['reverse']==o['island']==o['forget']
  assert o['reset']['P']!=o['live']['P']
 assert len(z['explicit'])==len(z['blender'])==5
 with zipfile.ZipFile(p/'results/Cup-S1.zip') as f:
  assert f.testzip() is None
  raw=f.read('input/S1.npz');assert sha(raw)==v['explicit']['s1_sha256']
  a=np.load(io.BytesIO(raw),allow_pickle=False);assert a['step']==64 and sum(a['first']>=0)==41
  assert ((a['first']<0)&(a['damage']>0)).sum()==87
  assert np.isfinite(a['x']).all() and np.isfinite(a['v']).all()
  assert f.read('explicit.py').replace(b'\r\n',b'\n').rstrip()==(p/'explicit.py').read_bytes().replace(b'\r\n',b'\n').rstrip()
  cfg=json.loads(f.read('restart.json'));assert cfg['digest']==sha(raw)
  assert len(cfg['actions'])==5
 a=(p/'Cup-Lab.html').read_text(encoding='utf-8')
 assert base64.b64decode(a.split('id="pack" type="text/plain">')[1].split('</script>')[0])==(p/'results/Cup-S1.zip').read_bytes()
 app=json.loads(a.split('id="raw" type="application/json">')[1].split('</script>')[0])
 assert sum(bool(x)for t in app['images'].values() for x in t)==1619
 for k,t in app['tracks'].items():
  assert t['stats']==s[k]
  vals=np.frombuffer(base64.b64decode(t['f']),dtype='<i2')
  assert len(vals)==s[k]['bonds']
  assert s[k]['fractures']==[int((vals<=2*i+s[k]['offset']).sum()) for i in range(len(s[k]['active']))]
 basic=read('web.json');assert not basic['errors'] and not basic['urls'] and basic['frames']==1619
 assert len(v['leases'])==28 and sum(j['code']!=0 for j in v['leases'])==2
 print('PASS offline integrity: 36 tracks, archive bytes, displayed counts, 5/5 replays, 0/5 Bullet cold, 5/5 explicit cold.')
if __name__=='__main__':verify()
