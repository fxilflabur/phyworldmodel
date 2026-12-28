"""Derive the public comparison ledger from the private numeric archive."""
import sys,hashlib,json,numpy as np
from pathlib import Path
r=Path(sys.argv[1]);out=Path(__file__).parent/'results'
def h(a):return hashlib.sha256(a.tobytes()).hexdigest()
def fetch(path):
 with np.load(r/path,allow_pickle=False)as d:return dict(d)
def field(z,beg=0):
 return {k:[h(t)for t in z[k][beg:]] for k in ('P','q','B','D','imp','imp2')}
d={tag:{} for tag in ['blender','explicit']};modes=['wall','rim','handle','flank','stop']
for k in modes:
 for spec in ('double','replay','restore'):
  o=fetch(f'data/{spec}/{k}/track.npz')
  d['blender'].setdefault(k,{})[spec]=field(o)
for name in ('live','restart','island','reverse','reset','fine','forget'):
 v=fetch('island/data/restart/after.npz' if name=='island'else f'data/{name}/after.npz')
 for i,k in enumerate(modes):
  ii=4-i if name=='reverse'else i
  d['explicit'].setdefault(k,{})[name]={t:h(v[t][ii]) for t in v if t not in ['L','src','dst']}
d['records']={str(f.relative_to(r)).replace(chr(92),'/'):hashlib.sha256(f.read_bytes()).hexdigest()for f in r.glob('**/*.npz')}
(out/'hashes.json').write_text(json.dumps(d,indent=1)+'\n')
