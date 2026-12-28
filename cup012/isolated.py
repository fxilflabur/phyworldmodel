"""Process boundary test. Only the saved S1, frozen model, source and public controls are available."""
import json,os,sys,hashlib,shutil,subprocess
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
w=Path.cwd()
tag='island';root=w/tag
root.mkdir(exist_ok=False);(root/'data').mkdir();(root/'input').mkdir()
for f in ['restart.json','explicit.py','input/S1.npz']:
 shutil.copyfile(f,root/f)
for key,h in json.loads(Path('vendor/sources.json').read_text()).items():
 p=Path('vendor')/key;assert sha(p)==h
 (root/p.parent).mkdir(parents=True,exist_ok=True);shutil.copyfile(p,root/p)
ck=Path(os.environ['CK']);assert sha(ck)=='70581a65698c04dbc22b5383564ea1e92e23fd0be8995ef2c905ca904689ed8c'
shutil.copyfile(ck,root/'qkv_s1.pt')
assert list(root.rglob('*.npz'))==[root/'input/S1.npz']
env=dict(os.environ,CK=str(root/'qkv_s1.pt'),SE=str(root/'vendor/tools/physon_impact'),W=str(root),CUBLAS_WORKSPACE_CONFIG=':4096:8')
(root/'inventory.json').write_text(json.dumps({str(f.relative_to(root)):sha(f)for f in root.rglob('*') if f.is_file()}))
subprocess.run([sys.executable,'-B','explicit.py','restart','restart.json'],env=env,cwd=root,check=True)
# Compare only after the restoring process has exited. No reference passed to it.
assert sha(root/'data/restart/after.npz')==sha(w/'data/live/after.npz')
print('PASS: isolated cold file SHA',sha(root/'data/restart/after.npz'))
