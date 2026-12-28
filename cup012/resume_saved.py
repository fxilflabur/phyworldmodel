"""Standalone S1 runner. Call through your project's exclusive device wrapper with CUDA_VISIBLE_DEVICES set."""
from pathlib import Path
import json,zipfile,hashlib,os,sys,subprocess
import vendor
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main(repo,empty):
 if not __debug__ or len(os.environ.get('CUDA_VISIBLE_DEVICES','').split(','))!=1 or not os.environ.get('CUDA_VISIBLE_DEVICES'):raise RuntimeError('use one leased visible CUDA device')
 root=Path(empty).resolve();root.mkdir(parents=True,exist_ok=False)
 here=Path(__file__).resolve().parent
 chk=json.loads((here/'results/verification.json').read_text())['explicit']
 vendor.prepare(repo,root/'vendor')
 assert json.loads((root/'vendor/sources.json').read_text())==json.loads((here/'upstream.json').read_text())
 ck=root/'qkv_s1.pt'
 ck.write_bytes(subprocess.check_output(['git','-C',repo,'show',vendor.rev+':weights/impact_t1_v3/qkv_s1.pt']))
 assert digest(ck)=='70581a65698c04dbc22b5383564ea1e92e23fd0be8995ef2c905ca904689ed8c'
 (root/'input').mkdir();(root/'data').mkdir()
 with zipfile.ZipFile(here/'results/Cup-S1.zip')as arch:
  (root/'input/S1.npz').write_bytes(arch.read('input/S1.npz'))
 assert digest(root/'input/S1.npz')==chk['s1_sha256']
 env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',SE=str(root/'vendor/tools/physon_impact'),CK=str(ck),W=str(root),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 subprocess.run([sys.executable,'-B',str(here/'explicit.py'),'restart',str(here/'restart.json')],cwd=root,env=env,check=True)
 import numpy as np
 table=json.loads((here/'results/hashes.json').read_text())['explicit']
 raw=root/'data/restart/after.npz';z=np.load(raw,allow_pickle=False)
 for j,(key,speed) in enumerate(json.loads((here/'restart.json').read_text())['actions']):
  if key=='none':key='stop'
  for name,h in table[key]['live'].items():
   if hashlib.sha256(z[name][j].tobytes()).hexdigest()!=h:raise RuntimeError(f'reference differs at {key}/{name}. Preserve this run for numerical comparison.')
 print('Verified all branch tensors',digest(raw))
if __name__=='__main__':main(*sys.argv[1:])
