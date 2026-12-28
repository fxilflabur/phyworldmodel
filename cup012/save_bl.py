"""Extract S1 from a continuous run, never its suffix. Velocities are secant estimates."""
import numpy as np,json,sys
from pathlib import Path
def export(s,dest):
 p=Path('data')/s/'wall'
 init=dict(np.load(p/'initial.npz'));t=np.load(p/'track.npz')
 frame=32
 fields={k:t[k][frame-1:frame+1].copy()for k in ('P','q','imp','B','D')}
 fields.update(index=64,first=np.where(t['B'][frame],np.argmax(t['B'][:frame+1],axis=0)*2,-1),velocity=np.diff(fields['P'],axis=0)[0]*60,rest=np.linalg.norm(init['P0_m'][init['src']]-init['P0_m'][init['dst']],axis=1),**init)
 fields['firstTouch']=json.loads((p/'summary.json').read_text())['touch'][0]
 np.savez_compressed(str(dest),**fields)
if __name__=='__main__':export(sys.argv[1],sys.argv[2])
