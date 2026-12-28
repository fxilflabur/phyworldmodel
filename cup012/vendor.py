"""Read only the six required inference sources from the pinned Gitee version."""
import subprocess as sp, sys,hashlib,json
from pathlib import Path
rev='fd07196c03d8d62f63789df381642cbd9af4fc61'
def prepare(repo,dest):
 dest=Path(dest)
 sources={}
 for k in ['impact_data','impact_models','bl_est_init_roll_worker','voxel_shapes','run_full_model_pipeline','v3_model']:
  source=('tools/physon_impact/' if k!='v3_model' else 'tools/physon_amd/v3/')+k+'.py'
  data=sp.check_output(['git','-C',str(repo),'show',rev+':'+source])
  f=dest/source;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(data)
  sources[source]=hashlib.sha256(data).hexdigest()
 (dest/'sources.json').write_text(json.dumps(sources,indent=2))
if __name__=='__main__':prepare(sys.argv[1],sys.argv[2])

