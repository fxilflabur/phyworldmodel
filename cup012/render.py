"""Cycles presentation. Every pose comes from a trajectory, not a video generator."""
import bpy,sys,os,json,math,time,subprocess
import numpy as np
from pathlib import Path
from mathutils import Vector
W=Path(os.environ['W']);R=Path(os.environ['OBJ'])/'render';R.mkdir(exist_ok=True)
args=sys.argv[sys.argv.index('--')+1:]; job=args[0];slot=os.environ['WM04_SLOT']
log=R/(job+'.jsonl')
def record(**d):
 with log.open('a') as f:f.write(json.dumps(d)+'\n')
def mat(name,rgb,rough=.36,metal=0.):
 m=bpy.data.materials.new(name);m.use_nodes=True
 n=m.node_tree.nodes.get("Principled BSDF");n.inputs['Base Color'].default_value=(*rgb,1)
 n.inputs['Roughness'].default_value=rough;n.inputs['Metallic'].default_value=metal
 return m
def point(o,t):o.rotation_euler=(Vector(t)-o.location).to_track_quat('-Z','Y').to_euler()
def lamp(l,power,size,color,t=(0,0,.065)):
 bpy.ops.object.light_add(type='AREA',location=l);ob=bpy.context.object;ob.data.energy=power;ob.data.size=size;ob.data.color=color;point(ob,t)
bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene
sc.render.engine='CYCLES';pr=bpy.context.preferences.addons['cycles'].preferences
pr.compute_device_type='OPTIX';pr.get_devices()
gpu=[q for q in pr.devices if q.type=='OPTIX']
print('OptiX devices',[(q.name,q.id)for q in gpu],flush=True)
if len(gpu)!=1:raise RuntimeError('expected exactly one visible device')
for q in pr.devices:q.use=q==gpu[0]
sc.cycles.device='GPU';sc.cycles.samples=9;sc.cycles.max_bounces=3;sc.cycles.diffuse_bounces=2
sc.cycles.use_denoising=True;sc.cycles.denoiser='OPTIX'
sc.render.resolution_x=736;sc.render.resolution_y=688;sc.render.resolution_percentage=100
sc.render.image_settings.file_format='JPEG';sc.render.image_settings.quality=94
sc.render.use_persistent_data=True;sc.render.film_transparent=False
sc.world=bpy.data.worlds.new('Soft studio');sc.world.use_nodes=True
w=sc.world.node_tree.nodes.get('Background');w.inputs[0].default_value=(.28,.39,.5,1);w.inputs[1].default_value=.38
sc.view_settings.view_transform='AgX'
try:sc.view_settings.look='AgX - Medium High Contrast'
except:pass
iv=mat('Porcelain',(.83,.89,.86),.255);te=mat('Teal',(.016,.35,.31),.26);lip=mat('Lip',(.10,.51,.50),.21)
fl=mat('Table',(.055,.092,.114),.59);line=mat('Ruler',(.106,.176,.20),.61)
copper=mat('First sphere',(.88,.39,.096),.22,.77);steel=mat('Second sphere',(.18,.48,.85),.18,.68)
bpy.ops.mesh.primitive_plane_add(size=12);bpy.context.object.data.materials.append(fl)
for ax in range(2):
 for i in range(-9,10):
  loc=[0,0,.000008];loc[ax]=i*.05
  bpy.ops.mesh.primitive_plane_add(size=2,location=loc);ob=bpy.context.object
  ob.scale[ax]=.000135 if i else .00025;ob.data.materials.append(line)
lamp((-.25,-.32,.57),7,.37,(1,.89,.78))
lamp((.26,.12,.39),5,.27,(.71,.90,1))
lamp((.1,-.41,.18),1.25,.21,(.68,.84,1))
bpy.ops.object.camera_add(location=(.23,-.76,.45));cam=bpy.context.object;sc.camera=cam
cam.data.type='ORTHO';cam.data.ortho_scale=.356;cam.data.clip_start=.003;point(cam,(.049,-.019,.079))
objs=[]
def mesh(sphere):
 if sphere:bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2,radius=.00736)
 else:
  bpy.ops.mesh.primitive_cube_add(size=.01473);o=bpy.context.object;m=o.modifiers.new('Soft edge','BEVEL');m.width=.00072;m.segments=2;bpy.ops.object.modifier_apply(modifier=m.name)
 o=bpy.context.object;g=o.data;bpy.data.objects.remove(o,do_unlink=True)
 result=[]
 for m in (iv,te,lip):
  h=g.copy();h.materials.append(m);result.append(h)
 return result
cube=mesh(False);particles=mesh(True)
for i in range(376):
 o=bpy.data.objects.new('V'+str(i),cube[0]);o.rotation_mode='QUATERNION';sc.collection.objects.link(o);objs.append(o)
balls=[]
for j,m in enumerate((copper,steel)):
 bpy.ops.mesh.primitive_uv_sphere_add(radius=.030,segments=48,ring_count=24)
 bpy.ops.object.shade_smooth();ob=bpy.context.object;ob.data.materials.append(m);balls.append(ob)
cache={}
def load(name):
 if name not in cache:
  if name.startswith('gpu'):
   act={'wall':0,'rim':1,'handle':2,'flank':3,'stop':4}[name.split('_')[-1]]
   mode=name.split('_')[1];t=np.load(W/'data'/mode/'after.npz');q=np.load(W/'data/live/first.npz')
   a={k:np.concatenate([q[k][0,:-1],t[k][act]],axis=0)for k in ['P','B','imp','imp2']}
   a['L']=t['L']
  else:
   prefix,action=name.split('_')
   t=np.load(W/'data'/prefix/action/'track.npz');a={k:t[k] for k in ['P','q','L','B','imp','imp2']}
  cache[name]=a
 return cache[name]
def frame(name,j,prefix=''):
 d=load(name);isg=name.startswith('gpu')
 for i,o in enumerate(objs):
  o.hide_render=i>=len(d['L'])
  if o.hide_render:continue
  p=d['P'][j,i];g=particles if isg else cube;local=d['L'][i];mc=1 if local[0]>4 else 2 if local[2]==10 else 0
  if o.data!=g[mc]:o.data=g[mc]
  o.location=tuple(p)
  o.rotation_quaternion=(1.,0.,0.,0.) if isg else tuple(d['q'][j,i])
 for k,ob in enumerate(balls):
  v=d[('imp','imp2')[k]][j]
  ob.hide_render=abs(v).max()>1.8 or (k==1 and (name.startswith('single') or (j<=32 and not name.startswith('restore')) or 'stop'in name))
  ob.location=tuple(v)
 if job=='wide':
  # One fixed, wider lens for the original SE shot. Other panels keep the matched camera.
  sc.camera.data.ortho_scale=.845
  cam.location=(.44,-.74,.43);point(cam,(.259,.0,.055))
 else:sc.camera.data.ortho_scale=.38
 sc.render.filepath=str(R/f'{prefix}{name}_{j:03}.jpg')
 t=time.perf_counter();bpy.ops.render.render(write_still=True)
 record(slot=slot,name=name,index=j,seconds=time.perf_counter()-t,path=Path(sc.render.filepath).name)
if job=='wide':
 for j in range(56):frame('pilot_original',j,'wide_')
elif job.startswith('smoke'):
 for name,j in [('single_wall',1),('single_wall',8),('single_wall',28),('double_rim',45),('gpu_live_handle',72)]:frame(name,j,job+'_')
else:
 import fcntl
 todo=json.loads((W/'renders.json').read_text())
 while True:
  with (W/'next.txt').open('r+') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);i=int(lock.read())
   if i>=len(todo):break
   lock.seek(0);lock.write(str(i+1));lock.truncate()
  name,lo,hi=todo[i]
  for j in range(lo,hi):frame(name,j)
print('RENDER FINISHED',job,flush=True)
