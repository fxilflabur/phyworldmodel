"""Generate an instrumented worker from a pinned SE file in the run folder only."""
import hashlib,json
from pathlib import Path
def build(file):
 path=Path('vendor/tools/physon_impact/bl_est_init_roll_worker.py')
 assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads(Path('vendor/sources.json').read_text())[path.relative_to('vendor').as_posix()]
 s=path.read_text(encoding='utf8')
 def rep(a,b):
  nonlocal s
  assert s.count(a)==1,a
  s=s.replace(a,b)
 rep('ob.rigid_body.mass = 1.0','ob.rigid_body.mass = cfg.get("mass",1.0)')
 rep('    bpy.ops.object.empty_add(location=(0, 0, 0))', '''    from mathutils import Quaternion
    def line_pos(spec,step):
        return (np.array(spec["center"])/s_m+np.array(spec["velocity"])*(step-spec["at"])/(120*s_m))
    if "first" in cfg:
        def imp_pos_sim(step):return line_pos(cfg["first"],step)
    second=None
    if cfg.get("double"):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=imp_r_sim,segments=24,ring_count=12,location=(0,0,100))
        second=bpy.context.object
        second.name="second"
        bpy.ops.rigidbody.object_add()
        rb=second.rigid_body
        rb.mass=imp_mass_sim;rb.kinematic=True;rb.collision_shape='SPHERE'
        rb.friction=.3;rb.restitution=.2
    touch=[None,None]
    def raw_pose(ob):return np.array(ob.matrix_world.to_quaternion())
    def observe(step,who,obj):
        if touch[who] is not None:return
        xyz=np.array([b.matrix_world.translation[:] for b in obj_list])
        center=np.array(obj.matrix_world.translation[:])
        subset=np.flatnonzero(np.linalg.norm(xyz-center,axis=1)<imp_r_sim+1.05)
        if not len(subset):return
        # Distance to oriented voxel surface, sampled at the end of a Bullet frame.
        qp=np.array([obj_list[i].matrix_world.to_quaternion().to_matrix() for i in subset])
        d=np.einsum('nij,ni->nj',qp,center-xyz[subset])
        gap=np.linalg.norm(np.maximum(np.abs(d)-.475,0),axis=1)-imp_r_sim
        j=np.argmin(gap)
        if gap[j]<.05:touch[who]=[int(step),int(subset[j]),float(gap[j])]
    bpy.ops.object.empty_add(location=(0, 0, 0))''')
 rep('        if step > 0:\n            sc.frame_set(step)','''        if second is not None and step>cfg['branch']:
            if step<=cfg['second']['release']:
                second.location=Vector(tuple(line_pos(cfg["second"],step)))
            elif second.rigid_body.kinematic:
                second.rigid_body.kinematic=False
        if step > 0:
            sc.frame_set(step)
            observe(step,0,imp)
            if second is not None and step>cfg['branch']:observe(step,1,second)''')
 rep('        return {"step": step, "P": P.astype(np.float32),','''        imp2=np.array(second.matrix_world.translation[:])*s_m if second is not None else np.array([0.,0.,2.])
        return {"q":np.array([raw_pose(o) for o in obj_list],dtype=np.float32),"touch":touch,"imp2":imp2,"step": step, "P": P.astype(np.float32),''')
 rep('        apply_model_breaks(cmd.get("breaks", []))','''        if cmd.get("wipe",False):
            damage[~broken]=0.
            for j in np.flatnonzero(~broken):
                r=springs[j].rigid_body_constraint
                r.spring_stiffness_x=r.spring_stiffness_y=r.spring_stiffness_z=float(k0_arr[j])
        apply_model_breaks(cmd.get("breaks", []))''')
 rep('            sc.frame_set(step)','            sc.frame_set(step-shift)')
 rep('    # step 0 初始化稳定', """    shift=0
    warm=cfg.get("cold")
    if warm:
        h=np.load(warm,allow_pickle=False)
        shift=int(h["index"])-4
        touch[0]=h['firstTouch'].tolist()
        for ob in obj_list:
            ob.rotation_mode='QUATERNION'
            ob.rigid_body.kinematic=True
        apply_model_breaks(np.flatnonzero(h['B'][-1]))
        damage[:]=h['D'][-1]
        for j in np.flatnonzero(~broken):
            r=springs[j].rigid_body_constraint
            r.spring_stiffness_x=r.spring_stiffness_y=r.spring_stiffness_z=float(k0_arr[j]*(1-.85*damage[j]))
        sc.frame_set(1)
        poses=h['P'];rots=h['q']
        for frame in (2,3,4):
            u=(frame-2)*.5
            for i,o in enumerate(obj_list):
                o.location=Vector(tuple(((1-u)*poses[0,i]+u*poses[1,i])/s_m))
                o.rotation_quaternion=Quaternion(rots[0,i]).slerp(Quaternion(rots[1,i]),u)
            imp.location=Vector(tuple(((1-u)*h['imp'][0]+u*h['imp'][1])/s_m))
            sc.frame_set(frame)
        send_msg(snapshot(int(h['index'])))
        for o in obj_list:o.rigid_body.kinematic=False
    # step 0 初始化稳定""")
 rep('    advance_only(0)\n    update_damage(0)\n    send_msg(snapshot(0))','    if not warm:\n        advance_only(0)\n        update_damage(0)\n        send_msg(snapshot(0))')
 rep('    cur_step = 0', '    cur_step = int(h["index"]) if warm else 0')
 Path(file).write_text(s,encoding='utf8')
