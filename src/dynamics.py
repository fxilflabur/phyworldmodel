"""WorldIR-W1 compiler and deterministic rigid-body trajectory.  Physics owns time."""
from briefs import *
import numpy as np,xml.etree.ElementTree as ET,os,math,mujoco as mj
RATE=960;TICKS=6*RATE;HZ=24;G=9.81
S=Path(os.environ['S']);W=Path(os.environ['W'])
def text(x):return ' '.join(f'{float(v):.12g}'for v in x)
def check(q):
    if set(q)!=set(FIELDS):raise ValueError('unknown or missing fields')
    bounds=dict(length=(3.2,4.2),width=(1.44,1.9),wheelbase=(1.9,2.8),mass=(700,1200),cargo=(0,130),chest=(1.2,1.86),stroke=(.36,.9),lid=(9,21),brake=(.60,1.05))
    for k,(lo,hi) in bounds.items():
        if type(q[k])not in (int,float)or not lo<=q[k]<=hi:raise ValueError(k)
    if q['color']not in COL or q['layout']not in PAT or q['mount']not in ('rail','fixed'):raise ValueError('enum')
    if q['chest']+.03>q['length']*.5 or q['stroke']+.52>q['chest']:raise ValueError('clearance')
def wall(pattern):
    # order matters only for persistent identity; vary stack connectivity and layout.
    grids={'arch':[(0,0),(1,0),(2,0),(0,1),(2,1),(1,1),(1,2)],
      'tower':[(0,0),(1,0),(0,1),(1,1),(0,2),(1,2)],
      'step':[(0,0),(1,0),(2,0),(0,1),(1,1),(0,2)],
      'wall':[(j,i)for i in range(2)for j in range(4)],
      'gate':[(0,0),(1,0),(2,0),(3,0),(0,1),(3,1)],
      'rib':[(0,0),(1,0),(2,0),(3,0),(0,1),(2,1),(2,2)]}
    z=grids[pattern];n=max(k for k,l in z)+1
    blocks=[]
    for i,(j,k)in enumerate(z):
        # Several distinct barrier depths, lengths and stack load paths.
        dx,dy,dz={'step':(.75,.72,.72),'arch':(.79,.76,.74),'wall':(.82,.70,.73),'tower':(.73,.79,.78),'gate':(.87,.73,.70),'rib':(.68,.69,.755)}[pattern]
        parent=None if i==0 else (z.index((j,k-1)) if k else i-1)
        blocks.append(dict(id='wood%02d'%(i+1),parent='pallet',mate='wood%02d'%(parent+1)if parent is not None else None,
            size=[dx,dy,dz],center=[3.55,(j-(n-1)/2.)*(dy+.006)+.31,(dz+.004)*k+dz/2+.002],
            mass=round(dx*dy*dz*(30+3*(i%3)),6),material='plywood',core='endgrain',mask=21+i))
    return blocks
def ir(q,key='baseline',parent=None,unlock=None,seams=True,delay=0.,paint='marine',cameras=('track',),source='manual'):
    check(q)
    spec=dict(q)
    for k in FIELDS[:8]+['brake']:spec[k]=float(spec[k])
    blocks=wall(spec['layout'])
    shot=dict(truck='T04',bed='rack',cargo='ballast',lid='lid',suspension=['s0','s1','s2','s3'],wheel=['w0','w1','w2','w3'])
    control=dict(initial_m_s=5.45,start_brake_s=round(spec['brake']+delay,5),brake_time_s=.70,accelerate_s=1.95,stop_s=3.53,
       unlatch_tick=None if unlock is None else round(unlock*RATE),actuator_tick=2*RATE,break_threshold_N=250. if seams else None)
    world=dict(version='WorldIR-0.2/Wave1',units='SI/Z-up/wxyz',id='quay',branch=key,parent=parent,parts=shot,spec=spec,blocks=blocks,
        control=control,view=dict(paint=paint,cameras=list(cameras)),provenance=source,clock=[RATE,TICKS,HZ])
    world['physics']=h({k:v for k,v in world.items()if k not in ('branch','parent','view','provenance','id')})
    return world
def compile_world(r):
    q=r['spec'];L=q['length'];w=q['width'];C=q['chest'];b=q['wheelbase'];cw=w*.79;cx=-L/2+.115+C*.5
    root=ET.Element('mujoco',model='quay')
    ET.SubElement(root,'compiler',angle='radian',inertiafromgeom='true')
    ET.SubElement(root,'option',gravity='0 0 -9.81',timestep=str(1/RATE),iterations='55',tolerance='1e-10',integrator='implicitfast',cone='elliptic',solver='Newton')
    space=ET.SubElement(root,'worldbody')
    def body(p,name,pos):return ET.SubElement(p,'body',name=name,pos=text(pos))
    def box(p,name,size,m,pos=(0,0,0),collide=True,mu=.55):
        return ET.SubElement(p,'geom',name=name,type='box',pos=text(pos),size=text(np.array(size)*.5),mass=str(m),friction=f'{mu} .002 .0001',
            solref='.0035 1',solimp='.98 .998 .001',contype=str(int(collide)),conaffinity=str(int(collide)))
    ET.SubElement(space,'geom',name='asphalt',type='plane',size='0 0 .1',friction='.52 .002 .0001',solref='.0035 1',solimp='.98 .998 .001')
    truck=body(space,'T04',[-10.,0.,.655])
    # Straight lane guide, with real heave and pitch. Wheels have individual passive suspension and rolling joints.
    for name,kind,axis in [('lane','slide','1 0 0'),('heave','slide','0 0 1'),('pitch','hinge','0 1 0')]:
        ET.SubElement(truck,'joint',name=name,type=kind,axis=axis,damping='1.2' if name=='pitch'else'0.')
    box(truck,'chassis',[L,w,.385],q['mass']*.76)
    box(truck,'cab_shell',[L*.33,w*.92,1.05],q['mass']*.24,[L*.286,0.,.72])
    for i in range(4):
        offset=[b*.5*(1 if i>=2 else -1),w*.513*(-1 if i%2==0 else 1),-.315]
        spring=body(truck,'s%d'%i,offset)
        ET.SubElement(spring,'joint',name='sus%d'%i,type='slide',axis='0 0 1',stiffness='56000',springref=str(-(q['mass']+q['cargo']+q['lid']+25)*G/224000),
           damping='3900',limited='true',range='-.1 .11',solreflimit='.005 1')
        box(spring,'axle%d'%i,[.11,.10,.12],4,collide=False)
        wheel=body(spring,'w%d'%i,[0,0,0])
        ET.SubElement(wheel,'joint',name='spin%d'%i,type='hinge',axis='0 1 0',damping='.03',armature='.05')
        ET.SubElement(wheel,'geom',name='tyre%d'%i,type='cylinder',size='.34 .107',euler='1.57079632679 0 0',mass='19',friction='1.02 .003 .0001',solref='.0035 1',solimp='.97 .998 .001')
    rack=body(truck,'rack',[cx,0,.229]);box(rack,'rackbase',[C,cw,.07],25,collide=True)
    lid=body(rack,'lid',[0,0,.768])
    ET.SubElement(lid,'joint',name='hinge',type='hinge',axis='0 1 0',pos=text([C/2,0,0]),limited='true',range='0 1.255',damping=str(q['lid']*1.3),solreflimit='.004 1')
    box(lid,'top',[C,cw,.078],q['lid'])
    if q['cargo']>0:
        weight=body(rack,'ballast',[0,0,.278])
        if q['mount']=='rail':
            ET.SubElement(weight,'joint',name='rail',type='slide',axis='1 0 0',damping=str(q['cargo']*1.12),limited='true',
                  range=text([-q['stroke']/2,q['stroke']/2]),solreflimit='.004 1')
        box(weight,'payload',[.49,.69,.38],q['cargo'])
    eq=ET.SubElement(root,'equality')
    ET.SubElement(eq,'joint',name='latch',joint1='hinge',polycoef='0 0 0 0 0',solref='.003 1',solimp='.999 .9999 .0001')
    for f in r['blocks']:
        wood=body(space,f['id'],f['center']);ET.SubElement(wood,'freejoint',name='free_'+f['id'])
        box(wood,'panel_'+f['id'],f['size'],f['mass'],mu=.50)
        if f['mate']:ET.SubElement(eq,'weld',name='seam_'+f['id'],body1=f['mate'],body2=f['id'],solref='.004 1',solimp='.98 .999 .001')
    # Same vehicle family is a constrained assembly. Exclude collisions with its own proxy hull.
    for shape in truck.iter('geom'):
        if shape.get('contype')!='0':shape.set('contype','2');shape.set('conaffinity','1')
    return ET.tostring(root,encoding='unicode')
def run(r):
    t0=time.perf_counter();xml=compile_world(r);m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m)
    q=r['spec'];c=r['control'];d.joint('lane').qvel[0]=c['initial_m_s']
    for j in range(4):d.joint('spin%d'%j).qvel[0]=c['initial_m_s']/.34
    names=[m.body(i).name for i in range(1,m.nbody)];idx={k:i+1 for i,k in enumerate(names)}
    floor=m.geom('asphalt').id;wood=set(m.geom('panel_'+f['id']).id for f in r['blocks'])
    dims=np.array([min(g.size[:3])*2 if g.type[0]==mj.mjtGeom.mjGEOM_BOX else (.214 if g.type[0]==mj.mjtGeom.mjGEOM_CYLINDER else 1.e4)for g in [m.geom(k) for k in range(m.ngeom)]])
    seams=[m.equality('seam_'+f['id']).id for f in r['blocks']if f['mate']]
    records=[];events=[];load=False;broken=False;maxF=0.;penetration=0.;worst=None;lo=0.;hi=0.;imp=0.;force=np.zeros(6);vmax=0.;parts=[];tick=time.perf_counter()
    mtotal=m.body_mass.sum()-sum(f['mass']for f in r['blocks'])
    lane=m.joint('lane').dofadr[0];hinge=m.joint('hinge').dofadr[0];ang=m.joint('hinge').qposadr[0];rail=m.joint('rail').qposadr[0] if q['mount']=='rail'and q['cargo'] else None
    def save(k):
        mj.mj_kinematics(m,d)
        poses=np.column_stack((d.xpos[1:],d.xquat[1:]))
        pitch=float(d.joint('pitch').qpos[0])
        row=dict(tick=k,pose=poses.tolist(),speed=float(d.qvel[lane]),angle=float(d.qpos[ang]),displacement=float(d.qpos[rail]) if rail is not None else 0.,
            suspension=[float(d.joint('sus%d'%i).qpos[0])for i in range(4)],spin=[float(d.joint('spin%d'%i).qpos[0])for i in range(4)],
            pitch=pitch,broken=broken,open=not bool(d.eq_active[0]))
        records.append(row)
    for k in range(TICKS):
        if k==1632:x17=float(d.joint("lane").qpos[0])-10.
        if k%40==0:save(k)
        t=k/RATE
        if k==c['unlatch_tick']:
            d.eq_active[0]=False;events.append(dict(kind='unlatch',tick=k,id='lid'))
        if c['start_brake_s']<=t<c['start_brake_s']+c['brake_time_s']:acc=-5.35
        elif t>=c['stop_s']:acc=-min(4.9,max(-2.,d.qvel[lane]*6.5))
        elif t>=c['accelerate_s']:acc=2.35
        else:acc=0.
        d.qfrc_applied[lane]=acc*mtotal
        # The opener exerts exactly the same torque schedule on the held and released branches.
        if k>=c['actuator_tick']:
            tau=q['lid']*q['chest']*.5*G
            d.qfrc_applied[hinge]=tau*(1.62 if t<2.37 else .88 if t<3.42 else .28)
        mj.mj_step(m,d)
        if abs(d.time-(k+1)/RATE)>1.e-7:raise ArithmeticError('time reset')
        fl=0.
        if d.ncon:
            g=d.contact.geom;dep=-d.contact.dist
            ratio=dep/dims[g].min(axis=1);j=ratio.argmax()
            if ratio[j]>penetration:
                penetration=float(ratio[j]);worst=[k,m.geom(g[j,0]).name,m.geom(g[j,1]).name,float(dep[j])]
            if d.ncon>0:
                for i,(aa,bb) in enumerate(g):
                    if floor not in (aa,bb) and (int(aa)in wood)!=(int(bb)in wood)and dep[i]>=0:
                        mj.mj_contactForce(m,d,i,force);fl+=float(np.linalg.norm(force[:3]))
        if fl>.01:
            maxF=max(maxF,fl);imp+=fl/RATE
            if not load:
                load=True;events.append(dict(kind='impact',tick=k+1,N=fl))
            if not broken and c['break_threshold_N'] is not None and fl>=c['break_threshold_N']:
                v=d.qvel.copy();d.eq_active[seams]=False;assert np.array_equal(v,d.qvel)
                broken=True;events.append(dict(kind='fracture',tick=k+1,N=fl,children=[f['id']for f in r['blocks']],group='pallet',
                    mass=sum(f['mass']for f in r['blocks']),deactivated=len(seams)))
        if rail is not None:lo=min(lo,float(d.qpos[rail]));hi=max(hi,float(d.qpos[rail]))
    save(TICKS);end=time.perf_counter()
    a=np.asarray([f['pose']for f in records]);assert np.isfinite(a).all()and np.isfinite(d.qvel).all()
    loc=a[:,[idx[b['id']]-1 for b in r['blocks']],:3]
    dx=loc-loc[0];spread=np.linalg.norm(loc[:,None]-loc[:,:,None],axis=-1)
    gap=np.abs(spread-spread[:1])
    k0=next((f['tick']for f in events if f['kind']=='impact'),None)
    metrics=dict(timing_s=end-t0,step_s=end-tick,peak_N=maxF,contact_sum_Ns=imp,peak_depth_ratio=penetration,worst=worst,
        impact_s=k0/RATE if k0 else None,broken=broken,peak_pair_gap_m=float(gap.max()),spread_end=float(gap[-1].max()),
        max_shift_m=float(np.linalg.norm(dx[:,:,:2],axis=-1).max()),maximum_lift_m=float(dx[:,:,2].max()),
        weight_travel_m=hi-lo,angle_max_deg=max(f['angle']for f in records)*180/math.pi,
        peak_pitch_deg=max(abs(f['pitch'])for f in records)*180/math.pi,
        x_1p7=x17,final_x=a[-1,0,0].item(),end_speed=records[-1]['speed'],
        clearance_min=float(np.min(a[:,[idx['w%d'%j]-1 for j in range(4)],2]-.34)),peak_speed=max(f['speed']for f in records),
        prefix=h([f for f in records if f['tick']<1920]),junction=h({k:v for k,v in records[48].items() if k!='open'}),path=h(records),events=h(events),xml_hash=hashlib.sha256(xml.encode()).hexdigest(),finite=True)
    return dict(ir=r,names=names,states=records,events=events,metrics=metrics)
