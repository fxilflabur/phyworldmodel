"""Build a single-file, network-independent playback from non-scoring trajectories and audited summaries."""
import argparse,base64,hashlib,json,struct,zlib
import numpy as np
from pathlib import Path
from panels import HERE,RESULT,read,sha

SCALE=4096


def encode(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def xyz(x):
    q=np.rint(x*SCALE)
    assert np.isfinite(q).all() and np.abs(q).max()<32768
    out=q.astype("<i2")
    assert np.abs(x-out.astype(float)/SCALE).max()<=.50001/SCALE
    return encode(out)


def png(rgb):
    # Lossless PNG packing of the raw acquired marker pixels. Every channel is copied verbatim.
    h,w,c=rgb.shape
    assert c==3 and rgb.dtype==np.uint8
    def block(k,b):
        return struct.pack(">I",len(b))+k+b+struct.pack(">I",zlib.crc32(k+b))
    raw=b"".join(b"\0"+row.tobytes() for row in rgb)
    payload=zlib.compress(raw,6)
    assert zlib.decompress(payload)==raw
    return base64.b64encode(b"\x89PNG\r\n\x1a\n"+block(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))
        +block(b"IDAT",payload)+block(b"IEND",b"")).decode("ascii")


def linkmesh(z):
    b=int(z["bound"]) if "bound" in z else 245
    return dict(a=z["a"].tolist(),b=z["b"].tolist(),inner=z["core"].astype(int).tolist(),bound=b)


def vertex_error(x,q,b):
    a=np.linalg.norm(x[:,:b].astype(float)-q[:,:b],axis=-1)
    return [round(v,8) for v in a.mean(1).tolist()]


def pack_learning(folder,task):
    d=dict(np.load(folder/f"{task}.npz",allow_pickle=False))
    mesh=linkmesh(d)
    choices={"world":("truth","keep","heal","rebond","shuffle","history"),
             "events":("truth","stream","old","dry"),"breaks":("truth","joint","timing","original","direct")}[task]
    examples=[]
    for j,identifier in enumerate(d["ids"]):
        frame=dict(id=int(identifier),series={})
        for name in choices:
            xs=d[name+"_x"][j]
            first=d[name+"_first"][j].astype(int)
            if task=="world":
                prefix=d["observed" if name=="truth" else "prediction"][j]
                xs=np.concatenate((prefix,xs))
            if name=="truth":
                truth=xs
            assert len(xs)==41
            # A fixed, shared camera rotation from the undeformed material axes. No per-frame alignment.
            direction=truth[0,[25,5,1]].astype(float)-truth[0,0]
            assert np.allclose(direction@direction.T,np.eye(3),atol=2.e-6)
            canonical=xs@direction.T
            distance=np.linalg.norm(xs[:,:mesh["bound"]].astype(float)-truth[:,:mesh["bound"]],axis=-1)
            bands=np.digitize(distance,[.002,.005,.015,.03]).astype(np.uint8)
            track=dict(x=xyz(canonical),first=first.tolist(),error=vertex_error(xs,truth,mesh["bound"]),bands=encode(bands))
            if task=="world" and name!="truth":
                track["mae"]=float(d["metric_"+name+"_position"][j])
            frame["series"][name]=track
        if task=="events":
            frame["events"]={k:d[k][j].tolist() for k in ("times","first_trigger","second","explicit","confidence")}
            frame["rgb"]=[[png(v) if np.any(v) else "" for v in exposure] for exposure in d["rgb"][j]]
        if task=="breaks":
            frame["counts"]={name:{k:int(d["metric_"+name+"_"+k][j]) for k in ("tp","truth","pred","same")} for name in choices[1:]}
        examples.append(frame)
    return dict(mesh=mesh,steps=d["steps"].tolist(),examples=examples)


def pack_glass(folder):
    z=dict(np.load(folder/"second.npz",allow_pickle=False))
    data=read(folder/"second.json")
    groups=[]
    for i in (0,4,8):
        arm={}
        for k,row in enumerate(data["conditions"][i:i+4]):
            j=i+k
            raw=z["first"][j]
            new=z["prior"][j]&(raw>0.)
            times=np.where(~z["prior"][j],0,np.where(new,np.rint(raw-160),601)).astype(int)
            reg=z["b"]<245
            assert ((times==0)&reg).sum()==row["old"]
            assert ((times>0)&(times<=600)&reg).sum()==row["new"]
            arm[row["arm"]]=dict(x=xyz(z["x"][:,j]),first=times.tolist(),summary=row)
        groups.append(dict(series=arm,height=data["conditions"][i]["height"]))
    return dict(mesh=linkmesh(z),steps=list(range(601)),examples=groups)


def material_demo(folder):
    z=dict(np.load(folder/"matched_positions.npz",allow_pickle=False))
    labels=read(folder/"positions.json")
    assert sha(folder/"matched_positions.npz")==labels["sha"]
    assert labels["counts"]==[109,296,336,290,347,284]
    assert labels["outside"]==[0,52,0,50,0,50]
    groups=[]
    for k in (0,1):
        arms={}
        for name,j in zip(("oldmat","expanded","analytic"),(k,k+2,k+4)):
            a=z["first"][j]
            prior=z["prior"][j]
            first=np.where(~prior,0,np.where(a>0,np.rint(a-160),601)).astype(int)
            region=z["b"]<245
            assert ((first>0)&(first<=600)&region).sum()==labels["counts"][j]
            onset=int(np.argmax(z["log"][:,j,13]>0))+1
            assert onset==154
            arms[name]=dict(x=xyz(z["x"][:,j]),first=first.tolist(),summary=dict(
                old=int((~prior&region).sum()),new=labels["counts"][j],new_outer=labels["outside"][j],onset=onset))
        groups.append(dict(series=arms,height=5.5))
    return dict(mesh=linkmesh(z),steps=list(range(601)),examples=groups)


def pack_energy(folder):
    d=dict(np.load(folder/"glass1.npz",allow_pickle=False))
    paths={}
    for j,m in enumerate(d["modes"]):
        if m not in ("release","gravity","free","fixed_k","double_viscosity","ramp"):
            continue
        v=d["log"][:,j]
        take=np.unique(np.r_[np.arange(0,340),np.arange(340,9840,5),9839])
        paths[str(m)]=np.column_stack((take+161,v[take,0],v[take,1],v[take,8],v[take,9])).round(8).tolist()
    return paths


def build(archive,preview=False):
    examples=archive/"examples"
    glass=archive/"unload"
    meta=read(examples/"sources_demo.json")
    for name,h in meta["files"].items():
        assert sha(examples/name)==h
    audit=read(RESULT/"glass_audit.json")
    assert audit["second_hash"]==sha(glass/"second.npz")
    assert audit["refinement"]["1"]["hash"]==sha(glass/"glass1.npz")
    data=dict(scale=SCALE,glass=pack_glass(glass),energy=pack_energy(glass),audit=audit,panels={},proof=meta)
    for task in ("world","events","breaks"):
        data[task]=pack_learning(examples,task)
    if (glass/"matched_positions.npz").exists():
        data["material"]=material_demo(glass)
    if not preview:
        assert "material" in data
        for task in ("world","events","breaks","geometry","ensemble","recovery","coverage","robust","integration","order"):
            data["panels"][task]=read(RESULT/"summaries"/f"{task}.json")
        data["topology"]=read(RESULT/"topology_audit.json")
    template=(HERE/"lab23.html").read_text(encoding="utf8")
    assert template.count("@ACTUAL_DATA@")==1
    text=template.replace("@ACTUAL_DATA@",json.dumps(data,allow_nan=False,separators=(",",":"),ensure_ascii=False).replace("<","\\u003c"))
    return text.encode("utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--preview",action="store_true")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    packed=build(args.archive,args.preview)
    if args.check:
        assert args.out.read_bytes()==packed
    else:
        args.out.write_bytes(packed)
    print(args.out,len(packed),sha(args.out))
