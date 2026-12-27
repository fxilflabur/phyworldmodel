"""Export the exact mainline-compatible FT19 initial state and the C5 continuation from a verified archive.
This tool only reads array and archive bytes. No GPU and no Python object unpickling.
"""
import argparse,io,tarfile,json,hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
REC=ROOT/"results/abc_c5/records/release.json"


def h(x):return hashlib.sha256(x).hexdigest()


def extract(path,folder):
    release=json.loads(REC.read_text(encoding="utf8"))
    with tarfile.open(path,"r:gz") as data:
        world=data.extractfile("stats/world44.npz").read()
        assert h(world)==release["example"]
    with np.load(io.BytesIO(world),allow_pickle=False) as fields:
        assert set(fields.files)=={"initial","height","context","h","weak","strong","posterior"}
        start=fields["initial"].tobytes()
        posterior=fields["posterior"]
        assert np.isfinite(posterior).all() and ((posterior>=0)&(posterior<=1)).all()
    with np.load(io.BytesIO(start),allow_pickle=False) as state:
        assert int(state["step"])==0 and len(state["x"])==8
        key=hashlib.sha256()
        for name in sorted(state.files):
            if name=="digest":continue
            v=np.ascontiguousarray(state[name])
            key.update((name+str(v.dtype)+str(v.shape)).encode("ascii"));key.update(v.tobytes())
        assert str(state["digest"])==key.hexdigest()
        assert not {"field","gap","level","truth","reference"}&set(state.files)
        metadata=dict(parent=key.hexdigest(),seed=int(state["seed"]),shape=state["shape"].tolist(),
                      batch=len(state["x"]),posterior=posterior.tolist(),lock=release["mainline"],
                      files={"ft19-initial.npz":h(start),"world44.npz":h(world)})
    if folder:
        folder.mkdir(exist_ok=True,parents=True)
        payloads={"ft19-initial.npz":start,"world44.npz":world,
                  "state.json":(json.dumps(metadata,indent=2)+"\n").encode("utf8")}
        for name,body in payloads.items():
            f=folder/name
            if not f.exists():
                with f.open("xb") as stream:stream.write(body)
            assert f.read_bytes()==body
    print(json.dumps(metadata,ensure_ascii=False))


if __name__=="__main__":
    assert __debug__
    q=argparse.ArgumentParser()
    q.add_argument("archive",type=Path)
    q.add_argument("--output",type=Path)
    a=q.parse_args()
    extract(a.archive,a.output)
