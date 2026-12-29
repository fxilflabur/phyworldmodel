"""Build a local-only transport ZIP from a committed worktree and a completed private result directory."""
from pathlib import Path
import argparse,json,subprocess,hashlib,zipfile

ROOT=Path(__file__).resolve().parents[3]
BRANCH="research/physon-ft21-23"
BASE="32e410681b73a94144a4a1574af44f61975ec9d3"


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args],text=True,encoding="utf8").strip()


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda:fp.read(2097152),b""):
            h.update(block)
    return h.hexdigest()


def make(directory):
    root=directory.resolve()
    assert (root/"FT21-23-lab.html").is_file() and (root/"README.md").is_file()
    assert git("branch","--show-current")==BRANCH and not git("status","--porcelain")
    tip=git("rev-parse","HEAD")
    branch="refs/heads/"+BRANCH
    bundle=root/("physon-ft21-23-"+tip[:12]+".bundle")
    if not bundle.exists():
        git("bundle","create",str(bundle),branch)
    assert git("bundle","list-heads",str(bundle)).split()==[tip,branch]
    git("bundle","verify",str(bundle))
    meta={"head":tip,"base":BASE,"branch":BRANCH,"bundle":bundle.name,"bundle_sha":sha(bundle),
          "commits":int(git("rev-list","--count",BASE+"..HEAD")),
          "changed_paths":len(git("diff","--name-only",BASE+"..HEAD").splitlines())}
    (root/"local_git.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    exact={"README.md","local_git.json","versions.zip",bundle.name,"FT21-23-lab.html","FT21-23-physics.mp4",
           "FT21-23-physics.json","FT21-23-research.mp4","FT21-23-research.json","physon-ft21-23-runtime.zip",
           "physon-ft21-23-integrated.zip"}
    approved_dirs={"examples","unload","qa","reports"}
    paths={}
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        rel=f.relative_to(root)
        if rel.as_posix() not in exact and rel.parts[0] not in approved_dirs:
            continue
        assert f.resolve().is_relative_to(root) and not f.is_symlink()
        assert f.suffix.lower() in {".zip",".bundle",".html",".txt",".mp4",".json",".md",".png",".jpg",".npz"}
        paths[rel.as_posix()]=f
    assert exact<=set(paths)
    hashes={k:sha(f) for k,f in paths.items()}
    (root/"SHA256SUMS").write_text("".join(h+"  "+k+"\n" for k,h in sorted(hashes.items())),encoding="utf8",newline="\n")
    paths["SHA256SUMS"]=root/"SHA256SUMS"
    target=root/("Physon-FT21-23-"+tip[:7]+"-offline.zip")
    with zipfile.ZipFile(target,"x",allowZip64=True) as z:
        for name,file in sorted(paths.items()):
            mode=zipfile.ZIP_DEFLATED if file.suffix in (".html",".json",".md",".txt") else zipfile.ZIP_STORED
            z.write(file,arcname=name,compress_type=mode)
    with zipfile.ZipFile(target) as z:
        assert set(z.namelist())==set(paths)
        checks=z.read("SHA256SUMS").decode("utf8").splitlines()
        assert len(checks)==len(paths)-1
        for row in checks:
            desired,name=row.split("  ",1)
            digest=hashlib.sha256()
            with z.open(name) as f:
                for block in iter(lambda:f.read(2097152),b""):
                    digest.update(block)
            assert digest.hexdigest()==desired,name
    value=sha(target)
    target.with_suffix(".zip.sha256").write_text(value+"  "+target.name+"\n",encoding="utf8")
    print(json.dumps(dict(meta,archive=target.name,sha=value,size=target.stat().st_size,entries=len(paths)),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    make(p.parse_args().archive)
