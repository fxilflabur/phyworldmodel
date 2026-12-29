"""Run consecutive, independent experiments inside a single explicitly leased GPU.

Children are new processes with separate output directories. A failure blocks all dependent children.
Run from the sealed FT21–23 bundle, via its lease.sh. This program cannot acquire devices.
"""
from pathlib import Path
import datetime,sys,os,subprocess,time,json,hashlib

base=Path(os.environ["FT_ROOT"])
receipt=Path(os.environ["FT_RECEIPT"])
assert receipt.parent==base/"records"
assert len(os.environ["CUDA_VISIBLE_DEVICES"])==1 and (receipt/"gpu").is_file()
assert (receipt/"gpu").read_text().strip()==os.environ["CUDA_VISIBLE_DEVICES"]
FROZEN="3e6234ccf40324201ca8e5e5bec2ff59436fceb2210b51ef3a776ab9e1ad83ce"
RECOVERY="b4a30f1e9c83e180867ce8a00662eb85c56bfb8626553896d15331e4253c7283"
SENSOR="c3f8f05ab3d84d5bb915033302c726a6be922e0bbca14b15a6cb69c9d044892a"
TOPO="ab0e064fb20fc72d3ac4f1e55c585e9a37da069b4329c915c6470c63e4ba40fb"

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")+"\n"


def program(target,command):
    work=base/"bundles"/target[:16]
    manifest=work/("sources.json" if target==FROZEN else "manifest.json")
    assert digest(manifest)==target
    for name,h in json.loads(manifest.read_text()).items():
        assert digest(work/name)==h
    args=command.split()
    script=work/args[0]
    if target==FROZEN and args[0]=="../topology22.py":
        assert digest(script)==TOPO
    else:
        assert args[0] in json.loads(manifest.read_text())
    return work,args


def dispatch(target,steps):
    for line in steps:
        tag,cmd=line.split(" ",1)
        work,args=program(target,cmd)
        out=base/"records"/tag
        out.mkdir()
        (out/"args").write_text("\n".join(args)+"\n")
        (out/"source").write_text(str(work)+"\n")
        (out/"parent").write_text(receipt.name+"\n")
        (out/"start").write_text(timestamp())
        start=time.monotonic()
        print("START",tag,flush=True)
        with (base/"records"/(tag+".out")).open("xb") as f:
            p=subprocess.run([sys.executable,"-B","-u",*args],env=dict(os.environ,FT_RECEIPT=str(out)),
                             cwd=work,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        (out/"rc").write_text(str(p.returncode)+"\n")
        (out/"end").write_text(timestamp())
        print("END",tag,p.returncode,round(time.monotonic()-start,3),flush=True)
        if p.returncode:
            return False
    return True


if __name__=="__main__":
    stage=sys.argv[1]
    if stage=="supplement":
        checks=[dispatch(FROZEN,["topology ../topology22.py"]),
            dispatch(RECOVERY,["r_pilot prepare_r.py pilot","r_input prepare_r.py fit","r_bench fit_r.py pilot",
                               "r_train fit_r.py train","r_tune tune_r.py"]),
            dispatch(SENSOR,["s_pilot learn_s.py pilot","s_input learn_s.py generate","s_bench learn_s.py bench",
                             "s_fit learn_s.py fit","s_tune tune_s.py"])]
    elif stage=="verification":
        checks=[dispatch(RECOVERY,["r_score study_r.py score "+sys.argv[2]]),
                dispatch(SENSOR,["s_score study_s.py score "+sys.argv[3]])]
    else:
        raise SystemExit("Unknown suite")
    print("RESULTS",checks,flush=True)
    sys.exit(0 if all(checks) else 1)
