"""Check the proposed P3 matrix and its P2 anchors. Standard library only. No experiment jobs."""
from collections import Counter
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "docs"
RESULT = ROOT / "results/amd_v03_p2"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def geometry(side, block, cutoff):
    """Count each undirected bond exactly once, before applying each panel's initial notch."""
    assert side % block == 0
    width=side//block
    index=lambda i,j: (i//block)*width + j//block
    radius=math.floor(cutoff)
    inside=Counter()
    crossing=Counter()
    for i in range(side):
        for j in range(side):
            for di in range(radius+1):
                for dj in range(-radius,radius+1):
                    if (di==0 and dj<=0) or di*di+dj*dj>cutoff**2:
                        continue
                    if i+di>=side or not 0<=j+dj<side:
                        continue
                    u,v=index(i,j),index(i+di,j+dj)
                    if u==v:
                        inside[u]+=1
                    else:
                        crossing[min(u,v),max(u,v)]+=1
    return inside,crossing


def size(arm,d):
    kind=arm["history"]
    width=arm.get("width",0)
    linear=lambda n,m:n*m+m
    if kind=="none":
        return 0
    if kind in ("mlp","lag_diff"):
        return linear(d*(1+len(arm.get("lags",[]))),width)+linear(width,d)
    if kind=="gru":
        return 3*width*(d+width+2)+linear(width,d)
    assert kind=="causal_transformer" and d%arm["heads"]==0
    # Biased Q,K,V,O, two biased FFN layers, two affine layer normalizations.
    return arm["layers"]*(4*linear(d,d)+linear(d,arm["ffn"])+linear(arm["ffn"],d)+4*d)


def check(plan):
    assert __debug__ and plan["status"]=="proposal_only" and not plan["training_started"]
    assert not plan["scope"]["launch_jobs"]
    ref=DOC/"Transformer驱动物元世界模型的三种架构.md"
    assert hashlib.sha256(ref.read_bytes()).hexdigest()==plan["source"]["source_document_sha256"]
    assert read(RESULT/"analysis/summary.json")["verdict"]=="RELEASE_TO_P3"
    data=read(RESULT/"dataset.json")
    g,f,d,c=[plan[k] for k in ("grid","frame","data","controls")]
    inner,cross=geometry(g["side"],g["block_side"],g["cutoff"])
    assert len(inner)==g["region_tokens"]==100
    assert sum(inner.values())==g["internal"] and set(inner.values())=={data["center_keys"]}
    assert sum(cross.values())==g["across"] and len(cross)==g["region_pairs"]
    assert g["raw_bonds"]==g["internal"]+g["across"]
    assert g["candidate_blocks"]*data["center_keys"]==g["candidate_bonds"]
    assert Counter(cross.values())=={34:180,5:162}
    assert data["shapes"]["feat"][2:]==[100,32]
    assert 32+2+2+2+2+data["shapes"]["external"][-1]==g["input_channels"]
    assert math.isclose(f["micro_dt"]*f["steps_per_frame"],f["dt"])
    lo,hi=f["raw_indices_inclusive"]
    horizon=f["prediction_steps"]
    length=f["observed_tokens"]
    t0,t1=f["train_origin_inclusive"]
    assert t0-(length-1)-f["first_history_lag"]>=lo and t1+horizon<=hi
    assert all(t0<=i<=t1 for i in f["eval_origins"]) and set(f["eval_origins"])<=set(data["origins"])
    assert f["horizons"]==data["horizons"] and not f["rollout_truth_inputs_after_origin"]
    assert [d[k+"_half_open"] for k in ("fit","reserved_policy","validation","calibration","prior_test_reference_only")]==[data["ids"][k] for k in ("fit","policy","dev","cal","test")]
    p=d["confirmatory_panel"]
    a,b=p["planned_material_seed_half_open"]
    assert p["status"]=="not_generated" and b-a==p["families"]==4*p["per_loading_mode"]
    assert not set(range(a,b)).intersection(set(range(100000,101024))|set(range(900000,900064))|set(range(820000,820256)))
    assert c["paired_seeds"]==list(range(42,47))
    arms={v["id"]:v for v in plan["arms"]}
    assert set(arms)=={"AP","F","R","D","G","T"} and not arms["AP"]["train"]
    assert set(c["eligible_baselines"])==set(arms)-{"T"}
    base=c["baseline_trainable_params"]
    assert all(read(RESULT/f"a-fit/AP_{seed}.json")["result"]["params"]==base for seed in c["paired_seeds"])
    totals={}
    for label,v in arms.items():
        assert max(v.get("lags",[0]))<length
        assert v["added_params"]==size(v,g["hidden_channels"]),label
        if v["train"]:
            totals[label]=base+v["added_params"]
    spread=max(totals.values())/min(totals.values())-1
    assert spread<c["trainable_parameter_spread_max"]
    windows=(d["fit_half_open"][1]-d["fit_half_open"][0])*(t1-t0+1)
    batch=c["effective_batch"]
    assert windows%batch==0 and all(batch%v==0 for v in c["microbatch_candidates"])
    assert c["training_epochs"]%c["eval_period"]==0
    with (RESULT/"extension/analysis/routing.csv").open(encoding="utf8") as src:
        runs={(r["branch"],r["method"],r["budget"]):float(r["f1"]) for r in csv.DictReader(src) if r["group"]=="nominal"}
    assert [round(runs[k],5) for k in (("lr","original","20"),("tiny","original","20"),
            ("tiny","matched","20"),("tiny","matched","100"))]==[.38785,.80550,.80753,.82403]
    with (RESULT/"extension/analysis/timing.csv").open(encoding="utf8") as src:
        assert round(median(float(r["speedup"]) for r in csv.DictReader(src) if r["budget"]=="20" and r["branch"]=="tiny"),2)==4.63
    return dict(proposal_only=True,training_jobs_started=0,full_run_proposed_fits=len(totals)*len(c["paired_seeds"]),
                eval_only_AP=len(c["paired_seeds"]),trainable=totals,spread_pct=round(100*spread,3),
                windows_per_epoch=windows,updates_per_fit=c["training_epochs"]*(windows//batch),
                raw_bonds=sum(inner.values())+sum(cross.values()),crossing=sum(cross.values()),
                block_interfaces=len(cross),p2_center_coverage_pct=round(100*g["candidate_bonds"]/g["raw_bonds"],4),
                confirmatory_origins_per_seed=len(f["eval_origins"])*p["families"])


def meta_check(plan):
    """Construct standard shape-only layers to cross-check formulas. No forward pass."""
    import sys
    import torch
    from torch import nn
    sys.path.insert(0,str(ROOT/"tools/physon_amd/v3_p2"))
    import coarse
    def trainable(layer):
        return sum(p.numel() for p in layer.parameters() if p.requires_grad)
    d=plan["grid"]["hidden_channels"]
    sizes={}
    with torch.device("meta"):
        base=trainable(coarse.GridDynamics())
        assert base==plan["controls"]["baseline_trainable_params"]
        for spec in plan["arms"]:
            if not spec["train"]:
                continue
            name=spec["id"]
            width=spec.get("width",0)
            if spec["history"] in ("mlp","lag_diff"):
                dim=d*(1+len(spec.get("lags",[])))
                layer=nn.Sequential(nn.Linear(dim,width),nn.SiLU(),nn.Linear(width,d))
            elif spec["history"]=="gru":
                layer=nn.ModuleList([nn.GRU(d,width,batch_first=True),nn.Linear(width,d)])
            else:
                layer=nn.ModuleList([nn.TransformerEncoderLayer(d,spec["heads"],spec["ffn"],
                          dropout=0.,batch_first=True,norm_first=True) for _ in range(spec["layers"])])
            assert trainable(layer)==spec["added_params"],name
            sizes[name]=base+trainable(layer)
    return sizes


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser=argparse.ArgumentParser()
    parser.add_argument("--meta",action="store_true",help="Cross-check parameter counts using PyTorch meta tensors")
    args=parser.parse_args()
    plan=read(DOC/"P3-first-matrix.json")
    result=check(plan)
    if args.meta:
        assert meta_check(plan)==result["trainable"]
        result["pytorch_meta_checked"]=True
    print(json.dumps(result,indent=2))
