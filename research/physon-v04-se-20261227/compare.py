"""Read pinned Git blobs, independently summarize paired outcomes. Only standard library."""
import csv
import io
import json
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "phyworldmodel"
FT = "fc04ca01430a96a2dfe5a4662d58c81de7bf9f88"
SE = "a922706b4400c90fda0220ce836cb9fbf500df01"
mean = statistics.fmean


def read(rev, path):
    return subprocess.check_output(["git", "-C", str(ROOT), "show", rev + ":" + path]).decode("utf-8-sig")


def table(panel, file):
    return list(csv.DictReader(io.StringIO(read(FT, f"results/amd_v04_{panel}/tables/{file}.csv"))))


def gold(file):
    return json.loads(read(SE, "results/" + file + ".json"))


def samples(panel, name):
    rows = table(panel, name + "_primary")
    group = {}
    for x in rows:
        index = (int(x["scene"]), int(x["seed"]))
        assert index not in group
        group[index] = {k: float(v) for k, v in x.items() if v}
    assert set(group) == {(s, t) for s in range(256) for t in range(101, 109)}
    return group


def paired(panel, candidate, baseline, columns):
    l, r = (samples(panel, name) for name in (candidate, baseline))
    assert all(l[k]["layout"] == r[k]["layout"] for k in l)
    answer = {}
    diffs = []
    for col in columns:
        delta = [mean(l[s, t][col] - r[s, t][col] for t in range(101, 109)) for s in range(256)]
        diffs.append(delta)
        a, b = (mean(row[col] for row in data.values()) for data in (l, r))
        answer[col] = dict(candidate=a, baseline=b, percent=100*(a/b-1) if b else None,
                           lower=sum(x < 0 for x in delta), higher=sum(x > 0 for x in delta))
    # First two fields define the joint counts, always after averaging seeds within a scene.
    answer["first_two"] = {key: sum((x > 0 if key[0] == "+" else x < 0) and
                                    (y > 0 if key[1] == "+" else y < 0)
                                    for x, y in zip(*diffs[:2])) for key in ("++", "+-", "-+", "--")}
    return answer


def volume():
    rows = samples("wave", "FT10_multi")
    def f1(seed):
        t, p, n = (sum(rows[i, seed][k] for i in range(256)) for k in ("tp", "fp", "fn"))
        return 2*t / (2*t+p+n)
    def exact(r):
        return r["fp"] + r["fn"] == 0
    counts = [sum(exact(rows[s, t]) for t in range(101, 109)) for s in range(256)]
    result = dict(trajectory_count=len(rows), aggregate_f1=mean(map(f1, range(101, 109))),
                  exact_event_set_count=sum(counts), exact_set_all_seeds=counts.count(8),
                  wrong_set_all_seeds=counts.count(0), no_break_cases=sum(rows[s, 101]["true_breaks"]==0 for s in range(256)))
    mixed = [s for s in range(256) if 0 < counts[s] < 8]
    assert all(len({rows[s,t]["true_breaks"] for t in range(101,109)})==1 for s in range(256))
    result["mixed_cases"] = len(mixed)
    for metric in ("pos", "vel", "impulse_error"):
        def center(s, match):
            seeds = [rows[s, t] for t in range(101, 109)]
            return mean(r[metric] for r in seeds if exact(r) == match)
        pairs = [(center(s, True), center(s, False)) for s in mixed]
        result["mixed_" + metric] = dict(exact=mean(p[0] for p in pairs),
                            inexact=mean(p[1] for p in pairs), exact_lower=sum(a < b for a, b in pairs))
    for match in [True, False]:
        sub = [r for r in rows.values() if exact(r) == match]
        result["exact" if match else "inexact"] = dict(n=len(sub), pos=mean(d["pos"] for d in sub),
                vel=mean(d["vel"] for d in sub), true_breaks=mean(d["true_breaks"] for d in sub),
                sum_pos_fraction=sum(d["pos"] for d in sub)/sum(r["pos"] for r in rows.values()))
    return result


def routing():
    out = {}
    data = gold("amd_v3_mechanism")["rungs"]
    for k in ("mp", "qkv", "vcycle"):
        v = data[k]
        base, head, all_path = (v[path + "_overall_ibs"] for path in ("plain", "head_only", "oracle"))
        out[k] = dict(plain=base, head=head, full=all_path, head_fraction=(base-head)/(base-all_path))
    return out


def simulation():
    # Indices reconstructed from the published scripts, not runtime logs of sampled ids.
    specs = gold("material_specs_train_confirmed")
    assert len(specs) == 12
    def residues(values):
        return sorted({i % len(specs) for i in values})
    for file, token in [("generate_data_v3", "specs[int(scene) % len(specs)]"),
                        ("v3_rollout_finetune", "range(0, 768, 24)"),
                        ("v3_calibrate_family", "range(768, 896, 2)")]:
        assert token in read(SE, "tools/physon_amd/v3/" + file + ".py")
    out = {"spec_cycle": len(specs), "default_finetune_indices_mod": residues(range(0, 768, 24)),
           "calibration_indices_mod": residues(range(768, 896, 2))}
    for suffix in ("", "_finetuned", "_finetuned_countthr"):
        scenes = gold("amd_v6c_full_sim_s1" + suffix)["scenes"]
        assert len(scenes) == 16 and len({r["scene"] for r in scenes}) == 16
        assert all(r["family"] == specs[r["scene"] % len(specs)]["family"] for r in scenes)
        out[suffix or "base"] = dict(n=len(scenes), indices_mod=residues(r["scene"] for r in scenes),
            iou=mean(r["iou_final"] for r in scenes), pos_rmse=mean(r["pos_rmse_final"] for r in scenes),
            by_family={f: mean(r["iou_final"] for r in scenes if r["family"]==f)
                       for f in sorted({r["family"] for r in scenes})})
    return out


def blender():
    rows = gold("amd_3d_blender/roll3d_rows")["test_rows"]
    summary = gold("amd_3d_blender/summary_roll3d")["models"]
    assert len(rows)==24
    out = {}
    for model in sorted({r["ckpt"] for r in rows}):
        out[model] = {}
        for f in ("brittle", "ductile", "elastic", "visco"):
            pair = [r for r in rows if (r["ckpt"],r["family"]) == (model,f)]
            assert len(pair)==2 and {r["scene"] for r in pair}=={f"out_{f}_{t}" for t in (5,6)}
            item = {k: mean(v[k] for v in pair) for k in ("final_iou","pos_rmse_final","roll_broken_end","gt_broken_end")}
            assert all(abs(summary[model[:-3]]["by_family"][f][k]-v)<0.000051 for k,v in item.items())
            out[model][f] = item
    return out


def compare():
    return {"FT": FT, "SE": SE, "FT10": volume(),
        "FT9_VD_vs_centroid": paired("wave","FT9_VD","FT9_A",["post48","pos","vel","early_survivor"]),
        "FT9R_JVD_vs_VD": paired("revision","FT9_JVD","FT9_VD",["pos","early_survivor","vel","kin_abs"]),
        "FT9R_VDR_vs_VD": paired("revision","FT9_VDR","FT9_VD",["pos","kin_abs","early_survivor","vel"]),
        **{"FT8R_"+k: paired("revision",f"FT8_{k}_LATCH",f"FT8_{k}_HR",
                           ["drag48","drag255","lost255","pos","kin_abs","early_survivor"]) for k in ("X","XB")},
        "SE_routing": routing(), "SE_2D": simulation(), "SE_3D": blender()}


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, ensure_ascii=False, allow_nan=False))
