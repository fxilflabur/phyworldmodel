"""Read-only reanalysis of aggregate errors. No PyTorch, training, or simulator run."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "phyworldmodel"
RESULTS = REPO / "results"
FT3 = RESULTS / "amd_v04_confirm" / "tables"
FT7B = RESULTS / "amd_v04_ft7b" / "tables"
FT7C = RESULTS / "amd_v04_ft7c" / "tables"
FT7D = RESULTS / "amd_v04_ft7d" / "tables"
MODES = ("X", "Y", "biaxial", "oblique")
SOURCES = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def record(path):
    raw = path.read_bytes()
    SOURCES[path.relative_to(REPO).as_posix()] = hashlib.sha256(raw).hexdigest()
    return raw.decode("utf-8-sig")


def rows(path):
    return list(csv.DictReader(record(path).splitlines()))


def close(x, y, what):
    require(math.isclose(x, float(y), rel_tol=1e-9, abs_tol=1e-12), (what, x, y))


def panel(path, key, total, main, nseed):
    data = rows(path)
    require(len(data) == total * nseed, f"unexpected size in {path.name}")
    cells = {(int(r[key]), int(r["seed"])): r for r in data}
    seeds = range(101, 101 + nseed)
    require(set(cells) == {(i, s) for i in range(total) for s in seeds}, path.name)
    selected = [[cells[i, s] for s in seeds] for i in range(main)]
    require(all(len({r["mode"] for r in row}) == 1 for row in selected), path.name)
    require(Counter(int(row[0]["mode"]) for row in selected) == {i: main//4 for i in range(4)}, path.name)
    return selected


def modes(panel_data):
    return [int(row[0]["mode"]) for row in panel_data]


def motion():
    published = {r["name"]: r for r in rows(FT3 / "metrics.csv")
                 if r["group"] == "nominal" and r["h"] == "end"}
    results = {}
    mode_ids = None
    for start in ("19", "32"):
        names = ["ft" + start, "ft_record" + start]
        panels = [panel(FT3 / f"error_{n}.csv", "family", 704, 512, 16) for n in names]
        if mode_ids is None:
            mode_ids = modes(panels[0])
        require(modes(panels[0]) == modes(panels[1]) == mode_ids, "FT3 pairing")
        for n, p in zip(names, panels):
            for key, official in [("end", "pos"), ("vel", "vel")]:
                a = fmean(float(r[key]) for seq in p for r in seq)
                close(a, published[n][official], (n, key))
        counts = []
        sensitivity = []
        for i, (a, b) in enumerate(zip(*panels)):
            dx, dv = [fmean(float(r[k]) - float(t[k]) for r, t in zip(a, b))
                      for k in ("end", "vel")]
            require(math.isfinite(dx) and math.isfinite(dv) and min(abs(dx), abs(dv)) > 1e-12,
                    f"non-finite/ambiguous comparison {start}/{i}")
            counts.append((int(dx > 0)*2 + int(dv > 0), mode_ids[i]))
            denominators = [fmean(float(r[k]) for r in b) for k in ("end", "vel")]
            require(min(denominators) > 0, "zero reference error")
            sensitivity.append((dx/denominators[0], dv/denominators[1]))
        groups = {}
        for j, label in enumerate((*MODES, "all")):
            values = Counter(k for k, m in counts if m == j or label == "all")
            groups[label] = [values[i] for i in range(4)]
        results[start] = {
            "counts": groups,
            "position_lower_velocity_higher_by_more_than": {
                f"{pct}%": sum(x < -pct/100 and y > pct/100 for x,y in sensitivity)
                for pct in (0, 1, 2, 5)
            },
            "end_pos_change": float(published[names[0]]["pos"])/float(published[names[1]]["pos"]) - 1,
            "end_vel_change": float(published[names[0]]["vel"])/float(published[names[1]]["vel"]) - 1,
        }
    return results


def events(folder, tags, total=320, main=256):
    published = {r["tag"]: r for r in rows(folder / "metrics.csv")
                 if r["prior"] == "FT2" and r["group"] == "main"}
    output = {}
    paired = None
    for tag in tags:
        data = panel(folder / f"cells_FT2_{tag}.csv", "scene", total, main, 8)
        truth = [(r["mode"], r["future_true"]) for seq in data for r in seq]
        if paired is None:
            paired = truth
        require(truth == paired, f"{folder} unpaired reference")
        for seq in data:
            require(len({r["future_true"] for r in seq}) == 1, "seed-dependent truth")
            for r in seq:
                require(float(r["future_true"]) == float(r["tp"]) + float(r["fn"]), "TP+FN")
                require(float(r["future_pred"]) == float(r["tp"]) + float(r["fp"]), "TP+FP")
                # All false positives through 64 partition into <=48 and (48,64].
                early_fp = float(r["all_fp"]) - float(r["fp"])
                early_true = float(r["early_survivor"]) - early_fp
                absent = float(r["fn"]) - early_true
                require(0 <= early_fp and 0 <= early_true <= float(r["fn"]), "early partition")
                require(0 <= absent <= float(r["all_fn"]), "miss partition")
        aggregate = {}
        for j, label in enumerate((*MODES, "all")):
            selected = [seq for seq in data if int(seq[0]["mode"]) == j or label == "all"]
            flat = [r for seq in selected for r in seq]
            res = {k: fmean(float(r[k]) for r in flat) for k in
                   ("pos", "vel", "kin_abs", "kin_pred", "kin_true", "future_true", "future_pred",
                    "tp", "fp", "fn", "early_survivor", "all_fp", "all_fn")}
            res["early_fp"] = res["all_fp"] - res["fp"]
            res["early_true_future"] = res["early_survivor"] - res["early_fp"]
            res["unpredicted_by_64"] = res["fn"] - res["early_true_future"]
            res["unpredicted_fraction_of_fn"] = res["unpredicted_by_64"] / res["fn"]
            res["n"] = len(selected)
            by_seed = [[math.fsum(float(row[k]) for row in block) for k in ("tp", "fp", "fn")]
                       for block in zip(*selected)]
            res["recall"] = fmean(tp/(tp+fn) for tp, fp, fn in by_seed)
            res["f1"] = fmean(2*tp/(2*tp+fp+fn) for tp, fp, fn in by_seed)
            res["fraction_missed_total"] = res["fn"]*len(selected)/(main*float(published[tag]["fn"]))
            res["fraction_events_total"] = res["future_true"]*len(selected)/(main*float(published[tag]["future_true"]))
            if label == "all":
                for k, value in res.items():
                    if k in published[tag]:
                        close(value, published[tag][k], (tag, k))
            aggregate[label] = res
        output[tag] = aggregate
    return output


def ft7c_comparisons(traces):
    gate = {(r["mode"],r["kind"],r["ref"]):r for r in rows(FT7C / "gates.csv")}
    result = {}
    for kind, variants in [("material", "HGT"), ("motion", "HGI")]:
        for condition in ("X", "XB"):
            values = {}
            for arm in variants:
                tag = condition + "_" + arm
                if kind == "material":
                    series = panel(FT7C / f"fixed_{tag}.csv", "scene", 320, 256, 8)
                    values[arm] = fmean(float(r["E"]) for seq in series for r in seq)
                else:
                    values[arm] = traces[tag]["all"]["pos"]
            for ref in variants[1:]:
                measure = values["H"] / values[ref] - 1
                published = gate[condition, kind, ref]
                close(measure, published["relative"], (kind, condition, ref))
                close(values["H"]-values[ref], published["delta"], (kind, condition, ref))
                result[f"{condition}_{kind}_H_vs_{ref}"] = {
                    "recomputed_relative": measure, "published_pass": published["passed"] == "True",
                    "published_interval_absolute": [float(published[k]) for k in ("lo","hi")],
                }
    return result


def ft7d_comparisons(traces):
    published = rows(FT7D / "gates.csv")
    costs = {r["tag"]: r for r in rows(FT7D / "performance.csv")}
    source = json.loads(record(FT7D / "summary.json"))
    require(source["trajectories"] == 704*17*8 and source["violations"] == 0, "FT7D size or violations")
    require(len(published) == 8, "FT7D comparisons")
    result = {}
    for row in published:
        ch, ref = row["mode"], row["ref"]
        candidate, base = traces[ch+"_HR"]["all"], traces[ch+"_"+ref]["all"]
        delta = candidate["pos"] - base["pos"]
        rel = delta / base["pos"]
        close(delta,row["delta"],ch+ref)
        close(rel,row["relative"],ch+ref)
        close(candidate["vel"]/base["vel"]-1,row["velocity"],ch+ref)
        close(candidate["f1"]-base["f1"],row["f1"],ch+ref)
        result[f"{ch}_HR_vs_{ref}"] = {
            "recomputed_relative": rel, "published_pass": row["passed"] == "True",
            "published_interval_absolute": [float(row[k]) for k in ("lo","hi")],
        }
    for ch in ("X","XB"):
        perf = costs[ch+"_HR"]
        cost = float(perf["time_ratio"]) <= 2 and float(perf["memory_ratio"]) <= 2
        approved = cost and all(result[f"{ch}_HR_vs_{r}"]["published_pass"] for r in ("K","N","IR"))
        official = next(s for s in source["summary"] if s["mode"] == ch)
        require(approved == official["approved"] and cost == official["cost"], "FT7D decision")
        result[ch+"_approved"] = approved
    return result


def limits():
    root = REPO / "tools" / "physon_amd"
    checks = {
        "v3_p32/teacher32.py": ["b_crit_np[i] = 0.095 * float(crit_scales[i])", "soft_limit = b_crit * 0.55",
                                "mag = k_base * b_stiff * stretch * active", "assert steps==64 and substeps==4 and dt==.03",
                                "inc = (stretch - soft_limit).clamp_min(0.0) * (2.5 * dt)",
                                "((stretch > b_crit) | (damage >= 1.0))"],
        "v3_p32x/datax.py": ["crit_scales=uniform(.66,.85)", "from teacher32 import Reference"],
        "v4_confirm/matrix4.py": ["SIGMAS=(.25,.25,.35)"],
        "v4_confirm/holdout4.py": ["assert 256*.075*.45*float(crit.max())<1."],
    }
    for rel, fragments in checks.items():
        src = record(root / rel)
        require(all(t in src for t in fragments), f"review constants in {rel}")
    return {str(h): round(256*2.5*.03*.45*.095*.85*(1+h), 9) for h in (.25, .35)}


def check_event_boundaries():
    # Include both sides of every relevant substep boundary. 257 means no break.
    for actual, predicted in product((0,128,129,192,193,256,257), repeat=2):
        eligible = actual > 192
        future = eligible and actual <= 256
        report = eligible and 192 < predicted <= 256
        fn = int(future and not report)
        fp = int(report and not future)
        all_fp = int(actual > 128 and predicted <= 256 and not (128 < actual <= 256))
        early = int(predicted <= 192 and eligible)
        expected_absent = int(192 < actual <= 256 and predicted > 256)
        require(fn-early+all_fp-fp == expected_absent, "substep boundary")


def build():
    check_event_boundaries()
    history = events(FT7C, ("X_H", "XB_H", "X_G", "XB_G", "X_I", "XB_I"))
    final = events(FT7D, [m+"_"+r for m in ("X","XB") for r in ("HR","IR","GR","K","N","H")], 704, 512)
    evaluator = record(REPO / "tools/physon_amd/v4_observer/metrics7.py")
    require(all(x in evaluator for x in ("possible=true>192", "yes=(possible&actual)",
            "early=(got<=192)&possible", "report=(got>192)&(got<=256)&possible", "actual=true<=256",
            "any_pred=init&(got<=256)", "init=true>128", "any_true=init&actual",
            "(report&~yes).sum(-1)", "(any_pred&~any_true).sum(-1)")), "review event logic")
    return {
        "scope": "Post-hoc, FT3, FT7B, FT7C and FT7D nominal panels only. Data stay separate.",
        "order": ["both_better", "position_only", "velocity_only", "both_worse"],
        "ft3_commit_vs_record": motion(),
        "ft7b_after48_FT2": events(FT7B, ("X_R", "XB_R", "XB_I", "XB_K")),
        "ft7c_after48_FT2": history,
        "ft7c_comparisons": ft7c_comparisons(history),
        "ft7d_after48_FT2": final,
        "ft7d_comparisons": ft7d_comparisons(final),
        "upper_damage_if_never_above_threshold": limits(),
        "sources_sha256": dict(sorted(SOURCES.items())),
    }


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--save", action="store_true", help="Create evidence.json once without overwriting.")
    opts = args.parse_args()
    out = HERE / "evidence.json"
    value = build()
    if opts.save:
        with out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
    require(json.loads(out.read_text(encoding="utf-8")) == value, "Snapshot or input data changed.")
    print("Verified", len(SOURCES), "source files.")
    print(value["order"])
    for start, v in value["ft3_commit_vs_record"].items():
        print("FT3", start, v["counts"])
        print("Opposing changes by magnitude:", v["position_lower_velocity_higher_by_more_than"])
    for name, v in value["ft7b_after48_FT2"].items():
        print("FT7B", name, "recall %.4f, F1 %.4f, biaxial shares of misses %.4f and events %.4f" %
              (v["all"]["recall"], v["all"]["f1"], v["biaxial"]["fraction_missed_total"],
               v["biaxial"]["fraction_events_total"]))
    for panel_key,arm in (("ft7c_after48_FT2","H"), ("ft7d_after48_FT2","HR")):
        for cond in ("X","XB"):
            v = value[panel_key][cond+"_"+arm]["all"]
            print(panel_key,cond,arm,"recall %.4f, F1 %.4f, FN %.2f, too early %.2f, unpredicted %.2f (%.4f of FN)" %
                  (v["recall"], v["f1"], v["fn"], v["early_true_future"],v["unpredicted_by_64"], v["unpredicted_fraction_of_fn"]))
    print("Damage caps", value["upper_damage_if_never_above_threshold"])


if __name__ == "__main__":
    main()
