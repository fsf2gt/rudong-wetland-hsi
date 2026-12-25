"""Recompute the paper's results from target-level held-out predictions. Python 3.10+."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

if not __debug__:
    raise RuntimeError("Run without -O so integrity checks remain active.")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--predictions", type=Path, help="Complete predictions from train.py.")
parser.add_argument("--output", type=Path, help="New directory for regenerated tables.")
args = parser.parse_args()
if args.predictions is not None and args.output is None:
    parser.error("--predictions requires --output to preserve the archived results")
OUT = args.output if args.output is not None else ROOT / "results"
OUT.mkdir(parents=True, exist_ok=args.output is None)

def read(name):
    path = args.predictions if name == "predictions.csv" and args.predictions else DATA / name
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f))[1:]

def save(name, columns, records):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(records)

def fmt(x):
    return f"{x:.2f}"

def delta(a, b):
    d = mean(b) - mean(a)
    return f"{d:+.2f}" if abs(d) >= 0.005 else "0.00"

def stats(values):
    return f"{mean(values):.2f} ± {stdev(values):.2f}"

classes = dict(read("species.csv"))
truth = dict(read("targets.csv"))
counts = Counter(truth.values())
assert len(truth) == 181 and len(classes) == 11 and counts.keys() == classes.keys()
save("I", "class scientific_name targets", [(c, name, counts[c]) for c, name in classes.items()] + [("Total","11 species",len(truth))])
candidates = Counter()
seen = set()
for t, y, x, angle, kept in read("search.csv"):
    y, x = int(y), int(x)
    assert t in truth and -5 <= y <= 4 and -5 <= x <= 4 and (t, y, x) not in seen
    seen.add((t, y, x))
    use = -4 <= y <= 2 and -4 <= x <= 2 and float(angle) <= 0.1
    assert int(kept) == use and (use or y or x)
    candidates[t] += int(use)
assert len(seen) == 18100 and sum(candidates.values()) == 8634
assert (min(candidates.values()), max(candidates.values())) == (23, 49)
parts = ["P1","P2","P3"]
splits = defaultdict(set)
for p, f, i, t, role in read("splits.csv"):
    assert t in truth and role in ("train", "validation" if int(i) else "test")
    splits[p, f, int(i), role].add(t)
sizes = []
for p in parts:
    test_ids = []
    for f in "123":
        row = [p, f]
        pool = splits[p, f, 0, "train"]
        inner_valid = []
        for i in range(3):
            tr = splits[p, f, i, "train"]
            va = splits[p, f, i, "validation" if i else "test"]
            universe = pool if i else set(truth)
            assert tr and va and not tr & va and tr | va <= universe
            row.extend((len(tr), len(va), len(universe - tr - va)))
            (inner_valid if i else test_ids).extend(va)
        assert sorted(inner_valid) == sorted(pool)
        sizes.append(row)
    assert sorted(test_ids) == sorted(truth)
save("VII","partition outer_fold train test excluded train1 val1 excluded1 train2 val2 excluded2",sizes)

# Pool all outer folds separately for each partition and network seed.
groups = defaultdict(dict)
for m, arm, p, f, seed, t, label in read("predictions.csv"):
    group = groups[m, arm, p, seed]
    assert t in splits[p,f,0,"test"] and t not in group and label in classes
    group[t] = label
classic = ["LR","SVC","RF"]
nets = ["Shallow","SSFTT","HyperRoPE-SST","DSFormer"]
representations = ["center","median","mean"]
conditions = {m:representations for m in classic}
conditions["Shallow"] = representations + ["mean_aug"]
conditions.update({m:["fixed","shifted"] for m in nets[1:]})
expected = {(m,a,p,s) for m, arms in conditions.items() for a in arms for p in parts
            for s in (["20261015" if m == "RF" else "0"] if m in classic else ["20261102","20261103","20261104"])}
assert set(groups) == expected
scores = defaultdict(list)
for (m, a, p, seed), pred in groups.items():
    assert pred.keys() == truth.keys()
    freq = Counter(pred.values())
    tp = Counter(c for t,c in pred.items() if truth[t] == c)
    f1 = []
    for c in classes:
        f1.append(200 * tp[c] / (counts[c] + freq[c]))
        scores[m,a,p,c,"F"].append(f1[-1])
        scores[m,a,p,c,"P"].append(100 * tp[c] / freq[c] if freq[c] else 0)
        scores[m,a,p,c,"R"].append(100 * tp[c] / counts[c])
    scores[m,a,p,"Macro-F1","F"].append(mean(f1))

def series(m, arm, c="Macro-F1", metric="F"):
    return [mean(scores[m,arm,p,c,metric]) for p in parts]

def four(v):
    return list(map(fmt, v + [mean(v)]))

def pair(m):
    return ("mean","mean_aug") if m == "Shallow" else ("fixed","shifted")

save("II","model " + " ".join(a+"_"+p for a in representations for p in parts+["mean"]),
     [[m] + sum([four(series(m,a)) for a in representations],[]) for m in classic+["Shallow"]])
gain, fig, pr = [], [], []
for m in nets:
    lo,hi = pair(m)
    a,b = series(m,lo),series(m,hi)
    gain.append([m,*four(a),*four(b),delta(a,b)])
    for j,p in enumerate(parts):
        fig.append([m,p,b[j],stdev(scores[m,hi,p,"Macro-F1","F"]),b[j]-a[j]])
    fig.append([m,"Mean",mean(b),"",mean(b)-mean(a)])
save("III","model baseline_P1 baseline_P2 baseline_P3 baseline_mean aug_P1 aug_P2 aug_P3 aug_mean delta_pp",gain[1:]+gain[:1])
save("figure5","model partition augmented_macro_f1_pct sample_sd_seeds delta_pp",fig)
base = {"LR":"median","SVC":"mean","RF":"median"}
for name,k,models in [("IV",0,classic+nets),("V",1,nets)]:
    save(name,"class "+" ".join(models),[[c]+[stats(series(m,base.get(m,pair(m)[k]),c)) for m in models]
                                       for c in list(classes)+["Macro-F1"]])
for c in classes:
    for m in nets:
        row = [c,m]
        for metric in ["P","R"]:
            a,b = [series(m,arm,c,metric) for arm in pair(m)]
            row.extend([stats(a),stats(b),delta(a,b)])
        pr.append(row)
save("VIII","class model baseline_precision aug_precision delta_P_pp baseline_recall aug_recall delta_R_pp",pr)
config = json.loads((DATA/"parameters.json").read_text())
rows = []
for m in classic+nets:
    spec = config[m]
    if m == "LR":
        grid = {"C":spec["C_candidates"]}
    elif m == "SVC":
        grid = {"C":spec["svc_C"],"gamma":[f"{x:g}/224" for x in spec["svc_gamma_multipliers"]]}
    elif m == "RF":
        grid = {"max_features":[14 if x["max_features"]=="sqrt" else int(x["max_features"]*224) for x in spec["candidates"]],
                "min_samples_leaf":[x["min_samples_leaf"] for x in spec["candidates"]]}
    else:
        grid = {"learning_rate":spec["rates"],"updates":spec["steps"]}
    for label, values in grid.items():
        rows.append([m,label,", ".join(map(str,dict.fromkeys(values)))])
save("VI","model hyperparameter grid",rows)
print("Verified 181 targets, 27 splits, 8634 retained candidates and 21177 predictions.")
for row in gain:
    print(row[0],row[4],"->",row[8],row[-1],"pp")
