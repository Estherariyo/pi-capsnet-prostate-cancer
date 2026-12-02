"""Component ablations (nocaps, norecon, nozonal) against the proposed model (bv1), the
baseline and the gate-disabled model, with the rule of forced_fn_analysis.py: the 17
empty-mask csPCa patients are always false negatives, whatever the model predicted.
Usage: python ablation_analysis.py <dir with slices_*.csv> <marksheet.csv>. Pure csv + numpy."""
import csv, math, json, sys
from collections import defaultdict
import numpy as np
L = sys.argv[1]; MS = sys.argv[2]
ms = defaultdict(lambda: {"cs": 0, "isup": 0})
for r in csv.DictReader(open(MS)):
    p = int(r["patient_id"]); ms[p]["cs"] |= int(r["case_csPCa"] == "YES"); ms[p]["isup"] = max(ms[p]["isup"], int(r["case_ISUP"]))
names = {"baseline": "slices_cv_baseline_fold%d.csv", "bv1": "slices_cv_segfirst_bv1_fold%d.csv", "gateoff": "slices_cv_segfirst_gateoff_fold%d.csv", "nocaps": "slices_abl_nocaps_fold%d.csv", "norecon": "slices_abl_norecon_fold%d.csv", "nozonal": "slices_abl_nozonal_fold%d.csv"}
P = {}
for m, pat in names.items():
    rows = {}
    for k in range(5):
        for r in csv.DictReader(open(f"{L}/" + pat % k)):
            p = int(r["patient_id"]); d = rows.setdefault(p, dict(fold=k, s3=0.0, s4=0.0, c3=0, c4=0, overlap=0, les=[], fp_free=[]))
            d["s3"] = max(d["s3"], float(r["prob_ge3"])); d["s4"] = max(d["s4"], float(r["prob_ge4"]))
            gr = int(r["gt_rank"]); d["c3"] |= int(gr >= 3); d["c4"] |= int(gr >= 4)
            if int(r["gt_lesion_px"]) > 0:
                d["les"].append(float(r["dice"]));
                if float(r["dice"]) > 1e-5: d["overlap"] = 1
            else:
                d["fp_free"].append(int(int(r["pred_lesion_px"]) > 0))
    P[m] = rows
def auc(y, s):
    y = np.asarray(y); s = np.asarray(s); pos = s[y == 1]; neg = s[y == 0]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))
def met(tp, fn, tn, fp):
    se = tp / (tp + fn); sp = tn / (tn + fp); ppv = tp / max(1, tp + fp)
    return dict(tp=tp, fn=fn, tn=tn, fp=fp, sens=se, spec=sp, acc=(tp + tn) / (tp + fn + tn + fp), f1=2 * ppv * se / (ppv + se) if ppv + se else 0)
def forced(m, k=None, thr="cs"):
    tp = fn = tn = fp = 0
    for p, d in P[m].items():
        if k is not None and d["fold"] != k: continue
        if thr == "cs": pos = ms[p]["cs"]; inmask = d["c3"]; pred = d["s3"] > 0.5
        else: pos = int(ms[p]["isup"] >= 3); inmask = d["c4"]; pred = d["s4"] > 0.5
        if pos:
            if inmask and pred: tp += 1
            else: fn += 1
        else:
            if pred: fp += 1
            else: tn += 1
    return met(tp, fn, tn, fp)
out = {}
for m in P:
    o = {}
    for thr in ("cs", "hg"):
        folds = [forced(m, k, thr) for k in range(5)]
        o[thr] = dict(pooled=forced(m, None, thr), folds=folds,
                      mean={x: float(np.mean([f[x] for f in folds])) for x in ("sens", "spec", "acc", "f1")},
                      sd={x: float(np.std([f[x] for f in folds], ddof=1)) for x in ("sens", "spec", "acc", "f1")})
    # AUROC with the 17 as positives at their own scores
    au = []
    for k in range(5):
        ids = [p for p, d in P[m].items() if d["fold"] == k]
        au.append(auc([ms[p]["cs"] for p in ids], [P[m][p]["s3"] for p in ids]))
    o["auroc_folds"] = au; o["auroc_mean"] = float(np.mean(au)); o["auroc_sd"] = float(np.std(au, ddof=1))
    # lesion Dice per fold, FP rate on lesion-free slices per fold
    ld = []; fpr = []
    for k in range(5):
        l = [x for p, d in P[m].items() if d["fold"] == k for x in d["les"]]; f = [x for p, d in P[m].items() if d["fold"] == k for x in d["fp_free"]]
        ld.append(float(np.mean(l))); fpr.append(float(np.mean(f)))
    o["lesion_dice_mean"] = float(np.mean(ld)); o["lesion_dice_sd"] = float(np.std(ld, ddof=1)); o["lesion_dice_folds"] = ld
    o["n_lesion_slices"] = sum(len(d["les"]) for d in P[m].values())
    o["fp_rate_free_mean"] = float(np.mean(fpr)); o["fp_rate_free_sd"] = float(np.std(fpr, ddof=1))
    o["fp_rate_free_pooled"] = float(np.mean([x for d in P[m].values() for x in d["fp_free"]])); o["n_free_slices"] = sum(len(d["fp_free"]) for d in P[m].values())
    # FN split
    seg = cls = 0; missed = set()
    for p, d in P[m].items():
        if ms[p]["cs"] and d["c3"] and not d["s3"] > 0.5:
            missed.add(p)
            if d["overlap"]: cls += 1
            else: seg += 1
    o["fn_split"] = dict(input=17, segmentation=seg, classifier=cls, total=17 + seg + cls); o["_missed"] = sorted(missed)
    out[m] = o
def corr(m, p):
    d = P[m][p]
    if ms[p]["cs"]: return bool(d["c3"] and d["s3"] > 0.5)
    return not d["s3"] > 0.5
mc = {}
pids = sorted(P["bv1"])
for a, b in [("bv1", x) for x in ("baseline", "gateoff", "nocaps", "norecon", "nozonal")] + [(x, "baseline") for x in ("gateoff", "nocaps", "norecon", "nozonal")]:
    for sub in ("all", "pos", "neg"):
        sel = [p for p in pids if sub == "all" or (sub == "pos") == bool(ms[p]["cs"])]
        n01 = sum(corr(a, p) and not corr(b, p) for p in sel); n10 = sum(corr(b, p) and not corr(a, p) for p in sel)
        n = n01 + n10; kk = min(n01, n10)
        pe = min(1.0, 2 * sum(math.comb(n, i) for i in range(kk + 1)) / 2 ** n) if n else 1.0
        chi = (abs(n01 - n10) - 1) ** 2 / n if n else 0
        mc[f"{a}_vs_{b}_{sub}"] = dict(a_only=n01, b_only=n10, p_exact=pe, chi2_cc=chi)
out["mcnemar_forced"] = mc
bm = set(out["bv1"]["_missed"])
out["overlap"] = {m: len(bm & set(out[m]["_missed"])) for m in P}
json.dump(out, open(f"{L}/ablation_analysis.json", "w"), indent=2)
for m in P:
    o = out[m]
    for thr in ("cs", "hg"):
        mm, sd, pl = o[thr]["mean"], o[thr]["sd"], o[thr]["pooled"]
        print(f"{m:8s} {thr} sens {100*mm['sens']:.1f}±{100*sd['sens']:.1f} spec {100*mm['spec']:.1f}±{100*sd['spec']:.1f} acc {100*mm['acc']:.1f}±{100*sd['acc']:.1f} F1 {mm['f1']:.3f}±{sd['f1']:.3f} pooled TP{pl['tp']} FN{pl['fn']} FP{pl['fp']} TN{pl['tn']}")
    print(f"{m:8s} AUROC {o['auroc_mean']:.3f}±{o['auroc_sd']:.3f}  lesionDice {o['lesion_dice_mean']:.3f}±{o['lesion_dice_sd']:.3f} (n={o['n_lesion_slices']})  FPrate-free {100*o['fp_rate_free_mean']:.1f}±{100*o['fp_rate_free_sd']:.1f}% pooled {100*o['fp_rate_free_pooled']:.1f}% (n={o['n_free_slices']})  split {o['fn_split']}")
for k, v in mc.items(): print(k, v)
print(out["overlap"])
for m in P: print(m, "per-fold cs sens", [round(100*f["sens"],1) for f in out[m]["cs"]["folds"]], "spec", [round(100*f["spec"],1) for f in out[m]["cs"]["folds"]])
