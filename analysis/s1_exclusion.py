"""Supplementary Table S1: patient-level csPCa metrics with the 17 empty-mask
csPCa patients excluded (n = 1,459: 408 positives, 1,051 negatives)."""
import csv, json, statistics as st, numpy as np
ms = {}
for r in csv.DictReader(open("marksheet.csv")):
    p = int(r["patient_id"]); ms[p] = ms.get(p, 0) | int(r["case_csPCa"] == "YES")
names = {"bv1": "slices_cv_segfirst_bv1_fold%d.csv", "baseline": "slices_cv_baseline_fold%d.csv", "gateoff": "slices_cv_segfirst_gateoff_fold%d.csv"}
def auc(y, s):
    y = np.asarray(y); s = np.asarray(s); pos = s[y == 1]; neg = s[y == 0]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))
out = {}
for m, pat in names.items():
    folds = []
    for k in range(5):
        P = {}
        for r in csv.DictReader(open("logs/" + pat % k)):
            p = int(r["patient_id"]); d = P.setdefault(p, [0.0, 0])
            d[0] = max(d[0], float(r["prob_ge3"])); d[1] |= int(int(r["gt_rank"]) >= 3)
        ids = [p for p in P if not (ms[p] == 1 and P[p][1] == 0)]   # drop the 17
        y = [P[p][1] for p in ids]; s = [P[p][0] for p in ids]; pr = [int(v > 0.5) for v in s]
        tp = sum(a and b for a, b in zip(y, pr)); fn = sum(a and not b for a, b in zip(y, pr))
        tn = sum((not a) and (not b) for a, b in zip(y, pr)); fp = sum((not a) and b for a, b in zip(y, pr))
        se, sp = tp / (tp + fn), tn / (tn + fp); ppv = tp / (tp + fp)
        folds.append(dict(n=len(ids), pos=tp + fn, tp=tp, fn=fn, fp=fp, tn=tn, sens=se, spec=sp, acc=(tp + tn) / len(ids),
                          f1=2 * ppv * se / (ppv + se), auroc=auc(y, s)))
    out[m] = folds
    f = lambda k, sc=100: f"{st.mean(x[k] for x in folds)*sc:.1f} ± {st.stdev(x[k] for x in folds)*sc:.1f}"
    g = lambda k: f"{st.mean(x[k] for x in folds):.3f} ± {st.stdev(x[k] for x in folds):.3f}"
    print(m, "n", sum(x["n"] for x in folds), "pos", sum(x["pos"] for x in folds), "| acc", f("acc"), "sens", f("sens"), "spec", f("spec"), "F1", g("f1"), "AUROC", g("auroc"),
          "| pooled TP/FN/FP/TN", sum(x["tp"] for x in folds), sum(x["fn"] for x in folds), sum(x["fp"] for x in folds), sum(x["tn"] for x in folds))
json.dump(out, open("logs/s1_exclusion.json", "w"), indent=1)
