"""Reviewer-revision analysis over the per-slice CSVs written by
evaluate.py --dump-slices, for three models: baseline (parallel MiniSegCaps),
B v1 (segmentation-led cascade, gate 1->2) and gate-off (B v1 recipe with
gate_floor = gate_ceil = 1.0).

Patient score = max over that patient's validation slices of P(rank >= 3)
(identical to evaluate.py); patient call = score > 0.5.

Two reference standards:
  cache   - patient positive iff any retained slice carries lesion pixels
            (what training/evaluation saw; the 17 empty-mask csPCa patients
            count as negatives)
  marksheet - patient positive iff case_csPCa == YES in the PI-CAI marksheet
            (the 17 count as positives, i.e. as misses unless flagged)

Outputs a JSON with per-fold and pooled metrics, patient-level AUROC,
exact McNemar tests between models, the false-negative split, and
lesion-positive-slice Dice.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

MODELS = {
    "baseline": "slices_cv_baseline_fold{k}.csv",
    "bv1": "slices_cv_segfirst_bv1_fold{k}.csv",
    "gateoff": "slices_cv_segfirst_gateoff_fold{k}.csv",
}


def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p)
    tp = int(((y == 1) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    tn = int(((y == 0) & (p == 0)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    sens = tp / max(1, tp + fn); spec = tn / max(1, tn + fp)
    ppv = tp / max(1, tp + fp)
    f1 = 2 * ppv * sens / (ppv + sens) if (ppv + sens) > 0 else 0.0
    return dict(tp=tp, fn=fn, tn=tn, fp=fp, sensitivity=sens, specificity=spec,
                accuracy=(tp + tn) / max(1, len(y)), ppv=ppv, f1=f1, n=int(len(y)))


def mcnemar(correct_a, correct_b):
    a = np.asarray(correct_a); b = np.asarray(correct_b)
    n01 = int((a & ~b).sum())   # A right, B wrong
    n10 = int((~a & b).sum())   # A wrong, B right
    n = n01 + n10
    p = binomtest(n01, n, 0.5).pvalue if n > 0 else 1.0
    return dict(a_right_b_wrong=n01, a_wrong_b_right=n10, p_exact=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="/workspace/minisegcaps/logs")
    ap.add_argument("--marksheet", default="/workspace/minisegcaps/data/picai_labels/clinical_information/marksheet.csv")
    ap.add_argument("--out", default="/workspace/minisegcaps/logs/revision_analysis.json")
    args = ap.parse_args()

    ms = pd.read_csv(args.marksheet)
    ms_pos = ms.groupby("patient_id")["case_csPCa"].agg(lambda s: int((s == "YES").any()))

    per_patient = {}   # model -> DataFrame (patient_id, fold, score, cache_gt)
    lesion_dice = {}
    for m, pat in MODELS.items():
        frames = []
        dice_rows = []
        for k in range(5):
            f = os.path.join(args.logs, pat.format(k=k))
            if not os.path.exists(f):
                raise SystemExit(f"missing {f}")
            d = pd.read_csv(f)
            d["patient_id"] = d["patient_id"].astype(int)
            g = d.groupby("patient_id").agg(score=("prob_ge3", "max"),
                                            cache_gt=("gt_rank", lambda r: int((r >= 3).any())))
            g["fold"] = k
            frames.append(g.reset_index())
            les = d[d["gt_lesion_px"] > 0]
            dice_rows.append(dict(fold=k, n_lesion_slices=int(len(les)),
                                  dice_lesion_slices=float(les["dice"].mean()),
                                  dice_all_slices=float(d["dice"].mean()),
                                  n_slices=int(len(d))))
        pp = pd.concat(frames, ignore_index=True)
        pp["ms_gt"] = pp["patient_id"].map(ms_pos).astype(int)
        pp["pred"] = (pp["score"] > 0.5).astype(int)
        per_patient[m] = pp
        lesion_dice[m] = dice_rows

    out = {"models": {}, "mcnemar": {}, "notes": {}}
    empty17 = None
    for m, pp in per_patient.items():
        res = {"per_fold": [], "pooled": {}}
        for k in range(5):
            f = pp[pp["fold"] == k]
            row = {"fold": k,
                   "cache": metrics(f["cache_gt"], f["pred"]),
                   "marksheet": metrics(f["ms_gt"], f["pred"]),
                   "auroc_cache": float(roc_auc_score(f["cache_gt"], f["score"])),
                   "auroc_marksheet": float(roc_auc_score(f["ms_gt"], f["score"]))}
            row.update(lesion_dice[m][k])
            res["per_fold"].append(row)
        for ref in ("cache", "marksheet"):
            vals = {key: [r[ref][key] for r in res["per_fold"]] for key in
                    ("sensitivity", "specificity", "accuracy", "f1")}
            res["pooled"][ref] = {
                "counts": metrics(pp[f"{ref}_gt" if ref == "cache" else "ms_gt"], pp["pred"]),
                "fold_mean": {k2: float(np.mean(v)) for k2, v in vals.items()},
                "fold_sd": {k2: float(np.std(v, ddof=1)) for k2, v in vals.items()},
                "auroc_fold_mean": float(np.mean([r[f"auroc_{ref}"] for r in res["per_fold"]])),
                "auroc_fold_sd": float(np.std([r[f"auroc_{ref}"] for r in res["per_fold"]], ddof=1)),
                "auroc_pooled": float(roc_auc_score(pp["cache_gt" if ref == "cache" else "ms_gt"], pp["score"])),
            }
        res["dice"] = {
            "lesion_slices_fold_mean": float(np.mean([r["dice_lesion_slices"] for r in res["per_fold"]])),
            "lesion_slices_fold_sd": float(np.std([r["dice_lesion_slices"] for r in res["per_fold"]], ddof=1)),
            "all_slices_fold_mean": float(np.mean([r["dice_all_slices"] for r in res["per_fold"]])),
        }
        # the 17: marksheet-positive, cache-negative
        e = pp[(pp["ms_gt"] == 1) & (pp["cache_gt"] == 0)]
        empty17 = sorted(e["patient_id"].tolist())
        fn_ms = pp[(pp["ms_gt"] == 1) & (pp["pred"] == 0)]
        res["fn_split_marksheet"] = {
            "total_fn": int(len(fn_ms)),
            "fn_among_17_empty_mask": int(((fn_ms["cache_gt"] == 0)).sum()),
            "fn_with_lesion_mask": int(((fn_ms["cache_gt"] == 1)).sum()),
            "the17_flagged_positive": int((e["pred"] == 1).sum()),
            "the17_n": int(len(e)),
        }
        out["models"][m] = res

    out["notes"]["empty_mask_patients"] = empty17
    pids = per_patient["bv1"]["patient_id"].tolist()
    for a, b in (("bv1", "baseline"), ("bv1", "gateoff"), ("gateoff", "baseline")):
        A = per_patient[a].set_index("patient_id").loc[pids]
        B = per_patient[b].set_index("patient_id").loc[pids]
        for ref, col in (("cache", "cache_gt"), ("marksheet", "ms_gt")):
            ca = (A["pred"] == A[col]).to_numpy(); cb = (B["pred"] == B[col]).to_numpy()
            pos = (A[col] == 1).to_numpy(); neg = ~pos
            out["mcnemar"][f"{a}_vs_{b}_{ref}"] = {
                "overall_correct": mcnemar(ca, cb),
                "positives_sensitivity": mcnemar(ca[pos], cb[pos]),
                "negatives_specificity": mcnemar(ca[neg], cb[neg]),
            }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    for m in per_patient:
        per_patient[m].to_csv(os.path.join(args.logs, f"patients_{m}.csv"), index=False)

    # compact console summary
    for m, res in out["models"].items():
        for ref in ("cache", "marksheet"):
            p = res["pooled"][ref]
            fm, fs = p["fold_mean"], p["fold_sd"]
            print(f"{m:9s} {ref:9s} sens {100*fm['sensitivity']:.1f}+/-{100*fs['sensitivity']:.1f} "
                  f"spec {100*fm['specificity']:.1f}+/-{100*fs['specificity']:.1f} "
                  f"acc {100*fm['accuracy']:.1f} F1 {fm['f1']:.3f} "
                  f"AUROC {p['auroc_fold_mean']:.3f}+/-{p['auroc_fold_sd']:.3f} pooled {p['auroc_pooled']:.3f} "
                  f"counts {p['counts']['tp']}/{p['counts']['fn']}/{p['counts']['fp']}/{p['counts']['tn']}")
        d = res["dice"]
        print(f"{m:9s} dice all {d['all_slices_fold_mean']:.3f} lesion-only {d['lesion_slices_fold_mean']:.3f}+/-{d['lesion_slices_fold_sd']:.3f}")
        print(f"{m:9s} fn split {res['fn_split_marksheet']}")
    for k, v in out["mcnemar"].items():
        print(k, {kk: (vv["a_right_b_wrong"], vv["a_wrong_b_right"], round(vv["p_exact"], 4)) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
