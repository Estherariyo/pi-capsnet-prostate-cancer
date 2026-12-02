"""Supplementary Table S2: both models retrained on the prostate bounding-box crop.
Reads slices_bbox_{bv1,baseline}_fold{k}.csv (evaluate.py --dump-slices).
Rule as in the main analysis: a csPCa-positive patient (marksheet) without lesion
pixels in the crop is a false negative whatever the model predicts."""
import csv, json, math, os, statistics as st, sys
import numpy as np
L = sys.argv[1]; MS = sys.argv[2]; FIX = sys.argv[3]   # bbox logs dir, marksheet, forced_fn_analysis.json (fixed crop)
ms = {}
for r in csv.DictReader(open(MS)):
    p = int(r['patient_id']); ms[p] = ms.get(p, 0) | int(r['case_csPCa'] == 'YES')

def auc(y, s):
    y = np.asarray(y); s = np.asarray(s); pos = s[y == 1]; neg = s[y == 0]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))

R = {}
for m in ('bv1', 'baseline'):
    folds = []; allp = {}
    for k in range(5):
        P = {}; dall = []; dles = []
        for r in csv.DictReader(open(os.path.join(L, f'slices_bbox_{m}_fold{k}.csv'))):
            p = int(r['patient_id']); d = P.setdefault(p, [0.0, 0])
            d[0] = max(d[0], float(r['prob_ge3'])); d[1] |= int(int(r['gt_rank']) >= 3)
            dall.append(float(r['dice']))
            if int(r['gt_lesion_px']) > 0: dles.append(float(r['dice']))
        tp = fn = tn = fp = 0; y = []; s = []
        for p, (sc, inmask) in P.items():
            pred = sc > 0.5; pos = ms[p]
            y.append(pos); s.append(sc)
            if pos:
                if inmask and pred: tp += 1
                else: fn += 1
            else:
                if pred: fp += 1
                else: tn += 1
            allp[p] = (pos, bool(inmask and pred) if pos else (not pred))
        se, sp = tp / (tp + fn), tn / (tn + fp); ppv = tp / max(1, tp + fp)
        folds.append(dict(tp=tp, fn=fn, tn=tn, fp=fp, sens=se, spec=sp, acc=(tp + tn) / len(P), f1=2 * ppv * se / (ppv + se),
                          auroc=auc(y, s), dice_all=st.mean(dall), dice_les=st.mean(dles), empty=sum(1 for p, (sc, im) in P.items() if ms[p] and not im)))
    R[m] = dict(folds=folds, correct=allp)

def msd(m, key, d=1, sc=100):
    v = [f[key] for f in R[m]['folds']]
    return f"{st.mean(v)*sc:.{d}f} ± {st.stdev(v)*sc:.{d}f}"

# McNemar on positives and overall, bv1 vs baseline under the bbox crop
A, B = R['bv1']['correct'], R['baseline']['correct']
def mc(sel):
    n01 = sum(A[p][1] and not B[p][1] for p in sel); n10 = sum(B[p][1] and not A[p][1] for p in sel); n = n01 + n10
    k = min(n01, n10); pval = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return n01, n10, pval
pos = [p for p in A if A[p][0]]; allpid = list(A)
mpos, mall = mc(pos), mc(allpid)

FX = json.load(open(FIX))
def fixed(m, key, d=1, sc=100, thr='cs'):
    return f"{FX[m][thr]['mean'][key]*sc:.{d}f} ± {FX[m][thr]['sd'][key]*sc:.{d}f}"
rows = [["Metric, 5-fold mean ± SD", "Proposed, bounding-box crop", "Baseline, bounding-box crop", "Proposed, fixed crop", "Baseline, fixed crop"],
        ["csPCa positives without lesion pixels in the crop", str(sum(f['empty'] for f in R['bv1']['folds'])), str(sum(f['empty'] for f in R['baseline']['folds'])), "17", "17"],
        ["Sensitivity (%)", msd('bv1', 'sens'), msd('baseline', 'sens'), fixed('bv1', 'sens'), fixed('baseline', 'sens')],
        ["Specificity (%)", msd('bv1', 'spec'), msd('baseline', 'spec'), fixed('bv1', 'spec'), fixed('baseline', 'spec')],
        ["Accuracy (%)", msd('bv1', 'acc'), msd('baseline', 'acc'), fixed('bv1', 'acc'), fixed('baseline', 'acc')],
        ["F1", msd('bv1', 'f1', 3, 1), msd('baseline', 'f1', 3, 1), fixed('bv1', 'f1', 3, 1), fixed('baseline', 'f1', 3, 1)],
        ["AUROC", msd('bv1', 'auroc', 3, 1), msd('baseline', 'auroc', 3, 1), f"{FX['bv1']['auroc_mean']:.3f} ± {FX['bv1']['auroc_sd']:.3f}", f"{FX['baseline']['auroc_mean']:.3f} ± {FX['baseline']['auroc_sd']:.3f}"],
        ["Dice, lesion-positive slices", msd('bv1', 'dice_les', 3, 1), msd('baseline', 'dice_les', 3, 1), f"{FX['bv1']['lesion_dice_mean']:.3f} ± {FX['bv1']['lesion_dice_sd']:.3f}", f"{FX['baseline']['lesion_dice_mean']:.3f} ± {FX['baseline']['lesion_dice_sd']:.3f}"],
        ["Pooled TP / FN / FP / TN", " / ".join(str(sum(f[k] for f in R['bv1']['folds'])) for k in ('tp', 'fn', 'fp', 'tn')),
         " / ".join(str(sum(f[k] for f in R['baseline']['folds'])) for k in ('tp', 'fn', 'fp', 'tn')),
         " / ".join(str(FX['bv1']['cs']['pooled'][k]) for k in ('tp', 'fn', 'fp', 'tn')),
         " / ".join(str(FX['baseline']['cs']['pooled'][k]) for k in ('tp', 'fn', 'fp', 'tn'))]]
note = (f"Under the bounding-box crop, McNemar test of the two models on the 425 positives: {mpos[0]} detected only by the proposed model "
        f"and {mpos[1]} only by the baseline (exact p = {mpos[2]:.2f}); over all 1,476 patients {mall[0]} against {mall[1]} (p = {mall[2]:.2f}). "
        "Lesion-positive Dice is computed on the resized bounding-box patches and is not directly comparable with the fixed-crop values.")
# Where the sensitivity gain comes from: the 17 patients empty under the fixed crop vs the other 408 positives
GL = os.path.join(os.path.dirname(os.path.abspath(FIX)))
fixp = {m: {int(r['patient_id']): r for r in csv.DictReader(open(os.path.join(GL, f'patients_{m}.csv')))} for m in ('bv1', 'baseline')}
e17 = [p for p, r in fixp['bv1'].items() if r['ms_gt'] == '1' and r['cache_gt'] == '0']
rest = [p for p, r in fixp['bv1'].items() if r['ms_gt'] == '1' and r['cache_gt'] == '1']
gain = {}
for m in ('bv1', 'baseline'):
    rec = [p for p in e17 if A[p] is not None]
    gain[m] = dict(rec_det=sum(R[m]['correct'][p][1] for p in e17),
                   rest_fixed=sum(int(fixp[m][p]['pred']) for p in rest), rest_bbox=sum(R[m]['correct'][p][1] for p in rest))
note += (f" Of the 17 positives without lesion pixels in the fixed crop, {len(e17) - 2} have lesion pixels in the bounding-box crop; the proposed model "
         f"detects {gain['bv1']['rec_det']} of them and the baseline {gain['baseline']['rec_det']}. On the remaining {len(rest)} positives, detections rise from "
         f"{gain['bv1']['rest_fixed']} to {gain['bv1']['rest_bbox']} (proposed) and from {gain['baseline']['rest_fixed']} to {gain['baseline']['rest_bbox']} (baseline).")
json.dump(dict(rows=rows, widths=[3.0, 2.0, 2.0, 2.0, 2.0], note=note,
               raw={m: R[m]['folds'] for m in R}, mcnemar_pos=mpos, mcnemar_all=mall),
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's2_rows.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
for r in rows: print(' | '.join(r))
print(note)
