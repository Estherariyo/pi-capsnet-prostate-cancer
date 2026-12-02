import json, sys, statistics as st, glob, os
runs = {"p=0 (B v1)": ("bv1/logs/evaluate_cv_segfirst_fold%d.log", None),
        "p=0.15": ("bp15/logs/evaluate_cv_segfirst_bp15_fold%d.log", "single_pass"),
        "p=0.3": ("bp3/logs/evaluate_cv_segfirst_bp3_fold%d.log", "single_pass"),
        "p=0.5": ("bp5/logs/evaluate_cv_segfirst_bp5_fold%d.log", "single_pass")}
POS85 = 85  # per-fold csPCa positives incl. the 17 (83+2, 82+3, 82+3, 79+6, 82+3)
EMPTY = [2, 3, 3, 6, 3]
for name, (pat, key) in runs.items():
    f0 = pat % 0
    if not os.path.exists(f0): print(name, "missing"); continue
    se, sp, sef, dice, miss, tps, dsens = [], [], [], [], 0, 0, []
    for k in range(5):
        t = open(pat % k).read(); j = json.loads(t[t.index("{"):])
        jj = j[key] if key else j
        p = jj["csPCa_ISUP>=2 (rank>=3)"]["patient_level"]
        se.append(100 * p["sensitivity"]); sp.append(100 * p["specificity"]); dice.append(jj["dice_mean"])
        sef.append(100 * p["tp"] / (p["tp"] + p["fn"] + EMPTY[k])); miss += p["fn"]; tps += p["tp"]
        if key: dsens.append(100 * j["dual_pass"]["csPCa_ISUP>=2 (rank>=3)"]["patient_level"]["sensitivity"])
    print(f"{name}: sens {st.mean(se):.1f}±{st.stdev(se):.1f} | sens17FN {st.mean(sef):.1f}±{st.stdev(sef):.1f} | spec(17 as neg) {st.mean(sp):.1f}±{st.stdev(sp):.1f} | dice {st.mean(dice):.3f}±{st.stdev(dice):.3f} | TP {tps} missed-in-crop {miss}" + (f" | dual-pass sens {st.mean(dsens):.1f}" if dsens else ""))
